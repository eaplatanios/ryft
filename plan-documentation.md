# Ryft Documentation: Website, Guides, and READMEs

**Status:** proposed plan; nothing in it is implemented yet

**Date:** 2026-12-07

**Revised:** 2026-12-07, after an external review. Each point of the review was checked against the source before it
was adopted. The main changes are a much simpler XLA example that is now verified (section 8), no inline Rust in
pages instead of page doctests (section 5.2), a rustdoc build that covers feature-gated APIs and leaves out internal
crates (section 5.6), README corrections moved to phase 1, and a first publication with a small set of pages
(section 12). A second review pass added a build script defect that blocks the rustdoc build (section 5.6), the
remaining README code blocks that do not compile (section 2.3), and a cleaner split between phase 1 and the first
publication. Revised again on 2026-12-08 with hosting on GitHub Pages (section 5.7), tabs for the kernel compilers
(section 5.3), and extensibility as a main message of the entry page and the READMEs (section 8.5).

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
6. **The entry page example already works on both backends.** A 60-line program that defines a small model, takes
   gradients, and trains with Adam was compiled and run against the current tree through the `ryft` facade, on
   built-in arrays and on XLA (section 8). The training loop is the same text in both tabs.
7. **Show that Ryft is built to be extended.** The core does not depend on any backend, and the XLA backend does not
   depend on any kernel compiler. Backends (e.g., built-in arrays and XLA) and kernel compilers (e.g., cuTile,
   Triton, and Mosaic GPU) are separate crates that plug in through public traits. The entry page, the main README,
   and the crate READMEs say this with one shared diagram and concrete links (section 8.5).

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
- README code blocks are not compiled anywhere, and several would not compile or run as written (section 2.3).
- Documentation builds of `ryft-xla-sys` fail when a platform feature is enabled. Its build script returns early when
  `DOCS_RS` is set, before it emits the `RYFT_PJRT_PLUGIN_*` variables, and `src/lib.rs` reads those with `env!`
  whenever a platform feature is on. This affects docs.rs and the `/api/` build alike (section 5.6).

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
| `crates/ryft-kernels/README.md` line 65              | Says values staged by `ryft-xla` do not implement `KernelCall`. `ryft_xla::Array` does (`kernels/staging.rs`), and so do the traced array values inside compiled and batched functions (`ryft-kernels/src/authoring.rs`), so a `#[kernel]` function can be called on XLA arrays directly in both cases. |
| `crates/ryft-macros/README.md` first example         | Uses `ZeroOperation<DataType>` with `Value<Type = DataType>`. The matching rustdoc example in `lib.rs` uses `ArrayType`, so the README example is out of date. |
| `crates/ryft-mlir/README.md` second example          | Calls `ryft::mlir::dialects::...` inside a crate that does not depend on `ryft`, so it cannot compile as a doctest of `ryft-mlir`. |
| `crates/ryft-macros/README.md` second example        | Marked `rust,ignore`, so it is never compiled.                                                   |
| `crates/ryft-pjrt/README.md` both examples           | Use `?` inside a `main` that has no return type.                                                 |
| `crates/ryft-checkpoints/README.md` example          | Uses `?` with no enclosing function and opens `gpt2/model.safetensors`, which needs a download.   |
| `crates/ryft-triton/README.md` example               | Marked `rust,ignore`, and it uses a `definition` that the snippet never defines.                 |
| `crates/ryft/examples/stable_hlo_matmul.rs`          | Header comment still says "once `ryft-core` lands its higher-level frontend".                     |
| `CONTRIBUTING.md` lines 18 to 21 and 39 to 112       | Describe an Astro and mdBook site under `docs/`, `docs.yaml`, and an `.mdx` workflow. None exist. |

### 2.4 The earlier documentation site

Commit `6214ff7bc` (2026-05-17) added a site with two parts, which were an Astro, Tailwind, and Solid.js landing
site and an mdBook called "The Ryft Book" with 12 short placeholder chapters, deployed to GitHub Pages with a
`CNAME` for `ryft.dev`, a domain that the project does not own.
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
- **The crates are layered so that Ryft can be extended.** `ryft-core` depends only on `ryft-macros`, so the core
  knows no backend. `ryft-xla` is a backend built on the public traits of the core (i.e., `Context`, `Value`, and
  `Operation`), and it reaches each platform (i.e., CPU, CUDA, ROCm, TPU, Neuron, Metal, and MPS) through a PJRT
  plugin. `ryft-kernels` defines the kernel language and the `KernelCompiler` trait, and neither it nor `ryft-xla`
  depends on a kernel compiler. `ryft-cuda`, `ryft-triton`, and `ryft-mosaic` add compilers from the outside, through
  `KernelCompiler`, `KernelCustomCallAdapter`, and `RuntimeProvider`. No current README or page says any of this.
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
- A reader of the entry page or the main README learns in the first screen that Ryft is built to be extended, which
  backends and kernel compilers exist today, and where to start when adding one.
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

Use **mdBook 0.5 as a single site**, with `mdbook-tabs` and `mdbook-katex`. Links are checked by `lychee` over the
assembled output (section 5.6) rather than by `mdbook-linkcheck2`, which runs during the book build, before the API
reference is in place, and would reject every link from a guide into `/api/`.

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

crates/ryft-docs/              unpublished crate (`publish = false`) that owns all guide code
├── Cargo.toml                 backend-free crates always, native crates optional behind `xla` (see below)
└── src/
    ├── lib.rs                 module tree, README synchronization tests
    └── guides/<section>/<page>.rs       code for one page on the built-in backend, with unit tests
        guides/<section>/<page>_xla.rs   the same examples on XLA, behind the `xla` feature
```

Key `book.toml` settings are `site-url = "/ryft/"` (the site is served under the repository name, see section 5.7),
`edit-url-template` pointing at `docs/src`, the Rust playground "run" button turned off (the playground cannot build
Ryft), and `[rust] edition = "2024"`. No `cname` is set, because there is no custom domain.

Two details of the `ryft-docs` manifest matter from the start.

- **Native crates are optional.** `ryft-mlir`, `ryft-pjrt`, `ryft-triton`, and `ryft-mosaic` depend on `ryft-xla-sys`
  unconditionally, and `ryft` enables `xla` by default. `ryft-docs` therefore depends on `ryft` with default features
  off, and on `ryft-xla`, `ryft-cuda`, `ryft-triton`, and `ryft-mosaic` only behind its own `xla` feature. Otherwise
  the built-in backend tests would still run the `ryft-xla-sys` build script and need the native archive. The kernel
  compiler tabs (section 5.3) add three more features, `cutile`, `triton`, and `mosaic-gpu`, with the same names and
  dependencies as the features of `ryft-experimental`.
- **Binary size on macOS.** The unit test binary of `ryft-core` already needed `strip = "symbols"` to stay under the
  2 GiB limit for executables on macOS (see the workspace `Cargo.toml`). The `ryft-docs` test binary links the XLA
  archive and many generic instantiations, so phase 1 measures it and adds
  `[profile.test.package.ryft-docs] strip = "symbols"` if it is anywhere near the limit. If it keeps growing, the
  tests split into a few targets by section (e.g., core, XLA, and kernels), which bounds the size and still keeps the
  number of link steps small.

### 5.2 Tested code

Two mechanisms cover every code block that a reader can see.

1. **Guide code lives in `ryft-docs`.** Each example is a complete top-level function between
   `// ANCHOR: name` and `// ANCHOR_END: name` comments. Pages include it with
   `{{#include ../../../crates/ryft-docs/src/guides/...rs:name}}`. A unit test in the same file calls the function
   and asserts on its result. Using one library crate (rather than one example binary per page) means one test binary
   and one link step, which matters because binaries that link `ryft-core` and the XLA archive are large.
2. **README code is doctested.** A crate adds
   `#[cfg(doctest)] #[doc = include_str!("../README.md")] struct ReadmeDoctests;` to its `lib.rs`. README blocks
   must be complete programs without hidden `#` lines, because GitHub and crates.io show those lines. Three crates
   need care.
   - The main README belongs to `ryft`, so the path is `"../../../README.md"`, and `ryft` needs `ryft-optimizers` as a
     development dependency unless the facade re-exports it (section 11). The dependency is acyclic.
   - `ryft-macros` is a procedural macro crate with no dependency on `ryft`, so its README examples cannot compile
     there. `ryft-macros-tests`, which already depends on `ryft`, `ryft-core`, and `ryft-kernels`, hosts that doctest.
   - README examples in `ryft-mlir` and `ryft-pjrt` must use their own crate paths, not `ryft::mlir` or `ryft::pjrt`.

Pages contain **no inline Rust**. Every `rust` block under `docs/src` consists of an `{{#include}}` line and nothing
else, including three-line snippets. An earlier draft of this plan also doctested the pages themselves with
`include_str!`. That cannot work, because rustdoc reads the raw Markdown before mdBook expands the includes and would
try to compile each `{{#include ...}}` line as Rust. One rule is simpler than a third mechanism, and it gives every
snippet formatting and editor support.

Rules that keep this honest:

- A test in `ryft-docs` scans `docs/src/**/*.md` and fails on any `rust` block that holds anything other than a
  single include of a region that exists.
- `rust,ignore` is not allowed on the site or in READMEs. `rust,no_run` is allowed for code that needs a GPU, a
  native archive built with GPU support (e.g., the Triton compiler reports that compilation is unavailable with the
  CPU archive), a download, or a multi-process launch. Such code still compiles. `compile_fail` is allowed where the
  point is that something is rejected.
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
allocator options and profile-guided optimization) show the CUDA-specific code directly and mark it `no_run` in CPU
CI. Kernels have their own tabs, described at the end of this section.

To keep the tabs small, model and loss code is written once over `A: ArrayOperations` and shown above the tabs. Each
tab then shows one complete function (e.g., `main`), so the included region starts at column zero and can be copied
and run. The two functions differ only in where the arrays live and how results are read back, because Ryft recovers
the execution context from the arrays themselves. On XLA that means a `Session::new()` and a `session.place(...)`
before the computation and a `copy_to_host()` when printing (section 8.2). Neither tab names a context type.

Pages that apply to one backend have no tabs. Compilation, sessions, export, and the XLA pages are XLA-only. Program
rendering and interpretation examples use the built-in backend.

**Kernel compiler tabs.** The kernel pages use a second tab group, with one tab per kernel compiler (i.e.,
**"cuTile"**, **"Triton"**, and **"Mosaic GPU"**). It has its own `global` key, so the choice of compiler is
remembered across the kernel pages and does not move the backend tabs. This fits how kernels work in Ryft. A
`#[kernel]` function does not depend on any compiler, and the compiler is chosen when the session is created, through
a `KernelCompilerBinding` in the compilation options of the session. The same kernel then runs on a GPU by calling its
function on XLA arrays. The tests of `ryft-experimental` already run one shared kernel (`vector_add`) through all three
compilers with code that is generic over the compiler, so the tabs show a difference that is real and small.

A page with these tabs has three parts.

1. **The kernel, shown once above the tabs.** It is also called on built-in arrays there, which runs the reference
   interpreter on the host and gives the expected result. This part needs no GPU and runs in CPU CI.
2. **The tabs, with one complete function per compiler** that creates the session (e.g.,
   `fn session() -> Result<Session, Box<dyn Error>>`). Each tab shows the `Cargo.toml` features it needs, what the
   compiler needs installed, and the code. The functions differ in three places only.

   | Tab        | Runtime provider added to the session | Compiler, target, and options                                         | Custom call adapter           |
   |------------|---------------------------------------|-----------------------------------------------------------------------|-------------------------------|
   | cuTile     | `ryft_cuda::xla::runtime_provider()`    | `ryft_cuda::kernels::cutile`, with a Python interpreter that has cuTile | `CuTileCustomCallAdapter`     |
   | Triton     | `ryft_cuda::xla::runtime_provider()`    | `ryft_triton::kernels`, with `Target::Cuda { major, minor }`            | `TritonCustomCallAdapter`     |
   | Mosaic GPU | None, because PJRT runs these kernels  | `ryft_mosaic::kernels::gpu`                                            | `MosaicGpuCustomCallAdapter`  |

3. **The call, shown once below the tabs.** It places the inputs on the session, calls the kernel function, copies
   the result to the host, and compares it with the result of the interpreter.

Rules for these tabs.

- **One kernel for all tabs.** The example kernel must be in the subset that all three compilers support. Triton is
  the narrowest (i.e., `F32` arrays with static shapes). The first choice is `vector_add`, which the existing tests
  cover on all three. Features that only one compiler has (e.g., the extension operations of Mosaic GPU, which need
  `KernelCompilerBinding::new_with_extensions`) are shown on the page of that compiler, without tabs.
- **Testing.** The code in the tabs is `no_run`. It is compiled in CPU CI with the three features enabled, and it
  runs on a GPU machine behind the environment variables that the existing kernel tests use (e.g.,
  `RYFT_PJRT_RUN_TRITON_KERNELS=1`). A tab is added only after its code has run on a GPU.
- **Maturity is stated in the tab.** Mosaic GPU is experimental and needs a recent NVIDIA GPU, and its tab says so
  in one line and links to Platform Support.
- **No tabs for compilers that cannot run.** Mosaic TPU and ROCm have rows in the Platform Support matrix and no tab.

### 5.4 Output and rendered programs

JAX pages show the output of each cell. Ryft pages should too, without a page build that executes code.

- Each test asserts on the printed value or rendered program with a string literal. The page includes that literal as
  a `text` block by region, so the output on the page is the string that the test checked.
- Rendered programs (e.g., the result of `trace` or the residuals of a rematerialized function) follow the existing
  snapshot wrapping style of the repository.
- Exact strings suit programs, shapes, types, and integers. Floating-point results can differ in the last digits
  between x86-64, Arm, and CUDA, so examples print them with modest precision (e.g., `{:.4}`). The displayed output
  comes from the built-in backend test, which is deterministic, and the XLA test compares numerically with a
  tolerance.

### 5.5 Math, diagrams, and callouts

- **Math:** `mdbook-katex`, which renders at build time and has none of the delimiter problems of the built-in
  MathJax support.
- **Diagrams:** box-drawing diagrams in `text` blocks, as the documentation guidelines already require for rustdoc.
  mdBook's content column defaults to 750 px, which is narrower than rustdoc's 960 px, so the spike in phase 0
  measures how many columns fit and either sets a narrower budget for guide diagrams or widens the column in
  `docs/theme`. `mdbook-mermaid` is added only if a guide needs a graph that is too dense for that format.
- **Callouts:** the built-in `> [!NOTE]`, `> [!TIP]`, and `> [!WARNING]` syntax, which also renders on GitHub.
- **"In JAX" notes:** the built-in callouts cannot collapse, so these use a `<details>` element with an "In JAX"
  summary, styled in `docs/theme`. A blank line after the summary keeps the Markdown inside it rendering.

### 5.6 API reference and docs.rs

- The site publishes the rustdoc of `main` under `/api/`. Guides link to it with relative links, and a link checker
  (i.e., `lychee` over the assembled output) verifies that every linked item exists. A renamed or removed API then
  breaks the documentation build, which is the second guard against staleness.
- The rustdoc build needs three things that a plain `cargo doc --workspace --no-deps` does not give.
  - **Feature-gated APIs.** Much of what the guides link to is behind features that are off by default (e.g.,
    `ryft::cuda` behind `cutile`, the `xla` modules of `ryft-cuda`, `ryft-triton`, `ryft-mosaic`, `ryft-rocm`, and
    `ryft-checkpoints`, the `object-store` and `zarr` features of `ryft-checkpoints`, and the platform plugin loaders
    of `ryft-pjrt`). The build runs with `DOCS_RS=1`, under which the `ryft-xla-sys` build script returns before it
    downloads or links anything, so these features can be enabled without native artifacts. The build uses an
    explicit feature list per crate rather than `--all-features`, which would also turn on `generate-bindings` in
    `ryft-xla-sys` (and with it `bindgen`) and the testing and benchmarking features of `ryft-xla`.
  - **One invocation.** All published crates and their features go into a single
    `DOCS_RS=1 cargo doc --no-deps -p <crate> ... --features <crate>/<feature>,...` command, not one command per
    crate. Features are then resolved once for the whole set, and rustdoc writes its shared files (i.e., the search
    index and the lists of trait implementors across crates) in one pass.
  - **A build script fix.** Today `DOCS_RS=1` with any platform feature fails to compile `ryft-xla-sys`
    (section 2.2). The build script has to emit empty `RYFT_PJRT_PLUGIN_*` values before it returns in the `DOCS_RS`
    branch. This is a prerequisite for the `/api/` build and for docs.rs, and it is the first item of phase 1.
  - **Published crates only.** The build excludes `ryft-docs`, `ryft-experimental`, `ryft-experiments`, and
    `ryft-macros-tests`, so internal crates do not appear under `/api/`.
  - **Feature labels.** If `doc_cfg` is still unstable on the toolchain that docs.rs uses, each crate needs
    `#![cfg_attr(docsrs, feature(doc_cfg))]`, and the workspace needs `check-cfg = ['cfg(docsrs)']` under
    `[lints.rust]` so the pinned stable toolchain does not warn about an unknown `cfg`. docs.rs passes
    `--cfg docsrs` on its own.
- Released versions are on docs.rs. Every published crate gets a `[package.metadata.docs.rs]` section that selects
  the same features as the `/api/` build. Each crate's docs.rs build must be checked once without network access.
- Every published crate sets `documentation` to its own docs.rs page and `homepage` to the site.
- `ryft-core` and `ryft-macros` get crate-level documentation (section 10).

### 5.7 Hosting and CI

- **Hosting:** GitHub Pages for the existing repository, which serves the site at
  `https://eaplatanios.github.io/ryft/`. It needs no domain, no new account, and no new service. Pull request
  previews are the one thing it lacks, and the build artifact can be downloaded instead.
- **Why not `ryft.github.io`:** that address belongs to whoever owns the GitHub account named `ryft`, and that
  account is a personal account of someone else (checked 2026-12-07), so it is not available. An organization with
  another name would work the same way (e.g., `ryft-rs`, which did not exist on that date, would give
  `ryft-rs.github.io`). It would need a new organization and either moving the repository into it or deploying into
  a second repository, so it is an option for later and not a prerequisite.
- **Why not docs.rs for the guides:** docs.rs builds rustdoc for one published crate version at a time. It cannot
  serve an mdBook, and guides written as rustdoc modules would lose the tabs, the entry page, and the navigation
  across crates. They would also update only when a crate is published, while the site follows `main`. docs.rs stays
  the API reference for releases (section 5.6).
- **Keeping the address changeable:** every link inside the book and from the book into `/api/` is relative, so the
  site does not depend on the `/ryft/` prefix. Moving to a custom domain later is a change to `site-url` and a
  `cname` entry, and GitHub Pages then redirects the old `github.io` address to the domain. The absolute address
  appears only in READMEs, the `homepage` fields, and rustdoc "Guides" links. A test in `ryft-docs` keeps those in
  one form, so a move is one search and replace.
- **`docs.yaml` workflow**, on pull requests and pushes to `main` that touch `docs/**`, `crates/**`, any
  `README.md`, `Cargo.toml`, `Cargo.lock`, `rust-toolchain.toml`, or the workflow file itself, so changes to the
  toolchain, the workspace dependencies, and the workflow run the checks too:
  1. Build the book and fail on warnings.
  2. Run `cargo test -p ryft-docs` on the built-in backend.
  3. Run `cargo test -p ryft-docs --features xla` on the XLA CPU plugin.
  4. Run the README doctests of every crate that has a README example.
  5. Build the rustdoc as section 5.6 describes with warnings denied, assemble it under `/api/`, and run `lychee`
     over the whole output, which checks links within the book and from the book into the API reference together.
  6. On `main` only, deploy to GitHub Pages. This step is added in phase 2a. In phase 1 the workflow builds and
     checks only, so the public address does not show a one-page site before the first publication.
- **Caching and runner size:** the XLA job caches `~/.cache/ryft/xla`, which is where the `ryft-xla-sys` build
  script extracts the native archive, keyed by the pinned XLA and JAX commits, and it sets `CARGO_INCREMENTAL=0` as
  the existing artifact workflow does. Phase 1 confirms that a standard hosted runner has the disk and memory to link
  `ryft-docs` with the XLA archive. The local debug binary of the entry page example was 335 MB with debug
  information off, so this is expected to fit.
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
"Guide pages" section so the rules have one home (phase 1). That section states which of the existing rustdoc rules
carry over. Terminology, American spelling, hyphenation, "function" for methods, the "i.e.," and "e.g.,"
parentheticals, sparing use of colons and semicolons, and box-drawing diagrams all apply to guides. The rules that are
specific to rustdoc (e.g., `# Parameters` sections, intra-doc links, and the 120-column reflow of doc comments) do
not. It also records one exception to the Rust conventions, which is that guide and README examples return
`Result<(), Box<dyn std::error::Error>>` from `main` instead of a crate-specific error type, because they combine
errors from several crates and should read like user code.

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
| Quickstart **(added)**        | One page in the style of "How to think in JAX". Arrays, operations and `?`, gradients, batching, compilation, random numbers, and printing. It is self-contained, so it explains random state and splitting itself (enough to initialize weights) and does not send the reader to pages that are written later. | Both | P0 |
| Ryft for JAX Users **(added)** | A table from JAX names to Ryft names (e.g., `grad`, `vmap`, `jit`, pytrees, `jax.checkpoint`, `custom_jvp`, `shard_map`, `jax.export`, Optax, Orbax, and Pallas), then the main differences, which are explicit errors, explicit contexts, no implicit scalar broadcasting, and static types. | None | P0 |

### Core Concepts

| Page                                   | Covers                                                                                  | Tabs     | Priority |
|----------------------------------------|-----------------------------------------------------------------------------------------|----------|----------|
| Parameter Structures **(added)**       | `Parameterized` and its derive, leaves and paths, mapping and filtering, `Parameterwise` arithmetic. The equivalent of JAX pytrees. It comes first because the entry page example starts with `#[derive(Parameterized)]`. | Built-in | P0 |
| Backends and Contexts                  | What a value, a type, a backend, and a context are. Eager execution and tracing. How Ryft finds the context from the arrays, and the few cases that need `in_context` (e.g., empty inputs and array IR values on XLA). Which backend to use for what, and that a backend is a separate crate built on public traits of the core. | Both | P0 |
| Writing Backend-Independent Code       | The `A: ArrayOperations` bound, what it includes, and what to do when a function also differentiates. | Both | P0 |
| Errors and Operators **(added)**       | `Result` everywhere, the operator sugar, why examples clone before `+` and `*`, when operators panic and when they poison a tracer, the error types. It is in the launch set because the first example already shows `?` and `.clone()`. | Built-in | P0 |
| Transforms and Programs **(added)**    | How transforms work by running a function on tracers. `trace`, reading a rendered program, `interpret`, and how transforms compose. | Built-in | P0 |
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
| A Complete Training Loop     | The entry page example grown into a realistic loop. A compiled step with donation, feeding mini-batches from the host (i.e., `session.place` per batch, fixed or bucketed batch shapes so the step is not recompiled, and which readbacks make the loop wait for the device), checkpoints, and resuming. | XLA | P1 |
| Models                       | `ryft-models`. How models are written as plain parameter structures, layers as functions, tokenizers, and the Inkling 2 importer. | Both | P2 |

### Kernels

| Page                            | Covers                                                                                          | Tabs     | Priority |
|---------------------------------|-------------------------------------------------------------------------------------------------|----------|----------|
| The Kernel Language             | `#[kernel]`, inputs and outputs, grids, block mappings, masking at boundaries, running a kernel on the host, verification. | Built-in | P1 |
| Using Kernels in Programs **(added)** | One kernel run with each compiler, in kernel compiler tabs (section 5.3). Then calling a `#[kernel]` function inside compiled and batched functions, and the `stage_kernel_with_*` functions for derivative rules, fallbacks, and kernels without inputs. | Kernel compilers | P2 |
| CUDA                            | The cuTile compiler, its toolchain, its options, and launching precompiled CUDA artifacts with `ryft-cuda`. | None | P2 |
| Triton                          | The Triton compiler, the supported subset, targets, and options.                                 | None     | P2       |
| Mosaic GPU                      | The Mosaic GPU compiler, targets, options, extension operations, and its experimental status.    | None     | P2       |
| Tuning and Ahead-of-Time Bundles **(added)** | Schedule tuning and compiling kernels ahead of time.                                | Kernel compilers | P2 |

"Using Kernels in Programs" is the page that shows the same kernel on every compiler. The three compiler pages then
cover only what is specific to each one, so the setup code is not repeated on them.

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
| Architecture and Extension Points **(added)** | The crate layers in one diagram, then one table of what can be added (i.e., a backend, a platform, a kernel compiler, an operation, a transform rule, a lowering rule, an optimizer, and a checkpoint format), the trait to implement for each, the crate in this repository that already does it, and the guide to read (section 8.5). | None | P0 |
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
- Totals are 64 pages, of which 24 are P0, 19 are P1, and 21 are P2.

## 8. Entry Page and Main README Example

### 8.1 The example

The program below defines a two-layer perceptron, computes a mean squared error, takes gradients, and trains with
Adam on the XOR problem. Both versions of `main` were compiled and run against the current tree on 2026-12-07, in a
throwaway crate that depended on `ryft` (with its default `xla` feature) and on `ryft-optimizers`. The XLA version
ran on the CPU plugin. It has not been run on CUDA yet.

The model, the loss, and the data are written once and are shown above the tabs. The model and the loss work on
every backend. `xor_problem` builds the data and the initial model as host arrays. It returns `ProgramError`, which is
the only error that `Array::matrix` and `Array::vector` return, so it matches `forward` and `loss`, and
`Box<dyn std::error::Error>` stays in `main` alone. The version that was compiled returned the boxed error from
`xor_problem` as well. That one signature is the only difference from the code below, and phase 1 compiles this form.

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

/// An initial model, and the four examples of the XOR problem with their targets.
fn xor_problem() -> Result<(Mlp<Array>, Array, Array), ProgramError> {
    let inputs = Array::matrix(4, 2, vec![-1.0f32, -1.0, -1.0, 1.0, 1.0, -1.0, 1.0, 1.0])?;
    let targets = Array::matrix(4, 1, vec![-1.0f32, 1.0, 1.0, -1.0])?;
    let model = Mlp {
        hidden: Linear {
            weights: Array::matrix(2, 4, vec![0.5f32, -0.4, 0.3, 0.2, -0.3, 0.6, 0.2, -0.5])?,
            bias: Array::vector(vec![0.0f32; 4])?,
        },
        output: Linear {
            weights: Array::matrix(4, 1, vec![0.4f32, -0.5, 0.3, 0.2])?,
            bias: Array::vector(vec![0.0f32])?,
        },
    };
    Ok((model, inputs, targets))
}
```

The "Built-in arrays" tab:

```rust
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let (mut model, inputs, targets) = xor_problem()?;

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
            println!("step {step:>3}: loss = {:.4}", loss.elements::<f32>()?[0]);
        }
    }
    println!("predictions = {:.3?}", model.forward(&inputs)?.elements::<f32>()?);
    Ok(())
}
```

Values are read with `elements::<f32>()`, which checks the requested element type against the data type of the
array and prints `f32` values without the extra digits that widening to `f64` shows.

### 8.2 The XLA tab

The XLA version of `main` differs in three places. It creates a session, moves the model and the data to the device
with one `place` call, and copies values back to the host before printing them. The training loop itself is the same
text, because `differentiate_at` and the optimizer find the session from the arrays. This is the function as it was
compiled, with nothing left out, so the tab can be copied and run together with the shared block.

```rust
use ryft::xla::{PlacementOptions, Session};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let (model, inputs, targets) = xor_problem()?;

    // A CUDA GPU if a CUDA feature is enabled and a GPU is present, and the CPU otherwise.
    let session = Session::new()?;
    let (mut model, inputs, targets) = session.place((model, inputs, targets), PlacementOptions::default())?;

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
            println!("step {step:>3}: loss = {:.4}", loss.copy_to_host()?.elements::<f32>()?[0]);
        }
    }
    println!("predictions = {:.3?}", model.forward(&inputs)?.copy_to_host()?.elements::<f32>()?);
    Ok(())
}
```

Both versions printed the same output.

```text
step   0: loss = 1.3196
step  50: loss = 0.0767
step 100: loss = 0.0001
step 150: loss = 0.0000
predictions = [-1.000, 1.000, 1.000, -1.000]
```

The 200 eager steps on the XLA CPU plugin took under one second, including compilation of each operation on first
use.

Three facts make this version this small, and each was checked in the source and then by running it.

- Host arrays can be placed directly. `ryft::Array` is a host value that `Session::place` uploads, so a whole
  parameter structure of host arrays moves in one call. `PlaceInput` is needed only to mix kinds of leaves in one
  structure (e.g., host arrays next to arrays that are already on a device).
- No context is named. A `ryft::xla::Array` knows its session, and `differentiate_at` recovers the context from the
  first leaf of its input. `mlp.rs` passes a context explicitly only because its generic `train` function also runs
  over array IR values, which cannot recover a session from every leaf.
- `ryft-optimizers` runs eagerly on XLA arrays without changes.

An earlier draft of this section used `ProjectedContext`, `in_context`, and `PlaceInput`. None of them is needed,
and they should not appear on the entry page.

One question is left for phase 0, which is whether a third variant that wraps the step in `jit` belongs on the entry
page or only in the Quickstart. The recommendation is to keep the entry page eager and show the compiled step in the
Quickstart, because the compiled version adds type annotations that distract from the loop.

### 8.3 Entry page layout

1. Title and one sentence that says what Ryft is. The sentence includes that Ryft is built to be extended with new
   backends, kernel compilers, and operations.
2. Three cards, which are "Arrays and operations on any backend", "Transforms: differentiation, batching, and
   compilation", and "Built to be extended: backends, kernel compilers, operations, and transform rules plug in
   through public traits". Running on CPUs, GPUs, and other accelerators moves into the third card, as what the XLA
   backend provides.
3. The example above in tabs, with its output. One sentence under it points out that the two tabs are two backends
   running the same model code.
4. Three links, to Installation, the Quickstart, and Ryft for JAX Users.
5. A "Built to be extended" section (section 8.5), with the diagram, the list of what exists today, and a link to
   Architecture and Extension Points.
6. A list of the guide sections with one line each.
7. The crates that build on the core (i.e., optimizers, checkpoints, models, and kernels).

### 8.4 Main README layout

1. Title, one-paragraph description, and badges for crates.io, docs.rs, and the guide. The description says that
   Ryft is built to be extended and names the backends and kernel compilers that exist today.
2. An accurate status note that says the APIs still change and no longer says the core is unusable.
3. The built-in arrays version of the example, then a short "Run it on a GPU" block with the `Cargo.toml` feature
   line and the three changed places, and a link to the Quickstart.
4. A "Built to be extended" section (section 8.5). Its diagram is also the crate map, so the README has one diagram
   and not two. A table with one line per crate follows it.
5. A feature list with links to the guides.
6. Installation in brief, with a link to the Installation page.
7. Why "Ryft", license, and acknowledgements, unchanged.

The low-level StableHLO example leaves the main README. It stays as `examples/stable_hlo_matmul.rs` and is shown in
the `ryft-mlir` and `ryft-pjrt` READMEs and on the Low-Level Bindings page.

### 8.5 The "Built to be extended" section

The entry page and the main README carry the same section, and the Architecture and Extension Points page expands
it. It has three parts.

**A diagram of the layers.** It shows the core in the middle, what plugs in below it, and what builds on top. The
sketch below is a starting point, and the spike of phase 0 measures how wide it can be on the site.

```text
        your code       ryft-models       ryft-optimizers       ryft-checkpoints
┌──────────────────────────────────────────────────────────────────────────────┐
│ ryft-core      arrays, operations, programs, and transforms                  │
│ ryft-kernels   the kernel language                                           │
└───────────────────┬──────────────────────────────────────┬───────────────────┘
                    │ backends                             │ kernel compilers
     ┌──────────────┴──────────────┐        ┌──────────────┴──────────────┐
     │ built-in arrays (ryft-core) │        │ cuTile      (ryft-cuda)     │
     │ XLA (ryft-xla)              │        │ Triton      (ryft-triton)   │
     │   CPU, CUDA, and others     │        │ Mosaic GPU  (ryft-mosaic)   │
     │ your backend                │        │ your compiler               │
     └─────────────────────────────┘        └─────────────────────────────┘
```

**What exists today, and how it plugs in.** A short list, with each claim stated as a fact about the code.

- Backends. Built-in arrays ship in `ryft-core`. XLA is a separate crate that uses only public traits of the core,
  and it runs on CPUs, NVIDIA GPUs, and other accelerators through PJRT plugins.
- Kernel compilers. One `#[kernel]` function compiles with cuTile, Triton, or Mosaic GPU, and it also runs on the
  host. Each compiler is its own crate, and the XLA backend does not depend on any of them. The line links to the
  page with the kernel compiler tabs (section 5.3).
- Operations and transform rules. A new operation is a type that implements `Operation`, usually with
  `#[derive(Operation)]`. Derivative rules can be replaced for any function with `composite`, and batching and
  rematerialization take policies.
- Libraries. Optimizers, checkpoint formats and file systems, and models are ordinary crates on top of the core.
  A custom optimizer implements `Optimizer`, and a model is a plain parameter structure.

**Where to start.** One link per kind of extension, taken from the table on the Architecture and Extension Points
page.

| To add               | Implement                                                        | Example in this repository          | Guide |
|----------------------|------------------------------------------------------------------|-------------------------------------|-------|
| A backend            | `Context`, `Value`, and the operation traits                     | `ryft-xla`                          | Writing a Backend |
| A platform under XLA | Nothing in Rust. A PJRT plugin is loaded by `ryft-pjrt`.         | The `cuda-13` feature               | Sessions and Platforms |
| A kernel compiler    | `KernelCompiler`, `KernelCustomCallAdapter`, and `RuntimeProvider` | `ryft-cuda`, `ryft-triton`, `ryft-mosaic` | Kernels |
| An operation         | `Operation` and its rule traits                                  | The operations of `ryft-core`       | Adding a New Operation |
| A derivative rule    | `composite(f).with_jvp(...)` or `.with_vjp(...)`                 |                                     | Custom Derivatives |
| A lowering rule or a runtime | `LowerableOperation` and `RuntimeProvider`               | `ryft-cuda`                         | Lowering Rules and Runtime Extensions |
| An optimizer         | `Optimizer`                                                      | `ryft-optimizers`                   | Optimizers |
| A checkpoint format  | `ArrayFormat` and `FileSystem`                                   | `ryft-checkpoints`                  | Checkpointing |

Rules for this section, wherever it appears.

- **Facts, not adjectives.** The text says what can be added and which trait does it. It does not call Ryft
  "flexible" or "pluggable" without saying how.
- **Maturity stays visible.** Every backend, platform, and compiler that is named links to Platform Support, and
  anything experimental or unverified is marked where it is named (e.g., Mosaic GPU, ROCm, Metal, and MPS).
- **Only links that work.** The guides in the table are written in different phases. Until a guide exists, its row
  links to the API reference of the trait, and the row gains the guide link when the page is published. The
  Architecture and Extension Points page is in the first publication, so the section always has one link to it.
- **The claims are checked.** Two of them are about dependencies, so the documentation workflow checks that
  `ryft-core` depends on no other Ryft crate except `ryft-macros`, and that `ryft-xla` does not depend on `ryft-cuda`,
  `ryft-triton`, `ryft-mosaic`, or `ryft-rocm` (e.g., with `cargo tree`). The trait names in the table are rustdoc
  links, which the rustdoc build checks.

## 9. Crate READMEs

### 9.1 Template

Every crate README follows the same order, so readers know where to look.

1. **Title and one sentence.** What the crate is.
2. **Status note**, only where the crate is experimental or unverified on some platform.
3. **What it provides.** Three to six bullets.
4. **Example.** One complete program that is doctested (section 5.2), with `no_run` when it needs a GPU, a native
   archive built with GPU support, a download, or a multi-process launch.
5. **How it fits in Ryft.** Two or three sentences that name the crates below and above it, and whether `ryft`
   re-exports it. Where it applies, this section also says how the crate takes part in extending Ryft (section 9.3),
   with a link to Architecture and Extension Points.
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
| `ryft-macros`      | `#[derive(Parameterized)]` and one more macro.                         | Parameter Structures, Adding a New Operation, The Kernel Language | Fix the out-of-date `Operation` example and the ignored one. Add the three missing macros, the "fits in" section, and links. Its doctest is hosted by `ryft-macros-tests`. |
| `ryft-xla`         | A session, a compiled function, and reading the result back.           | Sessions and Platforms, Compilation, XLA Backend | Rewrite. Remove "Coming Soon". |
| `ryft-kernels`     | The existing vector addition kernel.                                   | Kernels                                         | Correct the `KernelCall` paragraph, which is false. Add links. |
| `ryft-optimizers`  | The existing AdamW example, made a complete program.                   | Optimizers, A Complete Training Loop            | Add `main`, the "fits in" section, and links. |
| `ryft-checkpoints` | The short save and load example from `lib.rs`, with the download example as a complete `no_run` program. | Checkpointing | Wrap the existing example in `main`. Reorder to the template. Add links. |
| `ryft-models`      | Building a small random Inkling 2 decoder and computing logits.        | Models                                          | Add an example and links. |
| `ryft-cuda`        | The existing artifact example.                                         | CUDA                                            | Add the summary, the "fits in" section, and links. |
| `ryft-triton`      | The existing compile example as a complete `rust,no_run` program that defines its kernel, because the CPU archive reports that compilation is unavailable. | Triton | Complete the example. Reorder to the template. Fix the title. |
| `ryft-mosaic`      | Compiling a verified kernel to a Mosaic GPU module.                    | Mosaic GPU                                      | Add headings and an example. Fix the dead link. |
| `ryft-rocm`        | Constructing an artifact (compile only).                               | Platform Support                                | Add the summary, a status note, and an example. |
| `ryft-mlir`        | The existing parse and verify example.                                 | Low-Level Bindings                              | Fix the second example, which uses `ryft::mlir` paths. Review the roadmap list. Add links. |
| `ryft-pjrt`        | The existing examples, fixed so that they compile.                     | Low-Level Bindings, Sessions and Platforms      | Fix the examples. Review the roadmap list. |
| `ryft-xla-sys`     | None (it is a `-sys` crate). A `Cargo.toml` and environment example instead. | Installation                              | Add the summary and links. |
| `ryft-experiments` | The command that runs the training binary.                             | A Complete Training Loop                        | Add run commands and links. |
| `ryft-experimental` (in `crates/experimental`) | None. It is test-only and unpublished.     | None                                            | Fix the dead link. Otherwise leave. |
| `ryft-macros-tests` | None. It has no README and stays that way.                            | None                                            | Host the `ryft-macros` README doctest. |

The `python/README.md` file documents the JAX parity tools and is out of scope, apart from a link from the
contributor documentation.

### 9.3 Extensibility in each README

A crate either defines something that others implement, or it implements something that another crate defines, or
both. Its README says which, in one or two sentences inside "How it fits in Ryft". Crates that are not in the table
(i.e., `ryft-xla-sys`, `ryft-experiments`, `ryft-experimental`, and `ryft-macros-tests`) need no such sentence.

| Crate              | What its README points out |
|--------------------|----------------------------|
| `ryft` (main README) | The whole picture (section 8.5). |
| `ryft-core`        | It defines the traits that everything else plugs into (i.e., `Context`, `Value`, `Operation`, and the rule traits of each transform), and it depends on no backend. The built-in array backend is one implementation of these traits and serves as the reference. Users add operations, derivative rules, and batching and rematerialization policies without changing the crate. |
| `ryft-macros`      | Its macros are the short way to extend Ryft (i.e., `#[derive(Parameterized)]` for your own types, `#[derive(Operation)]` for new operations, `#[capability]` for new value capabilities, and `#[kernel]` for kernels). |
| `ryft-xla`         | It is a backend built only on public traits of `ryft-core`, so another backend can be written the same way. It runs on several platforms through PJRT plugins. It can be extended itself, with kernel compilers (`KernelCompilerBinding` and `KernelCustomCallAdapter`), runtimes (`RuntimeProvider`), custom calls, and lowering rules, and it depends on no kernel compiler crate. |
| `ryft-kernels`     | It defines the kernel language and the `KernelCompiler` trait, and it runs kernels on the host. Compilers for devices are separate crates, and one kernel works with all of them. |
| `ryft-cuda`        | It is a kernel compiler (cuTile) and a kernel runtime for NVIDIA GPUs, added from the outside. Neither `ryft-kernels` nor `ryft-xla` depends on it. |
| `ryft-triton`      | It is a second compiler for the same kernels, and it reuses the kernel runtimes of `ryft-cuda` and `ryft-rocm` instead of adding its own. |
| `ryft-mosaic`      | It is a third compiler for the same kernels. It also adds its own kernel operations through `KernelExtension`, which shows that a compiler can extend the kernel language. |
| `ryft-rocm`        | It is a kernel runtime for AMD GPUs, added the same way as the one in `ryft-cuda`. The status note says it has not run on hardware. |
| `ryft-pjrt`        | It loads PJRT plugins, which is how the XLA backend reaches new hardware without changes to Ryft. |
| `ryft-mlir`        | It wraps MLIR dialects, and a new dialect can be added next to the existing ones. |
| `ryft-optimizers`  | Every optimizer implements one trait (`Optimizer`) and works on any backend. A custom optimizer or schedule implements `Optimizer` or `Schedule`. |
| `ryft-checkpoints` | Array formats, file systems, and the policies that decide when to save and what to keep are traits (e.g., `ArrayFormat`, `FileSystem`, and `PreservationPolicy`) with built-in implementations. |
| `ryft-models`      | Models are plain parameter structures over any backend, so they need no base class or registry. |

## 10. Rustdoc and Crate Metadata

- Write crate-level documentation for `ryft-core`. It should hold a short overview, a module map grouped by topic,
  and links to the guides. It should not repeat the README example, because `ryft-core` cannot use the `ryft` facade
  paths.
- Write crate-level documentation for `ryft-macros` that lists each macro with a one-line description.
- Decide whether the `ryft` facade uses the main README as its crate documentation
  (i.e., `#![doc = include_str!("../../../README.md")]`). The recommendation is no. A short facade overview with
  links reads better on docs.rs, and the README is doctested separately.
- Add `[package.metadata.docs.rs]`, `documentation`, and `homepage` to every published crate, and the `doc_cfg`
  attribute and `check-cfg` lint entry if they are needed (section 5.6).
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
| `Array::from_host_buffer` takes an `ArrayType` and raw bytes.                                         | None, now that this is verified. Guides build host arrays and call `session.place`, which uploads a whole parameter structure. | None needed. `mlp.rs` should switch to `place` and `copy_to_host` so the example and the guides agree. |
| Backend-independent code that differentiates needs a long `where` clause (see `TrainingDomain` in `mlp.rs`). | Guides cannot show one generic training function for both backends. | Deferred. A bound alias does not help, because Rust does not imply the `where` clauses of a trait for its users, as the comment on `TrainingDomain` notes. Hiding them takes a trait with a function that performs the transform, or a change to the associated types. Guides do not need it, because each tab uses a concrete array type. |
| `ryft-core` has no compilation backend.                                                               | All compilation guides are XLA-only, and the built-in tab has nothing for them. | None needed. State it plainly. |
| The operator sugar takes arrays by value.                                                             | Examples carry `.clone()` calls that readers will ask about.     | Explain it once on the Errors and Operators page. Operators on references are a possible later change. |
| There is no general host callback.                                                                    | The JAX "External callbacks" page has no counterpart.            | None for now. Mention `print` and custom calls. |

## 12. Execution Plan

Each phase ends with something that can be reviewed on its own.

### Phase 0: Decisions and spike

- [ ] Confirm the decisions in section 14.
- [x] Verify the entry page example on built-in arrays and on the XLA CPU plugin (section 8, done 2026-12-07).
- [ ] Run the XLA version of the entry page example on CUDA.
- [ ] Run one kernel on a GPU with each of cuTile, Triton, and Mosaic GPU in the form the kernel compiler tabs will
      show (section 5.3), i.e., a binding in the compilation options of the session and a direct call of the kernel
      function on XLA arrays. This call path has a unit test with a test compiler on the CPU, and the existing GPU
      tests and `cutile_kernel.rs` go through `StagedFunction::stage` and `stage_kernel` instead. If the direct call
      does not work with a compiler, the shared part below the tabs uses `stage_kernel`, and the tabs stay the same.
      Also confirm that `ryft-docs` compiles with the three kernel compiler features in CPU CI.
- [ ] Build a three-page mdBook spike with one tabbed example whose code is included from a compiled file. Confirm
      region includes, synchronized tabs, KaTeX, callouts, the `<details>` notes, how many columns a box-drawing
      diagram can use, and the look of the entry page with mdBook 0.5.4.
- [ ] Reproduce the `ryft-xla-sys` documentation build failure with `DOCS_RS=1` and a platform feature, so the fix in
      phase 1 has a check to pass, and write down the single `cargo doc` command for the rustdoc build of section
      5.6, with every published crate and its features.

### Phase 1: Correct what is wrong, and lay the foundations

Corrections come first, because the READMEs mislead visitors today and fixing them does not depend on the site.
Nothing is deployed in this phase.

- [ ] Fix the `ryft-xla-sys` build script so documentation builds work with platform features (section 5.6).
- [ ] If the facade re-exports are approved (section 14), add the `optimizers`, `checkpoints`, and `models` features
      to `ryft` now, before any example or README is written against the separate crates.
- [ ] Fix every item in the table of section 2.3. After this step every code block in every README compiles, and
      none is marked `rust,ignore`.
- [ ] Add the README doctest hook to every crate with a README example (section 5.2).
- [ ] Rewrite the main README around the training loop (section 8.4), and rewrite the READMEs of `ryft-core` and
      `ryft-xla`. Until the site is live, their "Learn more" links point at rustdoc, and phase 2a adds guide links.
      The main README gets its "Built to be extended" section here (section 8.5), and the two crate READMEs get their
      extensibility sentences (section 9.3). Add the dependency check of section 8.5 to `docs.yaml`.
- [ ] Replace the stale documentation section of `CONTRIBUTING.md` with the new workflow (i.e., how to build the
      book, where guide code lives, and how to add a page).
- [ ] Create `crates/ryft-docs` with optional native dependencies, the entry page example and its tests on both
      backends, the README synchronization test, and the test that rejects inline Rust in pages. Measure the test
      binary and add `strip = "symbols"` if needed (section 5.1).
- [ ] Create `docs/` with `book.toml` and a minimal `index.md` that holds only the tabbed example, which is enough to
      exercise the includes, the tabs, and the pipeline. `SUMMARY.md` lists only pages that exist. The full outline
      stays in section 7 of this plan and is not shown in the sidebar.
- [ ] Add `.github/workflows/docs.yaml` with steps 1 to 5 of section 5.7 (i.e., build and check, without deployment).
- [ ] Add the "Guide pages" section to `.agents/documentation-guidelines.md`, and a short documentation section to
      `AGENTS.md` that routes to it.

### Phase 2a: First publication

- [ ] Write the 14 pages that a new reader needs first. They are the entry page in full (section 8.3),
      Installation, Quickstart, Ryft for JAX Users, Parameter Structures, Backends and Contexts, Errors and
      Operators, Creating Arrays, Introduction to Differentiation, Just-In-Time Compilation, Sessions and Platforms,
      Architecture and Extension Points, Glossary, and Platform Support. The last two are in this set because every
      other page links to them, and Architecture and Extension Points is in it because the entry page and the main
      README link to it.
- [ ] Write the crate-level documentation of `ryft-core` and `ryft-macros`, and add the docs.rs metadata.
- [ ] Add the deployment step to `docs.yaml`, publish the site, and add guide links to the READMEs.

### Phase 2b: Rest of the launch set

- [ ] Write the remaining 10 P0 pages, starting with Introduction to Batching and Optimizers, because the entry
      page and the Quickstart already use both.
- [ ] Bring the other crate READMEs to the template (section 9), with the extensibility sentences of section 9.3,
      and add the new examples for `ryft-models`, `ryft-mosaic`, and `ryft-rocm`.

### Phase 3: Core guides

- [ ] Write the 19 P1 pages, in the order Differentiation, Compilation, Operations, Arrays, References, Sharding,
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
   linked, a Limits section, no internal trait names in a beginner page, no links to pages that do not exist yet,
   and working links.
5. Build the book and run the documentation checks.

Pages within a phase are independent once their examples exist, so they can be written in parallel.

## 13. Verification

- **Book:** `mdbook build docs` with no warnings, and `lychee` over the assembled site including `/api/`.
- **Guide code:** `cargo test -p ryft-docs`, then the same with `--features xla`, each with a 600-second timeout.
- **READMEs:** `cargo test --doc -p <crate>` for each crate with a README example.
- **Rustdoc:** the build of section 5.6 (i.e., `DOCS_RS=1`, the documented features, and published crates only)
  with warnings denied.
- **Stale statements:** after phase 1, a search for "Coming Soon", "next few weeks", "should not be dependent", and
  `plan-pallas.md` returns nothing in any README, and a search for `rust,ignore` returns nothing in any README or
  page.
- **Extensibility claims:** the dependency check of section 8.5 passes, and every backend, platform, and kernel
  compiler named in a "Built to be extended" section has a row in Platform Support.
- **Rendering:** the entry page, one tabbed page, and one page with math are checked in a browser at desktop and
  mobile widths, in the light and dark themes.
- **GPU:** the guide tests with `--features cuda-13`, by hand, before the site is announced.

## 14. Open Decisions

| Decision                         | Recommendation                                                                | Alternative |
|----------------------------------|-------------------------------------------------------------------------------|-------------|
| Site generator                   | mdBook 0.5 as a single site.                                                  | mdBook plus a separate designed landing page. Docusaurus or Starlight if a marketing page and built-in versioning outweigh compiled snippet includes. |
| Hosting and address              | GitHub Pages for this repository, at `https://eaplatanios.github.io/ryft/`.    | A new GitHub organization (e.g., `ryft-rs.github.io`), or a custom domain bought later. `ryft.github.io` is taken, and docs.rs cannot host the guides (section 5.7). |
| Backend tabs                     | "Built-in arrays" and "XLA", with XLA code that is the same on CPU and CUDA. The verified example shows that the two tabs then differ only in setup and readback. | A third tab with an explicit `Platform::Cuda` session, which CPU CI can compile but not run. |
| Guide code location              | A new unpublished `crates/ryft-docs` library crate with optional native dependencies. | More examples under `crates/ryft/examples`, at the cost of one binary per page. |
| Facade re-exports                | Add optional `optimizers`, `checkpoints`, and `models` features to `ryft` at the start of phase 1, so the main README and the entry page example are written once, with one dependency and one version. The dependencies are acyclic. | Document the separate dependencies as they are. |
| Sidebar before all pages exist   | List only written pages. Keep the roadmap in this plan.                        | Show unwritten pages as grayed-out draft chapters, which makes most of the sidebar unclickable at launch. |
| Section naming                   | Plain task names (e.g., "Differentiation").                                    | JAX's numbered levels (i.e., 101 to 601). |
| Unsupported backends             | No pages for Mosaic TPU and ROCm, and a row each in Platform Support.           | Stub pages that say "not supported yet". |
| API reference for `main`         | Self-host rustdoc under `/api/` with the feature-gated APIs and without unpublished crates, and check links against it. | Link only to docs.rs, which lags `main` and cannot be link-checked for new APIs. |
| API gaps (section 11)            | Do the facade re-exports now. Defer a shorter bound for generic training code, which guides do not need. | Document everything as it is. |
| Location of this plan            | Keep it at the repository root as requested, next to the other top-level plans. | Move it to `.tasks/plan_documentation.md`, which `AGENTS.md` names for task plans but which is ignored by git. |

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
- **A native dependency bump can break the documentation build and the installation instructions.** If `main`
  changes the pinned XLA commit before the matching prebuilt archive is published, the `ryft-xla-sys` build script
  falls back to building from source with Bazel. The documentation workflow would then fail, and so would a reader
  who follows the git dependency on the Installation page. Until releases exist, that page names a revision that is
  known to have published artifacts rather than the tip of `main`.
- **64 pages is a lot of writing.** The priorities exist so the site can go live with 14 pages and grow. A page that
  is not written yet is absent from the sidebar, so the site never shows a list of titles that lead nowhere.
