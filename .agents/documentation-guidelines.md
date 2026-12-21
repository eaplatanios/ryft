# Documentation Guidelines

Write for the person who needs to use or change Ryft. Start with the question they brought to the page. A crate user
needs to know what they can build. Someone reading a function signature needs to know what a call will do. A maintainer
may need to know why a buffer must stay alive after a call returns.

Use the section for what you are writing, along with [Ryft terminology](#ryft-terminology) and
[formatting](#formatting). For publishing and visual layout, see [links and packaging](#links-and-packaging) and [tables
and diagrams](#tables-and-diagrams).

## Writing and Revising

- Lead with the result, action or constraint. Give the sentence a concrete subject and a verb that tells the reader
  what happens. "Reading the scalar on the host waits for the device to finish" tells a caller where execution blocks.
- Use full forms such as "we will", "you are" and "does not" in documentation and comments. Avoid contractions.
- Name the value or function again when "it", "this" or "the latter" could refer to several things. Use the same
  term for the same concept throughout. Introduce a technical term where the reader first needs it.
- Explain a choice through its consequence. Say what `None` selects in Ryft and when that default matters. Compare
  with JAX or another system when the comparison helps the reader answer a question.
- Keep conditions that change the answer, including feature flags, platform limits, ownership, errors and uncertainty.
  Distinguish what an example demonstrates from what the API guarantees.
- When changing a sentence, reread the whole paragraph. Cut introductions that only announce the topic, repeated
  explanations and stock transitions. Preserve the author's voice, technical rationale, invariants and useful links.
  A shorter paragraph that loses the reason for a decision is a worse explanation.

For a substantial revision, try answering the reader's question from the page alone. Could they predict the result of
changing one input, recognize success or tell when a resource can be released? Check that answer against the current
implementation and tests. If the answer depends on context from the authoring conversation, put the missing fact
where the reader needs it.

## README Files

Show what the crate does through a task a real caller would use it for. Before the first example, explain the scope.
For a crate with several tools, say what each takes and produces. Link to a self-contained example and explanation
for each tool or related group, as the [macros README](../crates/ryft-macros/README.md) does for two parameter derives.

Write for a Cargo project using crates.io. Prefer `ryft`, state the features the example needs and say when to disable
defaults. Use a published subcrate directly when it fits better. Match imports to those dependencies. Keep paths into
a local checkout for contributor instructions and test fixtures. Put commands and prerequisites for code under
`tools/` in [USAGE files](#usage-files) beside the tools. Omit references to that code from published READMEs.

Give the example a visible result or assertion. Follow the same values through the explanation. Show what the caller
supplies, what Ryft creates and owns, and where responsibility passes to another layer. Keep setup and inspection in
proportion to their role. Change one input so the reader can check their understanding.

- The [kernel example](../crates/ryft-kernels/README.md#example) squares five samples in tiles of two. The fifth sample
  gives the reader a reason to care about the boundary of the last tile.
- The [XLA example](../crates/ryft-xla/README.md#example) appends a zero to a sampled signal. The energy stays at 9, but
  the shape changes. The dispatcher needs another specialization. The example checks both the result and cache use.

For links that also work on crates.io, follow [links and packaging](#links-and-packaging).

### README Layout

Give each README a short subtitle that describes its purpose. Put matching Markdown rules (`---`) above and below
it, with a blank line on each side of each rule. Use separate centered paragraphs for the wordmark and subtitle,
or a bold title and italic subtitle for text-only READMEs. GitHub gives an `h1` border different spacing and
contrast from a Markdown rule.

Match the [root README license notice](../README.md#license) exactly. Preserve the line break after `by you,` when
reflowing the surrounding prose.

## USAGE Files

Write `USAGE.md` for a contributor in a checkout. Start with what the tool does and when to use it. Put the working
directory, required versions, environment variables and hardware beside the command that needs them. Separate a
portable check from a device run so someone without a GPU can see what they can still verify.

Give a copyable command and describe the result. Name any files it creates or modifies, where to find the output and
what success establishes. Explain optional flags through the decision they change. Where a common failure has a known
remedy, place it beside the failing step. Keep implementation details that affect interpretation or reproducibility.

For example, the [kernel benchmarks](../crates/ryft-kernels/tools/benchmarks/USAGE.md) offer both checks and timings.

> You can run `--check` without a GPU. The runner type-checks the baseline and working sources with all three
> adapters enabled. It skips the CUDA PJRT plugin and exits before collecting timings.

## Guides and Runnable Examples

Keep runnable Cargo examples in `crates/ryft/examples/<area>/`. Register them in `crates/ryft/Cargo.toml` with
the area as the target name prefix (e.g., `models_inkling_2_import`). Link to that example from the owning crate.

Use a guide to carry a task across APIs. Start from a result the reader can check. Follow a concrete value through
each consequential step, introduce the next abstraction when it solves a problem, and show how to recover from a
likely mistake. Link to rustdoc for the complete API contract.

Keep runnable examples easy to copy. Distinguish complete programs from excerpts. In code comments, teach the Ryft
concept where the reader encounters it and explain what they should observe. Leave self-explanatory Rust statements
uncommented. Verify examples with their stated dependencies and features. Report any environment you could not check.

The book under `docs/` shows 86 columns of code. Format the programs in `docs/examples` to 80 columns and wrap their
comments by hand, so that no block scrolls sideways. Keep diagrams and dependency entries within 86 columns. In these
programs, open each step with a short comment that starts with what the step does (e.g., "Create a session, which
..."), separate steps with a blank line and leave one before the final `Ok(())`. Explain every Ryft object where a
program first creates it. Split a chain that rustfmt would break awkwardly into two statements. Offer backend choices
as a tab group. [`crates/ryft-docs/README.md`](../crates/ryft-docs/README.md) gives the commands, and its checks enforce
both limits.

## Rustdoc

### Modules and Functions

- Link the first mention of each Ryft item (e.g., ``[`Operation`]``). For an item outside the current scope,
  give the explicit path (e.g., ``[`Operation`](crate::Operation)``).
- Open a module with its purpose. Explain its conceptual model, ownership, lifecycle and entry points as applicable.
  Link to the relevant APIs. See the arrays, programs and compilation modules in `ryft-core`.
- Make each function's description self-contained. Describe semantics and edge cases, introduce mathematical notation
  locally and add an example when it clarifies the behavior. Explain how callers can distinguish meaningful outcomes.
  Keep private function and method names out of public rustdoc, even as inline code.
- For example, [`ArrayBatch::batch_size`](../crates/ryft-core/src/arrays/batching.rs) can return a size, report
  replication or reject a dynamic extent. Make all three outcomes clear.

  ```rust
  /// Returns the number of items along the mapped axis.
  ///
  /// If the mapped axis has a static extent `n`, this function returns `Ok(Some(n))`. A replicated value has no
  /// mapped axis, so the result is `Ok(None)`.
  ///
  /// # Errors
  ///
  /// Returns [`BatchingError::DynamicBatchAxis`] if the mapped axis has no static extent.
  ```

- When arguments need explanation beyond the main description, use a dedicated `# Parameters` section with bullets
  in the exact form ``///   - `arg_name`: description...``. Indent continuation lines under the bullet. Omit the
  section when the roles are already clear. Keep empty `///` lines only between elements within the documentation,
  never immediately before an item or its attributes.
- For a public `unsafe` API, explain which handle or representation it exposes, why the operation is unsafe, what
  callers must guarantee and why Ryft exposes it (e.g., interoperability).

### Where the Contract Belongs

- Start a type's documentation with what one instance represents. Choose a name that conveys its role and scope.
  Explain how callers use the type before describing the order of internal steps.
- Document every struct, enum, trait, module and function, including private ones, with the exceptions below.
  Document the variants of an enum when their names need explanation. If one needs documentation, document all of
  them. Leave a blank line between documented variants and between documented struct fields, including private fields.
- For error enums, document the enum and any fields whose roles are unclear (e.g., which bound is inclusive). Let
  `#[error(...)]` describe each variant. Omit variant docstrings and leave a blank line between adjacent variants.
  See `ShardingError` and `BroadcastingError` in `ryft-core`.
- Put public contracts on the trait or implementing type. Omit `///` on trait implementation blocks. For `From`,
  also omit documentation on `from` itself. Explain conversion semantics, including any normalization on a round trip,
  on the more domain-specific type (e.g., the transform error that converts to and from `ProgramError`).
- Public hooks for other workspace crates are public API. Explain why callers need them, invariants, locking order,
  reentrancy and `# Errors` where applicable. Reserve `#[doc(hidden)]` for macro support and items public solely
  for type-system reasons, such as the payload of an uninhabited variant. Follow the
  [API design rules](rust-conventions.md#api-design) for visibility and exhaustive matching.
- Omit docstrings on test functions and `tests` modules, including `//!`. Use descriptive test names and ordinary
  comments to explain non-obvious intent.

## Code Comments

Explain the decision a maintainer might accidentally undo. Put `//` beside the relevant step or at the start of the
implementation. For callbacks and threaded code, name the owner, the event that ends the borrow or releases the
resource, and what happens if setup fails. Check names against the code when editing an old comment.

For example, the [PJRT execution path](../crates/ryft-pjrt/src/programs.rs) has to keep callback data alive across
an asynchronous launch. The useful information is when the allocation can be released.

```rust
// Reclaim each callback with `Box::from_raw` so Rust drops it if setup fails. After a successful launch, the execution
// fence keeps the callbacks alive until every participating device finishes.
```

In production code, tests and examples, put a short `//` comment immediately above each explicit `drop(...)` call and
each binding that keeps a guard alive.

- For `drop(value)`, explain why the code releases the value at that point. For example, other readers may need the
  reserved memory while the handler processes the result.
- For a binding such as `let _reservation = ...`, say what the guard holds or tracks and how long it must stay alive.
  For example, a writer may reuse one scratch buffer across all chunks. Replacing `_reservation` with `_` would drop a
  newly returned guard immediately.

Keep each `SAFETY:` explanation distinct and directly above the operation it justifies. Explain why that operation's
preconditions hold. Preserve TODOs under the [repository safeguards](../AGENTS.md#working-tree-and-index-safeguards).

## Ryft Terminology

- In documentation strings, use "function" for callable APIs, including methods, rather than distinguishing methods
  from free functions in prose.
- In documentation strings, refer to binary input roles as "left-hand side input" and "right-hand side input".
- In prose, write array ranks with plain numerals (e.g., "rank-0" and "rank-3"), without backticks or spelled-out
  numbers.
- Put data type names (e.g., `F16` and `BF16`) in backticks in documentation strings, code comments, and the prose
  and tables of `README.md` and `USAGE.md`. Leave Boolean, Token and Zero unquoted in prose, including their plurals.
  Keep explicit references to these variants in backticks (e.g., `DataType::Boolean`, `DataType::Token`, and
  `DataType::Zero`).
- Use "parameterized structure" for a value that implements [`Parameterized<P>`](../crates/ryft-core/src/parameters.rs),
  or simply "structure" when the context is clear. Name the leaf type when it matters (e.g., "a parameterized structure
  of array types"). Reserve "parameter structure" for `Parameterized::ParameterStructure`, which replaces the leaves
  with `Placeholder`.
- Describe general optimization APIs in terms of parameters, objectives and optimization steps. Use "model", "loss"
  and "training" when describing a specific machine learning application. Preserve published titles and established
  algorithm terminology.
- For arrays and types, use "shape" for an array's shape, "extent" for the size of a dimension (static or runtime), and
  "dimension" for the dimension itself. Do not introduce "geometry" or other new umbrella nouns for these concepts.
  GPU backend crates keep "geometry" only in its standard CUDA meaning (e.g., launch/grid or descriptor geometry).
- Follow [operation terminology](skills/add-or-review-core-operation/SKILL.md#terminology) for program and kernel
  boundaries. Keep the established MLIR and native vocabulary for those systems.

## Formatting

- Use title case for Markdown headings in plans, guides, READMEs, USAGE files, skills and their references. Preserve the
  capitalization of identifiers, crate names, acronyms and product names.
- Reflow each edited paragraph in Markdown, rustdoc and code comments to 120 columns, counting indentation and comment
  markers. Check for lines over the limit and for short lines in the middle of a paragraph. If the next word fits,
  bring it up and reflow the rest of the paragraph. Preserve deliberate breaks, paragraph boundaries, list indentation,
  links, examples, tables and code blocks.
- Use American spelling throughout documentation, comments, diagnostics and identifiers (e.g., "analyze", "behavior",
  "canceled", "color", "initialize" and "acknowledgment" rather than "analyse", "behaviour", "cancelled", "colour",
  "initialise" and "acknowledgement"). The plural noun "analyses" stays, and so does "cancellation". Preserve external
  names such as `PJRT_Error_Code_CANCELLED`.
- In comments and docstrings, avoid colons and semicolons unless needed. Use a sentence break or connect the ideas
  with "because", "so" or "which". Retain colons in parameter bullets, code and labels in tables and diagrams.
- Prefer examples and explanations in the sentence itself. When using parentheses for a restatement or complete
  enumeration, introduce it with `i.e.,` and use `e.g.,` for examples. Avoid adjacent parentheticals and name module
  locations in the prose.
- Do not hyphenate word pairs unnecessarily (e.g., write "structural zero tangent" and "zero leaf positions" rather
  than "structural-zero tangent" and "zero-leaf positions"). Always write "forward mode" and "reverse mode" without
  hyphens in documentation and code comments, including when they modify another word. Write composed and coordinated
  forms naturally (e.g., "forward over reverse mode" and "forward and reverse mode"). Keep hyphens only where the
  spelling requires them (e.g., "non-empty") or in established names (e.g., "Jacobian-Vector Product"). When an
  unhyphenated pair would be ambiguous, rephrase the sentence instead (e.g., "a zero constructed from its type alone"
  rather than "a type-only zero").
- Hyphenate the "non" prefix in documentation, comments and diagnostics (e.g., "non-zero", "non-empty", "non-finite",
  "non-negative" and "non-linear" rather than "nonzero", "nonempty", "nonfinite", "nonnegative" and "nonlinear"). In
  identifiers, separate it with an underscore (e.g., `non_zero_count` rather than `nonzero_count`) or a capital letter
  (e.g., `NonEmpty`). Preserve external names such as `NonZeroUsize`, `copy_nonoverlapping` and `O_NONBLOCK`.

## Links and Packaging

- Link to the precise section of the official documentation for an external contract. In checkout-only files such as
  `USAGE.md`, use relative links to nearby files.
- In published READMEs, use absolute links for destinations outside the page. Across the workspace, link to other
  crates' READMEs at `https://github.com/eaplatanios/ryft/blob/main/crates/<directory>/README.md`. For `ryft`, use
  `https://github.com/eaplatanios/ryft/blob/main/README.md`. Keep section anchors when linking to specific examples.
  Link to packaged source at `https://docs.rs/crate/<package>/latest/source/<path>`. Check the path against the Cargo
  archive, including the trailing slash on directory URLs.
- For logos in READMEs and rustdoc, use raw GitHub URLs that track `main`. Each SVG handles both light and dark themes.
  Embed a README wordmark with one centered `<img>` and meaningful alt text.
- For other repository-only files linked from a published README, use a verified public GitHub revision. Use `blob`
  for files and `tree` for directories. Keep local section links as `#heading`. Prefer Markdown reference links for
  long or repeated URLs. Check rendered links, especially when a package shares the root README.

## Tables and Diagrams

- When using Markdown tables in doc comments, align columns for source readability and indent the block content
  slightly so that the raw Rust file remains easy to scan.
- When a `rustdoc` diagram would materially improve documentation clarity, prefer a box-drawing diagram in a
  ```` ```text ```` block (e.g., `┌─┐`, `├`, `┬`, `▶`, and `▼`) over a rendered Mermaid diagram, so that it reads the
  same in the raw source and in rendered documentation. Use solid lines for the main flow and dotted lines (`┄` and
  `┆`) for optional, best-effort, or failure paths, and label edges with the vocabulary of the documented API. Wrap the
  names of functions, types, traits, and other Rust items in backticks, as in prose. Keep the diagram within 100
  columns, and prefer 95, which is what rustdoc's 960 px content width fits without horizontal scrolling. Lay out
  non-trivial diagrams on a character grid with a script rather than by hand, and check the alignment in the rendered
  page. Reserve `#[cfg_attr(doc, ryft_macros::mermaid)]` for graphs too dense to lay out legibly within that width.
- When a large `rustdoc` table needs color or layout that Markdown cannot express cleanly, prefer theme-aware raw HTML
  with colors derived from rustdoc CSS variables instead of hard-coded light-theme colors, and prefer a small local
  `<style>` block with namespaced classes over repeating large inline styles on every cell.
- Keep raw HTML and CSS in doc comments within the repo's 120-column limit by breaking declarations, tags, and table
  cells across multiple lines instead of leaving oversized single-line blocks.
