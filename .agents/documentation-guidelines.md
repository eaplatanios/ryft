# Documentation Guidelines

Read this reference when adding, changing, or reviewing documentation, including module/API rustdoc and explanatory
code comments. Preserve the documented contract, technical rationale, and links when improving prose.

- Use title case for Markdown headings, including those in plans, guides, and READMEs (e.g., "Check a Routed Kernel
  on the Host"). Preserve the spelling and capitalization of identifiers, crate names, acronyms, and product names.
- Keep Markdown files within 120 columns, including README and USAGE files. Reflow each edited paragraph to use the
  available width, preserving deliberate breaks, indentation, and code examples. Use reference links for long URLs.
- Every struct, enum, trait, module, and function should have a documentation string. Enum variants should have
  documentation unless their name is self-explanatory. If an enum variant requires a documentation string, then you must
  add documentation for all variants in that enum. Test functions and `tests` modules are exceptions. Omit `//!`
  module docstrings from `tests` modules. Give test functions descriptive names and use ordinary code comments for
  non-obvious intent rather than adding documentation strings.
- Do not add documentation strings to the variants of error enums. The `#[error(...)]` message of each variant already
  describes it, so document the enum itself, and the fields of a variant when their roles are not obvious (e.g., which
  bound is inclusive). Keep an empty line between adjacent variants. Refer to `ShardingError` and `BroadcastingError` in
  `ryft-core` for the expected form.
- When enum variants have documentation strings, keep an empty line between adjacent documented variants even for short
  unit variants or small enums.
- Keep an empty line between adjacent documented struct fields, including fields of private implementation structs.
- Do not attach rustdoc comments (i.e., `///`) to trait implementation blocks. Put reusable public contract
  documentation on the trait or implementing type, and explain implementation mechanics and invariants with ordinary
  code comments (i.e., `//`) at the beginning of the implementation or relevant method body.
- Prefer descriptive documentation that explains semantics and edge cases and includes examples where appropriate.
- In runnable examples, use code comments to teach Ryft concepts where the reader encounters them. Follow a concrete
  value through the important steps, explaining why each step matters and what the reader can expect to observe.
  Leave self-explanatory Rust statements uncommented.
- Write module overviews in the explanatory style of `ryft-core`'s arrays, programs, and compilation modules. Lead
  with the module's purpose, then explain its conceptual model, ownership relationships, lifecycle, and entry points
  as applicable, linking to the APIs that implement them.
- Keep function docstrings self-contained. When relevant, introduce mathematical notation naturally in each function's
  own description rather than relying on a shared notation explanation in a trait or module docstring.
- When simplifying existing documentation, preserve its architectural rationale, invariants, and relevant API links.
  Improve wording without discarding useful information merely to shorten the text.
- When documenting `ryft` behavior or defaults, state the concrete semantics directly. Explain what optional values
  such as `None` select instead of describing them as following another system. Keep external comparisons when the
  comparison itself is the point of the documentation.
- Link to external official documentation when relevant (e.g., for MLIR, StableHLO, PJRT, XLA, Rustonomicon, etc.).
- When linking external documentation, prefer the most precise relevant page/section instead of just using top-level
  project pages.
- In public rustdoc, describe behavior without naming private functions or methods, even as inline code.
- On first mention of in-repo entities, use rustdoc links (e.g., ``[`Operation`]``), and use explicit paths (e.g.,
  ``[`Operation`](crate::Operation)``) when not imported in the current scope.
- For function/method argument documentation strings, use a dedicated `# Parameters` section with this exact bullet
  style: ``///   - `arg_name`: description...`` and indent wrapped lines under the bullet. You may skip this section
  entirely in cases where the arguments do not need a description or where their role is clear from the main description
  of the function itself.
- Do not end function or method rustdoc blocks with an empty `///` line immediately before the item or its attributes.
  Keep empty rustdoc lines only for internal paragraph, list, table, or code-block separation.
- Do not add documentation strings to `From` implementations or their `from` functions. Document the conversion
  semantics, including paired conversions that form a normalizing cycle between two types, in the documentation string
  of the more domain-specific type (for example, a transform-owned error enum rather than the core `ProgramError`).
- For public `unsafe` APIs, include:
  - what handle/representation is being exposed,
  - why it is unsafe, and
  - why it is still exposed (e.g., extensibility/interoperability).
- Public items that other workspace crates need (e.g., backend hooks that `ryft-xla` calls on `ryft-core` types) are
  documented public API: explain why callers need them, the invariants callers must uphold, and any caveats (e.g.,
  locking order or reentrancy), and include `# Errors` where applicable. Do not use `#[doc(hidden)]` to avoid
  documenting them. Reserve `#[doc(hidden)]` for macro-expansion support and for items that are public only for
  type-system reasons (e.g., the payload of an uninhabited variant). Make items that are only used within their own
  crate `pub(crate)` or private instead of hiding them, and never make a type public solely to name it as a `Deref`
  target or in another public signature when the owning type can expose the needed functions directly.
- Do not mark in-repo types `#[non_exhaustive]`. Workspace crates evolve together, and the attribute forces wildcard
  `_` arms in other crates, which hide newly added variants that those crates should handle (e.g., a backend lowering
  that must cover every `ArrayReferenceTransform`). Match exhaustively instead, and use the attribute only for a
  published-API compatibility reason that the user explicitly asks for.
- For callback- and threading-heavy code, explain the lifetime/ownership invariants in comments. You can refer to
  documentation strings in the core traits of the `ryft-pjrt` crate for examples of this.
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
- When revising one sentence inside a documentation paragraph, reread and polish the whole paragraph so the final
  wording is coherent as a unit instead of sounding locally patched.
- Avoid colons and semicolons in comments and documentation strings unless they are genuinely necessary. Split the
  text into separate sentences or join clauses with words such as "because", "so", "and", or "which" instead (e.g.,
  write "The outputs must be unknown, because a known tangent would make the map affine." rather than "The outputs must
  be unknown: a known tangent would make the map affine."). The `# Parameters` bullet format, code, and labels inside
  tables and diagrams keep their colons.
- Introduce parentheticals that restate or enumerate the preceding phrase with "i.e.," and parentheticals that list
  non-exhaustive examples with "e.g.," (e.g., write "transform caching (i.e., `Transform` and `TransformCache`)" rather
  than "transform caching (`Transform` and `TransformCache`)"). Never place parentheticals back to back. Name module
  locations in the prose instead (e.g., "interpretation in `ryft_core::interpretation` via `Program::interpret`").
- Do not hyphenate word pairs unnecessarily (e.g., write "structural zero tangent" and "zero leaf positions" rather
  than "structural-zero tangent" and "zero-leaf positions"). Always write "forward mode" and "reverse mode" without
  hyphens in documentation and code comments, including when they modify another word. Write composed and coordinated
  forms naturally (e.g., "forward over reverse mode" and "forward and reverse mode"). Keep hyphens only where the
  spelling requires them (e.g., "non-empty") or in established names (e.g., "Jacobian-Vector Product"). When an
  unhyphenated pair would be ambiguous, rephrase the sentence instead (e.g., "a zero constructed from its type alone"
  rather than "a type-only zero").
- Use American spelling in documentation, comments, diagnostics, and identifiers (e.g., "analyze", "analyzes", and
  "analyzed" rather than "analyse", "analyses", and "analysed", and likewise "behavior", "color", and "initialize").
  The plural noun "analyses" (i.e., more than one analysis) is the same in both spellings and stays.
- When writing or editing docstrings and code comments, reflow the whole paragraph to use as much of the 120-column
  width as practical, counting indentation and comment markers. If the next word fits, usually keep it on the same
  line. Preserve paragraph boundaries, list indentation, links, code blocks, tables, and deliberate breaks that aid
  readability. Keep each `SAFETY:` explanation distinct and directly above the operation it justifies.
- In documentation strings, use "function" for callable APIs, including methods, rather than distinguishing methods
  from free functions in prose.
- In documentation strings, refer to binary input roles as "left-hand side input" and "right-hand side input".
- In prose, write array ranks with plain numerals (e.g., "rank-0" and "rank-3"), without backticks or spelled-out
  numbers.
- Put data type names (e.g., `F16` and `BF16`) in backticks in documentation strings, code comments, and the prose
  and tables of `README.md` and `USAGE.md`. Leave Boolean, Token and Zero unquoted in prose, including their plurals.
  Keep explicit references to these variants in backticks (e.g., `DataType::Boolean`, `DataType::Token`, and
  `DataType::Zero`).
- For arrays and types, use "shape" for an array's shape, "extent" for the size of a dimension (static or runtime), and
  "dimension" for the dimension itself. Do not introduce "geometry" or other new umbrella nouns for these concepts.
  GPU backend crates keep "geometry" only in its standard CUDA meaning (e.g., launch/grid or descriptor geometry).

## README Files

- Give each README a short subtitle that describes its purpose. Put matching Markdown rules (`---`) above and below
  it, with a blank line on each side of each rule. Use separate centered paragraphs for the wordmark and subtitle,
  or a bold title and italic subtitle for text-only READMEs. GitHub gives an `h1` border different spacing and
  contrast from a Markdown rule.
- Give readers a sense of the crate's scope before the first example. When a crate offers several distinct tools,
  briefly show what each takes and produces. Link each tool to a section with a self-contained example and an
  explanation of how it works. Group tools that solve one task together, as the
  [macros README](../crates/ryft-macros/README.md) does with the two parameter derives.
- Choose an example by looking at how real callers use the crate's defining abstractions. Give the reader a
  concrete task that exercises them. Follow the same values through the design, explaining what the crate
  creates, what it owns, and where responsibility passes to another layer. Show a small change whose outcome the
  reader can predict from that explanation. Keep supporting tasks such as inspection or setup in proportion to their
  role. Use the [kernel README](../crates/ryft-kernels/README.md) as a model for this progression.
- Write README examples for a Cargo project using crates.io. Prefer the `ryft` crate and name the features the example
  uses, including when to disable defaults. Use a published subcrate directly when it better fits the example. Match
  imports to the stated dependencies. Reserve local checkout paths for contributor instructions and test fixtures.
- Keep references to code under `tools/` out of published READMEs. Document contributor commands and prerequisites in
  `USAGE.md` alongside the relevant tools.
- In published READMEs, use absolute links for destinations outside the page. Across the workspace, link to other
  crates' READMEs at `https://github.com/eaplatanios/ryft/blob/main/crates/<directory>/README.md`. For `ryft`, use
  `https://github.com/eaplatanios/ryft/blob/main/README.md`. Keep section anchors when linking to specific examples.
  Link to packaged source at `https://docs.rs/crate/<package>/latest/source/<path>`. Check the path against the Cargo
  archive, including the trailing slash on directory URLs.
- For logos in READMEs and rustdoc, use raw GitHub URLs that track `main`. Each SVG handles both light and dark themes.
  Embed a README wordmark with one centered `<img>` and meaningful alt text.
- For other repository-only files, link to a verified public GitHub revision. Use `blob` for files and `tree` for
  directories. Keep local section links as `#heading`. Prefer Markdown reference links for long or repeated URLs.
  Check the rendered links, especially when a package shares the root README.
