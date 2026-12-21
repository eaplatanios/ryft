# Working in Ryft

Ryft is a Rust framework for numerical computing, program transformations, and compiler/runtime integration.
Keep changes focused, APIs small, ownership explicit, and unsafe boundaries narrow.

## Instruction Scope and Discovery

- Before editing, read each nested `AGENTS.md` on the path to the file. Starting at the repository root can leave
  crate instructions unloaded. Check every affected crate, including dependency contracts that govern callers.
- Before implementing or reviewing, follow the [shared conventions](#shared-conventions) and [task skills](#task-skills)
  for the work at hand. Read the applicable sections of linked references. A link alone does not load them.
- Follow explicit user instructions over repository defaults. Scoped rules refine shared conventions within their
  scope. Resolve ambiguity from the owning contract. Local rules never waive the safeguards below.

## Working-Tree and Index Safeguards

The checkout may contain long-running refactors and concurrent edits. Inspect status and relevant diffs before editing
and preserve unrelated work, including the user's staged changes.

- Never stage or unstage paths: do not use `git add`, `git rm`, `git rm --cached`, or equivalent index mutations.
  Delete files with plain `rm` when deletion is in scope; leave staging to the user.
- Never use `git stash`, `git checkout <path>`, `git reset`, or `git clean` to manage changes. Do not use `git restore`
  on tracked files except under the complete
  [staging-worktree restore exception](.agents/staging-worktree-restore-exception.md). That exception is limited to a
  clean, dedicated staging worktree and never applies to the owner checkout.
- Inspect committed versions with read-only commands such as `git show HEAD:<path>` and `git diff HEAD -- <path>`.
- Do not mutate unrelated files to work around builds broken by concurrent edits. Verify in isolation when possible,
  for example in a throwaway crate outside the workspace depending only on the crates being changed; report blockers.
- When moving or reordering code, preserve existing `TODO` comments exactly and keep each attached to its annotated code
  unless the user explicitly asks to resolve or remove it. Audit marker counts after broad mechanical moves.
- Do not manually edit generated `crates/ryft-xla-sys/src/bindings.rs` except when explicitly regenerating it as part
  of a version upgrade. Follow the upgrade skill, including its required post-generation adjustments. Avoid unrelated
  binary/editor artifacts such as `.DS_Store`.

## Workflow

- Inspect the relevant implementation, tests and diff. For substantial changes, architectural decisions or dependent
  phases, write `.tasks/plan_<task_name>.md` with intended behavior, scope, checkable steps and verification. Show
  the plan before implementation. Proceed unless the user asks to approve it first. Use client plan mode when helpful
  and available. Small, clear edits and explicitly waived narrow follow-ups can proceed directly.
- Fix the root cause within scope. Prefer existing modules and abstractions over new layers, dependencies or
  compatibility shims. Use subagents for independent work when useful and available, one bounded task per agent.
  Revisit the plan when evidence changes.
- Review the design and final diff. Resolve failures caused by or directly blocking the change. Report unrelated
  failures separately. Check off completed steps and record results and remaining limitations in the plan.
- After a durable user correction, improve the existing rule or skill that owns it. Link to specialized guidance
  instead of duplicating it. Keep one-off facts in the task plan.
- Never publish crates, push tags or create release assets from a checkout. Releases and the versions that the
  documentation site retains follow [Releases and Versions](CONTRIBUTING.md#releases-and-versions).

## Verification

- Start with checks scoped to the affected crate and behavior. Include integration tests, doctests, and downstream
  checks when the changed contract warrants them; unit tests alone are not always sufficient. Check the diff before
  deciding what to run or add, and report exactly what passed, failed, or could not run.
- For small changes that preserve behavior (e.g., turning a helper function into a trait implementation, renaming an
  item, or moving code), checking that the affected crates compile, including their tests, is sufficient. Do not rerun
  unit tests for them unless the user asks.
- Start potentially expensive local verification commands with an explicit **600-second timeout per command**, unless
  the user requests a longer run. Do not leave tests or benchmarks running for many minutes by default.
- If `rustc` is killed or uses extreme memory, stop broad retries and diagnose the failure. If new generic types or
  trait-solver obligations caused it, reduce that surface before rerunning. Do not assume every kill is a type issue.
- When changing a core trait contract consumed by derive macros, run the corresponding macro integration test crate
  (e.g., `ryft-macros-tests`) in addition to the macro crate's own unit tests.
- For user-requested renames or removals, run a targeted search afterward to verify that no old identifier references
  remain in the Ryft codebase.
- Documentation-only changes need relevant link, instruction, or rustdoc checks; choose verification that can expose
  actual defects rather than running unrelated builds.

## Shared Conventions

- [Rust](.agents/rust-conventions.md) covers code and API design, including tests. See
  [imports](.agents/rust-conventions.md#imports) for module ownership. Follow `rustfmt.toml` (120 columns).
- [Documentation](.agents/documentation-guidelines.md) covers READMEs, USAGE, guides, rustdoc, examples and comments.
  Preserve architectural rationale, invariants and links when revising prose.
- [Tests](.agents/unit-testing-guidelines.md) covers adding, changing and reviewing tests. Follow its
  [verification rules](.agents/unit-testing-guidelines.md#verification) when behavior or shared helpers change.
- [FFI](.agents/ffi-conventions.md) covers raw C interfaces, unsafe conversions and safe native wrappers.

## Task Skills

Use these for maintenance and review as well as new implementations. Choose the relevant workflow within each skill.

- [add-or-review-core-operation](.agents/skills/add-or-review-core-operation/SKILL.md) covers operations, capabilities,
  providers, transform rules and replay, reference validation, array IR values and backend integration, including
  outside `operations/`. When editing programs, instructions or portable kernels in any backend, consult its
  [terminology](.agents/skills/add-or-review-core-operation/SKILL.md#terminology).
- [add-mlir-dialect](.agents/skills/add-mlir-dialect/SKILL.md) covers typed dialect wrappers, registration, passes
  and custom dialect C API shims.
- [upgrade-xla](.agents/skills/upgrade-xla/SKILL.md) covers OpenXLA upgrades, native artifacts and build metadata,
  generated bindings, Protobuf, distributed-runtime bridges, PJRT APIs and argument structs, and release verification.
