---
name: upgrade-xla
description: >-
  Upgrade OpenXLA or maintain Ryft's native artifacts, generated bindings, PJRT APIs and argument structs,
  Protobuf definitions and distributed-runtime bridges. Also use for native release verification.
---

# Upgrade XLA

Follow the [root safeguards](../../../AGENTS.md#working-tree-and-index-safeguards),
[native conventions](../../../crates/ryft-xla-sys/AGENTS.md) and the relevant parts of the
[native checklist](../../../crates/ryft-xla-sys/README.md#contribution). Use the exact pinned sources and matching
binaries. Read [FFI conventions](../../ffi-conventions.md) and owning crate rules for binding changes. For dialect
changes, use [add-mlir-dialect](../add-mlir-dialect/SKILL.md) for the affected surface.

## Choose the Task

- **Repair at Existing Pins:** Follow the [PJRT and FFI checks](references/bindings.md#repair-at-the-current-pin)
  or [other native contracts](references/bindings.md#other-native-contracts) for the affected declarations.
  [Verify code changes](#verify-code-changes) and consumers. Leave pins, upgrade branches and generated
  `src/bindings.rs` alone.
- **Verify Published Assets:** Check the requested pin and release. For an authorized CI check, use the
  [verification-only dispatch](#choose-the-workflow) and verify the published archives.
- **Rebuild or Maintain Artifacts:** Keep the existing pins unless an upgrade is requested. Inspect the affected
  build inputs and follow [artifact verification](#finalize-artifacts-and-verify). A local build needs no dispatch.
- **Full Upgrade:** Follow the revision, build and compatibility steps below. Start the native build early when
  publication is in scope. Continue the compatibility audit while it runs.

Only dispatch a workflow within the user's authorized scope. Preparation, review and skill edits do not authorize
an upgrade, dispatch or publication. For preparation, deliver the patch and build plan. For review, report findings.

## Full Upgrade

For a requested upgrade, use the specified OpenXLA revision, or resolve the latest commit from the
[official repository](https://github.com/openxla/xla) when the user requests the latest or supplies no target. Record
the full old and new commit identifiers and verified source archive checksums in the task plan. Use the exact pins.

Inspect these sources before editing:

- `crates/ryft-xla-sys/MODULE.bazel`, `.bazelversion`, `.bazelrc`, `BUILD.bazel`, and `patches/` for source pins,
  dependency initialization, toolchains, and local compatibility changes.
- `crates/ryft-xla-sys/build.rs` and `Cargo.toml` for artifact selection, checksums, binding generation, and features.
- `.github/workflows/build_ryft_xla_sys.yaml` for the current platform matrix, checks, artifact names, and publication.
- The selected OpenXLA dependency declarations for exact LLVM/MLIR, StableHLO, Triton, and toolchain revisions;
  `JAX_COMMIT` and JAX's pinned sources for Mosaic dialects, runtime contracts, and build dependencies.
- Affected downstream crate manifests, wrappers, and changelogs. At minimum inspect `ryft-pjrt` and `ryft-mlir`;
  include `ryft-xla`, `ryft-triton`, and other consumers when the dependency changes reach them.

Follow [Pin the Sources](../../../crates/ryft-xla-sys/README.md#pin-the-sources) for the paired XLA revision and
checksum, conditional JAX pin, Triton revision, root overrides, patch integrity and lockfile refresh. Check
the effective `rules_ml_toolchain` pin and initialization against OpenXLA's `MODULE.bazel`. When the XLA or JAX pin
changes, run the [Mosaic GPU audit](references/bindings.md#mosaic-gpu).

Align hermetic `--repo_env` settings in `.bazelrc` with the selected toolchain, XLA's GPU build configuration, and
ROCm redistribution metadata. Repository-rule mismatches can fail before compilation. Revalidate local patches and
Bazel target names against the selected sources. Preserve Bazel sandboxing, a consistent MLIR C API target family,
and registration retention as explained in the native README.

For a full upgrade, create `u/eaplatanios/upgrade-xla-<commit>` using the selected OpenXLA commit, subject to the
repository's working-tree safeguards. Prepare the pin and toolchain patch and a concrete workflow plan. When
authorized, [start the build](#choose-the-workflow) as soon as suitable pushed inputs are available.

Read [Binding and compatibility audit](references/bindings.md) before changing bindings or wrappers. Compare old and
new pinned PJRT APIs/extensions, Protobuf messages, distributed-runtime bridges, LLVM/MLIR, StableHLO, Triton, and,
when affected, JAX Mosaic. Track inspected surfaces, changes, verification, and blockers in the plan. Update safe
APIs and tests together with their raw definitions, and propagate required compatibility changes through consumers.

## Choose the Workflow

The [workflow](../../../.github/workflows/build_ryft_xla_sys.yaml) **publishes by default**. Use the commands in
[Build and Publish](../../../crates/ryft-xla-sys/README.md#build-and-publish) with the verified repository, branch
and pushed revision. Verify that revision contains the intended inputs before dispatch.

- **Verification Only:** Pass `-f verify_published_only=true` to test the archives already published for the pin.
  CI builds Rust consumers against published `ryft-xla-sys-*` archives and skips native builds and publication.
  This check does not cover standalone PJRT plugin archives or new symbols absent from the published library.
- **Build and Publish:** Use the default only when publication is authorized. Confirm the pushed release tag
  `ryft-xla-sys-<XLA_COMMIT>-<XLA_BUILD>` points to the exact Ryft build commit. Increment `XLA_BUILD` to rebuild a
  published commit. Never move a published tag without explicit approval. The workflow checks the tag before building
  and again before releasing.

The workflow requires committed, pushed inputs, but `AGENTS.md` reserves staging and index curation for the user.
Do not stage, unstage, commit unrelated staged work, or use destructive Git commands to satisfy this requirement.
Use an already pushed suitable revision or a user-curated commit. If neither exists, finish the reviewable patch and
independent compatibility analysis, then explain the exact Git safeguard and request the needed user-curated commit
only when that prerequisite actually blocks dispatch. This skill does not grant an exception to the safeguard.

Inspect existing runs first. Another dispatch on the same ref in the same mode can cancel an active run. Record
the run ID, commit and release tag. Check that run about every ten minutes with brief requests while continuing
independent work. Diagnose and resolve failures before retrying. Never silently substitute another run or repeatedly
dispatch unchanged builds.

## Finalize Artifacts and Verify

Preserve `build.rs` resolution order: environment-provided artifact, verified download, then Bazel build where
supported. Keep checksum verification and artifact naming/URL logic explicit and current; do not enable a stale
binary to satisfy checks for new source.

For publication, wait for the exact run to complete successfully before updating release metadata. Verify the
expected tag, source commit, run and finalized assets. Follow the README's download and hashing procedure to update
`BuildConfiguration::precompiled_artifact_name`, `precompiled_artifact_url_prefix` and `precompiled_artifact_checksum`
where affected. Refresh every affected checksum from final release bytes. Workflow downloads can have nested
directories. Confirm that any intermediate file used for verification matches the published asset.

Run the native archive/source/symbol contract checks described in the README and workflow against the final artifact
and its exact pinned source roots. Do not substitute compilation for executable hardware coverage: GPU build rows
prove compilation/linking, while runtime qualification requires the matching supported environment.

After publishing or rebuilding artifacts, validate at least one downstream consumer link on **each affected platform**
against the final rebuilt artifact to catch deployment-target mismatches and stale exported symbols. When publication
is in scope, verify against the finalized published asset. Use CI for platforms unavailable locally and report any
remaining gap.

## Verify Code Changes

When crate code changes as part of an upgrade or repair, run the full affected `--lib` suites, including downstream
crates whose contracts changed. Follow [root verification](../../../AGENTS.md#verification) for command limits,
memory use and mechanical changes. Exercise the final source and matching binaries.

Update the changelog of every crate whose public API, wrappers, tests, or generated bindings changed, including
`ryft-mlir` and other downstream crates where applicable.

## Report Results

If the user names a GitHub Actions run to await before updating metadata, require that exact run to finish
successfully and refresh all affected checksums from its finalized release assets. Report a failed run as a blocker.

Report selected revisions, affected crates, the build run/release, artifact verification and downstream-link evidence,
and remaining unsupported or unverified behavior. Do not claim an upgrade is complete while its required artifact,
wrapper, checksum, or platform verification work remains.
