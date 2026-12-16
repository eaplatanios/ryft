**Pinned GPU Surface Review**

---

_Checking for Changes to Mosaic GPU in JAX and XLA_

---

Use [`check_surface.py`](check_surface.py) to compare the pinned JAX and XLA sources before and after an upgrade. The
tool runs locally, reads the sources without modifying them and checks that you recorded a decision for every changed
file in scope.

## Review Scope

The tool hashes every tracked file in the following directories.

- JAX `jax/experimental/mosaic/gpu`: authoring semantics and native lowering references.
- JAX `jaxlib/mosaic/dialect/gpu`: dialect types, operations, verification and serialization.
- JAX `jaxlib/mosaic/gpu`: native runtime, compiler and ABI implementation.
- XLA `xla/ffi/api`: custom-call ABI used by the runtime.
- XLA `xla/backends/gpu/runtime`: execution-side GPU integration.

For WGMMA packing and swizzling, the original reference was JAX revision
`a7606f995e1a92707cbeb257e487fa53e7abe84b`, specifically `mma_utils.py` and `fragmented_array.py` under
`jax/experimental/mosaic/gpu`. Check changes to their layouts against the PTX descriptor fields and the lowered
register indices in Ryft's matrix tests.

Even a comment change requires review. The tool ignores files outside these directories, so you still need to review the
upstream releases, check LLVM and PTX compatibility and test the Ryft wrappers. The tool rejects snapshots with a
different scope. Review the checker itself when changing the scope.

## Compare Upstream Revisions

Use clean upstream Git checkouts at the exact commits in `crates/ryft-xla-sys/MODULE.bazel`. For revisions that predate
the Bazel module, read the pins from `WORKSPACE`. Archive the old pin file and snapshot before changing pins. Review and
qualify local Ryft patches separately because the comparison requires clean upstream Git checkouts.

```sh
python3 crates/ryft-mosaic/tools/check_surface.py snapshot \
  --workspace /path/to/old/WORKSPACE --jax /path/to/old/jax --xla /path/to/old/xla > before.json
python3 crates/ryft-mosaic/tools/check_surface.py snapshot \
  --workspace crates/ryft-xla-sys/MODULE.bazel --jax /path/to/new/jax --xla /path/to/new/xla > after.json
python3 crates/ryft-mosaic/tools/check_surface.py diff before.json after.json > changes.json
```

## Record and Validate Decisions

Review each addition (`before: null`), removal (`after: null`) and content change in `changes.json`. Create
`decisions.json` with the following four fields.

- `before_pins` copies the `pins` object from `before.json`.
- `after_pins` copies the `pins` object from `after.json`.
- `reason` explains the upgrade, even when all files in scope are unchanged.
- `files` contains exactly the changed paths. For each path, copy the `before` and `after` values from the diff and add
  a nonempty `reason` explaining the compatibility decision and any required wrapper, ABI or test changes.

The tool checks your decisions without accessing the network, invoking a compiler or publishing results to CI.

```sh
python3 crates/ryft-mosaic/tools/check_surface.py check before.json after.json decisions.json
timeout 600 python3 -m unittest discover -s crates/ryft-mosaic/tools -p 'check_surface_test.py' -v
```

The checker rejects missing, extra, duplicate, stale or noncanonical paths and digests. It cannot authenticate the
reviewer or establish ABI compatibility. Keep the snapshots and decisions with immutable source hashes and the existing
native, serialization and sanitizer results. Rerun the affected wrapper tests, source round trips, target assembly and
device qualification.
