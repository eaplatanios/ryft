# `ryft-xla` Conventions

These rules refine the shared repository conventions for `ryft-xla`. The root workflow and Git safeguards still
apply. Consult these contracts when changing callers in other crates if the boundary of a lowered, compiled, or
exported program is relevant.

- Name the inputs and outputs of lowered, compiled, and exported programs after the view of the boundary that they
  cover:
  - A bare name (e.g., `input_types`, `output_count`, or `output_shardings`) covers only the public part, which is
    what the caller of a function passes and receives.
  - Prefix `logical_` when the name covers the whole logical boundary, whose inputs are the captures followed by the
    public inputs and whose outputs are the public outputs followed by the hidden final reference states.
  - Prefix `executable_` when the name follows the slots of the compiled executable in their own order.
  - Names that say what they count (e.g., `capture_count`) need no prefix.
  - Reserve `physical` for the storage of one array (e.g., its padded type or its layout).
- The boundary naming rule does not apply to `ryft-core`, nor to the names in `ryft-xla` that mirror its contracts. A
  core `Program` has one flat boundary whose inputs start with the lifted captures, so the bare names of
  `TypedProgram`, of the `inputs` that `CompilationDomain::execute` takes, of instruction signatures, and of
  `ProgramLoweringOptions` cover that whole boundary, and `ReferenceSource::flat_input_index` names a position in it.
