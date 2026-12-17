# Operation Layout and Construction

Group each operation in this order, omitting only implementations that do not apply:

1. Its type-family contract trait (e.g., `ConditionType`, `ScanType`, or `WhileType`), if any, and built-in
   implementations, followed by any runtime domain or value contract that its rules require, if any (e.g.,
   `ScanInterpretationDomain` or `WhilePredicate`) and its implementations.
2. Its `*_OPERATION_NAME` constant.
3. Its operation type, inherent functions, and formatting implementations, followed by `Operation`,
   `ReferenceDischargeableOperation`, `InterpretableOperation` using the appropriate capability bound,
   `PartiallyEvaluatableOperation`, `BatchableOperation`, `DifferentiableOperation`, `TransposableOperation`,
   `MemberOperation`, and `MemberInterpretableOperation` implementations.
4. Its operation provider trait and implementations where relevant.
5. Its capability or frontend trait and implementations, preceded by its options types (e.g., `ScanOptions` or
   `WhileOptions`) and followed by its global function where one exists (e.g., `scan()` or `r#while()`). Order
   explicit context implementations as `EagerContext` for `Array`, `EagerContext` for `ArrayIrValue`,
   `ProjectedContext`, `StagingContext`, `PartialEvaluationContext`, `BatchingContext`, `DifferentiationContext`, and
   `TranspositionContext`.
6. The private machinery of its rules: `BatchingContext` implementations, private rule structs (e.g., `ScanJvp`), and
   free helper functions in call order.

Downstream customization points that bound public rule implementations (e.g., `ScanInterpretationDomain` and
`ResidualStorageOperation`) must be public, documented with what their blanket implementations cover and the coherence
limit that those impose, and re-exported through the module facades.

Keep shared blanket implementations and substantial helper submodules shared; do not duplicate them to reproduce
this ordering. Keep additional universe-specific implementations of a shared operation type and their tests in its
defining module rather than introducing a separate module solely for those implementations. Reuse existing production
and testing macros from `crate::macros` where applicable, following their current contracts and importing them
unqualified as required by the Rust conventions. For example, elementwise operations can use
`define_elementwise_operation!` and `define_elementwise_capability!` rather than restating shared boilerplate.

Keep operation-specific composition helpers private to their eager interpretation implementations. Reusable numerical
functionality with an independent contract belongs in a capability that makes choices such as axes and precision
explicit. Nest helpers owned by one rule at the beginning of that rule's function body. When a backend needs to trace
the same decomposition, reuse the interpretation rule rather than exposing a public composition helper. Use
`MemberInterpretableOperation` when the composition needs the parent array IR domain's dimension values internally,
even if its instruction boundary contains only arrays.

Prefer validated builders such as `ArrayType::with_sharding` over direct metadata field assignments when constructing
or updating operation output types, and propagate validation errors through existing conversions.

Keep operation payload fields private when constructors, builders, and accessors cover their callers. For a single
type-universe `PhantomData` marker, use the standard field documentation (adapted as needed):
``[`PhantomData`] marker tying this [`Operation`] to the [`Type`] universe in which it is valid.``

Interpolate operation names from their `*_OPERATION_NAME` constants in diagnostics and expected diagnostic messages.
