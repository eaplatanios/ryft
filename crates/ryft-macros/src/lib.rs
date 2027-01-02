#![cfg_attr(docsrs, feature(doc_cfg))]
#![doc(
    html_logo_url = "https://raw.githubusercontent.com/eaplatanios/ryft/main/assets/logos/ryft-macros.svg",
    html_favicon_url = "https://raw.githubusercontent.com/eaplatanios/ryft/main/assets/logos/ryft-macros.svg"
)]

//! Procedural macros that the [`ryft`][ryft] facade re-exports. They describe the parameters of a model, extend the
//! operations that Ryft supports, define portable kernels, render diagrams in rustdoc and track changes to compiler
//! sources. Each macro documents its full contract, and the [README][readme] walks through an example for each one.
//!
//!   - [`#[derive(Parameter)]`](derive@Parameter) takes a struct or enum and treats each of its values as one leaf of a
//!     parameterized structure. Functions that map over leaves then receive the whole value (e.g., a quantized integer
//!     together with its scale).
//!   - [`#[derive(Parameterized)]`](derive@Parameterized) takes a struct or enum with one type parameter bounded by
//!     `Parameter` and implements `Parameterized` for it. Ryft can then visit its leaves with stable paths and rebuild
//!     it with a different leaf type, which is how transforms return gradients in the same structure as the model.
//!   - [`#[derive(Checkpointable)]`](derive@Checkpointable) saves and restores the fields of a named struct as
//!     separate checkpoint entries. Each field can use the context handler, JSON, or a stateful loader.
//!   - [`#[derive(Operation)]`](derive@Operation) takes an enum whose variants each wrap one operation payload and
//!     implements `Operation` and the other operation contracts by forwarding every call to the payload of the active
//!     variant. Use it to group several operations into one operation family.
//!   - [`#[capability]`](macro@capability) takes a capability trait and checks that it follows the capability
//!     conventions of Ryft. For each `projection(Family => Member)` argument, it also implements the trait for the
//!     values of `Family` by projecting them onto their `Member` values.
//!   - [`#[kernel]`](macro@kernel) takes a Rust function over array references and traces it into an experimental
//!     kernel definition that can be inspected, verified and compiled. It replaces the function with a module that
//!     builds the definition and, for most kernels, a callable that runs it. `#[kernel(inline)]` defines a helper that
//!     several kernels can share.
//!   - [`#[mermaid]`](macro@mermaid) takes a documented item and renders the Mermaid diagrams in its documentation when
//!     a browser loads the page. Apply it only to documentation builds, with `#[cfg_attr(doc, mermaid)]`.
//!   - [`sources_sha256!`](macro@sources_sha256) takes source files and string literals and computes their SHA-256
//!     digest at compile time. A kernel compiler can include the digest in its configuration key to invalidate cached
//!     artifacts when its lowering changes.
//!
//! For a step-by-step introduction, read [Parameter Structures][guide-parameter-structures] in the [Ryft guide][guide].
//!
//! [ryft]: https://github.com/eaplatanios/ryft/blob/main/README.md
//! [readme]: https://github.com/eaplatanios/ryft/blob/main/crates/ryft-macros/README.md
//! [guide]: https://platanios.ai/ryft/
//! [guide-parameter-structures]: https://platanios.ai/ryft/concepts/parameter-structures.html

use proc_macro::TokenStream;

mod capabilities;
mod checkpoints;
mod diagrams;
mod helpers;
mod kernels;
mod operations;
mod parameters;
mod sources;

use capabilities::CapabilityCodeGenerator;
use diagrams::DiagramRenderer;
use kernels::KernelCodeGenerator;
use operations::OperationCodeGenerator;
use parameters::ParameterizedCodeGenerator;
use sources::sources_sha256 as expand_sources_sha256;

/// Computes the SHA-256 digest of an ordered sequence of source files and string literals at compile time. The result
/// is a `&'static str` containing 64 lowercase hexadecimal digits. A kernel compiler can include the digest in its
/// configuration key to invalidate cached artifacts when its lowering changes.
///
/// Pass files as `include_str!("path")` calls with paths relative to the file containing the invocation. The compiler
/// tracks each file as a dependency and embeds only the digest. String literals can identify additional inputs such as
/// the version of an external IR.
///
/// ```rust
/// # use ryft_macros::sources_sha256;
/// const DIGEST: &str = sources_sha256!("fn alpha() {}\n", "beta");
/// assert_eq!(DIGEST, "50328e04cf612570ede5b3b3038e442dbcf12ecf981295c636b7657e8bcba799");
/// ```
///
/// Put all production code before the first test module in each file. Both modes stop at the first `#[cfg(test)]` or
/// `#[cfg(all(test, ...))]` attribute that applies to a module. Examples in comments or literals do not count. Both
/// modes replace CRLF with LF before hashing.
///
/// By default, each production prefix contributes its byte length as a little-endian `u64` followed by its bytes.
/// The test attribute must occupy its own line at column zero. The declaration must start at column zero with `mod`,
/// `pub mod`, `pub(crate) mod`, or `pub(super) mod` followed by a space. Both inline and external modules can have any
/// name. Blank lines, line comments and single-line attributes may separate the test attribute from the declaration.
///
/// Pass `rust` as the first argument to hash Rust tokens. This mode recognizes test modules at file scope regardless
/// of spacing and skips whitespace and comments, including documentation comments. It preserves literal contents, token
/// boundaries and compound punctuation. Each token contributes its byte length as a little-endian `u64` followed by its
/// spelling. A zero length ends each input. Use the default mode when comments or source positions affect the generated
/// code.
///
/// ```rust
/// # use ryft_macros::sources_sha256;
/// assert_eq!(sources_sha256!(rust, "a + b"), sources_sha256!(rust, "a+b // sum"));
/// assert_ne!(sources_sha256!(rust, "a && b"), sources_sha256!(rust, "a & &b"));
/// ```
#[proc_macro]
pub fn sources_sha256(input: TokenStream) -> TokenStream {
    expand_sources_sha256(input.into(), proc_macro::Span::call_site().local_file().as_deref())
        .unwrap_or_else(syn::Error::into_compile_error)
        .into()
}

/// Generates a [`Parameter`] implementation for the container this macro is applied on.
#[proc_macro_derive(Parameter)]
pub fn derive_parameter(input: TokenStream) -> TokenStream {
    ParameterizedCodeGenerator::generate_parameter_impl(input)
}

/// Implements `Parameterized<P>` for a struct or enum with one leaf type `P: Parameter`.
///
/// To traverse a generic field of type `S`, declare `S: Parameterized<P>` inline or in a `where` clause. Mapping
/// leaves to `T` then changes `S` to `S::To<T>`. The derive preserves fields independent of these types as metadata.
///
/// The derive infers the family from `S` unless you specify `S: Parameterized<P, Family = F>`. Use a generic parameter
/// or a named family type for `F`. Rust may fail to resolve projections such as `<Vec<P> as Parameterized<P>>::Family`.
/// For a given `P`, each family determines a single structure type, so use the same `S` for fields that share a family.
#[proc_macro_derive(Parameterized, attributes(ryft))]
pub fn derive_parameterized(input: TokenStream) -> TokenStream {
    ParameterizedCodeGenerator::generate_parameterized_impl(input)
}

/// Generates named checkpoint entries and a typed restore request for a struct with named fields.
///
/// Use `state.checkpointables(&context)` to borrow the fields for a synchronous save and
/// `state.into_checkpointables(&context)` to move them into a background save. Both use the same storage names.
/// Pass `State::checkpoint_loads(&context, ...)` to `load_checkpointables` or `load_checkpointables_async` to
/// reconstruct the struct. Supply one argument per non-JSON field in declaration order.
///
///   - An unmarked field uses a clone of the default handler. Pass its restore input (e.g., an array type or the
///     result of `model.parameter_types()?`).
///   - `#[checkpoint(json)]` writes JSON and deserializes it into the field type without an input.
///   - `#[checkpoint(stateful)]` restores an initialized object supplied by the caller. Add `per_process` for
///     a separate copy on each process. Stateful fields load last, in declaration order. A failure cannot undo
///     effects of a previous loader.
///   - `#[checkpoint(name = "weights")]` sets a stable storage name. The default is the Rust field name.
///
/// Enable the `checkpoints` feature of `ryft`. For a renamed facade, use `#[ryft(crate = "my_ryft")]`. When using
/// `ryft-checkpoints` directly, set `#[checkpoint(crate = "ryft_checkpoints")]` on the struct.
#[proc_macro_derive(Checkpointable, attributes(checkpoint, ryft))]
pub fn derive_checkpointable(input: TokenStream) -> TokenStream {
    checkpoints::expand(syn::parse_macro_input!(input as syn::DeriveInput))
        .unwrap_or_else(syn::Error::into_compile_error)
        .into()
}

/// Generates an [`Operation`] implementation for the enum this macro is applied on, together with the implementations
/// through which the enum dispatches every other operation contract to the payload of its active variant.
///
/// Every variant of the enum must wrap exactly one operation payload, which may be stored directly or boxed, and
/// the enum then behaves like whichever payload it holds. The macro always generates the `Display`, `Operation`,
/// `NamedCompositeOperation`, `InterpretableOperation`, and `OperationPayloadProjection`, implementations, one
/// `OperationProjection` implementation per projected member variant, and the owned `From<Payload>` and borrowed
/// `TryFrom<&Enum>` payload conversions. Unless a variant stores a native `GuardOperation`, it also generates an
/// `OperationProvider` implementation that rejects guard requests, and when a variant declares `#[ryft(collective)]` or
/// `#[ryft(lockstep)]`, it generates a `CollectiveOperation` or `LockstepOperation` implementation that delegates to
/// the payloads of the variants that declare it and reports no rule for every other variant.
///
/// Marking at least one variant with `#[ryft(batching_in_parent)]` generates `MemberBatchableOperation` for the enum.
/// This is independent of `#[ryft(dispatch(batching))]`, which generates `BatchableOperation` for standalone batching.
/// The payload-delegating `PartialEq`, `Eq`, and `Hash` implementations and the reference access, reference discharge,
/// partial evaluation, differentiation, and transposition dispatchers are also selected through
/// `#[ryft(dispatch(...))]`.
///
/// The macro supports the following optional `#[ryft(...)]` attributes:
///
/// ```text
/// // Enum-level attributes:
/// #[ryft(crate = "...")]                    // Path through which generated code names `ryft` (by default, `ryft`).
/// #[ryft(type(T), constant(C))]             // Operation type and stored constant type, which are otherwise inferred.
/// #[ryft(members(U [, structural(S)]...))]  // Member universes of the operation family.
/// #[ryft(dispatch(identity, access(R), discharge, partial_evaluation, batching, differentiation, transposition))]
///
/// // Variant-level attributes:
/// #[ryft(projected(U [, structural]))]      // Every input and output of the instruction belongs to `U`.
/// #[ryft(mixed(U [, structural]))]          // The instruction crosses member universes, and `U` may be defaulted.
/// #[ryft(family)]                           // The payload is a nested operation family of the same type.
/// #[ryft(partial_evaluation = path)]        // Rule for a projected member, nested family, or generic extension.
/// #[ryft(split_on_residual_demand = path)]  // Optional split rule for a nested family with a partial evaluation rule.
/// #[ryft(batching_in_parent)]               // Reuse this rule in the parent operation family.
/// #[ryft(batching_error = path)]            // Reject this variant or handle a nested family's declined operation.
/// #[ryft(collective)]                       // `CollectiveOperation` delegates to the payload of the variant.
/// #[ryft(composite)]                        // `NamedCompositeOperation` delegates to the payload of the variant.
/// #[ryft(lockstep)]                         // `LockstepOperation` delegates to the payload of the variant.
/// #[ryft(skip_from)]                        // Skips only the owned `From<Payload>` conversion of the variant.
/// ```
///
/// For example, the following enum derives an `Operation<Type = ArrayType>` implementation, along with the other
/// implementations listed above, for both of its variants:
///
/// ```rust,ignore
/// #[derive(Clone, Debug, Operation)]
/// enum BackendOperation<V: Value<Type = ArrayType>> {
///     Zero(ZeroOperation<ArrayType>),
///     Constant(ConstantOperation<V>),
/// }
/// ```
///
/// Refer to the documentation of the `Operation` trait in `ryft-core` for the canonical reference of this macro, which
/// covers the enum-level attributes, how the operation and constant types are inferred, the grammar of the variant
/// classes along with their boundary shapes and transform roles, the generated implementations and their contracts,
/// and the requirements and limitations of the macro.
#[proc_macro_derive(Operation, attributes(ryft))]
pub fn derive_operation(input: TokenStream) -> TokenStream {
    OperationCodeGenerator::generate_operation_impl(input)
}

/// Validates the conventions of the capability trait this attribute is applied on and, for every
/// `projection(Family => Member)` argument, generates the implementation through which the values
/// of the `Family` universe apply the capability by projecting onto their `Member` values.
///
/// The attribute supports the following optional arguments:
///
/// ```text
/// #[capability(crate = "...")]                 // Path through which generated code names `ryft` (by default, `ryft`).
/// #[capability(projection(Family => Member))]  // Implements the capability for `Family` values (may be repeated).
/// ```
///
/// For example, `#[capability(projection(ArrayIrType => ArrayType))]` implements a capability for array IR values by
/// projecting them onto their array members. The annotated trait is always emitted unchanged, including when the
/// attribute reports errors. Refer to the documentation of the `Capability` trait in `ryft-core` for the canonical
/// reference of this attribute, which covers the checked conventions, the generated projection implementations, and
/// the supported function signatures.
#[proc_macro_attribute]
pub fn capability(attributes: TokenStream, input: TokenStream) -> TokenStream {
    CapabilityCodeGenerator::generate_capability_impl(attributes.into(), input.into()).into()
}

/// Defines an experimental kernel by tracing a function over array references into a Ryft program.
///
/// By default the kernel is portable. The attribute replaces a function named `name` with a callable and a module
/// of the same visibility.
///
///   - `name` takes the `input`, `inout`, and `prefetch` arguments in declaration order, each as `&V` for the same
///     `V: KernelCall`. It returns a `Result` containing the `output` and updated `inout` values in declaration order,
///     either a single value or a tuple. Concrete `Array` values run the kernel through the host interpreter. Projected
///     staged values bind the kernel call and its body in their context.
///   - The module `name` exposes `name::definition`, which takes an `&ArrayType` for each argument in the same order
///     and returns a `Result<KernelDefinition, KernelError>`. It checks annotations and shape constraints, builds the
///     grid and parameter windows, and traces the body. The resulting definition can be inspected, verified, and
///     compiled independently. The callable builds this definition from the argument types with sharding removed,
///     because each kernel program runs on one device. The call itself retains the placement of its arguments.
///   - The same module provides `name::prepare` to [customize a call](#customizing-a-call) and `name::specialize`
///     to reuse the same definition and argument checks across calls. A kernel for a single tile can also
///     [inline its pullback](#inlining-a-tile-pullback) in an enclosing trace.
///
/// A kernel with a [symbolic grid](#symbolic-grids), a [target-specific operation family](#target-specific-operations)
/// or a peer binding generates only the definition module. To share part of a computation across kernels, call a
/// [Rust helper](#rust-helpers) or write an [inline helper](#inline-helpers) in kernel syntax. Both add operations to
/// the caller's program.
///
/// For example, `add(&left, &right)` below returns the sum of two vectors on success. Calling
/// `add::definition(&left_type, &right_type)` builds the corresponding definition without running the kernel.
///
/// ```rust,ignore
/// use ryft::{Array, kernel};
///
/// #[kernel(requires = left.shape()[0] == right.shape()[0])]
/// fn add(
///     #[input(data_type = F32, rank = 1)]
///     left: &Array,
///     #[input(data_type = F32, rank = 1)]
///     right: &Array,
///     #[output(data_type = F32, shape = [left.shape()[0]])]
///     output: &mut Array,
/// ) {
///     output.store(left.load() + right.load());
/// }
///
/// let left = Array::vector(vec![1.0f32, 2.0]).unwrap();
/// let right = Array::vector(vec![3.0f32, 5.0]).unwrap();
/// assert_eq!(add(&left, &right), Ok(Array::vector(vec![4.0f32, 7.0]).unwrap()));
/// ```
///
/// A grid runs one program per grid point. In this matrix product, each parallel pair `(i, j)` owns a block of the
/// output. The sequential axis `k` visits the blocks of the contracting dimension in order. Its first step initializes
/// the output block, so the example requires a positive contracting extent. Masked windows let edge blocks load zeros
/// for missing elements and publish only valid elements.
///
/// ```rust,ignore
/// use ryft::kernel;
///
/// #[kernel(
///     grid(
///         i = left.shape()[0].div_ceil(32),
///         j = right.shape()[1].div_ceil(32),
///         k = sequential(left.shape()[1].div_ceil(32)),
///     ),
///     requires = left.shape()[1] == right.shape()[0] && left.shape()[1] > 0,
/// )]
/// fn matmul(
///     #[input(data_type = F32, rank = 2, block = [32, 32], index = [i, k], boundary = masked)]
///     left: &Array,
///     #[input(data_type = F32, rank = 2, block = [32, 32], index = [k, j], boundary = masked)]
///     right: &Array,
///     #[output(
///         data_type = F32,
///         shape = [left.shape()[0], right.shape()[1]],
///         block = [32, 32],
///         index = [i, j],
///         boundary = masked,
///     )]
///     output: &mut Array,
/// ) {
///     if k == 0 {
///         output.store(zeros::<f32>([32, 32]));
///     }
///     output.accumulate(left.load_or(0.0).dot(right.load_or(0.0)));
/// }
/// ```
///
/// # Customizing a Call
///
/// For a portable kernel, `let (definition, inputs, finish) = add::prepare(&left, &right)?;` builds the same definition
/// as `add(&left, &right)` and validates the placement of the arguments. You can inspect the definition, serialize it
/// or choose how to invoke it. For example, to run the reference interpreter with a budget of four programs, unpack
/// `inputs` into `(left, right)` and evaluate `finish(definition.interpret(vec![left, right], 4)?)?`.
///
/// Pass arguments in declaration order. The owned `inputs` contain the placed `input` and `inout` values in declaration
/// order followed by the `prefetch` values. One input arrives directly, several as a tuple and none as `()`. Pass the
/// kernel's generic parameters and a final `_` for the value type as usual. For a zero-input kernel, specify the value
/// type explicitly when it cannot be inferred.
///
/// Pass a vector of `output` and `inout` values in declaration order to `finish`. It checks their types and count, then
/// returns the same single value or tuple as the ordinary call. It owns the expected types and can outlive the argument
/// borrows.
///
/// To reuse a definition, call `let (definition, binder) = add::specialize(&left_type, &right_type)?;` once with the
/// full argument types in declaration order. Supply the same type and const parameters as for `definition`. This traces
/// the physical definition without sharding and checks the supplied placements. Keep the `add::Binder` alongside the
/// definition or the executable compiled from it.
///
/// Use `binder.contract("add", 1, environment, numerics)?` to describe a versioned reference computation with the
/// binder's placed signature and `inout` aliases. Use `KernelEnvironment` and `KernelNumerics` from `ryft::kernels`.
/// The resulting `KernelContract` can check each verified candidate with `validate_kernel` and compare complete results
/// with `validate_outputs`. Updated inputs require exact agreement. Each definition keeps its own compiler artifact.
///
/// For each pair of inputs, `let ((left, right), finish) = binder.bind(&left, &right)?;` checks the full types,
/// including layout, memory and sharding, and returns the same inputs and result checker as `prepare` without retracing
/// or dispatching. The binder accepts any `KernelCall` value type. For a kernel with no inputs, call
/// `binder.bind::<Array>()` to select concrete host arrays. Each call returns an independent `finish` that can outlive
/// the binder.
///
/// A prefetched scalar can change value between calls. Its mapping and bounds checks still apply when running the
/// kernel. The binder checks types only. The caller must select the matching executable and validate any additional
/// runtime requirements before submitting work.
///
/// With XLA tracers, forward mode, linearization and reverse mode derive new kernels for eligible calls. The kernel
/// needs separate inputs and outputs, supported portable operations and only local array effects. Specialize scalar
/// prefetch values first. Wrap the ordinary function in `ryft::composite` to supply a derivative or batching rule. A
/// symbolic grid or an explicit operation family generates only the definition module.
///
/// # Inlining a Tile Pullback
///
/// For a portable kernel with at least one `input`, separate `output` parameters and no grid, output `tile`, `prefetch`
/// or `inout`, the module provides `inline_pullback_for_accumulation`. Use it in a [Rust helper](#rust-helpers) that
/// receives projected tiles. For example, given the input tiles of `add` above and a cotangent for its output, request
/// the two input cotangents in reverse order.
///
/// ```rust,ignore
/// let [d_right, d_left] = add::inline_pullback_for_accumulation(
///     &[left, right], [1, 0], &[(0, d_sum)], &[],
/// )?;
/// ```
///
/// The first argument lists the primal tiles in declaration order. Its length is checked at compile time. The helper
/// infers the physical definition from their types and calls `KernelDefinition::inline_pullback_for_accumulation` with
/// the original tiles. Pair each seeded output index with its cotangent in the third argument. The fourth takes output
/// indices paired with saved values from this same evaluation. An output may be both saved and seeded.
///
/// The kernel must be pure and operate on whole tiles. Each selected input and seeded output must have a cotangent.
/// The enclosing kernel chooses how to accumulate contributions, with `BF16` and `F16` cotangents returned in `F32`.
/// For generic kernels, supply the declared parameters followed by three placeholders for the tracing context,
/// operation family and result count (e.g., `product::inline_pullback_for_accumulation::<f32, 4, _, _, _>`).
///
/// # Scheduling a Verified Kernel
///
/// A schedule is not part of the kernel declaration. Write a Rust function that takes a `&VerifiedKernel` and returns
/// the schedule type of the compiler that will receive it, and pass it to `KernelDefinition::scheduled`. The method
/// verifies the definition with the default budget, calls the function once and returns the definition together with
/// its schedule. Calling `name` or `name::definition` never chooses a schedule.
///
/// For example, suppose `build` chooses a `KernelSchedule` after inspecting the input shapes of the `add` example.
/// There are two ways to build the same schedule.
///
/// ```rust,ignore
/// let (definition, schedule) = add::definition(&left_type, &right_type)?.scheduled(build)?;
/// let definition = add::definition(&left_type, &right_type)?;
/// let schedule = build(&definition.verify()?)?;
/// ```
///
/// Pass the schedule to the compiler when compiling the returned definition. The schedule type can also be specific
/// to a backend. The function takes `&VerifiedKernel<'_>` or, with `extension = Family`,
/// `&VerifiedKernel<'_, Family>`. The error of verification (`KernelInitializationError`) must convert to the error
/// type of the function through `From`.
///
/// Call the function directly to use a different verification budget. Specialize a symbolic grid or prefetched
/// scalars before either form, because verification needs their values.
///
/// # Batching Inputs
///
/// To transfer several read-only arguments together, list them once in `batch(...)` on a portable kernel. For example,
/// add `batch(right, left)` to the `add` kernel above. The order in the list determines the byte order of the arrays
/// and the order in which the binder returns them.
///
/// ```rust,ignore
/// let (definition, binder) = add::specialize(&left.r#type(), &right.r#type())?;
/// let packed = binder.pack(&right, &left)?;
/// let (right, left) = binder.unpack(&packed)?;
/// let ((left, right), finish) = binder.bind(&left, &right)?;
/// let sum = finish(definition.interpret(vec![left, right], 1)?)?;
/// ```
///
/// `specialize` checks the selected argument types and computes their byte ranges once. Each must be a statically
/// shaped integer or real floating-point array with whole-byte elements, default memory and no layout or sharding.
/// `binder.batch()` returns the resulting `KernelInputBatch`. Use its `packed_type()` as the type of a single staged
/// input. To send two requests to one program, create `let group = binder.group::<2>(1)?;`. Use a larger power of
/// two if the backend requires aligned field offsets.
///
/// Use `binder.pack` to pack concrete host arrays into a new vector. To reuse an exact-size byte slice, call
/// `binder.pack_into(&mut bytes, &right, &left)?`. This checks the length and every input before writing.
/// For transfers that retain the bytes, create a fixed number of buffers once with
/// `let mut buffers = ryft::kernels::KernelInputBuffers::new(binder.batch(), 2)?;`. Each call to
/// `binder.try_pack(&mut buffers, &right, &left)?` returns an `Option<Arc<[u8]>>`. Hand the bytes to the transport
/// and keep them alive until it finishes reading. If all buffers are in use, the call returns `None` without
/// waiting or allocating a replacement. Retry once a buffer is free.
///
/// For a group, allocate `KernelInputBuffers` for `group.batch()`. Prepare each request with
/// `binder.prepare_inputs(&right, &left)?`, then call `group.try_pack(&mut group_buffers, &[first, second])?`.
/// In the staged program, `group.unpack(&packed)?` recovers one vector of fields per request. Stage each call in
/// that order and keep its results associated with the request key.
///
/// For a single request, `binder.unpack(&packed)?` recovers the inputs on the host or in the staged program. A batch
/// of one returns its value directly. Keep the binder with the packed vector because the vector carries no type
/// information. Pass all arguments to `bind` in declaration order, including the unpacked ones. The ordinary callable,
/// `definition` and `prepare` continue to work with separate arguments and impose no batch restrictions.
///
/// To keep up to two independent requests in flight, use
/// `let mut requests = ryft::kernels::KernelPipeline::new(binder.batch(), 2)?;`. Call
/// `binder.try_submit(&mut requests, key, &right, &left, submit)?` for each request. The `submit` callback takes the
/// packed `Arc<[u8]>` and returns a pending kernel or page submission. The transport must keep the bytes alive while
/// reading them. If the key is pending, the pipeline is full or all buffers are in use, `try_submit` returns `false`
/// without calling `submit`. Keep resources needed for a retry outside the closure until it runs.
///
/// Use `requests.try_complete()` to poll for a ready result or `requests.complete()` to wait for one. Match each result
/// by key because completion order can differ from submission order. For a paged kernel, commit or reject each page
/// update before submitting work that depends on it.
///
/// To run submission callbacks concurrently, create the pipeline inside [`std::thread::scope`]. With
/// `let workers = requests.dispatcher(scope, 2)?;`, use
/// `binder.try_dispatch(&mut requests, &workers, key, &right, &left, submit)?`. Packing and input validation stay on
/// the caller. Each worker can enqueue the next call as soon as it returns a pending submission. Callbacks may borrow
/// resources from outside the scope and can start in any order. A callback error is reported with the accepted key at
/// completion. Rejection drops the callback without running it.
///
/// # Signatures
///
/// Use a safe, synchronous Rust function without a `const fn` qualifier or an explicit ABI. A kernel omits the return
/// type and writes its results through at least one `output` or `inout` parameter. For a kernel with no arguments,
/// specify the value type at the call site (e.g., `zero::<Array>()`). To stage it in an explicit context, import
/// `KernelCallContext` from the [kernel namespace](#kernel-namespace) and call
/// `context.call_projected_kernel(&definition, &[])`.
///
/// A kernel can specialize on element types and static sizes. Declare each type parameter with an `ArrayElement` bound,
/// either inline or in a `where` clause, and each constant as a `usize`. Use the type parameter in place of a data type
/// in annotations (e.g., `data_type = T`) and as a Rust type in the body (e.g., `value as T` or `zeros::<T>([BLOCK])`).
/// Use constants wherever [shape metadata](#shape-metadata) is accepted. Lifetime parameters, defaults, parameter
/// attributes, and other bounds are unsupported.
///
/// Supply these parameters in declaration order to each generated function. For example, given
/// `fn matmul<T: ArrayElement, const BLOCK: usize>(...)`, call `matmul::<bf16, 32, _>(&left, &right)` or build
/// `matmul::definition::<bf16, 32>(&left_type, &right_type)`. The trailing `_` lets Rust infer the callable's
/// `KernelCall` type. The element type is explicit because `Array` can hold different element types. The definition
/// checks the concrete input types against the specialization, including the integer requirement for prefetch values.
/// Generic parameters must have distinct names and cannot shadow the kernel, `definition`, built-in types, kernel
/// parameters or grid axes. The name `__KernelValue` and the prefix `__kernel_` are reserved.
///
/// A const parameter such as `BLOCK` can change the windows and the semantic key of a kernel. To tune compilation
/// of the same definition, keep a companion Rust `const fn` returning a `KernelSchedule` and pass its result to
/// `VerifiedKernel::compile`. For example, `KernelSchedule::new().with_pipeline_stages(stages)` requests a
/// `NonZeroUsize` stage count. The compiler checks which hints it supports.
///
/// All arguments of the attribute are optional.
///
///   - `grid(name = extent, ...)` declares the grid axes in order. An extent can use [shape metadata](#shape-metadata),
///     a prefetched scalar or a [symbolic binding](#symbolic-grids). An axis is parallel by default, also written
///     `parallel(extent)`. Use `sequential(extent)` for programs that run in order and may carry state between steps.
///     Each axis name binds the current coordinate in the body. Without a grid or an output tile, the kernel runs a
///     single program.
///   - `grid(row = prefetch(count, input.shape()[0]))` takes its extent from a `#[prefetch]` parameter named `count`.
///     The second argument is a static, inclusive maximum. In this example, a count of zero runs no programs and a
///     count equal to the number of rows visits every row. The interpreter binds the count on each call. To verify
///     a specific launch, call `definition.specialize_prefetch` with all prefetched scalars in declaration order.
///     Use an `inout` parameter to retain the rows beyond the chosen count.
///   - `grid(row = grouped(rows, size), column = columns)` splits a parallel axis into groups of adjacent rows. Both
///     arguments are [static sizes](#shape-metadata). The group size must be positive and divide the extent exactly.
///     An extent of zero gives an empty grid. A size of one leaves the grid unchanged. For example,
///     `grid(row = grouped(6, 3), column = 4)` uses a parallel grid of shape `[2, 4, 3]`. For a physical coordinate
///     `[group, column, offset]`, block mappings and the body see `row = group * 3 + offset`. Adjacent programs can
///     reuse an input tile for the same column. Grouping imposes no execution order or synchronization.
///   - `grid(task = cyclic(workers, rounds, chunk))` distributes independent tasks over parallel workers. Each round
///     assigns `chunk` consecutive tasks to each worker. The default chunk size is one. The arguments are static shape
///     expressions. Only the round count can be zero. The body and window mappings see the same `task` index,
///     `(round * workers + worker) * chunk + offset`. The final round runs in full. Use masked windows for partial
///     rounds and guard any other effects. For example, `cyclic(4, 3)` gives worker zero tasks 0, 4 and 8. Round and
///     offset are separate sequential axes. A task at the start of a new round cannot rely on the last offset of the
///     preceding round having completed.
///   - `requires = ...` specifies a Boolean constraint on shape metadata.
///   - `batch(name, ...)` selects one or more distinct `input` or `prefetch` arguments for
///     [packing into one byte vector](#batching-inputs).
///   - `extension = E` selects a [target-specific operation family](#target-specific-operations). A kernel generates
///     only the definition module. An inline helper requires a caller with the same family.
///   - `inline` declares an [inline helper](#inline-helpers) without a grid, `requires` or parameter annotations.
///   - `inline(path, ...)` lets a caller supply only the declared generic arguments of the listed helpers.
///   - `crate = "path"` selects the [kernel namespace](#kernel-namespace).
///
/// Give each kernel parameter a unique, immutable binding and exactly one annotation below. The array reference itself
/// is mutable for results. Omit explicit lifetimes. Axis names and parameter names must be distinct, and the prefix
/// `__kernel_` is reserved for generated bindings. In the annotations, `D` is an unqualified `DataType` variant (e.g.,
/// `F32`) or an element type parameter, `R` is an integer literal, and `S` is shape metadata.
///
///   - `#[input(data_type = D, rank = R, ...)]` on `&Array` declares a read-only argument.
///   - `#[input(peer = local, ...)]` on `&Array` reads the previous rank's array for an earlier `input` named `local`.
///     The peer inherits its full type from `local` and selects its own window. A pair can use `chunk_elements = N` to
///     request a local copy in chunks of `N` consecutive elements. Several peer inputs can request staging with
///     different chunk sizes. Each program checks once whether every chunk of all its staged windows is ready. If any
///     chunk is missing, the program reads all those windows directly from the peer. Use a non-empty parallel grid and
///     aligned, in-bounds windows. Each window extent must divide the corresponding extent of the source array. Each
///     contiguous run in row-major order must contain whole chunks. For example, a `[2, 4]` window of a `[4, 8]` matrix
///     has two runs of four elements, so it can use `chunk_elements = 4`. A chunk of eight elements would extend
///     outside the window. Both `N` and the number of chunks per window must be powers of two.
///   - `#[input(gather = local, ...)]` on `&Array` reads the arrays supplied for an earlier `input` named `local`,
///     concatenated along the first axis in rank order. The default is two devices. Use `ranks = N` to select two to
///     eight devices. The [static size](#shape-metadata) `N` can depend on the shapes of the other inputs. For example,
///     with `ranks = 4`, four inputs of shape `[4, 8]` give a read-only input of shape `[16, 8]`. Each device receives
///     the full gathered array as its first result, before the declared outputs. By default, a window can span several
///     devices' inputs. The backend must finish copying each remote shard before any program reads it. Programs using
///     only local rows can run during the copy. With two devices, add `chunk_elements = N` to stage the copy in chunks.
///     The staging rules above then apply to each half, and each window must fit within one half. In a larger group, a
///     gather must be the only peer binding and cannot use `chunk_elements`.
///   - `#[input(sum = local, ranks = N)]` on `&Array` reads the elementwise sum of an earlier `input` named `local`
///     across all devices, including the current device. Supply a non-empty, unsharded, dense row-major array of type
///     `I32` or `U32` per device. The sum has the same shape and type as `local`. Addition wraps modulo `2^32`. The
///     [static size](#shape-metadata) `N` can range from two to eight and defaults to two. The body can use the sum
///     directly without producing an extra result. A sum must be the only peer binding and cannot use `chunk_elements`.
///     On supported hardware, cuTile can sum the inputs as it loads a complete, in-bounds tile. Use ordinary block
///     loads without masks or element pointers.
///   - `#[output(data_type = D, shape = S, ...)]` on `&mut Array` declares a write-only result. The kernel must
///     initialize every element. It can accumulate into a window after initializing it, as in `matmul` above.
///   - `#[output(peer, data_type = D, shape = S, ...)]` on `&mut Array` writes a complete result for the next rank.
///     Only stores are allowed. All devices must finish the call before reading the result.
///   - `#[output(multicast, ranks = N, data_type = D, shape = S, ...)]` on `&mut Array` writes one shard of a result
///     for all devices. Each device must initialize its entire shard using only stores. The shape `S` describes that
///     device's non-empty `I32` or `U32` array of positive rank. After all devices complete successfully, each receives
///     the shards concatenated along the first axis in rank order. The [static size](#shape-metadata) `N` defaults to
///     two and can range from two to eight. A multicast output must be the only peer binding.
///   - `#[inout(data_type = D, rank = R, ...)]` on `&mut Array` declares a read-write argument, which is also a result
///     that holds its updated value.
///   - `#[prefetch(data_type = D)]` on `&Array` declares a rank-0 integer argument whose value is available to the
///     window mappings and, as a staged value, to the body. The generated functions take arguments in declaration
///     order. The underlying kernel operation and the [prepared arguments](#customizing-a-call) put prefetched values
///     after the other inputs.
///
/// With any peer binding, pass only the local input types to `name::definition` to construct a `PeerKernel`. All
/// devices must supply their local inputs before execution begins. Declare `ranks = N` on at most one peer input or
/// output. The [static size](#shape-metadata) `N` can range from two to eight and defaults to two. Direct `peer`
/// bindings form a ring in rank order. With `ranks = 4`, rank zero reads from rank three and writes to rank one. A
/// kernel can gather at most one input. A gather excludes staging any other input. With `extension = Family`, the
/// definition is a `PeerKernel<Family>` and each device uses that operation family. Peer kernels require a concrete
/// grid and exclude `batch`, `inout` and `prefetch`.
///
/// The `input`, `output`, and `inout` annotations may also declare the window of their parameter that each program
/// accesses. The default window covers the whole array.
///
///   - `block = [...]` is the static shape metadata of the block, together with either `index = [...]`, whose entries
///     are block indices (i.e., the window of each axis starts at the index times the block extent), or
///     `start = [...]`, whose entries are element offsets. Both have one entry per block axis, and each entry is
///     dimension arithmetic over grid axis names, prefetch parameter names, integer literals, and shape metadata, with
///     `+`, `-`, `*`, `/`, `%`, `min`, `max`, and `saturating_sub`. Each grid axis name evaluates to the current
///     program's coordinate along that axis. When every block index is the name of a distinct grid axis, the kernel
///     verifier checks window coverage without enumerating the grid.
///   - `boundary = masked` lets blocks extend past their array, in which case only their in-bounds elements are valid,
///     and `boundary = in_bounds`, the default, requires every block to lie within its array.
///
/// An output annotation may instead tile the output with `tile = T` and `boundary = B`, where `T` is the shape metadata
/// of each tile. This is the shorthand for a parallel grid with one program per output tile, whose inputs are whole
/// arrays, and it cannot be combined with `grid(...)`, other results, `prefetch` parameters, or input windows. The body
/// binds the coordinates of the current tile with `let [row, column] = output.tile_index();` and its stores into the
/// output write that tile.
///
/// # Symbolic Grids
///
/// Use `symbolic(name)` for a bounded grid extent to be chosen after tracing. For example,
/// `grid(i = symbolic(rows), j = sequential(symbolic(rows)), k = 2)` runs the same number of steps along `i` and `j`.
/// The generated `definition` function takes one additional `&DimensionVariable` per distinct name in order of first
/// use, after the argument types. In this example, call `update::definition(&input_type, &rows)` for a kernel named
/// `update` with one input. Supply a variable with a finite, exclusive upper bound. Repeated uses share its identity.
/// Two variables with the same display name can still have independent extents. Keep symbolic names distinct from
/// arguments, grid axes, generic parameters and generated names.
///
/// Before verification or compilation, call `definition.specialize_grid(&[3, 3, 2])` to supply one extent per axis,
/// including the repeated and static axes. Specialization checks the bounds and agreements without retracing the body.
/// Supply the expanded extents of cyclic assignments in order, including the chunk size only when it exceeds one. For
/// each grouped axis, supply its group count in place of its extent. Append the group sizes larger than one after all
/// other axes, in declaration order. For example, `grid(row = symbolic(rows), task = cyclic(2, 1, 2), column = 2)`
/// takes `[2, 2, 1, 2, 2]` for two rows. If the kernel also uses prefetched scalars, bind them with
/// `specialize_prefetch`. The selected launch must still cover every write-only output. An `inout` parameter can retain
/// elements outside the selected blocks. Symbolic names describe grid extents only. Array shapes, window sizes and tile
/// sizes must remain static.
///
/// # Shape Metadata
///
/// The definition evaluates static grid extents, output shapes, block and tile shapes, the `requires` constraint, loop
/// bounds, slice bounds, and shapes of constructed values. Use integer and Boolean literals, named constants, arrays,
/// and `argument.shape()[axis]` for a static argument extent. The axis must be a non-negative integer literal or a
/// `usize` const parameter below the declared rank. Arithmetic supports `+`, `-`, `*`, `/`, `%`, `div_ceil`, `min`,
/// `max`, and `saturating_sub`. Overflow or division by zero in checked arithmetic returns an error. Constraints can
/// combine comparisons using `&&` and `||`. Program coordinates, prefetched values and staged arrays cannot determine
/// static shapes.
///
/// Static expressions in the body use the bindings visible at the expression. For example, a local view named
/// `WIDTH` hides a module constant of that name, so `zeros::<f32>([WIDTH])` is invalid even though the constant is
/// a `usize`. Write `zeros::<f32>([self::WIDTH])` to name the constant. These checks also apply inside arithmetic,
/// view selections, scratch declarations and loop bounds. Launch annotations have their own scope, before any body
/// bindings. Indices of fully unrolled loops are static. Indices of staged loops are arrays.
///
/// In ranks, `argument.shape()[axis]` indices, axis lists and dimension arithmetic, integer literals can be unsuffixed
/// or use a Rust integer suffix. For example, `rank = 2`, `rank = 0x2usize`, and `rank = 2_u8` declare the same rank.
/// General shape expressions retain their Rust types, so use `input.shape()[0] + 1usize` to add one to an extent.
/// [Array scalar literals](#scalar-literals) have separate conversion rules.
///
/// Use `scalar::<T>(extent)` to stage a static `usize` expression as a rank-0 array. For example,
/// `scalar::<u32>(keys.shape()[2])` makes the page size available for arithmetic with a `u32` array in a loop.
/// The definition evaluates the expression once and converts the result to the requested numeric element type.
/// Out-of-range integers fail the conversion. Floating-point and complex results round once to their destination
/// format.
///
/// # Bodies
///
/// Parentheses and fragments forwarded by a declarative macro preserve the meaning of individual statements and types.
/// For example, `(value += 1);` is a compound assignment and a forwarded `$element:ty` of `i32` in
/// `full::<$element>(shape, literal)` requires an integer literal just like `full::<i32>(shape, literal)`.
///
///   - Declare values with `let` or `let mut`. A new binding cannot shadow a visible parameter, axis, local, or view.
///     Mutable locals support assignment and compound assignments `+=`, `-=`, `*=`, `/=`, `%=`, `&=`, `|=`, and `^=`.
///     A [Rust helper](#rust-helpers) can return arrays and dimensions to a tuple declaration or assignment.
///   - A bounded `for index in start..end` loop stages a `while` loop with a signed 64-bit scalar index. A loop with
///     zero iterations preserves the incoming values. Use `#[unroll(2)]` to group consecutive iterations in pairs
///     while keeping the index staged.
///   - A [bounded `while` loop](#bounded-while-loops) tests a staged Boolean before each iteration, up to a static
///     maximum number of iterations.
///   - An `if` statement stages a condition on a Boolean scalar. Both branches receive the same inputs. A branch that
///     leaves a mutable local untouched forwards its incoming value. See [static control flow](#static-control-flow) to
///     choose an `if` branch or unroll a `for` loop while tracing.
///   - An `if` expression requires an `else` branch and a trailing value in each branch. It can declare branch-local
///     variables and access references. It cannot assign to locals declared outside the expression.
///   - In tiled kernels, bind coordinates with `let [row, column] = output.tile_index();` outside loops and conditions.
///     [Tile views](#reference-views) can also take coordinates computed in the body.
///
/// The following expressions stage operations. The fill values of masked accesses must be scalar literals.
///
///   | Syntax                                              | Lowering                                              |
///   |-----------------------------------------------------|-------------------------------------------------------|
///   | `param.load()`                                      | read (rejected on a `masked` window)                  |
///   | `param.load_or(fill)`                               | masked load of the window, whose padding is `fill`    |
///   | `param.load_where(mask, fill)`                      | masked load under a Boolean `mask`                    |
///   | `param.store(value)`                                | write, which publishes only the valid elements        |
///   | `param.store_where(value, mask)`                    | masked store                                          |
///   | `param.swap(value)`                                 | write and return the previous elements                |
///   | `param.swap_where(value, mask, fill)`               | masked swap, which returns the previous elements      |
///   | `param.window_mask()`                               | Boolean mask of the valid elements of the window      |
///   | `param.accumulate(value)`                           | addition into the window, masked on a `masked` window |
///   | `param.atomic_accumulate(value)`                    | atomic addition into the window                       |
///   | `param.atomic_accumulate_where(value, mask)`        | atomic addition under a Boolean mask                  |
///   | `param.slice([a..b, ..])`                           | static sub-window (see below)                         |
///   | `param.index(axis, index)`                          | select a static index and remove the axis             |
///   | `param.dynamic_index(axis, scalar)`                 | select a runtime index and remove the axis            |
///   | `tiles.load([indices])`                             | load a tile, padded at the edges if declared so       |
///   | `tiles.store([indices], value)`                     | store a tile clipped to the selected view             |
///   | `tiles.atomic_accumulate([indices], value)`         | atomically add into each valid element of a tile      |
///   | `tiles.reduce_sum([indices], value)`                | add to an `F32` sum observed at kernel completion     |
///   | `scratch::<T>(shape)`                               | uninitialized scratch storage aligned for `T`         |
///   | `scratch_aligned::<T>(shape, alignment)`            | uninitialized scratch storage aligned to `alignment`  |
///   | `source.copy_to(target)`, `token.wait()`            | asynchronous copy and its completion                  |
///   | `left.dot(right)`                                   | contract axis 1 of `left` with axis 0 of `right`      |
///   | `left.dot::<T>(right)`                              | same contraction with result and accumulator type `T` |
///   | `left.dot(right, contracting = (a, b))`             | contract the specified pairs of axes                  |
///   | `left.scaled_dot(right, left_scales, right_scales)` | scale in `BF16`, accumulate in `F32` by default       |
///   | `value.reshape(shape)`                              | reshape preserving the element count                  |
///   | `value.transpose(permutation)`                      | reorder axes according to a static permutation        |
///   | `value.broadcast(shape, axes)`                      | map input axes to the listed output axes              |
///   | `value.reverse(axes)`                               | reverse elements along the listed axes                |
///   | `concatenate([left, right, ...], axis)`             | join one or more arrays along an axis                 |
///   | `value.clamp(minimum, maximum)`                     | elementwise clamping                                  |
///   | `+`, `-`, `*`, `/`, `%`, and unary `-`              | elementwise arithmetic                                |
///   | `&`, `\|`, `^`, and `!`                             | elementwise logic (`&&` and `\|\|` are rejected)      |
///   | `<<` and `>>`                                       | elementwise shifts of integers                        |
///   | `==`, `!=`, `<`, `<=`, `>`, and `>=`                | comparison, including grid coordinates with literals  |
///   | `value as T`                                        | element type conversion to the Rust scalar type `T`   |
///   | `select(mask, on_true, on_false)`                   | elementwise selection                                 |
///   | `value.stop_gradient()`                             | keep the value and set its tangent to zero            |
///   | `value.exp()` and other math functions              | elementwise math                                      |
///   | `real.complex(imaginary)`, `value.conjugate()`      | construct or conjugate complex values                 |
///   | `value.reduce_max([0])` and other reductions        | reduction over static axes                            |
///   | `value.argmax(axis)`                                | indices of the largest values along one axis          |
///   | `scalar::<T>(extent)`                               | rank-0 array from static shape metadata               |
///   | `zeros::<T>(shape)`, `ones::<T>(shape)`             | constants                                             |
///   | `full(shape, literal)`, `full::<T>(shape, literal)` | constant filled with `literal`                        |
///   | `iota::<T>(extent)`                                 | vector that counts up from zero                       |
///   | `iota_nd::<T>(shape, axis)`                         | tile that counts up from zero along `axis`            |
///
/// The unary math functions are `abs`, `ceil`, `conjugate`, `cos`, `count_leading_zeros`, `erf`, `exp`, `exp_m1`,
/// `floor`, `ln_1p`, `log`, `logistic`, `round`, `rsqrt`, `sign`, `sin`, `sqrt`, `tan`, and `tanh`. The binary math
/// functions are `atan2`, `complex`, `log_add_exp`, `maximum`, `minimum`, `pow`, `saturating_sub`, `shift_left`,
/// `shift_right`, `shift_right_arithmetic`, and `shift_right_logical`. `round()` resolves ties to even.
/// `round_with_method(RoundingMethod::AwayFromZero)` resolves them away from zero. Its argument is a Rust path to a
/// rounding method (e.g., an imported variant or `ryft_core::RoundingMethod::ToNearestEven`). `real.complex(imaginary)`
/// requires identical array types with `f32` or `f64` elements and produces `c64` or `c128` elements, respectively.
/// Conjugation negates the imaginary component of a complex array.
///
/// Shifts require integer inputs of the same type. `<<` is `shift_left`. `>>` is `shift_right`, which is arithmetic for
/// signed elements and logical for unsigned elements. Unlike in Rust, an amount that is negative or at least the bit
/// width is valid. The result is then zero, or `-1` for an arithmetic right shift of a negative value.
///
/// The reductions are `sum`, `product`, `mean`, `log_sum_exp`, `max`, `min`, `any`, and `all`. The longer
/// `reduce_*` forms (e.g., `reduce_product`) also work. Append `_keep_dims` to keep each reduced dimension at extent 1.
/// Reduction axes, transpose permutations, broadcast axes, reverse axes, and the axis lists of `dot` take explicit
/// arrays of non-negative integer literals or `usize` const parameters. For example, a kernel with `const AXIS: usize`
/// can call `values.sum([AXIS])` or `values.transpose([AXIS, 0])`. The axis of `concatenate` and `iota_nd` can use
/// shape metadata. `argmax` accepts one signed integer literal (e.g., `-1` for the last axis) or a `usize` const
/// parameter, removes that axis, and returns `i32` indices. The axis must be non-empty. Ties select the first maximum,
/// and any NaN selects the first NaN.
///
/// Grid and tile coordinates are dimensions. Arithmetic with other dimensions and static expressions supports `+`, `-`,
/// `*`, `/`, `%`, `minimum`, `maximum`, and `saturating_sub`. Casting a dimension first produces a signed 64-bit scalar
/// array and then converts its element type. The target `usize` is available only for a dimension.
///
/// A static expression combines integer literals, constants, `usize` const parameters, array extents and indices of
/// fully unrolled loops with the arithmetic of [shape metadata](#shape-metadata). In arithmetic and comparisons with
/// a dimension, it becomes a constant dimension. For example, `group * N` and `group * 4 + window` are dimensions
/// if `group` is a grid coordinate, `N` is a const parameter and `window` is an unrolled index. The comparison
/// `group < input.shape()[0] / N` stages a Boolean scalar. The definition reports a negative or overflowing
/// constant as an error. Next to an array, use `scalar::<T>(N)` instead.
///
/// The annotation in `let tile: Dimension = value;` declares a local as a dimension. Use it to start from a static
/// expression, as in `let tile: Dimension = 0;`, or for the result of a [Rust helper](#rust-helpers). The macro
/// recognizes the type by its name, and no other type annotation is available. The annotation also applies to later
/// assignments, including tuple assignments. For example, `tile = 1;` assigns a constant dimension to a mutable
/// `tile`. Tracing fails if the assigned value is an array.
///
/// A declared dimension also determines the inputs of dimension arithmetic and the result of each `if` branch.
/// For example, `let tile: Dimension = start(group) + N;` checks that `start` returned a dimension. With
/// `#[specialize] let tile: Dimension = if N > 1 { group } else { 0 };` only the selected branch is traced.
/// A runtime `if` requires both branches to return the same dimension type.
///
/// # Bounded While Loops
///
/// Use `#[bound(limit)]` when the number of iterations depends on a runtime value. The limit is checked
/// [shape metadata](#shape-metadata) in the range `1..=MAX_DIMENSION_EXTENT`. The predicate must produce a rank-0
/// Boolean array. For example, this kernel counts the elements of a non-empty vector up to a requested length.
///
/// ```rust,ignore
/// use ryft::kernel;
///
/// #[kernel(requires = samples.shape()[0] > 0)]
/// fn prefix_length(
///     #[input(data_type = F32, rank = 1)] samples: &Array,
///     #[input(data_type = U32, rank = 0)] length: &Array,
///     #[output(data_type = U32, shape = [])] count: &mut Array,
/// ) {
///     let mut index = 0u32;
///     let requested = length.load();
///     #[bound(samples.shape()[0])]
///     while index < requested {
///         index += 1u32;
///     }
///     count.store(index);
/// }
/// ```
///
/// With three samples, a request for five returns three. Reaching the bound ends the loop immediately, skipping another
/// predicate evaluation. A false initial predicate runs the body zero times. If the static bound could be zero, guard
/// the loop with a `#[specialize]` condition. An empty range remains valid in a `for` loop.
///
/// Add `#[pipeline(stages = N)]` before or after `#[bound(limit)]` to override the kernel's pipeline stage count
/// for this loop. Use a positive [static size](#shape-metadata) such as `3` or a `usize` const parameter. One stage
/// disables prefetching across iterations. The interpreter and compilers without support for this hint ignore it. The
/// positional limit, `window` and `results` options belong to [tile pipelines](#static-control-flow) on `for` loops.
///
/// The predicate and body trace once in separate regions. Loop state must preserve its types and reference identities
/// across iterations. A counter comparison such as `step < 3u32` with `step` starting at `0u32` lets the verifier
/// credit writes from the first iteration. Otherwise, initialize required outputs outside the loop. Complete each
/// asynchronous copy in its original region. Labels, `while let`, `break`, `continue` and `return` are unsupported.
///
/// # Static Control Flow
///
/// Use `#[specialize]` on an `if` statement or a `let` binding initialized by an `if` expression to evaluate a static
/// predicate once during tracing. Rust checks both branches, but only the selected branch emits operations or calls
/// helpers. Use `#[unroll]` on a bounded `for` loop to trace its body once per iteration. For example, the following
/// kernel sums a short vector with an optional bias:
///
/// ```rust,ignore
/// use ryft::{Array, kernel};
///
/// #[kernel(requires = samples.shape()[0] == WIDTH)]
/// fn total<const WIDTH: usize, const ADD_BIAS: usize>(
///     #[input(data_type = F32, rank = 1)] samples: &Array,
///     #[input(data_type = F32, rank = 0)] bias: &Array,
///     #[output(data_type = F32, shape = [])] output: &mut Array,
/// ) {
///     #[specialize]
///     let mut result = if ADD_BIAS == 1 { bias.load() } else { zeros::<f32>([]) };
///
///     #[unroll]
///     for i in 0..WIDTH {
///         result += samples.index(0, i).load();
///     }
///
///     output.store(result);
/// }
/// ```
///
/// `total::<3, 0, _>(&samples, &bias)` still takes a bias argument. Its body contains three additions and no bias
/// load. Both attributes accept [shape metadata](#shape-metadata), including indices of enclosing fully unrolled loops.
/// A fully unrolled index is a `usize`. Use it in static selections, tile indices, arithmetic and comparisons with
/// dimensions, or materialize it with `scalar::<T>(i)` for array arithmetic. A specialized initializer requires an
/// `else` and an array or dimension result in each arm. Assignments to outer array and dimension locals persist.
/// Keep scratch, views and copy tokens local to the branch or iteration that creates them.
///
/// Use `#[unroll(N)]` to trace up to `N` consecutive steps inside a staged loop. The factor must be a positive
/// [static size](#shape-metadata), such as a `usize` const parameter. The index remains an absolute `I64` scalar array,
/// including in a shorter final group. For example, `#[unroll(2)]` on `for i in 1..6` runs the pairs `(1, 2)` and
/// `(3, 4)`, then a separate loop runs the final step with `i = 5`. Mutable locals carry across all steps in order.
/// Only the steps traced for one full group and the final group count toward the unrolling limit.
///
/// Use `#[pipeline(limit)]` to overlap copies of short sequences of fully valid tiles with their consumers. The source
/// must be a read-only input or a static view of one. For example, to sum the rows of a matrix into a vector, use the
/// following loop in the body of a kernel:
///
/// ```rust,ignore
/// let mut sums = zeros::<f32>([matrix.shape()[1]]);
/// #[pipeline(8)]
/// for (_, row) in matrix {
///     sums += row;
/// }
/// output.store(sums);
/// ```
///
/// The leading extent of `matrix` must be at most eight. The body receives each loaded row in order. Bind `(i, row)`
/// to use the static index `i` as well. Ryft allocates up to two scratch buffers, starts each subsequent copy before
/// waiting for the current one and waits for every copy in the same region. The compiler determines whether copies and
/// computation can run concurrently. Select only full tiles and use `load_or` for a masked tail.
///
/// To process several inputs in lockstep, bind one tile per source. A plain source yields successive rows.
/// `chunks(axis, width)` preserves rank and requires complete, equal-width slices. The sources can differ in type and
/// shape but must yield the same number of tiles. Each group counts as one traced step.
///
/// ```rust,ignore
/// #[pipeline(32, stages = 3, results = 2)]
/// for (_, (a, b)) in (left.chunks(1, 128), right.chunks(0, 128)) {
///     let product = a.dot::<f32>(b);
///     total += product;
/// }
/// ```
///
/// Here `stages` bounds the number of input pairs and `results` bounds the number of outstanding products. With
/// `results`, the first statement must bind an immutable array. Its initializer can use the current input tiles and
/// static indices. Subsequent statements see the result and enclosing state and run in order. Omit `results` for direct
/// access to the tiles throughout the body. Both explicit chunks and result buffering require a static loop.
///
/// For a longer sequence use `#[pipeline(4096, window = 4, stages = 2)]`. Ryft traces four tiles inside a
/// bounded loop and a shorter final window if needed. The index is now an absolute staged `I64` scalar. For example,
/// `weights.dynamic_index(0, i).load()` reads the corresponding weight. Accumulators carry across windows, but each
/// window waits for all of its own copies. Only the traced tiles count toward the unrolling limit. Both options are
/// positive static integers. Omit `window` to keep the static index, or `stages` to keep the default of two scratch
/// buffers. Ryft uses at most one buffer per tile in a window.
///
/// A definition allows up to 1,024 traced steps across unrolled loops, including nested loops, inline helpers,
/// pipelines and both branches of staged conditions. An unselected static branch or an empty `#[unroll]` loop uses none
/// of this budget. An empty `#[unroll(N)]` loop traces one step without executing it. Use a plain `for` loop to keep a
/// larger computation compact.
///
/// Static code is checked even when it never runs. In a staged region, a binding used only by an unselected static
/// branch or an empty `#[unroll]` loop adds no input to the region. For example, a scratch allocation can stay private
/// to its program when only a disabled branch would have read it inside a loop. A read in either branch of a staged
/// condition still requires the reference.
///
/// # Dot Products
///
/// Both forms of `dot` accept optional named arguments after the right-hand side input. For example, to multiply
/// `[B, M, K]` by `[B, K, N]` and produce `[B, M, N]` with `f32` accumulation, use the following expression.
///
/// ```rust,ignore
/// left.dot::<f32>(right, contracting = ([2], [1]), batch = ([0], [0]), precision = DotInputPrecision::Highest)
/// ```
///
///   - `contracting` pairs axes to sum over. The default is `([1], [0])`, even for higher ranks.
///   - `batch` pairs axes that must have equal extents and appear once in the output. The default is `([], [])`.
///     Both options take two arrays of axes, one for each input. With const parameters `K` and `N`, use
///     `contracting = ([K], [N])`. The output contains the batch axes in the specified order followed by the remaining
///     axes of the left and then the right input.
///   - `precision` is a Rust path convertible to `DotPrecision` (e.g., an input precision or an algorithm preset).
///     It controls how the contraction is computed. The optional type argument independently specifies the
///     accumulation and result element type. Each backend determines which configurations it can compile.
///   - `left.dot::<f32>(right, cotangent = bf16)` rounds the output cotangent to `bf16` before multiplying it
///     by the other input in reverse mode. Use this option only with two `bf16` inputs, `f32` accumulation and
///     default precision. The gradient products still accumulate in `f32`. This can speed up the backward pass
///     at the cost of accuracy. The forward pass is unchanged.
///
/// For a block-scaled product, use `left.scaled_dot(right, left_scales, right_scales)`. The macro pairs each
/// element tile with its scale tile in a `BlockQuantizedValue` and calls `ScaledDot::scaled_dot`. By default,
/// `scaled_dot` contracts `[..., M, K]` with `[..., K, N]`, batches all leading axes, and accumulates in `f32`. The
/// [portable operation][scaled-dot] converts both the elements and the expanded scales to `bf16` before multiplying
/// them, even with `f32` accumulation. Use `scaled_dot::<T>` to select the accumulation and result type. Specifying
/// `contracting` or `batch` uses the same axis rules and defaults as `dot`. The `precision` and `cotangent` options
/// apply only to `dot`.
///
/// # Reference Views
///
/// The body receives references for `input`, `output`, and `inout` parameters and for scratch storage. Build a view
/// by chaining any of the following selections, inline or in a `let` binding. Each axis refers to the shape after
/// the preceding selections.
///
///   - `param.slice([1..4, ..])` selects one static range per axis, either `start..end` or `..` for a whole axis.
///   - `param.index(axis, index)` selects a single position and removes its axis. The axis and index use shape
///     metadata, and the index must be in bounds.
///   - `param.dynamic_index(axis, scalar)` removes a static axis at a position supplied by a rank-0 integer array or
///     a dimension. A dimension is converted to an `I64` scalar. A negative position counts from the end once, then
///     the position is clamped to the axis. An access on an empty axis fails.
///
/// These views support `load`, `load_or`, `load_where`, `store`, `store_where`, `swap`, `swap_where`, `accumulate`,
/// `atomic_accumulate`, `atomic_accumulate_where`, `window_mask`, and both arguments of `copy_to` under the original
/// access and boundary rules. Declaring a view captures the reference, metadata and dynamic indices once. Reassigning
/// an index local leaves the selection unchanged. The declaration itself accesses no storage. Later writes to the
/// selected elements remain visible through the view.
///
/// `input.slice([0..2]).window_mask()` selects the first two entries of the validity mask for the current input window.
/// If both entries are valid, `input.slice([0..2]).copy_to(buffer.slice([2..4])).wait();` copies those elements into
/// scratch. The source and destination are evaluated once, in order. A copy can read a valid slice of a masked window,
/// but fails verification if it could read padding. The destination must be writable. The copy clips writes to the
/// valid part of a masked destination. Views of the same storage must be provably disjoint. A tile collection requires
/// explicit tile indices and cannot be used as a whole reference for a mask or a copy.
///
/// To overlap independent work with a copy, bind `let token = source.copy_to(destination);` and issue `token.wait();`
/// exactly once in the same region. A nested staged condition or loop cannot use the outer token, even inside a
/// specialized branch or an unrolled loop. While the copy is outstanding, keep the source unchanged and leave the
/// destination untouched. A staged region captures only its dependencies, including assignments and the references and
/// indices behind any views it uses. A nearby condition or loop that uses independent data can run while the copy is
/// outstanding or after the wait. The verifier still checks each access and each compiler determines which copies it
/// can lower.
///
/// To access fixed-size tiles at runtime positions, declare a tile view with `let tiles = source.tiles([4]).pad(0.0);`.
/// A call to `tiles.load([i])` starts at element `4 * i` and fills missing elements with the padding literal. An index
/// past the last tile produces only padding. Supply one non-negative dimension or rank-0 integer array per tile axis.
///
/// Leave out `pad` if every index selects a complete tile, as in `let rows = table.tiles([1, 8]);` followed by
/// `rows.load([row, 0])`. Tracing rejects the kernel if an axis has no complete tile or a dimension's bounds exclude
/// every complete tile. When an index might be invalid, the kernel checks it at runtime and reports an error if it is
/// out of bounds. A compiler that cannot report runtime errors rejects a kernel that needs such a check.
///
/// Stores never need padding. For example, `let tiles = cache.dynamic_index(0, row).tiles([4]);` followed by
/// `tiles.store([i], value);` updates up to four elements in the chosen row, clipping at its edge. An index past the
/// last tile writes nothing. Use `tiles.atomic_accumulate([i], value);` to atomically add each valid element into
/// initialized storage. Parallel programs can update overlapping tiles when all accesses to the parameter are atomic
/// additions. The additions to different elements can interleave.
///
/// Use `tiles.reduce_sum([i], value);` or its alias `tiles.sum([i], value);` to add contributions to an `F32` tile.
/// The destination must be an `inout` array accessed only by such reductions. The compiler can defer additions until
/// kernel completion. Each valid element receives every contribution once in an unspecified order. Additions round to
/// nearest with ties to even and may flush subnormal inputs and results to signed zero.
///
/// An integer literal or a static expression such as `N` or `window * 4` becomes a constant dimension. Its bounds can
/// let a compiler prove that the tile is complete. A `u64` literal above `i64::MAX` stays an array so a masked access
/// can clamp it before conversion. Arithmetic on literals alone, such as `2u8 + 1u8`, remains array arithmetic in the
/// element type of the literals.
///
/// Padding applies beyond the edge of the selected view. Verification requires the entire source view of a tile load
/// to be initialized and free of padding from the parameter window. A tile store clips at both the view and the valid
/// window boundary. A read through a dynamic index requires the entire underlying reference to be initialized. A
/// dynamic index or tile store cannot establish complete initialization of a write-only output. Use an initialized
/// `inout` parameter for partial updates.
///
/// # Rust Helpers
///
/// Call a named Rust function on staged arrays and dimensions to reuse a computation. For example, a helper can compute
/// two outputs from one pair of inputs.
///
/// ```rust,ignore
/// use ryft::{Add, Array, ProgramError, Sub, kernel};
///
/// fn combine<V: Add + Sub>(left: &V, right: &V) -> Result<(V, V), ProgramError> {
///     Ok((left.add(right)?, left.sub(right)?))
/// }
///
/// #[kernel(requires = left.shape()[0] == right.shape()[0])]
/// fn butterfly(
///     #[input(data_type = F32, rank = 1)] left: &Array,
///     #[input(data_type = F32, rank = 1)] right: &Array,
///     #[output(data_type = F32, shape = [left.shape()[0]])] sums: &mut Array,
///     #[output(data_type = F32, shape = [left.shape()[0]])] differences: &mut Array,
/// ) {
///     let (sum, difference) = combine(left.load(), right.load());
///     sums.store(sum);
///     differences.store(difference);
/// }
/// ```
///
/// Pass one or more staged arguments. The macro evaluates them once from left to right and passes each array or
/// dimension by reference as a projected tracer. Generic capability bounds let a helper work both in the outer body and
/// in nested conditions and loops.
///
/// To select a policy while tracing, pass a qualified constant such as `Nvfp4ScaleSelection::FourOverSix` alongside
/// the staged arguments. The macro passes the constant by value. A bare name refers to a kernel binding.
///
/// A helper can compute a dimension for `tiles.load([helper(group)])` or `input.dynamic_index(0, helper(group))`.
/// The macro cannot see the helper's return type. To use it in dimension arithmetic or as a dimension argument, bind
/// it with `let tile: Dimension = helper(group);`. For a helper that borrows tile views, use `TileRead<V, I>` and
/// `TileWrite<V, I>` with a separate index type `I` to accept dimensions as well as scalar arrays. The shorter
/// `TileRead<V>` and `TileWrite<V>` take array indices.
///
/// A standalone call such as `record(value);` can return `Result<(), ProgramError>` or `Result<V, ProgramError>`, with
/// or without reference arguments. Use the call in an expression to keep a single result. To return several values,
/// wrap a flat tuple in the `Result`. A tuple assignment such as `(x, y) = combine(x, y);` evaluates the whole call
/// before updating the distinct mutable locals. Use a `let` pattern to introduce new names. Even when discarding all
/// the results, destructure the tuple explicitly, as in `let (_, _) = combine(x, y);`. The macro propagates errors and
/// checks that every result, including each discarded one, is a live array or dimension in the current trace.
///
/// A helper can also borrow references and views. In `update(&source, &mut destination, value)`, use
/// `&impl KernelRead<V>` and `&mut impl KernelWrite<V>` from the [kernel namespace](#kernel-namespace) for the first
/// two parameters and `&V` for the array value. Each borrow preserves the selected view and its access restrictions.
/// For tile views, use `TileRead` and `TileWrite`, whose functions are `tile_load`, `tile_store`,
/// `tile_atomic_accumulate`, and `tile_reduce_sum`. References and copy tokens cannot be returned.
///
/// To pass a fixed number of shared borrows together, use a non-empty array literal such as
/// `combine([&first, &second], &mut output)`. The helper takes the array by value as `[&impl KernelRead<V>; 2]`.
/// The macro checks all borrows in the call together, including each array element. Shared reads can overlap.
/// If either borrow is mutable, views of the same storage must be provably disjoint.
///
/// Helpers execute trusted Rust code **while tracing**. Both branches of a staged `if` and the body of a staged
/// zero-trip loop are traced. A host side effect in a helper can therefore occur even if the corresponding operations
/// never execute. The usual initialization, effect and backend checks apply to the staged operations.
///
/// The unqualified names `zeros`, `ones`, `full`, `scalar`, `iota`, `iota_nd`, `scratch`, `scratch_aligned`,
/// `concatenate`, and `select` always select the built-ins. Use a qualified path such as `self::zeros(value)` for a
/// helper with the same name or one hidden by a local binding. Rust resolves helper names, imports and module paths
/// in the generated module. Calls on a receiver such as `value.exp()` use the corresponding built-in capability.
///
/// # Inline Helpers
///
/// Use `#[kernel(inline)]` to write a reusable function over staged values in kernel syntax. For example, the same
/// butterfly computation can call this helper with `let (sum, difference) = combine(left.load(), right.load());`.
///
/// ```rust,ignore
/// use ryft::{Array, kernel};
///
/// #[kernel(inline)]
/// fn combine(left: &Array, right: &Array) -> (Array, Array) {
///     (left + right, left - right)
/// }
/// ```
///
/// Declare one or more immutable `&Array` or `&Dimension` arguments without parameter annotations. Use a trailing
/// expression that produces one `Array` or `Dimension` or explicitly lists a flat tuple of them. The generated function
/// takes its context from the first argument and adds operations directly to the current body, even inside a condition
/// or loop. An inline helper has no independent definition or launch. The caller's grid, window mappings and target
/// family still apply. As for a Rust helper, the caller needs `let tile: Dimension = helper(group);` for further
/// arithmetic with a returned dimension.
///
/// An inline helper can declare the same element type and size parameters as a kernel. List the helper in
/// the caller's `inline(...)` option to supply just those arguments. For example, a kernel annotated with
/// `#[kernel(inline(scale, math::shift))]` can call `scale::<f32, 4>(values)` for a helper declared with
/// `<T: ArrayElement, const WIDTH: usize>`. The macro supplies placeholders for the context and operation family. List
/// the paths exactly as used at the call site, including imports and aliases. Each inline helper can have its own list
/// for calls in its body.
///
/// Only listed paths with explicit generic arguments use this shorthand. Ordinary calls such as `ordinary::<T>(x)` and
/// calls without explicit arguments keep Rust's usual inference. If `scale` is listed, a distinct unlisted path such as
/// `self::scale` still takes the full spelling `self::scale::<f32, 4, _, _>(values)`. The names `__KernelContext` and
/// `__KernelExtension` are reserved for the inferred parameters.
///
/// By default an inline helper infers the caller's operation family, which must implement
/// `ryft_kernels::KernelExtension`. Use `#[kernel(inline, extension = E)]` when a helper requires a particular family
/// `E`. Its only generated type parameter is then the context. Use `inline(extension(product))` on the caller
/// to shorten calls to that helper or combine both kinds, as in
/// `inline(scale, extension(product, math::typed))`. If `product` has a fixed family and one declared type
/// parameter, its full spelling on an unlisted path is `product::<f32, _>(values)`. Use an ordinary Rust helper to run
/// the same computation on eager arrays or to borrow a reference view.
///
/// # Target-Specific Operations
///
/// Use `#[kernel(extension = self::GpuOperation)]` to trace a body with a compiler's operation family. The
/// family must implement `ryft_kernels::KernelExtension`. The macro generates `name::definition`, which returns
/// `Result<KernelDefinition<GpuOperation>, KernelError>`. Documentation and `#[cfg]` attributes apply to the module.
/// Other function attributes apply to `definition`. A helper in that trace can bind `KernelOperation::Extension`
/// through the context of its inputs. Verify the definition and pass it to a compiler that supports the family.
/// The portable `KernelCall` interface accepts the default family only.
///
/// For example, `ryft_mosaic::kernels::gpu` provides `nvfp4_matmul` and `tmem_matmul` for `GpuOperation`. Both helpers
/// can trace inside staged conditions and loops. The compiler checks operation, region and device support separately.
/// `tmem_matmul(left, right)` manages its tensor memory allocation and completion protocol within the call. Its native
/// lowering supports the entry region and bounded loop bodies on compatible architectures. To reuse one allocation
/// for several products, call `with_tmem_accumulator` from a Rust helper. Use `KernelDefinition::trace` for custom
/// signatures and resource lifetimes beyond the scope of the helper.
///
/// # Scalar Literals
///
/// A standalone unsuffixed numeric literal (e.g., a local initializer or the value of `store`) defaults to `i32` or
/// `f64`. The following contexts determine its element type when staging an array operation:
///
///   - As an input of an arithmetic operator, a comparison, a binary math function, or `clamp`, or as one of the two
///     value inputs of `select`, when another of these inputs is not a literal (e.g., `2.0` in `value * 2.0` and `0.0`
///     in `value.maximum(0.0)`). An integer literal next to a numeric array and a floating-point literal next to a
///     floating-point or complex array take the element type and memory placement of that array. Every other
///     combination leaves the literal with its default type, so a floating-point literal combined with an integer
///     array requires a cast.
///   - As the fill value of a masked access (i.e., `load_or`, `load_where`, and `swap_where`), where it always takes
///     the element type of the reference that it fills, whether that reference is a parameter, a slice, or scratch
///     storage.
///   - As the input of a cast (e.g., `0.1 as f32`), where it takes the target type of the cast.
///
/// One rule converts the literal from its spelling in all three places, so that a literal has the same value wherever
/// it is written:
///
///   - An integer literal that takes an integer element type keeps the value that it spells, so it may exceed `i32`
///     (e.g., `3_000_000_000` next to an `i64` array), and a value that the element type cannot represent (e.g., `256`
///     next to a `u8` array) is an error when the kernel definition is built instead of wrapping.
///   - A literal that takes a floating-point or complex element type is rounded once to the nearest value of that type,
///     and not through `f64` first. A magnitude becomes an infinity from the overflow threshold of that rounding on,
///     which lies halfway between the largest finite value and the power of two above it (e.g., `f32::MAX + 1` is
///     `f32::MAX`, and `1e400` is infinite). An integer literal may exceed every Rust integer type (e.g., the spelling
///     of `2^129` next to an `f64` array), and an integer zero has no sign (i.e., `-0` is `0`, unlike `-0.0`). A format
///     narrower than `f64` is reached through `Array::converted_to`, which defines the result for a value that the
///     format cannot hold (e.g., for the 8-bit formats without infinities or without a zero).
///   - Every other literal (e.g., `1.5` filling `i64` storage, or `1.5 as i64`) is the `f64` nearest to it converted
///     to the element type with `Array::converted_to`, like the same literal with an `f64` suffix.
///
/// A fill value with a type suffix has its own type and is converted to the element type of the reference. The value of
/// `full::<T>` and the padding of a tile view are Rust literals of their element type when the macro sees a concrete
/// Rust primitive (e.g., `pad(0.0)` for an `f32` parameter). Primitive names can also be qualified through
/// `core::primitive` or `std::primitive`. For other types, including `bf16`, generic parameters and aliases,
/// the macro uses the conversion rule above because the Rust type is resolved after expansion.
///
/// # Errors
///
/// The macro reports independent signature and parameter errors together. It checks the grid against the parameters
/// once the declarations are valid. Body bindings must be in scope. The macro checks built-in calls, and Rust resolves
/// helper paths and checks their signatures. The supported body attributes are `#[specialize]`, `#[unroll]`,
/// `#[unroll(...)]`, `#[pipeline(...)]` and `#[bound(...)]`. Closures, computed callees, unbounded loops and macro
/// invocations inside the body, including those inside type arguments, are unsupported. Rust resolves paths to types
/// and constants during compilation.
///
/// Pass an array as `helper(input.load())` or borrow the reference as `helper(&input)`. Use `&mut output` to let a
/// helper initialize an output. The macro rejects writes through a known read-only view even inside a disabled static
/// branch. Pass a grid coordinate as a dimension with `helper(i)` or as a staged array with `helper(i as i64)`.
/// A staged `for` index already has array type. Copy tokens belong to `wait()` and cannot be passed to helpers.
///
/// Building a definition can return a `KernelError` for incompatible types, invalid shape metadata, or a failure to
/// trace the body. For example, `tile_index()` must bind one coordinate per grid axis, whereas a tile load takes one
/// index per axis of the selected view. The callable reports definition and invocation failures as `ProgramError`.
/// Verification can impose further requirements on window coverage, initialization, and conflicting accesses before
/// interpretation or compilation. Verification rejects a nested kernel call that survives in the body. Extract the
/// shared arithmetic into a Rust or inline helper, or invoke the kernels separately in the surrounding Rust function.
///
/// If a compiler rejects a particular instruction, its error can identify the original expression and enclosing inline
/// helper calls. Source locations help identify the failing use when an operation appears more than once. They do not
/// contribute to the kernel's semantic key.
///
/// # Kernel Namespace
///
/// Generated code uses the absolute path `::ryft::kernels` by default, so a local item named `ryft` cannot shadow the
/// facade. Use `crate = "path"` to select a different path to the kernel API.
///
/// ```rust,ignore
/// #[ryft::kernel]                                           // `ryft` facade (default namespace).
/// #[ryft_macros::kernel(crate = "ryft_kernels")]            // Direct `ryft-kernels` dependency.
/// #[ryft_macros::kernel(crate = "kernels_alias")]           // Renamed `ryft-kernels` dependency.
/// #[facade_alias::kernel(crate = "facade_alias::kernels")]  // Renamed `ryft` facade dependency.
/// ```
///
/// A procedural attribute cannot see the path through which it was invoked. The override must name the kernel
/// namespace, which provides the hidden `__private::core` re-export used by generated code. Naming `ryft_core` directly
/// therefore produces unresolved paths. Relative paths, including explicit `self::` and `super::` prefixes, resolve
/// from the module that contains the annotated function.
///
/// [scaled-dot]: https://docs.rs/ryft-core/latest/ryft_core/operations/quantization/struct.ScaledDotOperation.html
#[proc_macro_attribute]
pub fn kernel(attributes: TokenStream, input: TokenStream) -> TokenStream {
    KernelCodeGenerator::generate_kernel_impl(attributes.into(), input.into()).into()
}

/// Renders the [Mermaid](https://mermaid.js.org/) diagrams in the documentation of the item that it is applied on.
///
/// The attribute rewrites every ```` ```mermaid ```` code fence (or `~~~mermaid` fence) in the outer documentation
/// attributes of the item, which include its `///` comments, into a `<pre class="mermaid">` HTML block, and inserts a
/// small module script before the first diagram of the item that loads Mermaid and renders the diagrams of the page in
/// the browser. The script renders each page once even when several of its items carry diagrams. It selects the dark
/// Mermaid theme when the page uses a dark rustdoc theme (i.e., `dark` or `ayu`), or when the page uses no other
/// built-in rustdoc theme and the browser prefers a dark color scheme. The theme is selected when the diagrams are
/// rendered, so diagrams pick up a rustdoc theme change only after the page is reloaded. All other documentation lines,
/// including other code fences, are preserved verbatim and in order, and items without diagrams are returned unchanged.
/// The attribute takes no arguments, and it rejects unterminated diagrams, code fences nested inside diagrams, and
/// attributes other than literal documentation attributes placed between the lines of a diagram. When it reports
/// errors, the item is still emitted unchanged, so that its uses elsewhere do not report additional errors about
/// a missing item.
///
/// Diagram text reaches Mermaid as written, except that HTML character references in it are decoded first, so that
/// labels can contain HTML elements spelled with entities (e.g., `&lt;code&gt;` for a `code` element).
///
/// The attribute is meant to be applied only when building documentation, so that ordinary builds never run it:
///
/// ```rust,ignore
/// /// Graph with a single edge.
/// ///
/// /// ```mermaid
/// /// flowchart LR
/// ///   source --> target
/// /// ```
/// #[cfg_attr(doc, mermaid)]
/// pub struct Graph;
/// ```
///
/// # Mermaid Bundle
///
/// When it expands an item with diagrams and the rustdoc output directory `<target>/doc` already exists, the attribute
/// writes a vendored Mermaid bundle to `<target>/doc/static.files.mermaid/mermaid.min.js` (unless that file already
/// exists with the same size), where `<target>` is `$CARGO_TARGET_DIR` or, when that variable is unset, `./target`
/// relative to the working directory of the compiler. Failing to write the bundle does not fail the build. The loader
/// script first requests this bundle relative to the rustdoc root path, which also works for documentation opened
/// directly from the file system, and then falls back to `https://cdn.jsdelivr.net/npm/mermaid@11/dist/mermaid.min.js`.
/// If neither loads, each diagram is replaced by a note saying that it could not be rendered.
///
/// Because the output directory is derived only from `CARGO_TARGET_DIR` and `./target`, documentation written
/// elsewhere (e.g., by `cargo doc --target <triple>`, which writes to `<target>/<triple>/doc`, or into a target
/// directory configured through `--target-dir` or `build.target-dir`) does not receive the bundle and renders its
/// diagrams through the CDN. The same holds when the bundle is deleted while the documentation of the crate is fresh,
/// because rustdoc only expands the attribute when it documents the crate again.
#[proc_macro_attribute]
pub fn mermaid(attributes: TokenStream, input: TokenStream) -> TokenStream {
    DiagramRenderer::render_diagrams(attributes.into(), input.into()).into()
}
