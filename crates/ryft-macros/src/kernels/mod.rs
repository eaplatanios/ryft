//! Expansion of the [`kernel`](crate::kernel) attribute. [`KernelParser`] checks the function signature, parameter
//! annotations and grid. [`KernelCodeGenerator`] translates the body into tracing calls for a kernel definition or an
//! inline helper. Each [`Scope`] tracks the bindings visible in its region and the assignments that leave it.

use std::cell::Cell;
use std::fmt::Display;
use std::rc::Rc;

use proc_macro2::{Literal, Span, TokenStream};
use quote::{ToTokens, format_ident, quote, quote_spanned};
use syn::ext::IdentExt;
use syn::parse::{ParseStream, Parser};
use syn::punctuated::Punctuated;
use syn::spanned::Spanned;
use syn::visit::Visit;
use syn::visit_mut::VisitMut;

use crate::helpers::attributes::Attribute;
use crate::helpers::idents::{IdentHelpers, same_name};
use crate::helpers::symbols::Symbol;
use crate::helpers::tokens::TokensHelpers;
use crate::kernels::functions::CallResults;
use crate::kernels::generics::{InlineHelper, parse_data_type};
use crate::kernels::shapes::{StaticDependency, integer_literal, parse_integer};
use crate::kernels::specialization::{has_directive, is_directive};
use crate::kernels::views::{TileView, View, is_view};

mod capabilities;
mod control_flow;
mod functions;
mod generics;
mod inline;
mod shapes;
mod specialization;
mod views;

const CRATE_ARGUMENT: Symbol = Symbol::new("crate");
const INLINE_ARGUMENT: Symbol = Symbol::new("inline");
const BATCH_ARGUMENT: Symbol = Symbol::new("batch");
const EXTENSION_ARGUMENT: Symbol = Symbol::new("extension");
const REQUIRES_ARGUMENT: Symbol = Symbol::new("requires");
const GRID_ARGUMENT: Symbol = Symbol::new("grid");

const INPUT_ANNOTATION: Symbol = Symbol::new("input");
const OUTPUT_ANNOTATION: Symbol = Symbol::new("output");
const INOUT_ANNOTATION: Symbol = Symbol::new("inout");
const PREFETCH_ANNOTATION: Symbol = Symbol::new("prefetch");

const DATA_TYPE_METADATA: Symbol = Symbol::new("data_type");
const PEER_METADATA: Symbol = Symbol::new("peer");
const GATHER_METADATA: Symbol = Symbol::new("gather");
const SUM_METADATA: Symbol = Symbol::new("sum");
const MULTICAST_METADATA: Symbol = Symbol::new("multicast");
const RANKS_METADATA: Symbol = Symbol::new("ranks");
const CHUNK_ELEMENTS_METADATA: Symbol = Symbol::new("chunk_elements");
const RANK_METADATA: Symbol = Symbol::new("rank");
const SHAPE_METADATA: Symbol = Symbol::new("shape");
const TILE_METADATA: Symbol = Symbol::new("tile");
const BOUNDARY_METADATA: Symbol = Symbol::new("boundary");
const BLOCK_METADATA: Symbol = Symbol::new("block");
const INDEX_METADATA: Symbol = Symbol::new("index");
const START_METADATA: Symbol = Symbol::new("start");

/// Prefix of the identifiers that generated code declares, which kernel functions cannot use for their own bindings.
const RESERVED_PREFIX: &str = "__kernel_";

/// `DataType` variants that have a scalar element type, each paired with its element type identifier and whether that
/// identifier is a primitive Rust scalar type rather than an item of `ryft-core`.
const ELEMENT_TYPES: [(&str, &str, bool); 31] = [
    ("F32", "f32", true),
    ("F64", "f64", true),
    ("I8", "i8", true),
    ("I16", "i16", true),
    ("I32", "i32", true),
    ("I64", "i64", true),
    ("U8", "u8", true),
    ("U16", "u16", true),
    ("U32", "u32", true),
    ("U64", "u64", true),
    ("Boolean", "bool", true),
    ("BF16", "bf16", false),
    ("F16", "f16", false),
    ("F8E3M4", "f8e3m4", false),
    ("F8E4M3", "f8e4m3", false),
    ("F8E4M3B11FNUZ", "f8e4m3b11fnuz", false),
    ("F8E4M3FN", "f8e4m3fn", false),
    ("F8E4M3FNUZ", "f8e4m3fnuz", false),
    ("F8E5M2", "f8e5m2", false),
    ("F8E5M2FNUZ", "f8e5m2fnuz", false),
    ("F8E5M3FNU", "f8e5m3fnu", false),
    ("F8E8M0FNU", "f8e8m0fnu", false),
    ("F6E2M3FN", "f6e2m3fn", false),
    ("F6E3M2FN", "f6e3m2fn", false),
    ("F4E2M1FN", "f4e2m1fn", false),
    ("I1", "i1", false),
    ("I2", "i2", false),
    ("I4", "i4", false),
    ("U1", "u1", false),
    ("U2", "u2", false),
    ("U4", "u4", false),
];

/// Diagnostic for every use of a kernel view other than one of its reference accesses.
const VIEW_ACCESSES_ERROR: &str = "kernel views only support the accesses `load`, `load_or`, `load_where`, `store`, \
    `store_where`, `swap`, `swap_where`, `accumulate`, `atomic_accumulate`, `atomic_accumulate_where`, `window_mask`, \
    and `copy_to`";

/// Generates the definition module for the [`kernel`](crate::kernel) attribute and a callable for portable kernels with
/// concrete grids. The generator holds the validated parameter annotations and grid. It evaluates shape metadata from
/// the argument types in `definition` and lowers the body into staging calls, tracking the visible bindings in a
/// [`Scope`] for each region. An inline helper uses the same body generator with array bindings supplied by its caller.
pub(crate) struct KernelCodeGenerator {
    /// [`syn::Path`] of the kernel namespace (i.e., `::ryft::kernels` unless overridden by the `crate = "..."`
    /// argument), through which generated code names the kernel API.
    kernels: syn::Path,

    /// Path of `ryft-core`, which generated code reaches through the hidden `__private::core` re-export of the kernel
    /// namespace, because a re-exported procedural attribute cannot see the path through which it was invoked.
    core: TokenStream,

    /// Inputs to an inline helper. The rank of an array is known only when called in an enclosing trace.
    inline: Option<Vec<Binding>>,

    /// Helper paths that take only the author-declared generic arguments at their call sites.
    inline_helpers: Vec<InlineHelper>,

    /// Read-only arguments in packing order. An empty list omits the batch methods.
    batch: Vec<syn::Ident>,

    /// Operation family selected by `extension = ...`. Only the default family supports the generated callable.
    extension: Option<syn::Path>,

    /// Element types and static sizes shared by the callable and its definition.
    generics: syn::Generics,

    /// Constraint over the shapes of the arguments, provided through the `requires = ...` argument.
    requirement: Option<syn::Expr>,

    /// Grid axes in declaration order, or [`None`] if the kernel omits the `grid(...)` argument.
    grid: Option<Vec<GridAxis>>,

    /// [`Parameter`]s of the kernel, in declaration order.
    parameters: Vec<Parameter>,

    /// Unique scratch origins within this expansion. Aliases carried into a nested region receive distinct input atoms
    /// even when they still refer to the same allocation.
    next_scratch: Cell<usize>,
}

impl KernelCodeGenerator {
    /// Generates the `#[kernel]` expansion for the provided attribute arguments and annotated function, which consists
    /// of the definition module and optional callable described in [`KernelCodeGenerator`]. On error the expansion
    /// contains only [`compile_error!`] invocations because the annotated function contains annotations and expressions
    /// understood only by the macro.
    ///
    /// As an example, the following kernel:
    ///
    /// ```ignore
    /// #[kernel]
    /// pub fn copy(
    ///     #[input(data_type = F32, rank = 1)] input: &Array,
    ///     #[output(data_type = F32, shape = [input.shape()[0]])] output: &mut Array,
    /// ) {
    ///     output.store(input.load());
    /// }
    /// ```
    ///
    /// expands to the following items, where `core` stands for `::ryft::kernels::__private::core`, the type checks of
    /// the arguments are elided, and `scope(...)` stands for the provenance scope of the source location of each
    /// lowered expression:
    ///
    /// ```ignore
    /// pub fn copy<__KernelValue: ::ryft::kernels::KernelCall>(
    ///     input: &__KernelValue,
    /// ) -> ::core::result::Result<__KernelValue, core::ProgramError> {
    ///     let __kernel_input_type = core::Typed::r#type(input)
    ///         .into_owned()
    ///         .with_sharding(::core::option::Option::<core::Sharding>::None)
    ///         .map_err(core::TypeError::from)?;
    ///     let __kernel_definition = copy::definition(&__kernel_input_type)
    ///         .map_err(core::ProgramError::custom)?;
    ///     let __kernel_outputs = <__KernelValue as ::ryft::kernels::KernelCall>::call_kernel(
    ///         &__kernel_definition,
    ///         &[input.clone()],
    ///     )?;
    ///     let [__kernel_output_0] = <[__KernelValue; 1] as ::core::convert::TryFrom<_>>::try_from(
    ///         __kernel_outputs,
    ///     ).map_err(|__kernel_outputs| core::ProgramError::InvalidOutputCount {
    ///         expected: 1,
    ///         actual: __kernel_outputs.len(),
    ///     })?;
    ///     ::core::result::Result::Ok(__kernel_output_0)
    /// }
    ///
    /// pub mod copy {
    ///     use super::*;
    ///
    ///     // The companion `specialize` returns this definition and a reusable binder. `prepare` also
    ///     // binds the first set of values and returns the definition, inputs and result checker.
    ///     pub fn definition(
    ///         input: &core::ArrayType,
    ///     ) -> ::core::result::Result<::ryft::kernels::KernelDefinition, ::ryft::kernels::KernelError> {
    ///         // ...
    ///         let __kernel_output_type = core::ArrayType::new_static(
    ///             core::DataType::F32,
    ///             [input.shape().dimensions()[0usize].value().ok_or_else(|| {
    ///                 ::ryft::kernels::KernelError::Type(core::TypeError::invalid(
    ///                     "kernel shape metadata requires a static axis extent",
    ///                 ))
    ///             })?],
    ///         )
    ///         .with_memory(input.memory());
    ///         let __kernel_operation = { /* Whole-array parameters on a rank-0 grid. */ };
    ///         ::ryft::kernels::__private::trace_kernel(
    ///             __kernel_operation,
    ///             |(__kernel_references, __kernel_coordinates, __kernel_prefetched)| {
    ///                 use core::Context as _;
    ///                 let __kernel_context = __kernel_references[0].context().clone();
    ///                 #[allow(unused_variables)]
    ///                 let input = __kernel_references[0usize].clone();
    ///                 #[allow(unused_variables)]
    ///                 let output = __kernel_references[1usize].clone();
    ///                 __kernel_context.invoke_with_provenance_scope(scope(...), || {
    ///                     Ok(core::ReferenceWrite::write(&(output.clone()), &(/* input.load() */))?)
    ///                 })?;
    ///                 ::core::result::Result::Ok(())
    ///             },
    ///         )
    ///     }
    /// }
    /// ```
    ///
    /// A kernel with a `grid(...)` argument, a block window, or a `#[prefetch]` parameter constructs its call with
    /// `KernelCallOperation::from_windows` and binds each grid axis name to `__kernel_coordinates[axis]` and each
    /// prefetch parameter to `__kernel_prefetched[position]` in the traced body. A callable with several results
    /// returns them as a tuple.
    pub(crate) fn generate_kernel_impl(attributes: TokenStream, item: TokenStream) -> TokenStream {
        Self::generate(attributes, item).unwrap_or_else(syn::Error::into_compile_error)
    }

    /// Creates a [`KernelCodeGenerator`] for the kernel namespace, shape constraint, grid, and parameters.
    fn new(
        kernels: syn::Path,
        requirement: Option<syn::Expr>,
        grid: Option<Vec<GridAxis>>,
        parameters: Vec<Parameter>,
    ) -> Self {
        let core = quote!(#kernels::__private::core);
        Self {
            kernels,
            core,
            inline: None,
            inline_helpers: Vec::new(),
            batch: Vec::new(),
            extension: None,
            generics: syn::Generics::default(),
            requirement,
            grid,
            parameters,
            next_scratch: Cell::new(0),
        }
    }

    /// Generates an inline helper or a kernel definition with a callable for concrete, portable launches.
    fn generate(attributes: TokenStream, item: TokenStream) -> syn::Result<TokenStream> {
        let mut function = syn::parse2::<syn::ItemFn>(item)?;
        let mut generator = KernelParser::new(attributes).extract_code_generator(&function)?;
        if let Some(inputs) = &generator.inline {
            return generator.generate_inline(&function, inputs);
        }
        let callable = (!generator.definition_only()).then(|| generator.generate_callable(&function, false));
        generator.rebase_definition_paths(&mut function.block);
        let definition = generator.generate_definition(&function)?;
        Ok(quote!(#callable #definition))
    }

    /// Adjusts paths from the annotated function for use one module deeper in the generated definition. The callable
    /// stays in the original module, so its code must be generated before this step.
    fn rebase_definition_paths(&mut self, block: &mut syn::Block) {
        /// Rewrites explicit `self` and `super` prefixes and parent types hidden by generated items.
        struct DefinitionPaths {
            /// The portable kernel module declares a `Binder` type that hides the same name in `use super::*`.
            shadows_binder: bool,
        }

        impl DefinitionPaths {
            /// Keep the end of the trait path in `<T as super::Trait>::Item` after the inserted `super` segment.
            fn visit_qualified_path(&mut self, qualifier: &mut Option<syn::QSelf>, path: &mut syn::Path) {
                let length = path.segments.len();
                self.visit_path_mut(path);
                if let Some(qualifier) = qualifier {
                    self.visit_qself_mut(qualifier);
                    qualifier.position += path.segments.len() - length;
                }
            }
        }

        impl VisitMut for DefinitionPaths {
            fn visit_expr_path_mut(&mut self, expression: &mut syn::ExprPath) {
                // An unqualified value, including a local, does not compete with the generated type.
                if expression.qself.is_none()
                    && expression.path.get_ident().is_some_and(|name| name.unraw() == "Binder")
                {
                    return;
                }
                self.visit_qualified_path(&mut expression.qself, &mut expression.path);
            }

            fn visit_meta_list_mut(&mut self, list: &mut syn::MetaList) {
                // Loop bounds, unroll factors and pipeline options can use paths inside opaque attribute tokens.
                if (list.path.is_ident("bound") || list.path.is_ident("unroll") || list.path.is_ident("pipeline"))
                    && let Ok(mut arguments) =
                        list.parse_args_with(Punctuated::<syn::Expr, syn::Token![,]>::parse_terminated)
                {
                    for argument in &mut arguments {
                        self.visit_expr_mut(argument);
                    }
                    list.tokens = arguments.into_token_stream();
                }
            }

            fn visit_path_mut(&mut self, path: &mut syn::Path) {
                syn::visit_mut::visit_path_mut(self, path);
                if path.leading_colon.is_none()
                    && let Some(first) = path.segments.first_mut()
                {
                    if first.ident == "self" {
                        first.ident = syn::Ident::new("super", first.ident.span());
                    } else if first.ident == "super" || self.shadows_binder && first.ident.unraw() == "Binder" {
                        let span = first.ident.span();
                        path.segments.insert(0, syn::parse_quote_spanned!(span=> super));
                    }
                }
            }

            fn visit_type_path_mut(&mut self, r#type: &mut syn::TypePath) {
                self.visit_qualified_path(&mut r#type.qself, &mut r#type.path);
            }
        }

        let mut paths = DefinitionPaths {
            shadows_binder: !self.definition_only()
                && !self.generics.type_params().any(|parameter| parameter.ident.unraw() == "Binder"),
        };
        let Self { kernels, core, extension, requirement, grid, parameters, .. } = self;
        paths.visit_path_mut(kernels);
        paths.visit_generics_mut(&mut self.generics);
        *core = quote!(#kernels::__private::core);

        if let Some(extension) = extension {
            paths.visit_path_mut(extension);
        }

        for helper in &mut self.inline_helpers {
            helper.rebase_path(&mut paths);
        }

        if let Some(requirement) = requirement {
            paths.visit_expr_mut(requirement);
        }

        for axis in grid.iter_mut().flatten() {
            match &mut axis.extent {
                GridExtent::Static(extent) | GridExtent::Prefetch { maximum: extent, .. } => {
                    paths.visit_expr_mut(extent)
                }
                GridExtent::Cyclic(call) | GridExtent::Grouped(call) => paths.visit_expr_call_mut(call),
                GridExtent::Symbolic(_) => {}
            }
        }

        for parameter in parameters {
            if let Some(
                Peer::Input { chunk_elements: Some(elements), .. }
                | Peer::GatheredInput { chunk_elements: Some(elements), .. },
            ) = &mut parameter.peer
            {
                paths.visit_expr_mut(elements);
            }

            if let Some(ranks) = &mut parameter.peer_ranks {
                paths.visit_expr_mut(ranks);
            }

            if let ShapeAnnotation::Shape(shape) = &mut parameter.shape {
                paths.visit_expr_mut(shape);
            }

            match &mut parameter.window {
                Window::WholeArray => {}
                Window::Tiled(tiling) => paths.visit_expr_mut(&mut tiling.tile),
                Window::Block(block) => {
                    paths.visit_expr_mut(&mut block.shape);
                    for expression in &mut block.expressions {
                        paths.visit_expr_mut(expression);
                    }
                }
            }
        }

        paths.visit_block_mut(block);
    }

    /// Returns the physical inputs in declaration order. The `definition` function derives the types of any peer
    /// references from their local sources.
    fn arguments(&self) -> impl Iterator<Item = &Parameter> {
        self.parameters.iter().filter(|parameter| parameter.access != Access::Output)
    }

    /// Returns the [`Parameter`]s that are references of the kernel body (i.e., every parameter except the `prefetch`
    /// parameters), in declaration order.
    fn references(&self) -> impl Iterator<Item = &Parameter> {
        self.parameters.iter().filter(|parameter| parameter.access != Access::Prefetch)
    }

    /// Returns the `prefetch` [`Parameter`]s, in declaration order.
    fn prefetches(&self) -> impl Iterator<Item = &Parameter> {
        self.parameters.iter().filter(|parameter| parameter.access == Access::Prefetch)
    }

    /// Returns the grid axes in declaration order, or an empty slice if the kernel declares no grid.
    fn axes(&self) -> &[GridAxis] {
        self.grid.as_deref().unwrap_or_default()
    }

    /// The definition evaluates the number of physical axes needed for each cyclic or grouped assignment.
    fn has_expanded_axis(&self) -> bool {
        self.axes().iter().any(|axis| matches!(axis.extent, GridExtent::Cyclic(_) | GridExtent::Grouped(_)))
    }

    /// Returns a physical index or an assignment. Ordinary grids have fixed indices at macro expansion time.
    fn axis_binding(&self, index: usize) -> TokenStream {
        if self.has_expanded_axis() { format_ident!("__kernel_axis_{index}").to_token_stream() } else { quote!(#index) }
    }

    /// A local, portable kernel can be called directly when its arguments determine every grid extent.
    fn definition_only(&self) -> bool {
        self.extension.is_some()
            || self.axes().iter().any(|axis| matches!(axis.extent, GridExtent::Symbolic(_)))
            || self.parameters.iter().any(|parameter| parameter.peer.is_some())
    }

    /// An enclosing kernel supplies the tile traversal. The definition checks window shapes and purity once the input
    /// types are known.
    fn generates_inline_pullback(&self) -> bool {
        !self.definition_only()
            && self.axes().is_empty()
            && self.tiled_output().is_none()
            && self.arguments().next().is_some()
            && self.arguments().all(|parameter| parameter.access == Access::Input)
    }

    /// Functions in the generated module hide same-named constants and helpers from its `use super::*` import.
    /// Inline helpers stay in the author's module. A const parameter or unrolled index resolves inside the definition.
    fn shadows_parent_item(&self, name: &syn::Ident, scope: Option<&Scope>) -> bool {
        let name = name.unraw();
        self.inline.is_none()
            && (name == "definition"
                || (name == "prepare" || name == "specialize") && !self.definition_only()
                || name == "inline_pullback_for_accumulation" && self.generates_inline_pullback())
            && !scope.is_some_and(|scope| scope.contains(&name))
            && !self.generics.const_params().any(|parameter| same_name(&parameter.ident, &name))
    }

    /// A dimension variable constrains the launch and cannot determine a static buffer or window shape.
    fn is_symbolic_extent(&self, name: &syn::Ident) -> bool {
        self.axes()
            .iter()
            .any(|axis| matches!(&axis.extent, GridExtent::Symbolic(binder) if same_name(binder, name)))
    }

    /// Returns the output [`Parameter`] whose window is tiled through the `tile` shorthand, if there is one.
    fn tiled_output(&self) -> Option<&Parameter> {
        self.parameters.iter().find(|parameter| matches!(parameter.window, Window::Tiled(_)))
    }

    /// Generates the functional callable of the kernel, which keeps the name, visibility, and attributes of the kernel
    /// function, takes the kernel arguments as values of any `KernelCall` type, builds the kernel definition for their
    /// types without their shardings, and invokes or stages it through `KernelCall::call_kernel`. Kernel parameter
    /// types are physical because a kernel runs on one device, so the placement of the arguments belongs to the call,
    /// which receives the `input` and `inout` arguments in declaration order followed by the `prefetch` arguments, each
    /// with its own sharding. The callable returns its one result directly and several results as a tuple, in the
    /// declaration order of the `output` and `inout` parameters. It allows the Clippy lint that passing a single cloned
    /// argument triggers. For custom dispatch, `specialize` traces once for the placed argument types and `prepare`
    /// also binds the supplied values. Generate these companions after rebasing paths because they belong to the
    /// definition module.
    fn generate_callable(&self, function: &syn::ItemFn, companions: bool) -> TokenStream {
        let Self { kernels, core, .. } = self;

        // The lint attribute of the generated function goes below its documentation and above its other attributes.
        let (documentation, attributes): (Vec<_>, Vec<_>) =
            function.attrs.iter().partition(|attribute| attribute.path().is_ident("doc"));
        let parameters = self.generics.params.iter();
        let (generics, specialization, constraints) = self.generics.split_for_impl();
        let specialization = specialization.as_turbofish();
        let arguments = self.arguments().map(|parameter| &parameter.name).collect::<Vec<_>>();
        let types = arguments.iter().map(|argument| format_ident!("__kernel_{}_type", argument)).collect::<Vec<_>>();
        let inputs = self
            .arguments()
            .filter(|parameter| parameter.access != Access::Prefetch)
            .chain(self.prefetches())
            .map(|parameter| &parameter.name)
            .collect::<Vec<_>>();
        let count = self.parameters.iter().filter(|parameter| parameter.is_result()).count();

        // Destructure the owned outputs in declaration order. Converting the vector to an array checks its length and
        // moves each result once, even for kernels with many outputs.
        let outputs = (0..count).map(|index| format_ident!("__kernel_output_{index}")).collect::<Vec<_>>();
        let (result, results) = Self::result_tuple(&outputs);
        let count = Literal::usize_unsuffixed(count);

        let visibility = &function.vis;
        let name = &function.sig.ident;
        let definition = if companions { quote!(self::definition) } else { quote!(#name::definition) };

        // Specialization starts with types. The ordinary call and the inline pullback start with values.
        let build = |from_types: bool| {
            let sources = arguments.iter().map(|argument| {
                if from_types {
                    quote!(#argument.clone())
                } else {
                    quote!(#core::Typed::r#type(#argument).into_owned())
                }
            });
            quote! {
                #(
                    let #types = #sources
                        .with_sharding(::core::option::Option::<#core::Sharding>::None)
                        .map_err(#core::TypeError::from)?;
                )*

                let __kernel_definition = #definition #specialization(#(&#types),*)
                    .map_err(#core::ProgramError::custom)?;
            }
        };

        if companions {
            let (input_type, input) = if let [input] = inputs.as_slice() {
                (quote!(__KernelValue), quote!(#input.clone()))
            } else {
                let types = inputs.iter().map(|_| quote!(__KernelValue));
                (quote!((#(#types),*)), quote!((#(#inputs.clone()),*)))
            };

            // The result checker borrows neither the binder nor the arguments. Only `prepare` also has the original
            // kernel's type and const parameters in scope.
            let elements = self.generics.type_params().map(|parameter| &parameter.ident);
            let sizes = self.generics.const_params().map(|parameter| &parameter.ident);
            let input_names = inputs.iter().map(|name| name.to_string());

            let finish = quote!(
                impl ::core::ops::FnOnce(::std::vec::Vec<__KernelValue>)
                    -> ::core::result::Result<#result, #core::ProgramError>
            );

            let bind = quote! {
                bind::<__KernelValue, #count, _>(
                    &[#((#input_names, #inputs)),*],
                    |[#(#outputs),*]| #results,
                )?
            };

            let pullback =
                self.generates_inline_pullback().then(|| self.generate_inline_pullback(&arguments, build(false)));
            let build = build(true);
            let signature = quote! {
                #build
                let __kernel_signature =
                    #kernels::__private::KernelSignature::new(&__kernel_definition, &[#(#inputs),*])?;
            };

            let argument_types = quote!(#(&#core::Typed::r#type(#arguments)),*);
            let batch = &self.batch;
            let batched = !batch.is_empty();
            let batch_field = batched.then(|| quote!(batch: #kernels::KernelInputBatch,));
            let batch_init =
                batched.then(|| quote!(, batch: #kernels::KernelInputBatch::new(::std::vec![#(#batch.clone()),*])?));
            let batch_errors = batched.then(|| {
                quote! {
                    /// The selected batch arguments must also support packing into a byte vector.
                }
            });

            // The ordinary `prepare` path never packs its inputs. Share the placed signature with `specialize` without
            // imposing batch constraints on values that will be passed individually.
            let signature_method = batched.then(|| {
                quote! {
                    /// Traces and checks the placed signature without requiring an input batch.
                    #[allow(clippy::too_many_arguments)]
                    fn signature #generics(
                        #(#arguments: &#core::ArrayType),*
                    ) -> ::core::result::Result<(
                        #kernels::KernelDefinition, #kernels::__private::KernelSignature,
                    ), #core::ProgramError>

                    #constraints

                    {
                        #signature
                        ::core::result::Result::Ok((__kernel_definition, __kernel_signature))
                    }
                }
            });
            let batch_methods = batched.then(|| self.generate_batch_methods());

            let (specialize, prepare) = if batched {
                let trace = quote!(self::Binder::signature #specialization);
                (
                    quote! {
                        let (__kernel_definition, __kernel_signature) = #trace(#(#arguments),*)?;
                    },
                    quote! {
                        let (__kernel_definition, __kernel_signature) = #trace(#argument_types)?;
                        let __kernel_finish = __kernel_signature.#bind;
                        let __kernel_inputs = #input;
                    },
                )
            } else {
                (
                    signature,
                    quote! {
                        let (__kernel_definition, __kernel_binder) = self::specialize #specialization(#argument_types)?;
                        let (__kernel_inputs, __kernel_finish) =
                            __kernel_binder.bind::<__KernelValue>(#(#arguments),*)?;
                    },
                )
            };

            return quote! {
                /// Checked argument and result types for repeated calls to one kernel specialization.
                #[derive(::core::clone::Clone, ::core::fmt::Debug)]
                pub struct Binder {
                    signature: #kernels::__private::KernelSignature,
                    #batch_field
                }

                impl Binder {
                    #signature_method

                    /// Describes a named, versioned reference computation with this specialization's placed signature
                    /// and in-place updates. Qualify each implementation against the reference before selecting it.
                    /// Change the version when the reference semantics change.
                    ///
                    /// # Errors
                    ///
                    /// Rejects an invalid contract or numerical policy, including approximate in-place updates.
                    pub fn contract(
                        &self,
                        __kernel_name: impl ::core::convert::Into<::std::string::String>,
                        __kernel_version: ::core::primitive::u64,
                        __kernel_environment: #kernels::KernelEnvironment,
                        __kernel_numerics: #kernels::KernelNumerics,
                    ) -> ::core::result::Result<#kernels::KernelContract, #kernels::KernelContractError> {
                        self.signature
                            .contract(__kernel_name, __kernel_version, __kernel_environment, __kernel_numerics)
                    }

                    /// Binds values in declaration order without retracing or invoking the kernel. Returns owned inputs
                    /// in call order and an independent result checker, as in [`prepare`].
                    ///
                    /// # Errors
                    ///
                    /// Rejects a change to any argument type, including its placement. The result function checks types
                    /// and count before returning the kernel's single result or tuple.
                    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
                    pub fn bind<__KernelValue: #kernels::KernelCall>(
                        &self,
                        #(#arguments: &__KernelValue),*
                    ) -> ::core::result::Result<(
                        #input_type,
                        #finish + use<__KernelValue>,
                    ), #core::ProgramError> {
                        let __kernel_finish = self.signature.#bind;
                        ::core::result::Result::Ok((#input, __kernel_finish))
                    }

                    #batch_methods
                }

                /// Traces the kernel for the placed argument types in declaration order and returns the physical
                /// definition and a reusable [`Binder`]. Verify or compile the definition before dispatch.
                ///
                /// # Errors
                ///
                /// Returns an error if the definition or the argument placements are invalid.
                #batch_errors
                pub fn specialize #generics(
                    #(#arguments: &#core::ArrayType),*
                ) -> ::core::result::Result<(#kernels::KernelDefinition, self::Binder), #core::ProgramError>
                #constraints
                {
                    #specialize
                    ::core::result::Result::Ok((
                        __kernel_definition, self::Binder { signature: __kernel_signature #batch_init }
                    ))
                }

                /// Returns the definition, owned inputs and a function that checks and packs the results. Inputs and
                /// `inout`s precede prefetches. One input is passed directly, several as a tuple and no inputs as `()`.
                /// Supply the outputs and `inout`s in declaration order.
                ///
                /// # Errors
                ///
                /// Checks the definition and placement. The result function checks types and count.
                #[allow(clippy::type_complexity)]
                pub fn prepare<#(#parameters,)* __KernelValue: #kernels::KernelCall>(
                    #(#arguments: &__KernelValue),*
                ) -> ::core::result::Result<(
                    #kernels::KernelDefinition,
                    #input_type,
                    #finish + use<#(#elements,)* #(#sizes,)* __KernelValue>,
                ), #core::ProgramError>
                #constraints
                {
                    #prepare
                    ::core::result::Result::Ok((__kernel_definition, __kernel_inputs, __kernel_finish))
                }

                #pullback
            };
        }

        let build = build(false);
        let unpack = self.unpack_results(&outputs);
        quote! {
            #(#documentation)*
            #[allow(clippy::cloned_ref_to_slice_refs)]
            #(#attributes)*
            #visibility fn #name<#(#parameters,)* __KernelValue: #kernels::KernelCall>(
                #(#arguments: &__KernelValue),*
            ) -> ::core::result::Result<#result, #core::ProgramError>
            #constraints
            {
                #build
                let __kernel_outputs = <__KernelValue as #kernels::KernelCall>::call_kernel(
                    &__kernel_definition,
                    &[#(#inputs.clone()),*],
                )?;
                #unpack
                ::core::result::Result::Ok(#results)
            }
        }
    }

    /// A single result is returned directly. Return several in a tuple, preserving their order.
    fn result_tuple(outputs: &[syn::Ident]) -> (TokenStream, TokenStream) {
        if let [output] = outputs {
            (quote!(__KernelValue), quote!(#output))
        } else {
            let types = outputs.iter().map(|_| quote!(__KernelValue));
            (quote!((#(#types),*)), quote!((#(#outputs),*)))
        }
    }

    /// Check the count and move each value out of the result vector once.
    fn unpack_results(&self, outputs: &[syn::Ident]) -> TokenStream {
        let core = &self.core;
        let count = Literal::usize_unsuffixed(outputs.len());
        quote! {
            let [#(#outputs),*] = <[__KernelValue; #count] as ::core::convert::TryFrom<_>>::try_from(
                __kernel_outputs,
            ).map_err(|__kernel_outputs| #core::ProgramError::InvalidOutputCount {
                expected: #count,
                actual: __kernel_outputs.len(),
            })?;
        }
    }

    /// Infers the physical definition from the primal tiles, then passes those same tiles with their placement to the
    /// pullback. Use the reserved prefix for generated parameters so that the kernel can declare its own context,
    /// extension or count names.
    fn generate_inline_pullback(&self, arguments: &[&syn::Ident], build: TokenStream) -> TokenStream {
        let Self { kernels, core, .. } = self;
        let parameters = self.generics.params.iter();
        let constraints = self.generics.where_clause.iter().flat_map(|clause| &clause.predicates);
        let count = Literal::usize_unsuffixed(arguments.len());
        let tile = quote!(#core::ProjectedValue<#core::ArrayType, #core::Tracer<__kernel_context>>);
        quote! {
            /// Infers the [`definition`] from the input tiles in declaration order and inlines its pullback.
            /// Pair each seeded output index with its cotangent and each saved output index with its value from
            /// the same forward evaluation. The result follows the selected input order, with half-precision
            /// cotangents returned in `F32` for accumulation.
            ///
            /// # Errors
            ///
            /// Returns an error if the definition is invalid, the kernel cannot be differentiated or inlined
            /// as a pure whole tile, or the selections or tile types are invalid.
            #[allow(non_camel_case_types, non_upper_case_globals, clippy::type_complexity)]
            pub fn inline_pullback_for_accumulation<
                #(#parameters,)* __kernel_context, __kernel_extension, const __kernel_count: ::core::primitive::usize,
            >(
                __kernel_primals: &[&#tile; #count],
                __kernel_input_indices: [::core::primitive::usize; __kernel_count],
                __kernel_seeds: &[(::core::primitive::usize, &#tile)],
                __kernel_saved_outputs: &[(::core::primitive::usize, &#tile)],
            ) -> ::core::result::Result<[#tile; __kernel_count], #core::ProgramError>
            where
                __kernel_context: #core::StagingContext<
                    Type = #core::ArrayIrType,
                    Constant = #core::ArrayIrValue<#core::Array>,
                    Operation = #kernels::KernelOperation<__kernel_extension>,
                >,
                __kernel_extension: #kernels::KernelExtension,
                #(#constraints,)*
            {
                let [#(#arguments),*] = *__kernel_primals;
                #build
                __kernel_definition.inline_pullback_for_accumulation(
                    __kernel_primals, __kernel_input_indices, __kernel_seeds, __kernel_saved_outputs,
                )
            }
        }
    }

    /// Generates the binder methods that work with a declared input batch. Keep the `KernelInputBatch` methods in
    /// declaration order, followed by the `KernelPipeline` methods for submitting independent requests.
    fn generate_batch_methods(&self) -> TokenStream {
        let Self { batch, kernels, core, .. } = self;
        let count = batch.len();
        let fields = (0..batch.len()).map(|index| format_ident!("__kernel_field_{index}")).collect::<Vec<_>>();
        let packet = quote!(::std::sync::Arc<[::core::primitive::u8]>);
        let (result, results) = Self::result_tuple(&fields);
        let unpack = self.unpack_results(&fields);
        quote! {
            /// Returns the batch in the order specified by `batch(...)`.
            pub fn batch(&self) -> &#kernels::KernelInputBatch {
                &self.batch
            }

            /// Groups a fixed number of requests in one packet. Prepare each request with [`Self::prepare_inputs`] and
            /// pass them to the group's `try_pack` function in the same order as the staged calls. Use
            /// `try_pack_partial` to fill any vacant lanes and [`Self::unpack_group`] to recover the inputs. Pass the
            /// required field alignment in bytes. Use `1` for dense packing.
            ///
            /// # Errors
            ///
            /// Returns an error for zero requests, a non-power-of-two alignment or an oversized packet or signature.
            pub fn group<const __KERNEL_LANES: ::core::primitive::usize>(
                &self,
                __kernel_alignment: ::core::primitive::usize,
            ) -> ::core::result::Result<#kernels::KernelInputGroup<__KERNEL_LANES>, #core::ProgramError> {
                self.batch.group(__kernel_alignment)
            }

            /// Packs the host arrays in batch order into one byte vector.
            ///
            /// # Errors
            ///
            /// Returns an error if an input type or storage size differs from the specialization.
            #[allow(clippy::too_many_arguments)]
            pub fn pack(&self, #(#batch: &#core::Array),*)
                -> ::core::result::Result<#core::Array, #core::ProgramError>
            {
                self.batch.pack(&[#(#batch),*])
            }

            /// Writes the host arrays in batch order into an exact-size byte slice.
            ///
            /// # Errors
            ///
            /// Returns an error for a wrong destination length or mismatched inputs, leaving the slice unchanged.
            #[allow(clippy::too_many_arguments)]
            pub fn pack_into(
                &self,
                __kernel_destination: &mut [::core::primitive::u8],
                #(#batch: &#core::Array),*
            ) -> ::core::result::Result<(), #core::ProgramError> {
                self.batch.pack_into(__kernel_destination, &[#(#batch),*])
            }

            /// Packs the host arrays into a reusable buffer. Returns `Ok(None)` if no buffer is available. Keep the
            /// returned bytes alive until the transfer has finished reading them.
            ///
            /// # Errors
            ///
            /// Returns an error for incompatible buffers or mismatched inputs, even when every buffer is in use.
            #[allow(clippy::too_many_arguments)]
            pub fn try_pack(
                &self,
                __kernel_buffers: &mut #kernels::KernelInputBuffers,
                #(#batch: &#core::Array),*
            ) -> ::core::result::Result<::core::option::Option<#packet>, #core::ProgramError> {
                self.batch.try_pack(__kernel_buffers, &[#(#batch),*])
            }

            /// Validates and borrows one arrived set of arrays in batch order. Pass the result to the pipeline's
            /// `try_prepare` function to retry admission without checking each input again.
            ///
            /// # Errors
            ///
            /// Returns an error for an input type or storage size that differs from the specialization.
            #[allow(clippy::too_many_arguments)]
            pub fn prepare_inputs<'__kernel_owner>(
                &'__kernel_owner self,
                #(#batch: &'__kernel_owner #core::Array),*
            ) -> ::core::result::Result<
                #kernels::KernelPreparedInputs<'__kernel_owner, #count>,
                #core::ProgramError,
            > {
                self.batch.prepare_inputs([#(#batch),*])
            }

            /// Recovers the inputs in batch order, returning a single value directly or several as a tuple. Pass the
            /// recovered values to [`Self::bind`] in the kernel's argument order.
            ///
            /// # Errors
            ///
            /// Returns an error if the packed type differs or an array operation fails.
            #[allow(clippy::type_complexity)]
            pub fn unpack<__KernelValue>(&self, __kernel_packed: &__KernelValue)
                -> ::core::result::Result<#result, #core::ProgramError>
            where
                __KernelValue: #core::Typed<Type = #core::ArrayType> + #core::Slice + #core::Reshape
                    + #core::ConvertElementType,
            {
                let __kernel_outputs = self.batch.unpack(__kernel_packed)?;
                #unpack
                ::core::result::Result::Ok(#results)
            }

            /// Recovers the inputs of each lane in batch order, including padding in vacant lanes. Each element has the
            /// same form as the result of [`Self::unpack`].
            ///
            /// # Errors
            ///
            /// Returns an error if the request batch or packed type differs or an array operation fails.
            #[allow(clippy::type_complexity)]
            pub fn unpack_group<const __KERNEL_LANES: ::core::primitive::usize, __KernelValue>(
                &self,
                __kernel_group: &#kernels::KernelInputGroup<__KERNEL_LANES>,
                __kernel_packed: &__KernelValue,
            ) -> ::core::result::Result<[#result; __KERNEL_LANES], #core::ProgramError>
            where
                __KernelValue: #core::Typed<Type = #core::ArrayType> + #core::Slice + #core::Reshape
                    + #core::ConvertElementType,
            {
                let __kernel_inputs = __kernel_group.unpack_fields::<#count, _>(&self.batch, __kernel_packed)?;
                ::core::result::Result::Ok(__kernel_inputs.map(|[#(#fields),*]| #results))
            }

            /// Packs the inputs in batch order and submits one request to the pipeline. Returns `Ok(false)` without
            /// invoking the callback if the key is pending, the pipeline is full or every buffer is in use. Give the
            /// transport ownership of the bytes until the transfer finishes reading them.
            ///
            /// # Errors
            ///
            /// Propagates input validation and submission errors. The callback must drain any work it enqueued before
            /// returning an error. The pipeline reports the outcome of accepted requests with their keys.
            #[allow(clippy::too_many_arguments)]
            pub fn try_submit<__KernelKey, __KernelSubmission, __KernelError>(
                &self,
                __kernel_pipeline: &mut #kernels::KernelPipeline<__KernelKey, __KernelSubmission>,
                __kernel_key: __KernelKey,
                #(#batch: &#core::Array,)*
                __kernel_submit: impl ::core::ops::FnOnce(#packet)
                    -> ::core::result::Result<__KernelSubmission, __KernelError>,
            ) -> ::core::result::Result<::core::primitive::bool, __KernelError>
            where
                __KernelKey: ::core::cmp::Eq,
                __KernelSubmission: #kernels::KernelPending,
                __KernelError: ::core::convert::From<#core::ProgramError>,
            {
                __kernel_pipeline.try_submit(&self.batch, __kernel_key, &[#(#batch),*], __kernel_submit)
            }

            /// Packs the inputs in batch order and hands the callback to the scoped dispatcher. Returns `Ok(false)`
            /// without invoking the callback when the key, pipeline, packet or queue is busy. The pipeline returns
            /// callback and device errors with the request key.
            ///
            /// # Errors
            ///
            /// Propagates input validation and dispatch errors. The callback must drain any work it enqueued before
            /// returning an error.
            #[allow(clippy::too_many_arguments)]
            pub fn try_dispatch<'__kernel_thread, __KernelKey, __KernelSubmission>(
                &self,
                __kernel_pipeline: &mut #kernels::KernelPipeline<
                    __KernelKey,
                    #kernels::KernelDispatch<__KernelSubmission>,
                >,
                __kernel_dispatcher: &#kernels::KernelDispatcher<'__kernel_thread>,
                __kernel_key: __KernelKey,
                #(#batch: &#core::Array,)*
                __kernel_submit: impl '__kernel_thread + ::core::marker::Send + ::core::ops::FnOnce(#packet)
                    -> ::core::result::Result<__KernelSubmission, __KernelSubmission::Error>,
            ) -> ::core::result::Result<::core::primitive::bool, #core::ProgramError>
            where
                __KernelKey: ::core::cmp::Eq,
                __KernelSubmission: '__kernel_thread + ::core::marker::Send + #kernels::KernelPending,
                __KernelSubmission::Error: '__kernel_thread + ::core::marker::Send
                    + ::core::convert::From<#core::ProgramError>,
            {
                __kernel_pipeline.try_dispatch(
                    __kernel_dispatcher, &self.batch, __kernel_key, &[#(#batch),*], __kernel_submit,
                )
            }
        }
    }

    /// Generates the definition module of the kernel, which has the name and visibility of the kernel function and the
    /// `#[cfg]` attributes that select it. Its `definition` function validates the argument types against their
    /// annotations and the shape requirement, builds the kernel call operation for the grid and the parameter
    /// annotations, and traces the lowered kernel body, in which the parameter names are bound to their references and
    /// prefetched values and the grid axis names to the grid coordinates. The module imports the items of its parent,
    /// so that paths in the kernel (e.g., a relative kernel namespace path or an element type in `zeros::<T>`) resolve
    /// as they would next to the function. The `definition` function allows the Clippy lints that the uniform lowering
    /// triggers (e.g., `Ok(value?)` in the provenance scopes of fallible expressions).
    fn generate_definition(&self, function: &syn::ItemFn) -> syn::Result<TokenStream> {
        let (generics, _, constraints) = self.generics.split_for_impl();
        let Self { kernels, core, .. } = self;
        let visibility = &function.vis;
        let name = &function.sig.ident;

        // Without a callable the module owns the kernel documentation and `definition` receives the remaining
        // attributes (e.g., `#[allow(...)]`, `#[deprecated]`, and `#[inline]`).
        let (module_attributes, definition_attributes): (Vec<_>, Vec<_>) = function
            .attrs
            .iter()
            .filter(|attribute| self.definition_only() || attribute.path().is_ident("cfg"))
            .partition(|attribute| attribute.path().is_ident("cfg") || attribute.path().is_ident("doc"));

        let mut rank_count = None;
        for ranks in self.parameters.iter().filter_map(|parameter| parameter.peer_ranks.as_deref()) {
            if rank_count.is_some() {
                return Err(syn::Error::new_spanned(ranks, "only one kernel parameter can specify `ranks`"));
            }
            let ranks = self.generate_peer_ranks(ranks)?;
            rank_count = Some(quote!(let __kernel_ranks = #ranks;));
        }

        let mut peers = Vec::new();
        let mut gathered_type = TokenStream::new();
        for (index, parameter) in self.parameters.iter().enumerate() {
            let Some(peer) = &parameter.peer else { continue };
            peers.push(match peer {
                Peer::Input { source, chunk_elements: None } => {
                    quote!(#kernels::PeerBinding::Input { parameter: #index, source: #source })
                }
                Peer::Input { source, chunk_elements: Some(elements) } => {
                    let elements = self.generate_size(elements, None)?;
                    quote!(#kernels::PeerBinding::StagedInput {
                        parameter: #index, source: #source, chunk_elements: #elements,
                    })
                }
                Peer::GatheredInput { source, chunk_elements } => {
                    let name = &parameter.name;
                    let local = &self.parameters[*source].name;
                    gathered_type = if rank_count.is_some() {
                        quote!(let #name = &#kernels::PeerKernel::gathered_type_for_ranks(#local, __kernel_ranks)?;)
                    } else {
                        quote!(let #name = &#kernels::PeerKernel::gathered_type(#local)?;)
                    };
                    let elements = if let Some(elements) = chunk_elements {
                        let elements = self.generate_size(elements, None)?;
                        quote!(::core::option::Option::Some(#elements))
                    } else {
                        quote!(::core::option::Option::None)
                    };
                    quote!(#kernels::PeerBinding::GatheredInput {
                        parameter: #index, source: #source, chunk_elements: #elements,
                    })
                }
                Peer::SummedInput { source } => {
                    quote!(#kernels::PeerBinding::SummedInput { parameter: #index, source: #source })
                }
                Peer::Output => quote!(#kernels::PeerBinding::Output { parameter: #index }),
                Peer::MulticastOutput => quote!(#kernels::PeerBinding::MulticastOutput { parameter: #index }),
            });
        }

        let extension = self.extension.as_ref().map(|path| quote!(<#path>));
        let (definition, bind_peers) = if peers.is_empty() {
            (quote!(#kernels::KernelDefinition #extension), TokenStream::new())
        } else {
            let peer_constructor = if rank_count.is_some() {
                quote!(#kernels::PeerKernel::new_with_ranks(__kernel_definition, __kernel_peers, __kernel_ranks))
            } else {
                quote!(#kernels::PeerKernel::new(__kernel_definition, __kernel_peers))
            };
            (
                quote!(#kernels::PeerKernel #extension),
                quote!(.and_then(|__kernel_definition| {
                    let __kernel_peers = ::std::vec![#(#peers),*];
                    #peer_constructor
                })),
            )
        };

        // The caller supplies each variable once, in first-use order. Cloning that variable at each use preserves its
        // identity even across different names that the caller chooses to bind to the same extent.
        let mut variables = Vec::<&syn::Ident>::new();
        for axis in self.axes() {
            if let GridExtent::Symbolic(name) = &axis.extent
                && !variables.iter().any(|variable| same_name(variable, name))
            {
                variables.push(name);
            }
        }

        let module_documentation = if !variables.is_empty() {
            format!(" Definition of the `{name}` kernel. Call `specialize_grid` before verifying the launch.")
        } else if self.extension.is_some() {
            format!(" Definition of the `{name}` kernel for verification and compilation with its operation family.")
        } else if !peers.is_empty() {
            format!(" Definition of the `{name}` kernel on multiple devices. Supply only the local input types.")
        } else {
            format!(
                " Definition of the `{name}` kernel, which can be inspected, verified, and compiled independently of \
                the `{name}` kernel function.",
            )
        };

        let symbolic_arguments = if variables.is_empty() {
            ""
        } else {
            ", followed by one dimension variable per distinct symbolic extent in first-use order"
        };
        let definition_documentation = format!(
            " Builds the definition of the `{name}` kernel from the argument types in declaration order\
            {symbolic_arguments}.\n\n\
            # Errors\n\n\
            Returns a `KernelError` if the types or shapes violate the kernel annotations, the grid or windows \
            are invalid, or tracing the body fails.",
        );

        let inputs = self
            .arguments()
            .filter(|parameter| parameter.peer.is_none())
            .map(|Parameter { name, .. }| quote!(#name: &#core::ArrayType))
            .chain(variables.iter().map(|name| quote!(#name: &#core::DimensionVariable)));

        // A rank count can read input shapes. Check all types before indexing dimensions.
        let checks = self.arguments().map(|parameter| {
            let Parameter { name, access, data_type, shape, .. } = parameter;
            match &parameter.peer {
                Some(Peer::Input { source, .. } | Peer::SummedInput { source }) => {
                    let source = &self.parameters[*source].name;
                    return quote!(let #name = #source;);
                }
                Some(Peer::GatheredInput { .. }) => return TokenStream::new(),
                Some(Peer::Output | Peer::MulticastOutput) => unreachable!(),
                None => {}
            }
            let ShapeAnnotation::Rank(rank) = shape else { unreachable!() };
            let annotation = match access {
                Access::Prefetch => "prefetch",
                Access::Inout => "inout",
                _ => "input",
            };
            let expected = parameter.generate_data_type(core);
            let message = if parameter.generic_element {
                let message = format!("kernel {annotation} `{name}` requires data type `{{:?}}` and rank `{rank}`");
                quote!(::std::format!(#message, #expected))
            } else {
                let message =
                    format!("kernel {annotation} `{name}` requires data type `{data_type}` and rank `{rank}`");
                quote!(#message)
            };
            quote! {
                if #name.data_type() != #expected || #name.rank() != #rank {
                    return ::core::result::Result::Err(#kernels::KernelError::Type(
                        #core::TypeError::invalid(#message),
                    ));
                }
            }
        });

        let requirement = self
            .requirement
            .as_ref()
            .map(|requirement| self.generate_predicate(requirement, None))
            .transpose()?
            .map(|requirement| {
                quote! {
                    if !(#requirement) {
                        return ::core::result::Result::Err(#kernels::KernelError::Type(
                            #core::TypeError::invalid("kernel shape requirement is not satisfied"),
                        ));
                    }
                }
            });

        let memory_source = self
            .arguments()
            .find(|parameter| parameter.access != Access::Prefetch)
            .map(|parameter| &parameter.name);

        let output_types = self
            .parameters
            .iter()
            .filter_map(|parameter| match &parameter.shape {
                ShapeAnnotation::Shape(shape) => Some((parameter, shape)),
                ShapeAnnotation::Rank(_) => None,
            })
            .map(|(parameter, shape)| {
                let name = &parameter.name;
                let data_type = parameter.generate_data_type(core);
                let r#type = format_ident!("__kernel_{}_type", name);
                let shape = self.generate_shape(shape, None)?;
                let memory = memory_source.map(|argument| quote!(.with_memory(#argument.memory())));
                Ok(quote! {
                    let #r#type =
                        #core::ArrayType::new_static(#data_type, #shape)#memory;
                })
            })
            .collect::<syn::Result<Vec<_>>>()?;

        let (grid_bindings, operation) = self.generate_operation()?;
        let reference_parameters = self
            .parameters
            .iter()
            .enumerate()
            .filter(|(_, parameter)| parameter.access != Access::Prefetch)
            .collect::<Vec<_>>();
        let references = reference_parameters.iter().map(|(_, parameter)| &parameter.name).collect::<Vec<_>>();
        let reference_indices = 0..references.len();
        let axes = self.axes().iter().map(|axis| &axis.name).collect::<Vec<_>>();
        let coordinates = self.axes().iter().enumerate().map(|(index, axis)| {
            let binding = self.axis_binding(index);
            match axis.extent {
                GridExtent::Cyclic(_) | GridExtent::Grouped(_) => quote!(#binding.coordinate(&__kernel_coordinates)?),
                _ => quote!(__kernel_coordinates[#binding].clone()),
            }
        });
        let prefetches = self.prefetches().map(|parameter| &parameter.name).collect::<Vec<_>>();
        let prefetch_indices = 0..prefetches.len();

        let mut scope = Scope::new(
            reference_parameters
                .iter()
                .map(|&(index, parameter)| Binding::parameter(parameter.name.clone(), index))
                .chain(axes.iter().map(|&name| Binding::dimension(name.clone())))
                .chain(prefetches.iter().map(|&name| Binding::local(name.clone(), false)))
                .collect(),
        );

        let body = self.generate_statements(&function.block.stmts, &mut scope)?;
        let metadata = self.generate_metadata_bindings(&scope);
        let context_import = scope.context_import(core);
        let companion = (!self.definition_only()).then(|| self.generate_callable(function, true));

        Ok(quote! {
            #[doc = #module_documentation]
            #(#module_attributes)*
            #visibility mod #name {
                #[allow(unused_imports)]
                use super::*;

                #companion

                #[doc = #definition_documentation]
                #[allow(clippy::cloned_ref_to_slice_refs, clippy::needless_question_mark)]
                #(#definition_attributes)*
                pub fn definition #generics(#(#inputs),*)
                    -> ::core::result::Result<#definition, #kernels::KernelError>
                #constraints
                {
                    #(#checks)*
                    #rank_count
                    #gathered_type
                    #requirement
                    #(#output_types)*
                    #grid_bindings
                    let __kernel_operation = #operation;
                    #metadata
                    #kernels::__private::trace_kernel(
                        __kernel_operation,
                        |(__kernel_references, __kernel_coordinates, __kernel_prefetched)| {
                            #context_import
                            let __kernel_context = __kernel_references[0].context().clone();

                            #(
                                #[allow(unused_variables)]
                                let #references = __kernel_references[#reference_indices].clone();
                            )*

                            #(
                                #[allow(unused_variables)]
                                let #axes = #coordinates;
                            )*

                            #(
                                #[allow(unused_variables)]
                                let #prefetches = __kernel_prefetched[#prefetch_indices].clone();
                            )*

                            #body

                            ::core::result::Result::Ok(())
                        },
                    ) #bind_peers
                }
            }
        })
    }

    /// Generates the physical axes and bindings for both mappings and the body. Cyclic assignments expand in place.
    /// Append group offsets in declaration order after all other axes have their physical positions.
    fn generate_grid_axes(&self) -> syn::Result<(TokenStream, TokenStream)> {
        let Self { core, kernels, .. } = self;
        let expanded = self.has_expanded_axis();
        let mut groups = TokenStream::new();
        let axes = self
            .axes()
            .iter()
            .enumerate()
            .map(|(index, GridAxis { name, extent, sequential })| {
                let binding = self.axis_binding(index);
                let name = name.unraw().to_string();
                let mut prefetch = TokenStream::new();
                let extent = match extent {
                    GridExtent::Static(shape) => {
                        let shape = self.generate_size(shape, None)?;
                        quote!(#core::Dimension::Static(#shape))
                    }
                    GridExtent::Symbolic(name) => quote!(#core::Dimension::Dynamic(::core::clone::Clone::clone(#name))),
                    GridExtent::Prefetch { parameter, maximum } => {
                        let Some(index) = self.prefetches().position(|input| same_name(&input.name, parameter)) else {
                            return Err(syn::Error::new_spanned(
                                parameter,
                                "kernel grid `prefetch` requires a `#[prefetch]` parameter",
                            ));
                        };
                        prefetch = quote!(.with_prefetch(#index));

                        // Dimension bounds have an exclusive upper endpoint. Use the same checked addition as shapes.
                        let upper = self.generate_size(&syn::parse_quote!((#maximum) + 1), None)?;
                        let parameter = parameter.unraw().to_string();
                        quote! {
                            #core::DimensionVariable::new(
                                #parameter,
                                #core::DimensionBounds::non_negative(::core::option::Option::Some(#upper))
                                    .map_err(#kernels::GridError::from)?,
                            )
                        }
                    }
                    GridExtent::Cyclic(call) => {
                        let workers = self.generate_size(&call.args[0], None)?;
                        let rounds = self.generate_size(&call.args[1], None)?;
                        let chunk = match call.args.get(2) {
                            Some(chunk) => self.generate_size(chunk, None)?,
                            None => quote!(1),
                        };
                        return Ok(quote! {
                            let #binding = #kernels::__private::CyclicAxis::append(
                                &mut __kernel_axes, #name, #workers, #rounds, #chunk,
                            )?;
                        });
                    }
                    GridExtent::Grouped(call) => {
                        let extent = self.generate_size(&call.args[0], None)?;
                        let group = self.generate_size(&call.args[1], None)?;
                        groups.extend(quote! {
                            let #binding = #kernels::__private::GroupedAxis::split(
                                &mut __kernel_axes, #binding, #group,
                            )?;
                        });
                        quote!(#core::Dimension::Static(#extent))
                    }
                };
                let execution = if *sequential { quote!(Sequential) } else { quote!(Parallel) };
                let axis = quote! {
                    #kernels::GridAxis::new(
                        #extent,
                        #kernels::GridExecution::#execution,
                    )
                    .with_name(#name)?
                    #prefetch
                };
                if expanded {
                    Ok(quote! {
                        let #binding = __kernel_axes.len();
                        __kernel_axes.push(#axis);
                    })
                } else {
                    Ok(axis)
                }
            })
            .collect::<syn::Result<Vec<_>>>()?;
        Ok(if expanded {
            (quote! { let mut __kernel_axes = ::std::vec::Vec::new(); #(#axes)* #groups }, quote!(__kernel_axes))
        } else {
            (TokenStream::new(), quote!(::std::vec![#(#axes),*]))
        })
    }

    /// Generates the shared grid bindings and kernel call operation. For a tiled output,
    /// `KernelCallOperation::from_tiled_output` constructs a parallel grid over the output tiles with whole array
    /// inputs. A kernel without a grid, block windows, or `prefetch` parameters runs a single program over whole
    /// arrays. Every other kernel constructs its call with `KernelCallOperation::from_windows` over its grid, with one
    /// window per reference parameter and the types of its `prefetch` parameters. The generated expression uses the
    /// `definition` function parameters and the `__kernel_<output>_type` bindings.
    fn generate_operation(&self) -> syn::Result<(TokenStream, TokenStream)> {
        let kernels = &self.kernels;

        let r#type = |parameter: &Parameter| {
            let name = &parameter.name;
            match parameter.access {
                Access::Output => {
                    let r#type = format_ident!("__kernel_{}_type", name);
                    quote!(#r#type)
                }
                _ => quote!(#name.clone()),
            }
        };

        if let Some(output) = self.tiled_output() {
            let Window::Tiled(Tiling { tile, boundary }) = &output.window else { unreachable!() };
            let inputs = self.arguments().map(|parameter| &parameter.name);
            let output_type = r#type(output);

            // The output keeps its declared position among the references, which the body binds in declaration order.
            let output_index =
                self.references().position(|parameter| same_name(&parameter.name, &output.name)).unwrap();
            let tile = self.generate_shape(tile, None)?;
            let boundary = boundary.generate(kernels);
            return Ok((
                TokenStream::new(),
                quote!(
                    #kernels::KernelCallOperation::from_tiled_output(
                        &[#(#inputs.clone()),*],
                        #output_type,
                        #output_index,
                        (#tile).to_vec(),
                        #boundary,
                    )?
                ),
            ));
        }

        if self.grid.is_none()
            && self.prefetches().next().is_none()
            && self.parameters.iter().all(|parameter| matches!(parameter.window, Window::WholeArray))
        {
            let parameters = self.references().map(|parameter| {
                let r#type = r#type(parameter);
                let access = parameter.access.generate(kernels);
                quote!(#kernels::KernelParameter::whole_array(#r#type, #access)?)
            });
            return Ok((
                TokenStream::new(),
                quote!({
                    let __kernel_parameters = ::std::vec![#(#parameters),*];
                    #kernels::KernelCallOperation::new(#kernels::Grid::new(::std::vec![])?, __kernel_parameters)?
                }),
            ));
        }

        let (bindings, axes) = self.generate_grid_axes()?;
        let parameters = self
            .references()
            .map(|parameter| {
                let r#type = r#type(parameter);
                let access = parameter.access.generate(kernels);
                let window = match &parameter.window {
                    Window::WholeArray => quote!(#kernels::ParameterWindow::WholeArray),
                    Window::Tiled(_) => unreachable!(),
                    Window::Block(Block { shape, boundary, expressions, starts }) => {
                        let shape = self.generate_shape(shape, None)?;
                        let boundary = boundary.generate(kernels);
                        let expressions = expressions
                            .iter()
                            .map(|expression| self.generate_mapping(expression))
                            .collect::<syn::Result<Vec<_>>>()?;
                        if *starts {
                            quote! {
                                #kernels::ParameterWindow::ElementStarts {
                                    block_shape: (#shape).to_vec(),
                                    boundary: #boundary,
                                    starts: ::std::vec![#(#expressions),*],
                                }
                            }
                        } else {
                            quote! {
                                #kernels::ParameterWindow::BlockIndices {
                                    block_shape: (#shape).to_vec(),
                                    boundary: #boundary,
                                    indices: ::std::vec![#(#expressions),*],
                                }
                            }
                        }
                    }
                };
                Ok(quote!((#r#type, #access, #window)))
            })
            .collect::<syn::Result<Vec<_>>>()?;

        let prefetches = self.prefetches().map(|parameter| &parameter.name);

        Ok((
            bindings,
            quote! {
                #kernels::KernelCallOperation::from_windows(
                    #kernels::Grid::new(#axes)?,
                    ::std::vec![#(#parameters),*],
                    ::std::vec![#(#prefetches.clone()),*],
                )?
            },
        ))
    }

    /// Generates the lowering of the provided kernel body statements, which declare their bindings in `scope`.
    fn generate_statements(&self, statements: &[syn::Stmt], scope: &mut Scope) -> syn::Result<TokenStream> {
        statements.iter().map(|statement| self.generate_statement(statement, scope)).collect()
    }

    /// Generates the lowering of one kernel body statement, which may declare bindings in `scope`.
    fn generate_statement(&self, statement: &syn::Stmt, scope: &mut Scope) -> syn::Result<TokenStream> {
        let expression = match statement {
            syn::Stmt::Local(local @ syn::Local { pat: syn::Pat::Slice(pattern), .. }) if local.attrs.is_empty() => {
                return self.generate_tile_coordinates(local, pattern, scope);
            }
            syn::Stmt::Local(local) => return self.generate_local(local, scope),
            syn::Stmt::Expr(expression, _) => expression,
            _ => return Err(syn::Error::new_spanned(statement, "kernel statements cannot contain items or macros")),
        };

        match unparen(expression) {
            syn::Expr::Call(call) => {
                let result = self.generate_call(call, scope, CallResults::Statement)?;
                let value = self.generate_scoped_value(expression.span(), result.tokens, scope);
                return Ok(quote!(#value;));
            }
            syn::Expr::Assign(assignment) => {
                return self.generate_assignment(&assignment.left, &assignment.right, scope);
            }
            syn::Expr::ForLoop(loop_expression) => return self.generate_loop(loop_expression, scope),
            syn::Expr::While(loop_expression) => return self.generate_while_loop(loop_expression, scope),
            syn::Expr::If(condition) if !condition.attrs.is_empty() => {
                return Ok(self.generate_specialized_condition(condition, scope, None)?.tokens);
            }
            syn::Expr::If(condition) => return self.generate_condition(condition, scope),
            syn::Expr::Binary(binary) => {
                let span = binary.op.span();
                let operator = match binary.op {
                    syn::BinOp::AddAssign(_) => Some(syn::BinOp::Add(syn::token::Plus(span))),
                    syn::BinOp::SubAssign(_) => Some(syn::BinOp::Sub(syn::token::Minus(span))),
                    syn::BinOp::MulAssign(_) => Some(syn::BinOp::Mul(syn::token::Star(span))),
                    syn::BinOp::DivAssign(_) => Some(syn::BinOp::Div(syn::token::Slash(span))),
                    syn::BinOp::RemAssign(_) => Some(syn::BinOp::Rem(syn::token::Percent(span))),
                    syn::BinOp::BitXorAssign(_) => Some(syn::BinOp::BitXor(syn::token::Caret(span))),
                    syn::BinOp::BitAndAssign(_) => Some(syn::BinOp::BitAnd(syn::token::And(span))),
                    syn::BinOp::BitOrAssign(_) => Some(syn::BinOp::BitOr(syn::token::Or(span))),
                    syn::BinOp::ShlAssign(_) => Some(syn::BinOp::Shl(syn::token::Shl(span))),
                    syn::BinOp::ShrAssign(_) => Some(syn::BinOp::Shr(syn::token::Shr(span))),
                    _ => None,
                };
                if let Some(op) = operator {
                    // Reuse the parsed inputs to preserve both their spans and the grouping of the right-hand side
                    // (e.g., `value *= first + second` multiplies by the entire sum).
                    let value = syn::Expr::Binary(syn::ExprBinary { op, ..binary.clone() });
                    return self.generate_assignment(&binary.left, &value, scope);
                }
            }
            _ => {}
        }

        let value = self.generate_value(expression, scope)?;
        Ok(quote!(#value;))
    }

    /// Generates the lowering of `let [row, column] = output.tile_index();`, which binds the coordinates of the output
    /// tile that the current program of a tiled kernel writes. Tile coordinates must be bound outside staged control
    /// flow, and their number must equal the rank of the output, which the traced body checks.
    fn generate_tile_coordinates(
        &self,
        local: &syn::Local,
        pattern: &syn::PatSlice,
        scope: &mut Scope,
    ) -> syn::Result<TokenStream> {
        let core = &self.core;
        let Some(initializer) = &local.init else {
            return Err(syn::Error::new_spanned(local, "tile coordinates require an initializer"));
        };

        if initializer.diverge.is_some() {
            return Err(syn::Error::new_spanned(local, "kernel `let else` is unsupported"));
        }

        let syn::Expr::MethodCall(call) = unparen(&initializer.expr) else {
            return Err(syn::Error::new_spanned(local, "kernel destructuring only supports tile coordinates"));
        };

        if identifier(&call.receiver)
            .is_none_or(|receiver| self.tiled_output().is_none_or(|output| !same_name(&receiver, &output.name)))
            || call.method != "tile_index"
            || !call.args.is_empty()
            || call.turbofish.is_some()
        {
            return Err(syn::Error::new_spanned(call, "tile coordinates require a tiled output"));
        }

        if scope.captures.is_some() {
            return Err(syn::Error::new_spanned(call, "tile coordinates must be bound outside loops and conditionals"));
        }

        let mut coordinates = Vec::new();
        for element in &pattern.elems {
            let syn::Pat::Ident(element) = element else {
                return Err(syn::Error::new_spanned(element, "tile coordinates require named bindings"));
            };
            let name = scope.validate_new_name(element, "tile coordinates", false)?.clone();
            scope.bindings.push(Binding::dimension(name.clone()));
            coordinates.push(name);
        }

        let axes = 0..coordinates.len();
        let rank = coordinates.len();

        Ok(quote! {
            if __kernel_coordinates.len() != #rank {
                return ::core::result::Result::Err(#core::TypeError::invalid(
                    "tile coordinate binding count must equal grid rank",
                ).into());
            }
            #(let #coordinates = __kernel_coordinates[#axes].clone();)*
        })
    }

    /// Generates a staged local or a view. Static bounds, tile shapes, and padding are evaluated once when the view is
    /// declared. Accesses still use the original reference so that subsequent writes remain visible.
    fn generate_local(&self, local: &syn::Local, scope: &mut Scope) -> syn::Result<TokenStream> {
        let Some(initializer) = &local.init else {
            return Err(syn::Error::new_spanned(local, "kernel locals require an initializer"));
        };

        if initializer.diverge.is_some() {
            return Err(syn::Error::new_spanned(local, "kernel `let else` is unsupported"));
        }

        let (pattern, is_dimension) = match &local.pat {
            syn::Pat::Ident(pattern) => (pattern, false),
            syn::Pat::Type(syn::PatType { pat: pattern, ty, .. })
                if let syn::Pat::Ident(pattern) = pattern.as_ref() =>
            {
                if !KernelParser::is_marker(ty, "Dimension") {
                    return Err(syn::Error::new_spanned(ty, "kernel locals only accept the type `Dimension`"));
                }
                (pattern, true)
            }
            syn::Pat::Tuple(tuple) if local.attrs.is_empty() => {
                return self.generate_tuple_local(tuple, &initializer.expr, scope);
            }
            _ if !local.attrs.is_empty() => {
                return Err(syn::Error::new_spanned(
                    &local.pat,
                    "`#[specialize]` requires a named local initialized by an `if` expression",
                ));
            }
            _ => return Err(syn::Error::new_spanned(&local.pat, "unsupported kernel local pattern")),
        };

        if local.attrs.is_empty()
            && !is_dimension
            && let syn::Expr::MethodCall(call) = unparen(&initializer.expr)
            && (call.method == "pad" || call.method == "tiles" || is_view(&initializer.expr))
        {
            return self.declare_view(pattern, &initializer.expr, scope);
        }

        let name = scope.validate_new_name(pattern, "locals", true)?.clone();
        let value = if !local.attrs.is_empty() {
            let syn::Expr::If(condition) = unparen(&initializer.expr) else {
                return Err(syn::Error::new_spanned(
                    &initializer.expr,
                    "`#[specialize]` requires a named local initialized by an `if` expression",
                ));
            };
            let result = if is_dimension { Self::generate_dimension } else { Self::generate_static_output };
            self.generate_specialized_condition(condition, scope, Some(result))?
        } else if is_dimension {
            self.generate_dimension(&initializer.expr, scope)?
        } else {
            self.generate_value(&initializer.expr, scope)?
        };

        scope.bindings.push(Binding {
            declared_dimension: is_dimension,
            kind: value.kind,
            ..Binding::local(name, pattern.mutability.is_some())
        });

        Ok(quote!(let #pattern = #value;))
    }

    /// Generates the lowering of an assignment of the provided `value` to the binding named by `target`.
    fn generate_assignment(
        &self,
        target: &syn::Expr,
        value: &syn::Expr,
        scope: &mut Scope,
    ) -> syn::Result<TokenStream> {
        if let syn::Expr::Tuple(tuple) = unparen(target) {
            return self.generate_tuple_assignment(tuple, value, scope);
        }

        let index = scope.assignment_index(target)?;
        let value = if scope.bindings[index].declared_dimension {
            self.generate_dimension(value, scope)?
        } else if index < scope.static_boundary {
            self.generate_static_output(value, scope)?
        } else {
            self.generate_value(value, scope)?
        };

        scope.bindings[index].assigned = true;
        scope.bindings[index].kind = value.kind;

        let name = &scope.bindings[index].name;
        Ok(quote!(#name = #value;))
    }

    /// Generates the lowering of a kernel body expression into the staged value that it computes, under a provenance
    /// scope that records the source location of the expression.
    fn generate_value(&self, expression: &syn::Expr, scope: &Scope) -> syn::Result<GeneratedValue> {
        let value = self.generate_unscoped_value(expression, scope)?;
        let tokens = self.generate_scoped_value(expression.span(), value.tokens, scope);
        Ok(GeneratedValue { tokens, kind: value.kind })
    }

    /// Generates the lowering of a kernel body expression without the provenance scope that
    /// [`KernelCodeGenerator::generate_value`] adds. The supported expressions are bindings, parenthesized expressions,
    /// value-producing `if` expressions, capability calls (e.g., `load`, `store`, `dot`, `exp`, and tile view loads),
    /// helper calls (e.g., `zeros::<T>(shape)` and `select(mask, on_true, on_false)`), arithmetic, logic, comparisons,
    /// negation, casts, and literals.
    fn generate_unscoped_value(&self, expression: &syn::Expr, scope: &Scope) -> syn::Result<GeneratedValue> {
        self.generate_expression(expression, scope, false)
    }

    /// Propagates a declared dimension through arithmetic and branch results. Other subexpressions, including the
    /// arguments of a helper returning a dimension, still determine their own types.
    fn generate_expression(
        &self,
        expression: &syn::Expr,
        scope: &Scope,
        dimension: bool,
    ) -> syn::Result<GeneratedValue> {
        let core = &self.core;
        let tokens = match unparen(expression) {
            syn::Expr::Path(path)
                if path.qself.is_none()
                    && let Some(name) = path.path.get_ident() =>
            {
                if is_reserved(name) {
                    return Err(syn::Error::new_spanned(name, "kernel bodies cannot use reserved `__kernel_` names"));
                }

                if scope.tile(name).is_some() {
                    return Err(syn::Error::new_spanned(name, "tile views require a load or store"));
                }

                if scope.view(name).is_some() {
                    return Err(syn::Error::new_spanned(name, VIEW_ACCESSES_ERROR));
                }

                if scope.static_indices.iter().any(|index| same_name(index, name)) {
                    return Err(syn::Error::new_spanned(
                        name,
                        "use `scalar::<T>(index)` to materialize an unrolled kernel index as an array",
                    ));
                }

                let binding = scope.read_binding(name)?;
                return Ok(GeneratedValue { tokens: quote!(#name.clone()), kind: binding.kind });
            }
            syn::Expr::If(condition) if !condition.attrs.is_empty() => {
                return Err(syn::Error::new_spanned(
                    &condition.attrs[0],
                    "place `#[specialize]` on the `let` binding of a value-producing `if`",
                ));
            }
            syn::Expr::If(condition) => {
                let result = if dimension { Self::generate_dimension } else { Self::generate_value };
                return self.generate_value_condition(condition, scope, result);
            }
            syn::Expr::MethodCall(call) => return self.generate_method_call(call, scope, dimension),
            syn::Expr::Call(call) => return self.generate_call(call, scope, CallResults::Single),
            syn::Expr::Binary(binary) => match binary.op {
                syn::BinOp::Eq(_)
                | syn::BinOp::Ne(_)
                | syn::BinOp::Lt(_)
                | syn::BinOp::Le(_)
                | syn::BinOp::Gt(_)
                | syn::BinOp::Ge(_) => self.generate_comparison(binary, scope)?,
                _ => return self.generate_arithmetic(binary, scope, dimension),
            },
            syn::Expr::Unary(unary) => self.generate_unary(unary, scope)?,
            syn::Expr::Cast(cast) => self.generate_cast(cast, scope)?,
            syn::Expr::Lit(literal) if is_scalar_literal(expression) => quote! {
                __kernel_context.lift(#core::ArrayIrValue::Array(#core::Array::scalar(#literal)?))?
            },
            syn::Expr::Loop(_) => {
                return Err(syn::Error::new_spanned(expression, "kernel loops require a bounded half-open range"));
            }
            syn::Expr::While(_) => {
                return Err(syn::Error::new_spanned(expression, "kernel `while` loops must be statements"));
            }
            syn::Expr::Break(_) | syn::Expr::Continue(_) | syn::Expr::Return(_) => {
                return Err(syn::Error::new_spanned(
                    expression,
                    "kernel control flow does not support `break`, `continue`, or `return`",
                ));
            }
            _ => return Err(syn::Error::new_spanned(expression, "unsupported kernel expression")),
        };

        Ok(GeneratedValue { tokens, kind: ValueKind::ArrayOrDimension })
    }

    /// Generates an ordinary Rust call or one of the built-in functions recognized by its unqualified name (i.e.,
    /// `zeros::<T>(shape)`, `ones::<T>(shape)`, `full(shape, literal)`, `scalar::<T>(size)`, `iota::<T>(extent)`,
    /// `iota_nd::<T>(shape, axis)`, `scratch::<T>(shape)`, `scratch_aligned::<T>(shape, alignment)`,
    /// `concatenate([inputs], axis)`, and `select(mask, on_true, on_false)`). Shapes, extents, axes, and alignments
    /// are shape metadata, `T` is the element type, and `full` may also name its element type explicitly (e.g.,
    /// `full::<f32>(shape, 0.5)`) instead of taking it from its literal. `iota` counts along the only axis of a vector,
    /// `iota_nd` counts along the selected axis of a tile, and `scratch` uses the natural alignment of `T`.
    fn generate_call(&self, call: &syn::ExprCall, scope: &Scope, results: CallResults) -> syn::Result<GeneratedValue> {
        /// Helpers supported in kernel expressions, in lowering order.
        enum Helper {
            Zeros,
            Ones,
            Full,
            Scalar,
            Iota,
            IotaNd,
            Scratch,
            ScratchAligned,
            Concatenate,
            Select,
        }

        let Self { kernels, core, .. } = self;

        let syn::Expr::Path(syn::ExprPath { qself: None, path, .. }) = unparen(&call.func) else {
            return Err(syn::Error::new_spanned(call, "kernel helpers require a function path"));
        };

        let Some(segment) = path.segments.first().filter(|_| path.leading_colon.is_none() && path.segments.len() == 1)
        else {
            return self.generate_function(path, call, scope, results);
        };

        let name = &segment.ident.unraw();
        let (helper, arity) = match name.to_string().as_str() {
            "zeros" => (Helper::Zeros, 1),
            "ones" => (Helper::Ones, 1),
            "full" => (Helper::Full, 2),
            "scalar" => (Helper::Scalar, 1),
            "iota" => (Helper::Iota, 1),
            "iota_nd" => (Helper::IotaNd, 2),
            "scratch" => (Helper::Scratch, 1),
            "scratch_aligned" => (Helper::ScratchAligned, 2),
            "concatenate" => (Helper::Concatenate, 2),
            "select" => (Helper::Select, 3),
            _ => return self.generate_function(path, call, scope, results),
        };

        if matches!(results, CallResults::Tuple(_)) {
            return Err(syn::Error::new_spanned(name, format!("kernel `{name}` produces a single value")));
        }
        if call.args.len() != arity {
            let unit = if arity == 1 { "argument" } else { "arguments" };
            return Err(syn::Error::new_spanned(
                call,
                format!("kernel `{name}` takes {arity} {unit} but received {}", call.args.len()),
            ));
        }

        let accepts_element_type = !matches!(helper, Helper::Concatenate | Helper::Select);
        let element = match &segment.arguments {
            syn::PathArguments::None => None,
            arguments if !accepts_element_type => {
                return Err(syn::Error::new_spanned(
                    arguments,
                    format!("kernel `{name}` does not take an element type"),
                ));
            }
            syn::PathArguments::AngleBracketed(syn::AngleBracketedGenericArguments { args, .. })
                if args.len() == 1
                    && let Some(syn::GenericArgument::Type(element)) = args.first() =>
            {
                Some(unparen_type(element))
            }
            arguments => {
                return Err(syn::Error::new_spanned(arguments, format!("kernel `{name}` requires one element type")));
            }
        };

        if accepts_element_type && element.is_none() && !matches!(helper, Helper::Full) {
            return Err(syn::Error::new_spanned(call, format!("kernel `{name}` requires one explicit element type")));
        }

        let mut kind = ValueKind::ArrayOrDimension;
        let tokens = match helper {
            Helper::Zeros | Helper::Ones => {
                let shape = self.generate_shape(&call.args[0], Some(scope))?;
                quote!(#kernels::KernelContextExtension::#name::<#element>(&__kernel_context, #shape)?)
            }
            Helper::Full => {
                let shape = self.generate_shape(&call.args[0], Some(scope))?;
                let value = &call.args[1];

                if !is_scalar_literal(value) {
                    return Err(syn::Error::new_spanned(value, "kernel fill values require a scalar literal"));
                }

                match element {
                    None => quote!(#kernels::KernelContextExtension::full(&__kernel_context, #shape, #value)?),
                    Some(element) => {
                        let value = if scalar_type_name(element).is_some_and(|name| {
                            ELEMENT_TYPES.iter().any(|(_, rust, primitive)| *primitive && name == rust)
                        }) {
                            quote!(#value)
                        } else {
                            self.generate_converted_scalar(&quote!(#element), value)
                        };
                        quote! {
                            #kernels::KernelContextExtension::full::<#element>(&__kernel_context, #shape, #value)?
                        }
                    }
                }
            }
            Helper::Scalar => {
                if let Some(element @ syn::Type::Infer(_)) = element {
                    return Err(syn::Error::new_spanned(element, "kernel `scalar` requires one explicit element type"));
                }
                let value = self.generate_size(&call.args[0], Some(scope))?;
                quote!(#kernels::KernelContextExtension::scalar::<#element>(&__kernel_context, #value)?)
            }
            Helper::Iota => {
                let extent = self.generate_size(&call.args[0], Some(scope))?;
                quote!(#kernels::KernelContextExtension::iota::<#element>(&__kernel_context, [#extent], 0)?)
            }
            Helper::IotaNd => {
                let shape = self.generate_shape(&call.args[0], Some(scope))?;
                let axis = self.generate_size(&call.args[1], Some(scope))?;
                quote!(#kernels::KernelContextExtension::iota::<#element>(&__kernel_context, #shape, #axis)?)
            }
            Helper::Scratch | Helper::ScratchAligned => {
                let index = self.next_scratch.get();
                self.next_scratch.set(index + 1);
                kind = ValueKind::Scratch(index);
                let shape = self.generate_shape(&call.args[0], Some(scope))?;
                let alignment = match call.args.get(1) {
                    Some(alignment) => self.generate_size(alignment, Some(scope))?,
                    None => quote!(::core::mem::align_of::<#element>()),
                };
                quote! {
                    #kernels::KernelContextExtension::scratch::<#element>(
                        &__kernel_context, #shape, #alignment
                    )?
                }
            }
            Helper::Concatenate => {
                let syn::Expr::Array(inputs) = unparen(&call.args[0]) else {
                    return Err(syn::Error::new_spanned(
                        &call.args[0],
                        "kernel `concatenate` requires an explicit array of inputs",
                    ));
                };

                if inputs.elems.is_empty() {
                    return Err(syn::Error::new_spanned(inputs, "kernel `concatenate` requires at least one input"));
                }

                let values = inputs
                    .elems
                    .iter()
                    .map(|input| self.generate_value(input, scope))
                    .collect::<syn::Result<Vec<_>>>()?;
                let axis = self.generate_size(&call.args[1], Some(scope))?;

                // Kernel concatenation has a static result extent and validates the axis even for a single input. The
                // mixed array IR capability computes an extent and skips a singleton concatenation.
                quote!({
                    let __kernel_inputs = ::std::vec![#(#values),*];
                    let __kernel_first_type = #core::Typed::r#type(&__kernel_inputs[0usize]);

                    let #core::ArrayIrType::Array(__kernel_array_type) = __kernel_first_type.as_ref() else {
                        return ::core::result::Result::Err(#core::TypeError::invalid(
                            "kernel `concatenate` requires array inputs",
                        ).into());
                    };

                    __kernel_context.bind(
                        #core::ArrayOperation::Concatenate(#core::ConcatenateOperation::<#core::ArrayType>::new(
                            #axis,
                            __kernel_array_type.rank(),
                        )?),
                        ::std::vec![],
                        &__kernel_inputs,
                    )?.remove(0)
                })
            }
            Helper::Select => {
                // The predicate is bound before the value inputs, because a value input that is not a literal is
                // lowered before the literals that take its type, and the predicate must still be evaluated first.
                let mask = self.generate_value(&call.args[0], scope)?;
                let on_true = self.generate_value(&call.args[1], scope)?;
                let on_false = self.generate_value(&call.args[2], scope)?;
                let selection = self.generate_inputs(
                    [(&call.args[1], on_true), (&call.args[2], on_false)],
                    scope,
                    |[on_true, on_false]| {
                        quote!(<_ as #core::Select>::select(&__kernel_predicate, &(#on_true), &(#on_false))?)
                    },
                );
                quote!({
                    let __kernel_predicate = #mask;
                    #selection
                })
            }
        };
        Ok(GeneratedValue { tokens, kind })
    }

    /// Generates the lowering of `left op right`, where `op` is one of `+`, `-`, `*`, `/`, `%`, `&`, `|`, `^`, `<<`,
    /// and `>>`, into the corresponding elementwise array operation or checked dimension operation when an input is a
    /// first-class `Dimension`. `&&` and `||` are rejected, because both inputs of a staged predicate are always
    /// evaluated.
    fn generate_arithmetic(
        &self,
        binary: &syn::ExprBinary,
        scope: &Scope,
        dimension: bool,
    ) -> syn::Result<GeneratedValue> {
        let function = match binary.op {
            syn::BinOp::Add(_) => ("add", BinaryFunction::ArrayOrDimension("Add")),
            syn::BinOp::Sub(_) => ("sub", BinaryFunction::ArrayOrDimension("Sub")),
            syn::BinOp::Mul(_) => ("mul", BinaryFunction::ArrayOrDimension("Mul")),
            syn::BinOp::Div(_) => ("div", BinaryFunction::ArrayOrDimension("Div")),
            syn::BinOp::Rem(_) => ("rem", BinaryFunction::ArrayOrDimension("Rem")),
            syn::BinOp::BitAnd(_) => ("and", BinaryFunction::Array("And")),
            syn::BinOp::BitOr(_) => ("or", BinaryFunction::Array("Or")),
            syn::BinOp::BitXor(_) => ("xor", BinaryFunction::Array("Xor")),
            syn::BinOp::Shl(_) => ("shift_left", BinaryFunction::Array("Shift")),
            syn::BinOp::Shr(_) => ("shift_right", BinaryFunction::Array("Shift")),
            syn::BinOp::And(_) => {
                return Err(syn::Error::new_spanned(
                    binary.op,
                    "use `&` instead of `&&`, because kernel predicates are staged values",
                ));
            }
            syn::BinOp::Or(_) => {
                return Err(syn::Error::new_spanned(
                    binary.op,
                    "use `|` instead of `||`, because kernel predicates are staged values",
                ));
            }
            _ => return Err(syn::Error::new_spanned(binary.op, "unsupported kernel arithmetic operator")),
        };
        self.generate_binary(function, &binary.left, &binary.right, scope, dimension)
    }

    /// Lowers a binary operator or math function. Grid and tile coordinates use checked dimension operations with other
    /// dimensions or static expressions. All other inputs use the corresponding elementwise array operation.
    fn generate_binary(
        &self,
        (method, binary): (&str, BinaryFunction),
        left: &syn::Expr,
        right: &syn::Expr,
        scope: &Scope,
        dimension: bool,
    ) -> syn::Result<GeneratedValue> {
        // A declared dimension fixes both inputs. Otherwise, a static expression becomes a constant dimension only if
        // the other input is a dimension.
        let generate_static = |input: &syn::Expr, other: ValueKind| match (binary, other) {
            (BinaryFunction::ArrayOrDimension(_), ValueKind::Dimension) => self.generate_dimension(input, scope),
            _ => self.generate_value(input, scope),
        };

        let (left_value, right_value) = if dimension && matches!(binary, BinaryFunction::ArrayOrDimension(_)) {
            (self.generate_dimension(left, scope)?, self.generate_dimension(right, scope)?)
        } else if scope.static_dependency(right).is_some() {
            let left_value = self.generate_value(left, scope)?;
            let right_value = generate_static(right, left_value.kind)?;
            (left_value, right_value)
        } else if scope.static_dependency(left).is_some() {
            let right_value = self.generate_value(right, scope)?;
            (generate_static(left, right_value.kind)?, right_value)
        } else {
            (self.generate_value(left, scope)?, self.generate_value(right, scope)?)
        };

        let core = &self.core;
        let kinds = (left_value.kind, right_value.kind);
        let (capability, dimension) = match binary {
            BinaryFunction::Array(name) => (name, false),
            BinaryFunction::ArrayOrDimension(name) => (name, kinds == (ValueKind::Dimension, ValueKind::Dimension)),
            BinaryFunction::Pow if kinds == (ValueKind::Dimension, ValueKind::Dimension) => {
                // Bind the array operation directly so that it reports the usual type error.
                let tokens = quote! {
                    __kernel_context.bind(
                        #core::ArrayOperation::Pow(#core::PowOperation::new()),
                        ::std::vec![],
                        &[#left_value, #right_value],
                    )?.remove(0)
                };
                return Ok(GeneratedValue { tokens, kind: ValueKind::ArrayOrDimension });
            }
            BinaryFunction::Pow => ("Pow", false),
        };
        let function = format_ident!("{method}");
        // The core root exports the scalar type as `Complex`.
        let capability = if capability == "Complex" {
            quote!(operations::Complex)
        } else {
            format_ident!("{capability}").to_token_stream()
        };

        let generate =
            |[left, right]: [TokenStream; 2]| quote!(<_ as #core::#capability>::#function(&(#left), &(#right))?);

        if dimension {
            let tokens = generate([left_value.tokens, right_value.tokens]);
            return Ok(GeneratedValue { tokens, kind: ValueKind::Dimension });
        }

        let tokens = self.generate_inputs([(left, left_value), (right, right_value)], scope, generate);

        Ok(GeneratedValue { tokens, kind: ValueKind::ArrayOrDimension })
    }

    /// Generates the lowering of an expression that must produce a dimension. A static expression is lifted directly as
    /// a `DimensionValue` constant rather than a rank-0 array. The staged code checks the type of a value whose kind is
    /// unknown, such as the result of a Rust helper.
    fn generate_dimension(&self, expression: &syn::Expr, scope: &Scope) -> syn::Result<GeneratedValue> {
        let Self { kernels, core, .. } = self;
        let tokens = if scope.static_dependency(expression).is_some() {
            let constant = self.generate_static_dimension(expression, scope)?;
            quote! {
                __kernel_context.lift(#core::ArrayIrValue::Dimension(
                    #core::DimensionValue::constant(#constant)?,
                ))?
            }
        } else {
            let value = self.generate_expression(expression, scope, true)?;
            match value.kind {
                ValueKind::Dimension => value.tokens,
                ValueKind::ArrayOrDimension | ValueKind::Unknown => {
                    quote!(#kernels::__private::kernel_dimension_input(&__kernel_context, #value)?.into_value())
                }
                ValueKind::Parameter(_) | ValueKind::Scratch(_) | ValueKind::Token => {
                    return Err(syn::Error::new_spanned(expression, "expected a kernel dimension"));
                }
            }
        };
        let tokens = self.generate_scoped_value(expression.span(), tokens, scope);
        Ok(GeneratedValue { tokens, kind: ValueKind::Dimension })
    }

    /// Generates one index of a tile access. A static index that fits a dimension can let a backend prove that the tile
    /// is complete.
    fn generate_tile_index(&self, expression: &syn::Expr, scope: &Scope) -> syn::Result<GeneratedValue> {
        // Keep a `U64` index beyond the signed dimension range as a scalar. A masked access can then clamp the index
        // before conversion and return padding on a load or skip the write on a store.
        if let Some(literal) = integer_literal(expression)
            && literal.suffix() == "u64"
            && literal.base10_parse::<i64>().is_err()
        {
            return self.generate_value(expression, scope);
        }

        // Arithmetic on literals alone is array arithmetic, which can wrap in the element type of its literals (e.g.,
        // `200u8 + 100u8`). Converting it to dimension arithmetic could select a different tile.
        if integer_literal(expression).is_some()
            || scope.static_dependency(expression) == Some(StaticDependency::Metadata)
        {
            return self.generate_dimension(expression, scope);
        }
        self.generate_value(expression, scope)
    }

    /// Generates the lowering of `left op right`, where `op` is one of `==`, `!=`, `<`, `<=`, `>`, and `>=`, into a
    /// comparison through the `Compare` capability. A dimension compared with a static expression on either side
    /// uses `compare_dimension` with a constant. Kernel initialization recognizes first step predicates in this form
    /// (e.g., `k == 0`).
    fn generate_comparison(&self, binary: &syn::ExprBinary, scope: &Scope) -> syn::Result<TokenStream> {
        let Self { kernels, core, .. } = self;

        let (direction, mirrored) = match binary.op {
            syn::BinOp::Eq(_) => ("Equal", "Equal"),
            syn::BinOp::Ne(_) => ("NotEqual", "NotEqual"),
            syn::BinOp::Lt(_) => ("LessThan", "GreaterThan"),
            syn::BinOp::Le(_) => ("LessThanOrEqual", "GreaterThanOrEqual"),
            syn::BinOp::Gt(_) => ("GreaterThan", "LessThan"),
            syn::BinOp::Ge(_) => ("GreaterThanOrEqual", "LessThanOrEqual"),
            _ => return Err(syn::Error::new_spanned(binary.op, "unsupported kernel comparison operator")),
        };

        let compare_dimension = |value: GeneratedValue, direction: &str, expression: &syn::Expr| {
            let direction = format_ident!("{}", direction);
            let constant = self.generate_static_dimension(expression, scope)?;
            Ok(quote! {
                #kernels::KernelContextExtension::compare_dimension(
                    &__kernel_context,
                    &(#value),
                    #core::ComparisonDirection::#direction,
                    #constant,
                )?
            })
        };

        let (left, right) = if scope.static_dependency(&binary.left).is_some() {
            let right = self.generate_value(&binary.right, scope)?;
            if right.kind == ValueKind::Dimension {
                return compare_dimension(right, mirrored, &binary.left);
            }
            (self.generate_value(&binary.left, scope)?, right)
        } else {
            let left = self.generate_value(&binary.left, scope)?;
            if left.kind == ValueKind::Dimension && scope.static_dependency(&binary.right).is_some() {
                return compare_dimension(left, direction, &binary.right);
            }
            (left, self.generate_value(&binary.right, scope)?)
        };

        let direction = format_ident!("{}", direction);

        Ok(self.generate_inputs([(&binary.left, left), (&binary.right, right)], scope, |[left, right]| {
            quote! {
                <_ as #core::Compare>::compare(
                    &(#left),
                    &(#right),
                    #core::ComparisonDirection::#direction,
                )?
            }
        }))
    }

    /// Generates the lowering of `-value` and `!value` into elementwise negation and logical negation.
    fn generate_unary(&self, unary: &syn::ExprUnary, scope: &Scope) -> syn::Result<TokenStream> {
        let core = &self.core;

        // Keep the sign on a signed integer literal. Its magnitude alone can exceed the type's maximum (e.g., `128i8`
        // in `-128i8`). Unsigned negation still uses the staged wrapping operation.
        if let syn::UnOp::Neg(_) = unary.op
            && let syn::Expr::Lit(syn::ExprLit { lit: syn::Lit::Int(integer), .. }) = unparen(&unary.expr)
            && matches!(integer.suffix(), "" | "i8" | "i16" | "i32" | "i64")
        {
            return Ok(quote! {
                __kernel_context.lift(#core::ArrayIrValue::Array(#core::Array::scalar(-#integer)?))?
            });
        }

        let function = match unary.op {
            syn::UnOp::Neg(_) => quote!(<_ as #core::Neg>::neg),
            syn::UnOp::Not(_) => quote!(<_ as #core::Not>::not),
            _ => return Err(syn::Error::new_spanned(unary.op, "unsupported kernel unary operator")),
        };

        let value = self.generate_value(&unary.expr, scope)?;

        Ok(quote!(#function(&(#value))?))
    }

    /// Generates the lowering of `value as T`, where `T` is a scalar element type, into an element type conversion
    /// through the `ConvertElementType` capability. When `value` is a first-class `Dimension`, it is first converted
    /// into a signed 64-bit scalar array through `DimensionToScalar`, and `usize` is also accepted. An unsuffixed
    /// literal is lowered as a constant of `T` through `KernelFill::into_scalar`.
    fn generate_cast(&self, cast: &syn::ExprCast, scope: &Scope) -> syn::Result<TokenStream> {
        let core = &self.core;
        let value = self.generate_value(&cast.expr, scope)?;
        let element = scalar_type_name(&cast.ty);

        let target = if let Some(name) = &element {
            ELEMENT_TYPES.iter().find(|(_, rust, _)| name == rust).map(|(data_type, _, _)| *data_type)
        } else if let syn::Type::Path(syn::TypePath { qself: None, path, .. }) = unparen_type(&cast.ty)
            && let Some(segment) = path.segments.last()
            && segment.ident == "Complex"
            && let syn::PathArguments::AngleBracketed(arguments) = &segment.arguments
            && arguments.args.len() == 1
            && let Some(syn::GenericArgument::Type(component)) = arguments.args.first()
        {
            match scalar_type_name(component) {
                Some(name) if name == "f32" => Some("C64"),
                Some(name) if name == "f64" => Some("C128"),
                _ => None,
            }
        } else {
            None
        };

        let generic = self
            .generics
            .type_params()
            .find(|parameter| element.as_ref().is_some_and(|name| same_name(&parameter.ident, name)));
        let data_type = if let Some(parameter) = generic {
            let name = &parameter.ident;
            quote!(<#name as #core::ArrayElement>::data_type())
        } else if value.kind == ValueKind::Dimension && element.is_some_and(|name| name == "usize") {
            quote!(if ::core::primitive::usize::BITS == 64 {
                #core::DataType::U64
            } else {
                #core::DataType::U32
            })
        } else {
            let Some(data_type) = target else {
                return Err(syn::Error::new_spanned(&cast.ty, "kernel casts require a Rust scalar element type"));
            };
            let variant = format_ident!("{data_type}");
            quote!(#core::DataType::#variant)
        };

        if unsuffixed_literal(&cast.expr).is_some() {
            let scalar = self.generate_scalar(&cast.expr, &data_type);
            return Ok(quote!(__kernel_context.lift(#core::ArrayIrValue::Array(#scalar))?));
        }

        let value = if value.kind == ValueKind::Dimension {
            let scalar = quote!(<_ as #core::DimensionToScalar>::to_scalar(&(#value))?);
            if target == Some("I64") {
                return Ok(scalar);
            }
            if generic.is_some() {
                // Preserve the concrete `as i64` lowering when specialization chooses the coordinate's scalar type.
                return Ok(quote!({
                    let __kernel_scalar = #scalar;
                    if #data_type == #core::DataType::I64 {
                        __kernel_scalar
                    } else {
                        #core::ConvertElementType::convert_element_type(&__kernel_scalar, #data_type)?
                    }
                }));
            }
            scalar
        } else {
            value.tokens
        };

        Ok(quote! {
            #core::ConvertElementType::convert_element_type(
                &(#value),
                #data_type,
            )?
        })
    }

    /// Generates an expression that converts a scalar literal `literal` into a host value of `#element` via
    /// `Array::scalar` and `Array::converted_to`, for non-primitive element types such as `bf16`, `f16`, and `f8*`.
    fn generate_converted_scalar(&self, element: &TokenStream, literal: &syn::Expr) -> TokenStream {
        let core = &self.core;
        let data_type = quote!(<#element as #core::ArrayElement>::data_type());
        let scalar = self.generate_scalar(literal, &data_type);
        quote!(#scalar.converted_to(#data_type)?.elements::<#element>()?.remove(0))
    }

    /// Generates a rank-0 host array for `literal`. For an unsuffixed numeric literal, `KernelFill::into_scalar`
    /// converts its spelling directly to `data_type`, using the same rounding as an input or a masked fill. Every other
    /// literal keeps its own type.
    fn generate_scalar(&self, literal: &syn::Expr, data_type: &TokenStream) -> TokenStream {
        let Self { kernels, core, .. } = self;
        match unsuffixed_literal(literal) {
            Some((kind, spelling)) => {
                let kind = format_ident!("{kind}");
                quote! {
                    #kernels::KernelFill::into_scalar(
                        #kernels::__private::ScalarLiteral::#kind(#spelling),
                        #data_type,
                    )?
                }
            }
            None => quote!(#core::Array::scalar(#literal)?),
        }
    }

    /// Passes the lowered inputs to `generate` in source order. An unsuffixed numeric literal next to a non-literal
    /// input takes its element type and memory placement from the first such input. Bind that input exactly once before
    /// generating the literals, so that effectful inputs keep their relative evaluation order. Passing each literal by
    /// its spelling avoids rounding through `f64` or restricting an integer to the range of `i32`.
    fn generate_inputs<const N: usize>(
        &self,
        inputs: [(&syn::Expr, GeneratedValue); N],
        scope: &Scope,
        generate: impl FnOnce([TokenStream; N]) -> TokenStream,
    ) -> TokenStream {
        let Self { kernels, core, .. } = self;

        let typed = inputs.iter().position(|(expression, _)| !is_scalar_literal(expression));
        let Some(typed) = typed.filter(|_| inputs.iter().any(|(input, _)| unsuffixed_literal(input).is_some())) else {
            return generate(inputs.map(|(_, value)| value.tokens));
        };

        let mut inputs = inputs;
        let (_, typed) = &mut inputs[typed];
        let value = std::mem::replace(&mut typed.tokens, quote!(__kernel_input));

        let inputs = inputs.map(|(expression, value)| {
            let Some((kind, spelling)) = unsuffixed_literal(expression) else {
                return value.tokens;
            };
            let kind = format_ident!("{kind}");
            let value = quote! {
                __kernel_context.lift(#core::ArrayIrValue::Array(
                    #kernels::__private::ScalarLiteral::#kind(#spelling).into_scalar_for_type(&__kernel_input_type)?
                ))?
            };
            self.generate_scoped_value(expression.span(), value, scope)
        });

        let operation = generate(inputs);

        quote!({
            let __kernel_input = #value;
            let __kernel_input_type = #core::Typed::r#type(&__kernel_input).into_owned();
            #operation
        })
    }

    /// Stages `value` under the provenance scope of its source expression, including when the surrounding operation
    /// determines the type of a literal.
    fn generate_scoped_value(&self, span: Span, value: TokenStream, scope: &Scope) -> TokenStream {
        let core = &self.core;
        let provenance = self.generate_provenance_scope(span, scope);
        quote! {
            __kernel_context.invoke_with_provenance_scope(
                #provenance,
                || ::core::result::Result::Ok::<_, #core::ProgramError>(#value),
            )?
        }
    }

    /// Generates the construction of the provenance scope that records the source location at `span`. Only the location
    /// macros carry `span`, so that the rest of the generated code keeps call-site spans, which keeps lints that target
    /// user code from firing on generated code.
    fn generate_provenance_scope(&self, span: Span, scope: &Scope) -> TokenStream {
        // Every staged expression calls `invoke_with_provenance_scope`. An inline helper's generic context already has
        // the trait bound. Definitions and nested regions call the method on a concrete context.
        if self.inline.is_none() || scope.captures.is_some() {
            scope.needs_context_import.set(true);
        }

        let core = &self.core;
        let location =
            quote_spanned!(span=> ::core::concat!(::core::file!(), ":", ::core::line!(), ":", ::core::column!()));

        quote!(#core::ProvenanceScope::new(#location))
    }
}

/// Parses a [`kernel`](crate::kernel) attribute and its function before lowering the body. Independent errors are
/// reported together so the author can correct several annotations in one compilation.
struct KernelParser {
    /// Kernel namespace used by the callable and definition.
    kernels: syn::Path,

    /// Whether the function stages array operations directly in its caller's trace.
    inline: bool,

    /// Complete paths listed in `inline(...)`.
    inline_helpers: Vec<InlineHelper>,

    /// The `batch` option and its argument names, in packing order.
    batch: Option<(syn::Path, Vec<syn::Ident>)>,

    /// Explicit operation family for the kernel definition or inline helper, if provided.
    extension: Option<syn::Path>,

    /// Optional constraint on the shapes of the arguments.
    requirement: Option<syn::Expr>,

    /// Explicit grid axes, in declaration order.
    grid: Option<Vec<GridAxis>>,

    /// Errors collected before checking relationships between the grid and the parameters.
    errors: Vec<syn::Error>,
}

impl KernelParser {
    /// Creates a new [`KernelParser`] from the arguments of the [`kernel`](crate::kernel) attribute. The `crate`
    /// argument selects the kernel namespace (defaulting to `::ryft::kernels`), and `inline` selects helper generation.
    /// Both modes support `inline(...)` and an explicit operation family in `extension`. For a launch,
    /// `batch(...)` selects read-only arguments, `requires` sets a shape constraint and `grid(...)` declares the grid
    /// axes. Each [`GridAxis`] has a unique name and is written as `name = extent`, `name = parallel(extent)`, or
    /// `name = sequential(extent)`, where [`GridExtent`] describes the allowed extents. Argument errors are collected
    /// for [`Self::extract_code_generator`] to report alongside errors in the function.
    fn new(attributes: TokenStream) -> Self {
        let mut kernels = Attribute::<syn::Path>::new(CRATE_ARGUMENT);
        let mut inline = Attribute::<bool>::new(INLINE_ARGUMENT);
        let mut inline_helpers = None;
        let mut batch = None;
        let mut extension = None;
        let mut requirement = Attribute::<syn::Expr>::new(REQUIRES_ARGUMENT);
        let mut grid = None::<Vec<GridAxis>>;
        let parser = syn::meta::parser(|meta| match &meta.path {
            path if path == &CRATE_ARGUMENT => kernels.set(&meta),
            // A list names the helpers that this function calls. The bare argument makes the function itself a helper.
            path if path == &INLINE_ARGUMENT && meta.input.peek(syn::token::Paren) => {
                if inline_helpers.is_some() {
                    return Err(syn::Error::new_spanned(path, "duplicate ryft attribute `inline(...)`"));
                }

                inline_helpers = Some(InlineHelper::parse(&meta)?);

                Ok(())
            }
            path if path == &INLINE_ARGUMENT => inline.set(&meta),
            path if path == &BATCH_ARGUMENT => {
                if batch.is_some() {
                    return Err(syn::Error::new_spanned(path, "duplicate ryft attribute `batch`"));
                }

                if !meta.input.peek(syn::token::Paren) {
                    return Err(syn::Error::new_spanned(path, "expected `batch(name, ...)`"));
                }

                let content;
                syn::parenthesized!(content in meta.input);

                let names = content
                    .parse_terminated(|input| input.parse::<syn::Ident>(), syn::Token![,])
                    .map_err(|error| syn::Error::new(error.span(), "kernel `batch` requires argument names"))?;
                if names.is_empty() {
                    return Err(syn::Error::new_spanned(path, "kernel `batch` requires at least one argument"));
                }

                batch = Some((path.clone(), names.into_iter().collect()));

                Ok(())
            }
            path if path == &EXTENSION_ARGUMENT => {
                if extension.is_some() {
                    return Err(syn::Error::new_spanned(path, "duplicate ryft attribute `extension`"));
                }

                extension = Some(meta.value()?.parse::<syn::Path>().map_err(|error| {
                    syn::Error::new(error.span(), "kernel `extension` requires an operation family type path")
                })?);

                Ok(())
            }
            path if path == &REQUIRES_ARGUMENT => requirement.set(&meta),
            path if path == &GRID_ARGUMENT => {
                if grid.is_some() {
                    return Err(syn::Error::new_spanned(path, "duplicate ryft attribute `grid`"));
                }

                let mut axes = Vec::<GridAxis>::new();

                meta.parse_nested_meta(|axis| {
                    // Nested metadata accepts keywords, but each axis must also be a valid Rust binding.
                    let path = &axis.path;
                    let name = syn::parse2::<syn::Ident>(quote!(#path))
                        .map_err(|_| axis.error("kernel grid axes require a name"))?;

                    if is_reserved(&name) {
                        return Err(syn::Error::new_spanned(
                            &name,
                            "kernel grid axis names cannot use the reserved `__kernel_` prefix",
                        ));
                    }

                    if axes.iter().any(|existing| same_name(&existing.name, &name)) {
                        return Err(syn::Error::new_spanned(&name, "kernel grid axis names must be unique"));
                    }

                    let extent = axis.value()?.parse::<syn::Expr>()?;
                    let (execution, extent) = match unparen(&extent) {
                        syn::Expr::Call(call) if call.args.len() == 1 => match identifier(&call.func) {
                            Some(execution) if execution == "sequential" => (Some(true), call.args[0].clone()),
                            Some(execution) if execution == "parallel" => (Some(false), call.args[0].clone()),
                            _ => (None, extent),
                        },
                        _ => (None, extent),
                    };
                    let extent = GridExtent::parse(extent)?;
                    if let GridExtent::Cyclic(call) = &extent
                        && execution.is_some()
                    {
                        return Err(syn::Error::new_spanned(
                            call,
                            "kernel `cyclic` already specifies parallel workers and sequential rounds",
                        ));
                    }
                    if let GridExtent::Grouped(call) = &extent
                        && execution == Some(true)
                    {
                        return Err(syn::Error::new_spanned(call, "kernel `grouped` requires a parallel grid axis"));
                    }
                    axes.push(GridAxis { name, extent, sequential: execution.unwrap_or(false) });

                    Ok(())
                })?;

                grid = Some(axes);

                Ok(())
            }
            _ => Err(meta.error(format_args!(
                "unsupported `kernel` argument `{}` (expected `crate = \"...\"`, `inline`, `inline(...)`, \
                `batch(...)`, `extension = ...`, `requires = ...`, or `grid(...)`)",
                meta.path.to_compact_string(),
            ))),
        });

        let errors = parser.parse2(attributes).err().into_iter().collect();

        Self {
            kernels: kernels.get().unwrap_or_else(|| syn::parse_quote!(::ryft::kernels)),
            inline: inline.get().unwrap_or(false),
            inline_helpers: inline_helpers.unwrap_or_default(),
            batch,
            extension,
            requirement: requirement.get(),
            grid,
            errors,
        }
    }

    /// Adds an error with the specified message spanning the provided tokens.
    ///
    /// # Parameters
    ///
    ///   - `tokens`: Tokens that the error spans.
    ///   - `message`: Message describing the error.
    fn add_error<T: ToTokens, U: Display>(&mut self, tokens: T, message: U) {
        self.errors.push(syn::Error::new_spanned(tokens, message));
    }

    /// Drains the errors collected by this [`KernelParser`] and combines them in declaration order, preserving their
    /// individual spans. Returns [`None`] if no errors have been collected.
    fn combined_error(&mut self) -> Option<syn::Error> {
        self.errors.drain(..).reduce(|mut combined, error| {
            combined.combine(error);
            combined
        })
    }

    /// Extracts a [`KernelCodeGenerator`] once the signature, parameter annotations, and body syntax are valid.
    fn extract_code_generator(mut self, function: &syn::ItemFn) -> syn::Result<KernelCodeGenerator> {
        self.errors.extend(Self::validate_signature(&function.sig, self.inline).err());
        if self.inline {
            return self.extract_inline(function);
        }

        let parameters = self.extract_parameters(&function.sig);
        self.validate_generics(&function.sig, parameters.iter().map(|parameter| &parameter.name));
        self.errors.extend(Self::validate_body(function).err());

        // An invalid annotation can hide a result or a grid axis. Only check relationships between declarations once
        // all of them have been parsed, to avoid spurious errors about missing or incompatible parameters.
        if let Some(error) = self.combined_error() {
            return Err(error);
        }

        Self::validate_grid(self.grid.as_deref(), &parameters, &function.sig.generics)?;

        if let Some(peer) = parameters.iter().find(|parameter| parameter.peer.is_some()) {
            if let Some(parameter) = parameters.iter().find(|p| matches!(p.access, Access::Inout | Access::Prefetch)) {
                return Err(syn::Error::new_spanned(
                    &parameter.name,
                    "peer kernels do not accept `inout` or `prefetch` parameters",
                ));
            }
            if self.batch.is_some()
                || self.grid.iter().flatten().any(|axis| matches!(axis.extent, GridExtent::Symbolic(_)))
            {
                return Err(syn::Error::new_spanned(
                    &peer.name,
                    "peer bindings cannot be combined with `batch` or symbolic grid axes",
                ));
            }
        }

        let mut generator = KernelCodeGenerator::new(self.kernels, self.requirement, self.grid, parameters);

        generator.generics = function.sig.generics.clone();
        generator.inline_helpers = self.inline_helpers;
        generator.extension = self.extension;

        if let Some((path, names)) = self.batch {
            if generator.definition_only() {
                return Err(syn::Error::new_spanned(
                    path,
                    "kernel `batch` requires a portable kernel without `extension` or symbolic grid axes",
                ));
            }

            for name in names {
                let Some(parameter) = generator.parameters.iter().find(|parameter| same_name(&parameter.name, &name))
                else {
                    return Err(syn::Error::new_spanned(name, "unknown kernel batch argument"));
                };

                if !matches!(parameter.access, Access::Input | Access::Prefetch) {
                    return Err(syn::Error::new_spanned(name, "kernel `batch` only accepts `input` and `prefetch`"));
                }

                if generator.batch.contains(&parameter.name) {
                    return Err(syn::Error::new_spanned(name, "duplicate kernel batch argument"));
                }

                generator.batch.push(parameter.name.clone());
            }
        }

        Ok(generator)
    }

    /// Checks the common function qualifiers. Only inline helpers return values directly.
    fn validate_signature(signature: &syn::Signature, inline: bool) -> syn::Result<()> {
        if signature.asyncness.is_some()
            || !matches!(signature.safety, syn::Safety::Default)
            || signature.constness.is_some()
            || signature.abi.is_some()
            || signature.variadic.is_some()
            || (!inline && !matches!(signature.output, syn::ReturnType::Default))
        {
            let message = if inline {
                "inline kernel functions must be safe and synchronous"
            } else {
                "kernel functions must be safe, synchronous, and return through output parameters"
            };
            return Err(syn::Error::new_spanned(signature, message));
        }
        Ok(())
    }

    /// Accepts only kernel control flow attributes in a body. Other attributes cannot retain their meaning on staged
    /// expressions, and relative paths inside macros would resolve in the generated definition module.
    fn validate_body(function: &syn::ItemFn) -> syn::Result<()> {
        /// Visits nested syntax, including type arguments that lowering otherwise passes through to Rust.
        #[derive(Default)]
        struct BodyValidator {
            /// First unsupported construct encountered in the body.
            error: Option<syn::Error>,

            /// Whether the next attribute is a supported control flow directive.
            directive: bool,
        }

        impl<'ast> Visit<'ast> for BodyValidator {
            fn visit_attribute(&mut self, attribute: &'ast syn::Attribute) {
                if std::mem::take(&mut self.directive) {
                    if attribute.path().is_ident("pipeline") {
                        match PipelineArguments::parse(attribute) {
                            Ok(arguments) => {
                                self.visit_expr(&arguments.bound);
                                for option in arguments.window.iter().chain(&arguments.stages).chain(&arguments.results)
                                {
                                    self.visit_expr(option);
                                }
                            }
                            Err(error) => {
                                self.error.get_or_insert(error);
                            }
                        }
                    } else if matches!(attribute.meta, syn::Meta::List(_)) {
                        match attribute.parse_args::<syn::Expr>() {
                            Ok(expression) => self.visit_expr(&expression),
                            Err(_) => {
                                self.error.get_or_insert_with(|| {
                                    let message = if attribute.path().is_ident("unroll") {
                                        "kernel `#[unroll(...)]` requires one static factor"
                                    } else {
                                        "kernel `#[bound(...)]` requires one static extent"
                                    };
                                    syn::Error::new_spanned(attribute, message)
                                });
                            }
                        }
                    }
                    return;
                }

                self.error.get_or_insert_with(|| {
                    let message = if attribute.path().is_ident("specialize") {
                        "use a single `#[specialize]` on an `if` statement or a `let` initialized by an `if`"
                    } else if attribute.path().is_ident("unroll") {
                        "use a single `#[unroll]` or `#[unroll(...)]` on a `for` loop"
                    } else if attribute.path().is_ident("pipeline") {
                        "use a single `#[pipeline(...)]` on a tile `for` loop or a bounded `while` loop"
                    } else if attribute.path().is_ident("bound") {
                        "use a single `#[bound(...)]` on a `while` loop"
                    } else {
                        "kernel body attributes are unsupported"
                    };
                    syn::Error::new_spanned(attribute, message)
                });
            }

            fn visit_macro(&mut self, invocation: &'ast syn::Macro) {
                self.error
                    .get_or_insert_with(|| syn::Error::new_spanned(invocation, "kernel body macros are unsupported"));
            }

            fn visit_stmt(&mut self, statement: &'ast syn::Stmt) {
                if let syn::Stmt::Expr(syn::Expr::While(expression), _) = statement {
                    let mut bound = false;
                    let mut pipeline = false;
                    for attribute in &expression.attrs {
                        if !pipeline && is_directive(attribute, "pipeline") {
                            pipeline = true;
                            match PipelineArguments::parse_stages(attribute) {
                                Ok(stages) => self.visit_expr(&stages),
                                Err(error) => {
                                    self.error.get_or_insert(error);
                                }
                            }
                        } else {
                            self.directive = !bound && is_directive(attribute, "bound");
                            bound |= self.directive;
                            self.visit_attribute(attribute);
                        }
                    }
                    self.visit_expr(&expression.cond);
                    self.visit_block(&expression.body);
                    return;
                }

                self.directive = has_directive(statement);
                syn::visit::visit_stmt(self, statement);
            }
        }

        // `syn` places inner attributes of the function body alongside the outer attributes of the function.
        let mut validator = BodyValidator::default();
        for attribute in &function.attrs {
            if matches!(attribute.style, syn::AttrStyle::Inner(_)) {
                validator.visit_attribute(attribute);
            }
        }

        validator.visit_block(&function.block);

        match validator.error {
            Some(error) => Err(error),
            None => Ok(()),
        }
    }

    /// Extracts the parameters in declaration order, reporting each malformed parameter independently.
    fn extract_parameters(&mut self, signature: &syn::Signature) -> Vec<Parameter> {
        let mut parameters = Vec::<Parameter>::new();
        for argument in &signature.inputs {
            let syn::FnArg::Typed(argument) = argument else {
                self.add_error(argument, "kernel functions cannot take `self`");
                continue;
            };

            match Self::extract_parameter(argument, &signature.generics, &parameters) {
                Ok(parameter) => {
                    if parameters.iter().any(|existing| same_name(&existing.name, &parameter.name)) {
                        self.add_error(&parameter.name, "kernel parameter names must be unique");
                    }
                    parameters.push(parameter);
                }
                Err(error) => self.errors.push(error),
            }
        }

        if parameters.len() == signature.inputs.len() && !parameters.iter().any(Parameter::is_result) {
            self.add_error(signature, "kernels require at least one `output` or `inout` parameter");
        }

        parameters
    }

    /// Extracts a named borrow shared by ordinary kernel parameters and inline helper inputs. Only an inline helper can
    /// borrow a dimension.
    fn extract_binding(argument: &syn::PatType, inline: bool) -> syn::Result<(&syn::Ident, &syn::TypeReference)> {
        let syn::Pat::Ident(pattern) = argument.pat.as_ref() else {
            return Err(syn::Error::new_spanned(&argument.pat, "kernel parameters require a name"));
        };

        if pattern.by_ref.is_some() || pattern.mutability.is_some() || pattern.subpat.is_some() {
            return Err(syn::Error::new_spanned(
                pattern,
                "kernel parameter bindings cannot use `ref`, `mut`, or subpatterns",
            ));
        }

        if is_reserved(&pattern.ident) {
            return Err(syn::Error::new_spanned(
                pattern,
                "kernel parameter names cannot use the reserved `__kernel_` prefix",
            ));
        }

        let reference = match unparen_type(&argument.ty) {
            syn::Type::Reference(reference) if !inline || reference.mutability.is_none() => reference,
            ty if inline => {
                return Err(syn::Error::new_spanned(
                    ty,
                    "inline kernel inputs must be shared `&Array` or `&Dimension` borrows",
                ));
            }
            _ => {
                return Err(syn::Error::new_spanned(
                    &argument.ty,
                    "kernel parameters must use `&Array` or `&mut Array`",
                ));
            }
        };

        if reference.lifetime.is_some() {
            return Err(syn::Error::new_spanned(
                reference,
                "kernel parameter references do not accept explicit lifetimes",
            ));
        }

        if !Self::is_marker(&reference.elem, "Array") && !(inline && Self::is_marker(&reference.elem, "Dimension")) {
            let message = if inline {
                "inline kernel inputs must use the canonical non-generic `Array` or `Dimension`"
            } else {
                "kernel parameters must use the canonical non-generic `Array`"
            };
            return Err(syn::Error::new_spanned(&reference.elem, message));
        }

        Ok((&pattern.ident, reference))
    }

    /// Accepts the canonical marker `name` (i.e., `Array` or `Dimension`), including a qualified path, without generic
    /// arguments.
    fn is_marker(element: &syn::Type, name: &str) -> bool {
        matches!(
            unparen_type(element),
            syn::Type::Path(syn::TypePath { qself: None, path, .. })
                if path.segments.last().is_some_and(|segment| segment.ident == name)
                    && path.segments.iter().all(|segment| segment.arguments.is_none())
        )
    }

    /// Extracts one kernel [`Parameter`] from a parameter of the kernel function, which must be a named `&Array` with
    /// an `#[input(...)]` or `#[prefetch(...)]` annotation, or a named `&mut Array` with an `#[output(...)]` or
    /// `#[inout(...)]` annotation.
    fn extract_parameter(
        argument: &syn::PatType,
        generics: &syn::Generics,
        previous: &[Parameter],
    ) -> syn::Result<Parameter> {
        let (name, reference) = Self::extract_binding(argument, false)?;
        let [annotation] = argument.attrs.as_slice() else {
            return Err(syn::Error::new_spanned(
                argument,
                "each kernel parameter requires exactly one `input`, `output`, `inout`, or `prefetch` annotation",
            ));
        };

        let access = match annotation.path() {
            path if path == &INPUT_ANNOTATION => Access::Input,
            path if path == &OUTPUT_ANNOTATION => Access::Output,
            path if path == &INOUT_ANNOTATION => Access::Inout,
            path if path == &PREFETCH_ANNOTATION => Access::Prefetch,
            _ => {
                return Err(syn::Error::new_spanned(
                    annotation,
                    "expected an `input`, `output`, `inout`, or `prefetch` annotation",
                ));
            }
        };

        let is_mutable = matches!(access, Access::Output | Access::Inout);
        if is_mutable != reference.mutability.is_some() {
            return Err(syn::Error::new_spanned(
                reference,
                "kernel `input` and `prefetch` parameters must use `&Array`, and kernel `output` and `inout` \
                parameters must use `&mut Array`",
            ));
        }

        let is_output = access == Access::Output;
        let mut data_type = Attribute::<syn::Expr>::new(DATA_TYPE_METADATA);
        let mut peer_input = Attribute::<syn::Expr>::new(PEER_METADATA);
        let mut gather = Attribute::<syn::Expr>::new(GATHER_METADATA);
        let mut sum = Attribute::<syn::Expr>::new(SUM_METADATA);
        let mut ranks = Attribute::<syn::Expr>::new(RANKS_METADATA);
        let mut chunk_elements = Attribute::<syn::Expr>::new(CHUNK_ELEMENTS_METADATA);
        let mut peer_output = Attribute::<bool>::new(PEER_METADATA);
        let mut multicast = Attribute::<bool>::new(MULTICAST_METADATA);
        let mut rank = Attribute::<syn::Expr>::new(RANK_METADATA);
        let mut shape = Attribute::<syn::Expr>::new(SHAPE_METADATA);
        let mut tile = Attribute::<syn::Expr>::new(TILE_METADATA);
        let mut boundary = Attribute::<syn::Expr>::new(BOUNDARY_METADATA);
        let mut block = Attribute::<syn::Expr>::new(BLOCK_METADATA);
        let mut index = Attribute::<syn::Expr>::new(INDEX_METADATA);
        let mut start = Attribute::<syn::Expr>::new(START_METADATA);
        annotation.parse_nested_meta(|meta| match &meta.path {
            path if path == &DATA_TYPE_METADATA => data_type.set(&meta),
            path if path == &PEER_METADATA && access == Access::Input => peer_input.set(&meta),
            path if path == &GATHER_METADATA && access == Access::Input => gather.set(&meta),
            path if path == &SUM_METADATA && access == Access::Input => sum.set(&meta),
            path if path == &RANKS_METADATA => ranks.set(&meta),
            path if path == &CHUNK_ELEMENTS_METADATA && access == Access::Input => chunk_elements.set(&meta),
            path if is_output && (path == &PEER_METADATA || path == &MULTICAST_METADATA) => {
                if meta.input.peek(syn::Token![=]) {
                    let flag = path.to_compact_string();
                    return Err(meta.error(format_args!("output `{flag}` is a flag and takes no value")));
                }
                if path == &PEER_METADATA { peer_output.set(&meta) } else { multicast.set(&meta) }
            }
            path if path == &PEER_METADATA => Err(meta.error("only kernel inputs and outputs accept `peer`")),
            path if path == &GATHER_METADATA => Err(meta.error("only kernel inputs accept `gather`")),
            path if path == &SUM_METADATA => Err(meta.error("only kernel inputs accept `sum`")),
            path if path == &MULTICAST_METADATA => Err(meta.error("only kernel outputs accept `multicast`")),
            _ if access == Access::Prefetch => Err(meta.error(format_args!(
                "unsupported `prefetch` metadata `{}` (expected `data_type`)",
                meta.path.to_compact_string(),
            ))),
            path if path == &RANK_METADATA && !is_output => rank.set(&meta),
            path if path == &SHAPE_METADATA && is_output => shape.set(&meta),
            path if path == &TILE_METADATA && is_output => tile.set(&meta),
            path if path == &BOUNDARY_METADATA => boundary.set(&meta),
            path if path == &BLOCK_METADATA => block.set(&meta),
            path if path == &INDEX_METADATA => index.set(&meta),
            path if path == &START_METADATA => start.set(&meta),
            path if path == &RANK_METADATA => Err(meta.error("kernel outputs take their rank from their `shape`")),
            path if path == &SHAPE_METADATA || path == &TILE_METADATA => {
                Err(meta.error("`shape` and `tile` metadata are only supported for kernel outputs"))
            }
            _ => {
                let supported = if multicast.is_set() || peer_output.is_set() {
                    "`ranks`, `data_type`, `shape`, `tile`, `block`, `index`, `start`, or `boundary`"
                } else if is_output && !data_type.is_set() {
                    "`peer`, `multicast`, `data_type`, `shape`, `tile`, `block`, `index`, `start`, or `boundary`"
                } else if is_output {
                    "`data_type`, `shape`, `tile`, `block`, `index`, `start`, or `boundary`"
                } else if gather.is_set() || peer_input.is_set() {
                    "`ranks`, `chunk_elements`, `block`, `index`, `start`, or `boundary`"
                } else if sum.is_set() {
                    "`ranks`, `block`, `index`, `start`, or `boundary`"
                } else if access == Access::Input && !data_type.is_set() && !rank.is_set() {
                    "`data_type`, `rank`, `peer`, `gather`, `sum`, `block`, `index`, `start`, or `boundary`"
                } else {
                    "`data_type`, `rank`, `block`, `index`, `start`, or `boundary`"
                };
                Err(meta.error(format_args!(
                    "unsupported `{}` metadata `{}` (expected {supported})",
                    annotation.path().to_compact_string(),
                    meta.path.to_compact_string(),
                )))
            }
        })?;

        let name = name.clone();
        let window =
            Self::extract_window(annotation, tile.get(), block.get(), index.get(), start.get(), boundary.get())?;
        let gathered = gather.is_set();
        let summed = sum.is_set();
        let binding = match (peer_input.get(), gather.get(), sum.get()) {
            (None, None, None) => None,
            (Some(source), None, None) => Some((PEER_METADATA, source)),
            (None, Some(source), None) => Some((GATHER_METADATA, source)),
            (None, None, Some(source)) => Some((SUM_METADATA, source)),
            _ => {
                return Err(syn::Error::new_spanned(
                    annotation,
                    "a kernel input accepts only one of `peer`, `gather`, or `sum`",
                ));
            }
        };
        if peer_output.is_set() && multicast.is_set() {
            return Err(syn::Error::new_spanned(annotation, "a kernel output cannot combine `peer` and `multicast`"));
        }
        if is_output && !peer_output.is_set() && !multicast.is_set() && ranks.is_set() {
            return Err(syn::Error::new_spanned(ranks.tokens(), "output `ranks` requires `peer` or `multicast`"));
        }
        if !is_output && binding.is_none() && ranks.is_set() {
            return Err(syn::Error::new_spanned(ranks.tokens(), "`ranks` requires `peer`, `gather`, or `sum`"));
        }
        if summed && chunk_elements.is_set() {
            return Err(syn::Error::new_spanned(chunk_elements.tokens(), "`sum` does not accept `chunk_elements`"));
        }
        if gathered && previous.iter().any(|input| matches!(input.peer, Some(Peer::GatheredInput { .. }))) {
            return Err(syn::Error::new_spanned(annotation, "only one kernel input can be gathered"));
        }

        let peer_ranks = ranks.get().map(Box::new);
        if let Some((key, peer)) = binding {
            if data_type.is_set() || rank.is_set() {
                return Err(syn::Error::new_spanned(
                    annotation,
                    "a peer input inherits `data_type` and `rank` from its source",
                ));
            }
            let source = identifier(&peer)
                .and_then(|name| previous.iter().position(|parameter| same_name(&parameter.name, &name)))
                .filter(|&index| previous[index].access == Access::Input && previous[index].peer.is_none())
                .ok_or_else(|| syn::Error::new_spanned(peer, format!("`{key}` must name an earlier local `input`")))?;
            let input = &previous[source];
            let ShapeAnnotation::Rank(rank) = input.shape else { unreachable!() };
            let chunk_elements = chunk_elements.get().map(Box::new);
            let peer = if gathered {
                Peer::GatheredInput { source, chunk_elements }
            } else if summed {
                Peer::SummedInput { source }
            } else {
                Peer::Input { source, chunk_elements }
            };
            return Ok(Parameter {
                name,
                access,
                peer: Some(peer),
                peer_ranks,
                data_type: input.data_type.clone(),
                generic_element: input.generic_element,
                shape: ShapeAnnotation::Rank(rank),
                window,
            });
        }
        if chunk_elements.is_set() {
            return Err(syn::Error::new_spanned(chunk_elements.tokens(), "`chunk_elements` requires a peer input"));
        }
        let data_type = data_type
            .get()
            .ok_or_else(|| syn::Error::new_spanned(annotation, "kernel parameters require `data_type` metadata"))?;
        let (data_type, generic_element) = parse_data_type(&data_type, generics)?;
        let shape = match access {
            Access::Output => ShapeAnnotation::Shape(
                shape
                    .get()
                    .ok_or_else(|| syn::Error::new_spanned(annotation, "kernel outputs require `shape` metadata"))?,
            ),
            Access::Prefetch => ShapeAnnotation::Rank(0),
            Access::Input | Access::Inout => {
                let rank = rank.get().ok_or_else(|| {
                    syn::Error::new_spanned(annotation, "kernel `input` and `inout` parameters require `rank` metadata")
                })?;
                let Some(rank) = integer_literal(&rank) else {
                    return Err(syn::Error::new_spanned(rank, "kernel parameter ranks must be integer literals"));
                };
                ShapeAnnotation::Rank(parse_integer(rank)?)
            }
        };

        let peer =
            if multicast.is_set() { Some(Peer::MulticastOutput) } else { peer_output.is_set().then_some(Peer::Output) };
        Ok(Parameter { name, access, peer, peer_ranks, data_type, generic_element, shape, window })
    }

    /// Extracts the [`Window`] of a kernel parameter from the `tile`, `block`, `index`, `start`, and `boundary`
    /// metadata of its `annotation`. A `tile` requires an explicit `boundary` and excludes the other metadata. A
    /// `block` array requires exactly one of the `index` and `start` arrays, whose length must equal that of the
    /// `block` array, and `boundary` defaults to `in_bounds`. Without either, the window is the whole array.
    fn extract_window(
        annotation: &syn::Attribute,
        tile: Option<syn::Expr>,
        block: Option<syn::Expr>,
        index: Option<syn::Expr>,
        start: Option<syn::Expr>,
        boundary: Option<syn::Expr>,
    ) -> syn::Result<Window> {
        let boundary = boundary
            .map(|boundary| match identifier(&boundary) {
                Some(policy) if policy == "masked" => Ok(Boundary::Masked),
                Some(policy) if policy == "in_bounds" => Ok(Boundary::InBounds),
                _ => Err(syn::Error::new_spanned(
                    boundary,
                    "unsupported kernel boundary policy (expected `masked` or `in_bounds`)",
                )),
            })
            .transpose()?;

        if let Some(tile) = tile {
            if let Some(expression) = block.as_ref().or(index.as_ref()).or(start.as_ref()) {
                return Err(syn::Error::new_spanned(
                    expression,
                    "output `tile` metadata cannot be combined with `block`, `index`, or `start` metadata",
                ));
            }

            let Some(boundary) = boundary else {
                return Err(syn::Error::new_spanned(
                    annotation,
                    "output tiling requires explicit `tile` and `boundary` metadata",
                ));
            };

            return Ok(Window::Tiled(Tiling { tile, boundary }));
        }

        let Some(block) = block else {
            return match index.as_ref().or(start.as_ref()) {
                Some(expression) => Err(syn::Error::new_spanned(
                    expression,
                    "`index`, `start`, and `boundary` metadata require `block` metadata",
                )),
                None if boundary.is_some() => Err(syn::Error::new_spanned(
                    annotation,
                    "`index`, `start`, and `boundary` metadata require `block` metadata",
                )),
                None => Ok(Window::WholeArray),
            };
        };

        let syn::Expr::Array(extents) = unparen(&block) else {
            return Err(syn::Error::new_spanned(block, "kernel `block` metadata requires an array"));
        };

        let (mapping, starts) = match (index, start) {
            (Some(_), Some(start)) => {
                return Err(syn::Error::new_spanned(start, "kernel windows take either `index` or `start` metadata"));
            }
            (Some(index), None) => (index, false),
            (None, Some(start)) => (start, true),
            (None, None) => {
                return Err(syn::Error::new_spanned(
                    block,
                    "kernel `block` metadata requires `index` or `start` metadata",
                ));
            }
        };

        let syn::Expr::Array(expressions) = unparen(&mapping) else {
            return Err(syn::Error::new_spanned(mapping, "kernel `index` and `start` metadata require arrays"));
        };

        if expressions.elems.len() != extents.elems.len() {
            return Err(syn::Error::new_spanned(
                &mapping,
                format!(
                    "kernel `{}` metadata requires one expression per `block` extent",
                    if starts { "start" } else { "index" },
                ),
            ));
        }

        Ok(Window::Block(Block {
            shape: block.clone(),
            boundary: boundary.unwrap_or(Boundary::InBounds),
            expressions: expressions.elems.iter().cloned().collect(),
            starts,
        }))
    }

    /// Validates the grid against the kernel signature. Axis names bind the coordinates in the body and symbolic
    /// extents bind dimension variables in the definition. The output `tile` shorthand infers a parallel grid from the
    /// single result, so it cannot be combined with `grid(...)`, other results, prefetches, or input windows.
    fn validate_grid(grid: Option<&[GridAxis]>, parameters: &[Parameter], generics: &syn::Generics) -> syn::Result<()> {
        let axes = grid.unwrap_or_default();
        for axis in axes {
            if parameters.iter().any(|parameter| same_name(&parameter.name, &axis.name)) {
                return Err(syn::Error::new_spanned(
                    &axis.name,
                    "kernel grid axis names cannot collide with parameter names",
                ));
            }

            if let GridExtent::Symbolic(name) = &axis.extent
                && (parameters.iter().any(|parameter| same_name(&parameter.name, name))
                    || axes.iter().any(|axis| same_name(&axis.name, name))
                    || generics.params.iter().any(|parameter| parameter.ident().is_some_and(|id| same_name(id, name))))
            {
                return Err(syn::Error::new_spanned(
                    name,
                    "symbolic grid extents cannot shadow kernel parameters, grid axes, or generic parameters",
                ));
            }
        }

        let tiling = parameters.iter().find_map(|parameter| match &parameter.window {
            Window::Tiled(tiling) => Some(tiling),
            _ => None,
        });

        if let Some(tiling) = tiling {
            if grid.is_some() {
                return Err(syn::Error::new_spanned(
                    &tiling.tile,
                    "`grid` cannot be combined with output `tile` metadata",
                ));
            }

            let results = parameters.iter().filter(|parameter| parameter.is_result()).count();
            let other = parameters.iter().any(|parameter| {
                parameter.access == Access::Prefetch
                    || (!parameter.is_result() && !matches!(parameter.window, Window::WholeArray))
            });

            if results != 1 || other {
                return Err(syn::Error::new_spanned(
                    &tiling.tile,
                    "output `tile` metadata requires a single result, whole array inputs, and no `prefetch` parameters",
                ));
            }
        }

        Ok(())
    }
}

/// Kernel parameter declared through an `#[input(...)]`, `#[output(...)]`, `#[inout(...)]`, or `#[prefetch(...)]`
/// annotation.
struct Parameter {
    /// Name of the parameter.
    name: syn::Ident,

    /// [`Access`] that the annotation of the parameter declares.
    access: Access,

    /// Binding to a group of devices, if present.
    peer: Option<Peer>,

    /// Number of devices for all peer bindings, if this parameter declares it.
    peer_ranks: Option<Box<syn::Expr>>,

    /// `DataType` variant (e.g., `F32`) or element type parameter (e.g., `T`).
    data_type: syn::Ident,

    /// Whether `data_type` names a kernel type parameter.
    generic_element: bool,

    /// [`ShapeAnnotation`] of the parameter.
    shape: ShapeAnnotation,

    /// [`Window`] of the parameter that each program of the kernel accesses.
    window: Window,
}

impl Parameter {
    /// Returns `true` if this parameter is a result of the kernel callable (i.e., an `output` or `inout` parameter).
    fn is_result(&self) -> bool {
        matches!(self.access, Access::Output | Access::Inout)
    }

    /// Returns the [`Boundary`] policy of the window of this parameter, which is [`Boundary::InBounds`] for a whole
    /// array window.
    fn boundary(&self) -> Boundary {
        match &self.window {
            Window::WholeArray => Boundary::InBounds,
            Window::Tiled(Tiling { boundary, .. }) | Window::Block(Block { boundary, .. }) => *boundary,
        }
    }

    /// Returns `true` if a tile padding literal can have this parameter's Rust element type directly.
    fn is_primitive_element(&self) -> bool {
        ELEMENT_TYPES
            .iter()
            .find(|(data_type, _, _)| self.data_type == data_type)
            .is_some_and(|(_, _, is_primitive)| *is_primitive)
    }

    /// Returns the scalar element type of this parameter (e.g., `f32` for `F32` and `#core::bf16` for `BF16`), which
    /// types the padding literals of its [`TileView`]s and the fill literals of its masked accesses.
    fn element_type(&self, core: &TokenStream) -> syn::Result<TokenStream> {
        if self.generic_element {
            return Ok(self.data_type.to_token_stream());
        }

        if let Some((_, element, is_primitive)) =
            ELEMENT_TYPES.iter().find(|(data_type, _, _)| self.data_type == data_type)
        {
            let element = format_ident!("{}", element);
            return if *is_primitive { Ok(quote!(::core::primitive::#element)) } else { Ok(quote!(#core::#element)) };
        }

        if self.data_type == "C64" {
            return Ok(quote!(#core::Complex<::core::primitive::f32>));
        }

        if self.data_type == "C128" {
            return Ok(quote!(#core::Complex<::core::primitive::f64>));
        }

        Err(syn::Error::new_spanned(
            &self.data_type,
            "kernel fill literals require a data type with a Rust scalar element type",
        ))
    }
}

/// A `peer`, `gather`, `sum`, or `multicast` annotation on a kernel [`Parameter`].
enum Peer {
    /// Read the previous rank's input. A pair can stage the input in chunks.
    Input { source: usize, chunk_elements: Option<Box<syn::Expr>> },

    /// Concatenate the devices' inputs in rank order. A pair can stage the remote half in chunks.
    GatheredInput { source: usize, chunk_elements: Option<Box<syn::Expr>> },

    /// Read the elementwise integer sum of the devices' inputs with the same type as the local source.
    SummedInput { source: usize },

    /// Write an output for the next rank.
    Output,

    /// Write this device's shard of an output that every device receives in rank order.
    MulticastOutput,
}

/// Access of a kernel [`Parameter`] that its annotation declares.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum Access {
    /// Read-only argument declared through `#[input(...)]`.
    Input,

    /// Write-only result declared through `#[output(...)]`.
    Output,

    /// Read-write argument that is also a result, declared through `#[inout(...)]`.
    Inout,

    /// Rank-0 integer argument whose value is prefetched for the window mappings and the body, declared through
    /// `#[prefetch(...)]`.
    Prefetch,
}

impl Access {
    /// Generates the `KernelParameterAccess` of a reference parameter with this access.
    fn generate(self, kernels: &syn::Path) -> TokenStream {
        match self {
            Self::Input | Self::Prefetch => quote!(#kernels::KernelParameterAccess::ReadOnly),
            Self::Output => quote!(#kernels::KernelParameterAccess::WriteOnly),
            Self::Inout => quote!(#kernels::KernelParameterAccess::ReadWrite),
        }
    }
}

/// Shape annotation of a kernel [`Parameter`].
enum ShapeAnnotation {
    /// Rank that the type of an argument must have (i.e., the `rank` metadata of an `input` or `inout` parameter, and
    /// `0` for a `prefetch` parameter).
    Rank(usize),

    /// Shape metadata expression for the static shape of an `output` parameter.
    Shape(syn::Expr),
}

/// Window of a kernel [`Parameter`] that each program of the kernel accesses.
enum Window {
    /// Whole array, at every grid point.
    WholeArray,

    /// Output tile of the current program of the `tile` shorthand.
    Tiled(Tiling),

    /// [`Block`] declared through the `block` metadata.
    Block(Block),
}

/// Partition of a kernel output into tiles, each of which is written by one program of a parallel grid, declared
/// through the `tile = ...` and `boundary = ...` metadata of the output annotation.
struct Tiling {
    /// Shape metadata expression for the static shape of each tile.
    tile: syn::Expr,

    /// [`Boundary`] policy for the tiles that extend past the output.
    boundary: Boundary,
}

/// Block window of a kernel parameter, declared through its `block`, `index` or `start`, and `boundary` metadata.
struct Block {
    /// Shape metadata array for the static shape of the block.
    shape: syn::Expr,

    /// [`Boundary`] policy for the blocks that extend past the array.
    boundary: Boundary,

    /// Mapping expression per block axis, which is a block index or an element start.
    expressions: Vec<syn::Expr>,

    /// Indicates whether the expressions are element starts (i.e., `start` metadata) rather than block indices (i.e.,
    /// `index` metadata).
    starts: bool,
}

/// Policy for the windows that extend past their array, which corresponds to the `BoundaryPolicy` of the kernel
/// namespace.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum Boundary {
    /// Windows may extend past their array (i.e., `boundary = masked`), and only their in-bounds elements are valid.
    Masked,

    /// Windows must lie within their array (i.e., `boundary = in_bounds`).
    InBounds,
}

impl Boundary {
    /// Generates the `BoundaryPolicy` that corresponds to this boundary.
    fn generate(self, kernels: &syn::Path) -> TokenStream {
        match self {
            Self::Masked => quote!(#kernels::BoundaryPolicy::Masked),
            Self::InBounds => quote!(#kernels::BoundaryPolicy::InBounds),
        }
    }
}

/// Axis of the grid of a kernel, declared through the `grid(...)` argument of the attribute.
struct GridAxis {
    /// Name of the axis, which the kernel body binds to the coordinate of the current program along it.
    name: syn::Ident,

    /// The axis extent, which can depend on static shapes, a symbolic input or a prefetched scalar.
    extent: GridExtent,

    /// Indicates whether the axis is sequential (i.e., `sequential(extent)`) rather than parallel.
    sequential: bool,
}

/// Source of a grid axis extent. A symbolic variable bounds the launch independently of the static buffer shapes.
enum GridExtent {
    /// A checked shape expression evaluated while building the definition.
    Static(syn::Expr),

    /// Checked worker and round counts, with an optional size for each contiguous chunk of tasks.
    Cyclic(syn::ExprCall),

    /// Checked logical extent and the number of consecutive coordinates per parallel group.
    Grouped(syn::ExprCall),

    /// A caller-supplied dimension variable whose identity can be shared across axes.
    Symbolic(syn::Ident),

    /// A prefetched scalar supplies the extent up to an inclusive maximum given by shape metadata.
    Prefetch { parameter: syn::Ident, maximum: syn::Expr },
}

impl GridExtent {
    /// Parses the extent after removing the optional execution policy.
    fn parse(expression: syn::Expr) -> syn::Result<Self> {
        if let syn::Expr::Call(call) = unparen(&expression)
            && identifier(&call.func).is_some_and(|name| name == "cyclic")
        {
            if !matches!(call.args.len(), 2 | 3) {
                return Err(syn::Error::new_spanned(
                    call,
                    "kernel `cyclic` requires worker and round counts and an optional chunk size",
                ));
            }
            return Ok(Self::Cyclic(call.clone()));
        }

        if let syn::Expr::Call(call) = unparen(&expression)
            && identifier(&call.func).is_some_and(|name| name == "grouped")
        {
            if call.args.len() != 2 {
                return Err(syn::Error::new_spanned(call, "kernel `grouped` requires an extent and a group size"));
            }
            return Ok(Self::Grouped(call.clone()));
        }

        if let syn::Expr::Call(call) = unparen(&expression)
            && identifier(&call.func).is_some_and(|name| name == "symbolic")
        {
            let error = || syn::Error::new_spanned(call, "kernel `symbolic` requires one dimension variable name");
            if call.args.len() != 1 {
                return Err(error());
            }
            let argument = unparen(&call.args[0]);
            let name = syn::parse2::<syn::Ident>(quote!(#argument)).map_err(|_| error())?;
            if is_reserved(&name) || name.unraw() == "definition" || name.unraw() == "__KernelValue" {
                return Err(syn::Error::new_spanned(&name, "symbolic grid extents cannot use generated kernel names"));
            }
            return Ok(Self::Symbolic(name));
        }

        if let syn::Expr::Call(call) = unparen(&expression)
            && identifier(&call.func).is_some_and(|name| name == "prefetch")
        {
            if call.args.len() != 2 {
                return Err(syn::Error::new_spanned(
                    call,
                    "kernel `prefetch` requires a parameter name and a maximum extent",
                ));
            }
            let parameter = identifier(&call.args[0]).ok_or_else(|| {
                syn::Error::new_spanned(&call.args[0], "expected the name of a `#[prefetch]` parameter")
            })?;
            return Ok(Self::Prefetch { parameter, maximum: call.args[1].clone() });
        }

        Ok(Self::Static(expression))
    }
}

/// Static metadata in a `#[pipeline(...)]` directive.
struct PipelineArguments {
    /// Maximum number of tiles in the source.
    bound: syn::Expr,

    /// Number of tiles per staged iteration. Omitting it unrolls the entire sequence.
    window: Option<syn::Expr>,

    /// Maximum number of scratch slots, defaulting to two.
    stages: Option<syn::Expr>,

    /// Maximum number of outstanding results when the first binding is a separate producer.
    results: Option<syn::Expr>,
}

impl PipelineArguments {
    /// A `while` loop supplies its own bound and accepts only a stage count.
    fn parse_stages(attribute: &syn::Attribute) -> syn::Result<syn::Expr> {
        let invalid =
            || syn::Error::new_spanned(attribute, "kernel `while` pipelines require `#[pipeline(stages = N)]`");
        let mut options = attribute
            .parse_args_with(Punctuated::<syn::MetaNameValue, syn::Token![,]>::parse_terminated)
            .map_err(|_| invalid())?;
        let option = options.pop().ok_or_else(invalid)?;
        if !options.is_empty() || option.path.get_ident().is_none_or(|name| name.unraw() != "stages") {
            return Err(invalid());
        }
        Ok(option.value)
    }

    /// Parse a single positional bound followed by named options in any order.
    fn parse(attribute: &syn::Attribute) -> syn::Result<Self> {
        let invalid = || syn::Error::new_spanned(attribute, "kernel `#[pipeline(...)]` requires one static extent");
        attribute.parse_args_with(|input: ParseStream| {
            let bound = input.parse().map_err(|_| invalid())?;
            let mut arguments = Self { bound, window: None, stages: None, results: None };
            while !input.is_empty() {
                input.parse::<syn::Token![,]>().map_err(|_| invalid())?;
                if input.is_empty() {
                    break;
                }
                let name = input.parse::<syn::Ident>().map_err(|_| invalid())?;
                let option = match name.unraw().to_string().as_str() {
                    "window" => &mut arguments.window,
                    "stages" => &mut arguments.stages,
                    "results" => &mut arguments.results,
                    _ => {
                        return Err(syn::Error::new_spanned(
                            name,
                            "expected `window`, `stages` or `results` in kernel pipeline",
                        ));
                    }
                };
                if option.is_some() {
                    return Err(syn::Error::new_spanned(&name, format!("duplicate kernel pipeline option `{name}`")));
                }
                input.parse::<syn::Token![=]>()?;
                *option = Some(input.parse()?);
            }
            Ok(arguments)
        })
    }
}

/// Lexical scope of a kernel body, which tracks the bindings that staged loops and conditions carry and the tile and
/// slice views that can be accessed. Scopes of nested regions are copies, so that their declarations do not leak out of
/// them.
#[derive(Clone)]
struct Scope {
    /// [`Binding`]s that are visible in this scope, in declaration order.
    bindings: Vec<Binding>,

    /// [`TileView`]s that are visible in this scope.
    tiles: Vec<TileView>,

    /// Named [`View`]s that are visible in this scope.
    views: Vec<(syn::Ident, View)>,

    /// Unrolled loop indices are host `usize` bindings available to shape expressions. They shadow no staged names and
    /// do not participate in the input lists of nested regions.
    static_indices: Vec<syn::Ident>,

    /// Number of enclosing bindings whose assignments leave a specialized branch or unrolled iteration.
    static_boundary: usize,

    /// Each top-level binding gets one flag shared by all regions. A shape read needs the original input type even when
    /// the region never captures the staged value.
    metadata: Rc<[Cell<bool>]>,

    /// Whether any region calls a trait method on a concrete tracing context.
    needs_context_import: Rc<Cell<bool>>,

    /// One flag per binding inherited from the enclosing staged scope. The two branches of a condition and all lexical
    /// blocks within a region share these flags. Each nested region starts its own capture set.
    captures: Option<Rc<[Cell<bool>]>>,
}

impl Scope {
    /// Creates a new top-level [`Scope`] with the provided [`Binding`]s.
    fn new(bindings: Vec<Binding>) -> Self {
        Self {
            metadata: (0..bindings.len()).map(|_| Cell::new(false)).collect(),
            needs_context_import: Rc::default(),
            bindings,
            tiles: Vec::new(),
            views: Vec::new(),
            static_indices: Vec::new(),
            static_boundary: 0,
            captures: None,
        }
    }

    /// One import in the outer scope covers every nested region.
    fn context_import(&self, core: &TokenStream) -> Option<TokenStream> {
        self.needs_context_import.get().then(|| quote!(use #core::Context as _;))
    }

    /// Returns a copy of this [`Scope`] for the region of a staged loop or condition.
    fn region(&self) -> Self {
        // An assignment before the region does not imply that the region itself updates the binding.
        let captures = (0..self.bindings.len()).map(|_| Cell::new(false)).collect();
        let mut region = Self { captures: Some(captures), ..self.clone() };
        for binding in &mut region.bindings {
            binding.assigned = false;
        }
        region
    }

    /// Marks a region input by declaration position. Locals declared inside the region need no input.
    fn capture(&self, index: usize) {
        if let Some(flag) = self.captures.as_ref().and_then(|captures| captures.get(index)) {
            flag.set(true);
        }
    }

    /// Resolves a staged read. Name validation and static metadata lookups do not require a region input.
    fn read_binding(&self, name: &syn::Ident) -> syn::Result<&Binding> {
        let index = self
            .binding_index(name)
            .ok_or_else(|| syn::Error::new_spanned(name, format!("unknown kernel binding `{name}`")))?;
        self.capture_binding(index, name)?;
        Ok(&self.bindings[index])
    }

    /// A copy and its wait must occur in the same region. Check this lexical restriction in both arms of a
    /// specialization, just like reference access permissions, before constructing the staged inputs.
    fn capture_binding(&self, index: usize, name: &syn::Ident) -> syn::Result<()> {
        if self.bindings[index].kind == ValueKind::Token
            && self.captures.as_ref().is_some_and(|captures| index < captures.len())
        {
            return Err(syn::Error::new_spanned(name, "a kernel copy token cannot cross a staged region boundary"));
        }
        self.capture(index);
        Ok(())
    }

    /// Returns a binding's position, which is stable in all descendant scopes.
    fn binding_index(&self, name: &syn::Ident) -> Option<usize> {
        self.bindings.iter().position(|binding| same_name(&binding.name, name))
    }

    /// Looks up a staged binding, treating raw identifiers and their ordinary spellings as the same name.
    fn binding(&self, name: &syn::Ident) -> Option<&Binding> {
        self.binding_index(name).map(|index| &self.bindings[index])
    }

    /// Returns the [`TileView`] named `name` in this [`Scope`], if there is one.
    fn tile(&self, name: &syn::Ident) -> Option<&TileView> {
        self.tiles.iter().find(|tile| same_name(tile.name(), name))
    }

    /// Returns the [`View`] named `name` in this [`Scope`], if there is one.
    fn view(&self, name: &syn::Ident) -> Option<&View> {
        self.views.iter().find(|(view, _)| same_name(view, name)).map(|(_, view)| view)
    }

    /// Returns whether a staged binding, view or unrolled loop index already occupies `name` in this scope.
    fn contains(&self, name: &syn::Ident) -> bool {
        self.contains_staged(name) || self.static_indices.iter().any(|index| same_name(index, name))
    }

    /// Returns whether `name` is unavailable to checked shape expressions.
    fn contains_staged(&self, name: &syn::Ident) -> bool {
        self.binding(name).is_some() || self.tile(name).is_some() || self.view(name).is_some()
    }

    /// Validates that `pattern` declares a new name in this [`Scope`] and returns that name. New names cannot use the
    /// reserved prefix of generated identifiers, bind by reference, have subpatterns, or shadow other [`Binding`]s or
    /// views, because staged regions carry bindings by name, and they can be mutable only if `mutable` is `true`. The
    /// provided `kind` (e.g., `"locals"`) names the declared bindings in diagnostics.
    fn validate_new_name<'o>(
        &self,
        pattern: &'o syn::PatIdent,
        kind: &str,
        mutable: bool,
    ) -> syn::Result<&'o syn::Ident> {
        let name = &pattern.ident;
        if pattern.by_ref.is_some() || pattern.subpat.is_some() || is_reserved(name) {
            return Err(syn::Error::new_spanned(
                pattern,
                format!("kernel {kind} cannot use the reserved `__kernel_` prefix, `ref`, or subpatterns"),
            ));
        }

        if !mutable && pattern.mutability.is_some() {
            return Err(syn::Error::new_spanned(pattern, format!("kernel {kind} cannot be mutable")));
        }

        if self.contains(name) {
            return Err(syn::Error::new_spanned(pattern, format!("kernel {kind} cannot shadow an existing binding")));
        }

        Ok(name)
    }

    /// Looks up an assignment target and checks that the corresponding local is mutable.
    fn assignment_index(&self, target: &syn::Expr) -> syn::Result<usize> {
        let Some(name) = identifier(target) else {
            return Err(syn::Error::new_spanned(target, "kernel assignment requires a local name"));
        };
        let index = self.binding_index(&name);
        match index {
            Some(index) if self.bindings[index].mutable => {
                // The other branch or an empty loop may need to forward the incoming value.
                self.capture_binding(index, &name)?;
                Ok(index)
            }
            None if self.tile(&name).is_none() && self.view(&name).is_none() => {
                Err(syn::Error::new_spanned(target, format!("unknown kernel binding `{name}`")))
            }
            _ => Err(syn::Error::new_spanned(target, format!("cannot assign to immutable kernel binding `{name}`"))),
        }
    }
}

/// Binding of a kernel body to a staged value (e.g., a parameter reference, a grid coordinate, a loop index, or a
/// local).
#[derive(Clone, Debug, PartialEq, Eq)]
struct Binding {
    /// Name of the binding.
    name: syn::Ident,

    /// Whether the current scope permits assignments to this binding.
    mutable: bool,

    /// Whether an assignment to this binding occurs in the current scope or one of its nested regions.
    assigned: bool,

    /// A `Dimension` annotation constrains every assignment. An inferred dimension can later hold an array.
    declared_dimension: bool,

    /// Information used when lowering accesses to this binding and operations on its value.
    kind: ValueKind,
}

impl Binding {
    /// Creates a local [`Binding`] for an array or a checked helper result.
    fn local(name: syn::Ident, mutable: bool) -> Self {
        Self { name, mutable, assigned: false, declared_dimension: false, kind: ValueKind::ArrayOrDimension }
    }

    /// Creates an immutable [`Binding`] for the reference parameter at `index` in [`KernelCodeGenerator::parameters`].
    fn parameter(name: syn::Ident, index: usize) -> Self {
        Self { kind: ValueKind::Parameter(index), ..Self::local(name, false) }
    }

    /// Creates an immutable [`Binding`] for a grid or tile coordinate or a dimension input of an inline helper.
    fn dimension(name: syn::Ident) -> Self {
        Self { kind: ValueKind::Dimension, ..Self::local(name, false) }
    }
}

/// Generates a branch's trailing expression under the result contract of the enclosing declaration or assignment.
type BranchResult = fn(&KernelCodeGenerator, &syn::Expr, &Scope) -> syn::Result<GeneratedValue>;

/// Code for one staged expression and the information its consumers need before tracing determines its type. Keeping
/// these together lets a branch return a local alias without leaking the local into the enclosing scope.
#[derive(Debug)]
struct GeneratedValue {
    /// Expression that stages the value.
    tokens: TokenStream,

    /// Information about the value that is known at macro expansion time.
    kind: ValueKind,
}

impl ToTokens for GeneratedValue {
    fn to_tokens(&self, tokens: &mut TokenStream) {
        self.tokens.to_tokens(tokens);
    }
}

/// Properties of a staged value that affect how subsequent expressions are lowered.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum ValueKind {
    /// Reference to a parameter at this index in [`KernelCodeGenerator::parameters`], with its window policy.
    Parameter(usize),

    /// Scratch allocation identified by the constructor call that introduced it.
    Scratch(usize),

    /// Completion token returned by an asynchronous copy.
    Token,

    /// Grid or tile coordinate, constant dimension, or a dimension computed from them.
    Dimension,

    /// An array or dimension, including a checked helper result whose precise type is known only when tracing.
    ArrayOrDimension,

    /// No kind is guaranteed, e.g., after joining different references or in statement position.
    Unknown,
}

impl ValueKind {
    /// Returns the parameter whose window this value accesses, if known.
    fn parameter(self, parameters: &[Parameter]) -> Option<&Parameter> {
        match self {
            Self::Parameter(index) => Some(&parameters[index]),
            Self::Scratch(_) | Self::Token | Self::Dimension | Self::ArrayOrDimension | Self::Unknown => None,
        }
    }

    /// Returns the information common to both incoming values at a control flow join.
    fn merge(self, other: Self) -> Self {
        match (self, other) {
            (left, right) if left == right => left,
            (Self::Parameter(_) | Self::Scratch(_) | Self::Token | Self::Unknown, _)
            | (_, Self::Parameter(_) | Self::Scratch(_) | Self::Token | Self::Unknown) => Self::Unknown,
            (Self::Dimension | Self::ArrayOrDimension, Self::Dimension | Self::ArrayOrDimension) => {
                Self::ArrayOrDimension
            }
        }
    }
}

/// How a binary operator or function dispatches to its `ryft-core` capability. Dimension operations lift static
/// expressions as dimensions and propagate that kind to subsequent expressions. Powers need a separate rule because
/// kernels require array inputs even though the core `Pow` capability also accepts a pair of dimensions.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum BinaryFunction {
    Array(&'static str),
    ArrayOrDimension(&'static str),
    Pow,
}

/// Returns `true` if `expression` is a scalar literal, which may be negated.
fn is_scalar_literal(expression: &syn::Expr) -> bool {
    match unparen(expression) {
        syn::Expr::Lit(syn::ExprLit { lit: syn::Lit::Int(_) | syn::Lit::Float(_) | syn::Lit::Bool(_), .. }) => true,
        syn::Expr::Unary(syn::ExprUnary { op: syn::UnOp::Neg(_), expr, .. }) => {
            matches!(unparen(expr), syn::Expr::Lit(syn::ExprLit { lit: syn::Lit::Int(_) | syn::Lit::Float(_), .. }))
        }
        _ => false,
    }
}

/// Returns the unqualified scalar name or the primitive named through `core::primitive` or `std::primitive`. Arbitrary
/// paths ending in a primitive name may refer to a different type.
fn scalar_type_name(r#type: &syn::Type) -> Option<syn::Ident> {
    let syn::Type::Path(syn::TypePath { qself: None, path, .. }) = unparen_type(r#type) else {
        return None;
    };

    if let Some(name) = path.get_ident() {
        return Some(name.unraw());
    }

    let mut segments = path.segments.iter();
    let (root, module, name) = (segments.next()?, segments.next()?, segments.next()?);
    if segments.next().is_some()
        || !(root.ident == "core" || root.ident == "std")
        || module.ident != "primitive"
        || path.segments.iter().any(|segment| !segment.arguments.is_none())
    {
        return None;
    }

    let name = name.ident.unraw();
    (name == "usize" || ELEMENT_TYPES.iter().any(|(_, rust, primitive)| *primitive && name == rust)).then_some(name)
}

/// Returns the `ScalarLiteral` variant name (i.e., `Integer` or `FloatingPoint`) and the decimal spelling of
/// `expression` if it is an integer or floating-point literal without a type suffix, which may be negated. The spelling
/// has no digit separators and starts with `-` when the literal is negated. An integer literal is spelled in base 10
/// whatever its radix, and it may exceed every Rust integer type, because the element type that it takes is only known
/// where the kernel is staged.
fn unsuffixed_literal(expression: &syn::Expr) -> Option<(&'static str, String)> {
    let (sign, literal) = match unparen(expression) {
        syn::Expr::Unary(syn::ExprUnary { op: syn::UnOp::Neg(_), expr, .. }) => ("-", unparen(expr)),
        expression => ("", expression),
    };
    match literal {
        syn::Expr::Lit(syn::ExprLit { lit: syn::Lit::Int(literal), .. }) if literal.suffix().is_empty() => {
            Some(("Integer", format!("{}{}", sign, literal.base10_digits())))
        }
        syn::Expr::Lit(syn::ExprLit { lit: syn::Lit::Float(literal), .. }) if literal.suffix().is_empty() => {
            Some(("FloatingPoint", format!("{}{}", sign, literal.base10_digits())))
        }
        _ => None,
    }
}

/// Returns `expression` without surrounding parentheses and invisible macro groups.
fn unparen(mut expression: &syn::Expr) -> &syn::Expr {
    loop {
        match expression {
            syn::Expr::Group(group) => expression = &group.expr,
            syn::Expr::Paren(paren) => expression = &paren.expr,
            _ => return expression,
        }
    }
}

/// Removes parentheses and the invisible groups that declarative macros put around forwarded type fragments.
fn unparen_type(mut r#type: &syn::Type) -> &syn::Type {
    loop {
        match r#type {
            syn::Type::Group(group) => r#type = &group.elem,
            syn::Type::Paren(paren) => r#type = &paren.elem,
            _ => return r#type,
        }
    }
}

/// Returns the identifier that `expression` consists of, if it consists of a single identifier.
fn identifier(expression: &syn::Expr) -> Option<syn::Ident> {
    match unparen(expression) {
        syn::Expr::Path(syn::ExprPath { qself: None, path, .. }) => path.get_ident().cloned(),
        _ => None,
    }
}

/// Returns `true` if `name` uses the reserved prefix of generated identifiers, in either spelling. Refer to
/// [`same_name`] for more information.
fn is_reserved(name: &syn::Ident) -> bool {
    name.unraw().to_string().starts_with(RESERVED_PREFIX)
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use pretty_assertions::assert_eq;
    use proc_macro2::{Delimiter, Group, TokenTree};
    use syn::parse_quote;

    use super::*;

    /// Returns the kernel function that most tests generate code for, which has two inputs and a tiled output.
    fn function() -> syn::ItemFn {
        parse_quote! {
            /// Gathers rows.
            #[cfg(feature = "kernels")]
            #[cfg_attr(feature = "kernels", inline)]
            pub fn gather(
                #[input(data_type = F32, rank = 2)] left: &Array,
                #[input(data_type = I32, rank = 1)] indices: &Array,
                #[output(data_type = F32, shape = [indices.shape()[0], 32], tile = [8, 32], boundary = masked)]
                output: &mut Array,
            ) {}
        }
    }

    /// Returns a [`KernelCodeGenerator`] for [`function`] that names the kernel namespace `kernels`.
    pub(super) fn generator() -> KernelCodeGenerator {
        KernelParser::new(quote!(crate = "kernels")).extract_code_generator(&function()).unwrap()
    }

    /// Returns the kernel function with a grid, block windows, a `prefetch` parameter, and two results that the tests
    /// of mapped calls generate code for.
    fn mapped_function() -> syn::ItemFn {
        parse_quote! {
            pub fn update(
                #[input(data_type = F32, rank = 2, block = [8, 32], index = [i, k], boundary = masked)] left: &Array,
                #[prefetch(data_type = I32)] offset: &Array,
                #[inout(data_type = F32, rank = 1, block = [8], start = [offset + i * 8])] state: &mut Array,
                #[output(data_type = I32, shape = [left.shape()[0]], block = [8], index = [i])] output: &mut Array,
            ) {}
        }
    }

    /// Returns a [`KernelCodeGenerator`] for [`mapped_function`] with the grid `(i, k)`, where `k` is sequential, that
    /// names the kernel namespace `kernels`.
    pub(super) fn mapped_generator() -> KernelCodeGenerator {
        KernelParser::new(quote!(crate = "kernels", grid(i = left.shape()[0].div_ceil(8), k = sequential(4))))
            .extract_code_generator(&mapped_function())
            .unwrap()
    }

    /// Returns the top-level [`Scope`] of [`function`] with an additional mutable `accumulator` local.
    pub(super) fn scope() -> Scope {
        let mut scope = Scope::new(
            ["left", "indices", "output"]
                .into_iter()
                .enumerate()
                .map(|(index, name)| Binding::parameter(format_ident!("{name}"), index))
                .collect(),
        );
        scope.bindings.push(Binding::local(format_ident!("accumulator"), true));
        scope
    }

    /// Returns the top-level [`Scope`] of [`mapped_function`].
    pub(super) fn mapped_scope() -> Scope {
        Scope::new(vec![
            Binding::parameter(format_ident!("left"), 0),
            Binding::parameter(format_ident!("state"), 2),
            Binding::parameter(format_ident!("output"), 3),
            Binding::dimension(format_ident!("i")),
            Binding::dimension(format_ident!("k")),
            Binding::local(format_ident!("offset"), false),
        ])
    }

    /// Returns the documentation of the definition module and of the `definition` function of the kernel `name`.
    fn definition_documentation(name: &str) -> (String, String) {
        (
            format!(
                " Definition of the `{name}` kernel, which can be inspected, verified, and compiled independently of \
                the `{name}` kernel function.",
            ),
            format!(
                " Builds the definition of the `{name}` kernel from the argument types in declaration order.\n\n\
                # Errors\n\n\
                Returns a `KernelError` if the types or shapes violate the kernel annotations, the grid or windows \
                are invalid, or tracing the body fails.",
            ),
        )
    }

    /// Returns the expected lookup of one axis on an input type before the enclosing expression propagates errors.
    pub(super) fn input_extent(input: &str, axis: usize) -> TokenStream {
        let input = format_ident!("{input}");
        quote! {
            #input.shape().dimensions()[#axis].value().ok_or_else(|| {
                kernels::KernelError::Type(kernels::__private::core::TypeError::invalid(
                    "kernel shape metadata requires a static axis extent",
                ))
            })
        }
    }

    /// Returns the construction of the provenance scope that the generated code records for each source location.
    pub(super) fn provenance() -> TokenStream {
        quote! {
            kernels::__private::core::ProvenanceScope::new(
                ::core::concat!(::core::file!(), ":", ::core::line!(), ":", ::core::column!())
            )
        }
    }

    /// Returns the lowering of `value` under the provenance scope that [`KernelCodeGenerator::generate_value`] adds.
    pub(super) fn scoped(value: TokenStream) -> TokenStream {
        let provenance = provenance();
        quote! {
            __kernel_context.invoke_with_provenance_scope(
                #provenance,
                || ::core::result::Result::Ok::<_, kernels::__private::core::ProgramError>(#value),
            )?
        }
    }

    /// Returns the lowering of the literal `literal` under the provenance scope of its expression.
    pub(super) fn scoped_literal(literal: TokenStream) -> TokenStream {
        scoped(quote! {
            __kernel_context.lift(kernels::__private::core::ArrayIrValue::Array(
                kernels::__private::core::Array::scalar(#literal)?
            ))?
        })
    }

    /// Returns the lowering of the constant dimension `extent` under the provenance scope of its expression.
    pub(super) fn scoped_dimension(extent: usize) -> TokenStream {
        scoped(quote! {
            __kernel_context.lift(kernels::__private::core::ArrayIrValue::Dimension(
                kernels::__private::core::DimensionValue::constant(#extent)?,
            ))?
        })
    }

    /// Returns the lowering of the unsuffixed literal with spelling `literal` of the provided `kind` (i.e., `Integer`
    /// or `FloatingPoint`), which takes the type of the other input of its operation, under the provenance scope of its
    /// expression.
    pub(super) fn scoped_input_literal(kind: &str, literal: TokenStream) -> TokenStream {
        let kind = format_ident!("{kind}");
        scoped(quote! {
            __kernel_context.lift(kernels::__private::core::ArrayIrValue::Array(
                kernels::__private::ScalarLiteral::#kind(#literal).into_scalar_for_type(&__kernel_input_type)?
            ))?
        })
    }

    /// Returns `operation` evaluated after the input `input`, whose type the unsuffixed literals of `operation` take.
    pub(super) fn with_input(input: TokenStream, operation: TokenStream) -> TokenStream {
        quote!({
            let __kernel_input = #input;
            let __kernel_input_type =
                kernels::__private::core::Typed::r#type(&__kernel_input).into_owned();
            #operation
        })
    }

    /// Returns `tokens` wrapped in the invisible group that declarative macros wrap around forwarded fragments.
    pub(super) fn invisible_group(tokens: TokenStream) -> syn::Expr {
        syn::parse2(TokenTree::Group(Group::new(Delimiter::None, tokens)).into()).unwrap()
    }

    /// Extracts the parameters of a valid signature, checking that none of the declarations produced diagnostics.
    fn parameters(signature: syn::Signature) -> Vec<Parameter> {
        let mut parser = KernelParser::new(quote!());
        let parameters = parser.extract_parameters(&signature);
        assert!(parser.errors.is_empty(), "{:?}", parser.errors);
        parameters
    }

    /// Returns the message of the error that extracting a kernel parameter from `argument` reports.
    fn parameter_error(argument: syn::FnArg) -> String {
        let syn::FnArg::Typed(argument) = argument else { panic!("expected a typed function argument") };
        KernelParser::extract_parameter(&argument, &syn::Generics::default(), &[])
            .err()
            .unwrap()
            .to_string()
    }

    /// Returns the [`Parameter`] that is extracted from `argument`.
    fn parameter(argument: syn::FnArg) -> Parameter {
        let syn::FnArg::Typed(argument) = argument else { panic!("expected a typed function argument") };
        KernelParser::extract_parameter(&argument, &syn::Generics::default(), &[]).unwrap()
    }

    #[test]
    fn test_kernel_code_generator_generate_kernel_impl() {
        let expansion = syn::parse2::<syn::File>(KernelCodeGenerator::generate_kernel_impl(
            quote!(crate = "kernels"),
            quote! {
                pub fn copy(
                    #[input(data_type = F32, rank = 1)] input: &Array,
                    #[output(data_type = F32, shape = [input.shape()[0]])] output: &mut Array,
                ) {
                    output.store(input.load());
                }
            },
        ))
        .unwrap();
        let [syn::Item::Fn(callable), syn::Item::Mod(module)] = expansion.items.as_slice() else {
            panic!("expected a callable and its definition module");
        };
        assert_eq!(callable.sig.ident, "copy");
        assert_eq!(module.ident, callable.sig.ident);
        assert_eq!(module.vis, callable.vis);
        assert_eq!(module.vis.to_compact_string(), "pub");

        let (_, items) = module.content.as_ref().unwrap();
        let [syn::Item::Use(_), syn::Item::Struct(binder), syn::Item::Impl(implementation), functions @ ..] =
            items.as_slice()
        else {
            panic!("expected the imports, binder and companion functions");
        };
        assert_eq!(binder.ident, "Binder");
        assert_eq!(binder.vis.to_compact_string(), "pub");
        assert_eq!(implementation.self_ty.to_compact_string(), "Binder");
        let methods = implementation
            .items
            .iter()
            .map(|item| {
                let syn::ImplItem::Fn(method) = item else { panic!("expected a binder method") };
                assert_eq!(method.vis.to_compact_string(), "pub");
                (method.sig.ident.to_string(), method)
            })
            .collect::<BTreeMap<_, _>>();
        assert_eq!(methods.keys().map(String::as_str).collect::<Vec<_>>(), ["bind", "contract"]);
        let contract: Vec<syn::Stmt> = parse_quote! {
            self.signature.contract(__kernel_name, __kernel_version, __kernel_environment, __kernel_numerics)
        };
        assert_eq!(methods["contract"].block.stmts, contract);

        // The checker captures neither the binder nor the input. A single input and result are passed directly.
        let signature: syn::Signature = parse_quote! {
            fn bind<__KernelValue: kernels::KernelCall>(&self, input: &__KernelValue) -> ::core::result::Result<(
                __KernelValue,
                impl ::core::ops::FnOnce(::std::vec::Vec<__KernelValue>)
                    -> ::core::result::Result<__KernelValue, kernels::__private::core::ProgramError>
                    + use<__KernelValue>,
            ), kernels::__private::core::ProgramError>
        };
        assert_eq!(methods["bind"].sig, signature);
        let bind: Vec<syn::Stmt> = parse_quote! {
            let __kernel_finish = self.signature.bind::<__KernelValue, 1, _>(
                &[("input", input)],
                |[__kernel_output_0]| __kernel_output_0,
            )?;
            ::core::result::Result::Ok((input.clone(), __kernel_finish))
        };
        assert_eq!(methods["bind"].block.stmts, bind);

        let functions = functions
            .iter()
            .map(|item| {
                let syn::Item::Fn(function) = item else { panic!("expected a companion function") };
                assert_eq!(function.vis.to_compact_string(), "pub");
                (function.sig.ident.to_string(), function)
            })
            .collect::<BTreeMap<_, _>>();
        assert_eq!(
            functions.keys().map(String::as_str).collect::<Vec<_>>(),
            ["definition", "inline_pullback_for_accumulation", "prepare", "specialize"],
        );

        // Only the definition receives the unplaced type. Preparation reuses the resulting binder.
        let specialize: Vec<syn::Stmt> = parse_quote! {
            let __kernel_input_type = input.clone()
                .with_sharding(::core::option::Option::<kernels::__private::core::Sharding>::None)
                .map_err(kernels::__private::core::TypeError::from)?;
            let __kernel_definition = self::definition(&__kernel_input_type)
                .map_err(kernels::__private::core::ProgramError::custom)?;
            let __kernel_signature = kernels::__private::KernelSignature::new(&__kernel_definition, &[input])?;
            ::core::result::Result::Ok((__kernel_definition, self::Binder { signature: __kernel_signature }))
        };
        assert_eq!(functions["specialize"].block.stmts, specialize);
        let prepare: Vec<syn::Stmt> = parse_quote! {
            let (__kernel_definition, __kernel_binder) = self::specialize(
                &kernels::__private::core::Typed::r#type(input)
            )?;
            let (__kernel_inputs, __kernel_finish) = __kernel_binder.bind::<__KernelValue>(input)?;
            ::core::result::Result::Ok((__kernel_definition, __kernel_inputs, __kernel_finish))
        };
        assert_eq!(functions["prepare"].block.stmts, prepare);

        // The pullback infers the same physical type as the callable, then uses the original placed values.
        let pullback: Vec<syn::Stmt> = parse_quote! {
            let [input] = *__kernel_primals;
            let __kernel_input_type = kernels::__private::core::Typed::r#type(input).into_owned()
                .with_sharding(::core::option::Option::<kernels::__private::core::Sharding>::None)
                .map_err(kernels::__private::core::TypeError::from)?;
            let __kernel_definition = self::definition(&__kernel_input_type)
                .map_err(kernels::__private::core::ProgramError::custom)?;
            __kernel_definition.inline_pullback_for_accumulation(
                __kernel_primals, __kernel_input_indices, __kernel_seeds, __kernel_saved_outputs,
            )
        };
        assert_eq!(functions["inline_pullback_for_accumulation"].block.stmts, pullback);

        // Invalid kernels expand to diagnostics without emitting either generated item.
        assert_eq!(
            KernelCodeGenerator::generate_kernel_impl(
                quote!(),
                quote!(
                    fn invalid() {}
                )
            )
            .to_string(),
            quote!(::core::compile_error! { "kernels require at least one `output` or `inout` parameter" }).to_string(),
        );
        assert_eq!(
            KernelCodeGenerator::generate_kernel_impl(
                quote!(grid(output = 2)),
                quote!(
                    fn invalid(#[output(data_type = F32, shape = [2])] output: &mut Array) {}
                )
            )
            .to_string(),
            quote!(::core::compile_error! { "kernel grid axis names cannot collide with parameter names" }).to_string(),
        );
    }

    #[test]
    fn test_kernel_code_generator_generate_kernel_impl_extension() {
        let module = syn::parse2::<syn::ItemMod>(KernelCodeGenerator::generate_kernel_impl(
            quote!(crate = "self::kernels", extension = super::Family<self::Operation>),
            quote! {
                /// Uses a custom operation family.
                #[allow(dead_code)]
                #[cfg(feature = "kernels")]
                #[deprecated(note = "use the new kernel")]
                #[inline]
                pub fn copy(
                    #[input(data_type = F32, rank = 1)] input: &Array,
                    #[output(data_type = F32, shape = [input.shape()[0]])] output: &mut Array,
                ) {
                    output.store(input.load());
                }
            },
        ))
        .unwrap();
        assert_eq!(module.ident, "copy");
        assert_eq!(module.vis.to_compact_string(), "pub");
        let attributes = module.attrs;
        assert_eq!(
            quote!(#(#attributes)*).to_string(),
            quote! {
                #[doc = " Definition of the `copy` kernel for verification and compilation with its operation family."]
                /// Uses a custom operation family.
                #[cfg(feature = "kernels")]
            }
            .to_string(),
        );
        let (_, items) = module.content.unwrap();
        let [syn::Item::Use(_), syn::Item::Fn(definition)] = items.as_slice() else {
            panic!("expected a single definition and its imports");
        };
        assert_eq!(definition.sig.ident, "definition");
        let (_, documentation) = definition_documentation("copy");
        let attributes = &definition.attrs;
        assert_eq!(
            quote!(#(#attributes)*).to_string(),
            quote! {
                #[doc = #documentation]
                #[allow(clippy::cloned_ref_to_slice_refs, clippy::needless_question_mark)]
                #[allow(dead_code)]
                #[deprecated(note = "use the new kernel")]
                #[inline]
            }
            .to_string(),
        );
        assert_eq!(
            definition.sig.output.to_compact_string(),
            quote! {
                -> ::core::result::Result<
                    super::kernels::KernelDefinition<super::super::Family<super::Operation>>,
                    super::kernels::KernelError
                >
            }
            .to_compact_string(),
        );
    }

    #[test]
    fn test_kernel_code_generator_generate_kernel_impl_peer() {
        let module = syn::parse2::<syn::ItemMod>(KernelCodeGenerator::generate_kernel_impl(
            quote!(crate = "kernels"),
            quote! {
                fn copy(
                    #[input(data_type = F32, rank = 1)] input: &Array,
                    #[input(peer = input)] remote: &Array,
                    #[output(data_type = F32, shape = [remote.shape()[0]])] output: &mut Array,
                ) {
                    output.store(remote.load());
                }
            },
        ))
        .unwrap();
        let (_, items) = module.content.unwrap();
        let [syn::Item::Use(_), syn::Item::Fn(definition)] = items.as_slice() else {
            panic!("expected a single definition and its imports");
        };
        let signature: syn::Signature = parse_quote! {
            fn definition(
                input: &kernels::__private::core::ArrayType
            ) -> ::core::result::Result<kernels::PeerKernel, kernels::KernelError>
        };
        assert_eq!(definition.sig, signature);
    }

    #[test]
    fn test_kernel_code_generator_generate_peer_ranks() {
        for (inputs, expected) in [
            (
                quote!(#[input(gather = local, ranks = 2 * combined.shape()[0])] combined: &Array),
                "`ranks` cannot depend on the gathered shape",
            ),
            (
                quote!(#[input(sum = local, ranks = local.shape()[0] > 2)] combined: &Array),
                "unsupported shape metadata operator",
            ),
            (
                quote! {
                    #[input(peer = local, ranks = 2)] combined: &Array,
                    #[output(peer, ranks = 4, data_type = I32, shape = [1])] extra: &mut Array
                },
                "only one kernel parameter can specify `ranks`",
            ),
        ] {
            let error = KernelCodeGenerator::generate(
                quote!(),
                quote! {
                    fn copy(
                        #[input(data_type = I32, rank = 1)] local: &Array,
                        #inputs,
                        #[output(data_type = I32, shape = [combined.shape()[0]])] output: &mut Array,
                    ) {
                        output.store(combined.load());
                    }
                },
            )
            .unwrap_err();
            assert_eq!(error.to_string(), expected);
        }
    }

    #[test]
    fn test_kernel_code_generator_generate_kernel_impl_symbolic_grid() {
        let module = syn::parse2::<syn::ItemMod>(KernelCodeGenerator::generate_kernel_impl(
            quote! {
                crate = "self::kernels", extension = self::Family,
                grid(i = symbolic(rows), j = sequential(symbolic(r#rows)), k = parallel(symbolic(columns))),
            },
            quote! {
                /// Updates a rectangle.
                #[inline]
                pub(super) fn update<const WIDTH: usize>(
                    #[inout(data_type = I32, rank = 2)] state: &mut Array,
                ) {}
            },
        ))
        .unwrap();
        assert_eq!(module.vis.to_compact_string(), "pub(super)");
        let (_, items) = module.content.unwrap();
        let [syn::Item::Use(_), syn::Item::Fn(definition)] = items.as_slice() else {
            panic!("expected a single definition and its imports");
        };
        assert!(definition.attrs.iter().any(|attribute| attribute.path().is_ident("inline")));
        let signature: syn::Signature = parse_quote! {
            fn definition<const WIDTH: usize>(
                state: &super::kernels::__private::core::ArrayType,
                rows: &super::kernels::__private::core::DimensionVariable,
                columns: &super::kernels::__private::core::DimensionVariable
            ) -> ::core::result::Result<super::kernels::KernelDefinition<super::Family>, super::kernels::KernelError>
        };
        assert_eq!(definition.sig, signature);
    }

    #[test]
    fn test_kernel_code_generator_rebase_definition_paths() {
        let KernelParser { kernels, requirement, grid, errors, .. } = KernelParser::new(quote!(
            crate = "super::kernels",
            requires = self::WIDTH == crate::WIDTH,
            grid(i = super::COUNT),
        ));
        assert!(errors.is_empty());
        let parameters = vec![parameter(parse_quote!(
            #[output(data_type = I32, shape = [super::WIDTH], block = [self::SIZE], index = [i + super::OFFSET])]
            output: &mut Array
        ))];
        let mut generator = KernelCodeGenerator::new(kernels, requirement, grid, parameters);
        let mut body = parse_quote!({
            output.store(zeros::<self::Element>([super::SIZE]));
            output.store(zeros::<<self::Marker as super::Types>::Element>([]));
            #[pipeline(self::COUNT, stages = super::STAGES, window = self::WIDTH)]
            for (_, tile) in input {}
        });
        generator.rebase_definition_paths(&mut body);
        assert_eq!(generator.kernels.to_compact_string(), "super::super::kernels");
        assert_eq!(generator.core.to_compact_string(), "super::super::kernels::__private::core");
        assert_eq!(generator.requirement.as_ref().unwrap().to_compact_string(), "super::WIDTH==crate::WIDTH");
        let GridExtent::Static(extent) = &generator.axes()[0].extent else { panic!("expected a static extent") };
        assert_eq!(extent.to_compact_string(), "super::super::COUNT");
        let output = &generator.parameters[0];
        let ShapeAnnotation::Shape(shape) = &output.shape else { panic!("expected an output shape") };
        let Window::Block(block) = &output.window else { panic!("expected a block window") };
        assert_eq!(shape.to_compact_string(), "[super::super::WIDTH]");
        assert_eq!(block.shape.to_compact_string(), "[super::SIZE]");
        assert_eq!(block.expressions[0].to_compact_string(), "i+super::super::OFFSET");
        let expected: syn::Block = parse_quote!({
            output.store(zeros::<super::Element>([super::super::SIZE]));
            output.store(zeros::<<super::Marker as super::super::Types>::Element>([]));
            #[pipeline(super::COUNT, stages = super::super::STAGES, window = super::WIDTH)]
            for (_, tile) in input {}
        });
        assert_eq!(body.to_compact_string(), expected.to_compact_string());
    }

    #[test]
    fn test_kernel_code_generator_rebase_definition_paths_binder() {
        // A type or module from the author's scope needs qualification. A bare value keeps its original binding.
        let mut generator = generator();
        let mut body = parse_quote!({
            let Binder = zeros::<Binder>([Binder::SIZE]);
            output.store(Binder::project(Binder));
            output.store(r#Binder::project(r#Binder));
        });
        generator.rebase_definition_paths(&mut body);
        let expected: syn::Block = parse_quote!({
            let Binder = zeros::<super::Binder>([super::Binder::SIZE]);
            output.store(super::Binder::project(Binder));
            output.store(super::r#Binder::project(r#Binder));
        });
        assert_eq!(body, expected);

        // A generic element type shadows the generated type inside the kernel definition.
        generator.generics = parse_quote!(<Binder: ArrayElement>);
        let mut body: syn::Block = parse_quote!({
            output.store(zeros::<Binder>([1]));
        });
        let expected = body.clone();
        generator.rebase_definition_paths(&mut body);
        assert_eq!(body, expected);
    }

    #[test]
    fn test_kernel_code_generator_arguments() {
        assert_eq!(
            mapped_generator().arguments().map(|parameter| parameter.name.to_string()).collect::<Vec<_>>(),
            vec!["left", "offset", "state"],
        );
    }

    #[test]
    fn test_kernel_code_generator_references() {
        assert_eq!(
            mapped_generator().references().map(|parameter| parameter.name.to_string()).collect::<Vec<_>>(),
            vec!["left", "state", "output"],
        );
    }

    #[test]
    fn test_kernel_code_generator_prefetches() {
        assert_eq!(
            mapped_generator().prefetches().map(|parameter| parameter.name.to_string()).collect::<Vec<_>>(),
            vec!["offset"],
        );
    }

    #[test]
    fn test_kernel_code_generator_axes() {
        assert_eq!(
            mapped_generator().axes().iter().map(|axis| axis.name.to_string()).collect::<Vec<_>>(),
            vec!["i", "k"],
        );
        assert!(generator().axes().is_empty());
    }

    #[test]
    fn test_kernel_code_generator_generates_inline_pullback() {
        let square = parse_quote! {
            fn square(
                #[input(data_type = F32, rank = 0)] x: &Array,
                #[output(data_type = F32, shape = [])] y: &mut Array,
            ) {
                y.store(x.load() * x.load());
            }
        };
        let portable = KernelParser::new(quote!()).extract_code_generator(&square).unwrap();
        assert!(portable.generates_inline_pullback());

        // Both an explicit grid and an output tile introduce traversal outside the body.
        let gridded = KernelParser::new(quote!(grid(i = 1))).extract_code_generator(&square).unwrap();
        assert!(!gridded.generates_inline_pullback());
        assert!(!generator().generates_inline_pullback());

        let mut launch = portable;
        launch.parameters[0].access = Access::Inout;
        assert!(!launch.generates_inline_pullback());
        launch.parameters[0].access = Access::Prefetch;
        assert!(!launch.generates_inline_pullback());
        launch.parameters.remove(0);
        assert!(!launch.generates_inline_pullback());
    }

    #[test]
    fn test_kernel_code_generator_tiled_output() {
        assert_eq!(generator().tiled_output().unwrap().name, "output");
        assert!(mapped_generator().tiled_output().is_none());
    }

    #[test]
    fn test_kernel_code_generator_generate_callable() {
        assert_eq!(
            generator().generate_callable(&function(), false).to_string(),
            quote! {
                /// Gathers rows.
                #[allow(clippy::cloned_ref_to_slice_refs)]
                #[cfg(feature = "kernels")]
                #[cfg_attr(feature = "kernels", inline)]
                pub fn gather<__KernelValue: kernels::KernelCall>(left: &__KernelValue, indices: &__KernelValue)
                    -> ::core::result::Result<__KernelValue, kernels::__private::core::ProgramError>
                {
                    let __kernel_left_type = kernels::__private::core::Typed::r#type(left)
                        .into_owned()
                        .with_sharding(::core::option::Option::<kernels::__private::core::Sharding>::None)
                        .map_err(kernels::__private::core::TypeError::from)?;
                    let __kernel_indices_type = kernels::__private::core::Typed::r#type(indices)
                        .into_owned()
                        .with_sharding(::core::option::Option::<kernels::__private::core::Sharding>::None)
                        .map_err(kernels::__private::core::TypeError::from)?;
                    let __kernel_definition = gather::definition(&__kernel_left_type, &__kernel_indices_type)
                        .map_err(kernels::__private::core::ProgramError::custom)?;
                    let __kernel_outputs = <__KernelValue as kernels::KernelCall>::call_kernel(
                        &__kernel_definition,
                        &[left.clone(), indices.clone()],
                    )?;
                    let [__kernel_output_0] = <[__KernelValue; 1] as ::core::convert::TryFrom<_>>::try_from(
                        __kernel_outputs,
                    ).map_err(|__kernel_outputs| kernels::__private::core::ProgramError::InvalidOutputCount {
                        expected: 1,
                        actual: __kernel_outputs.len(),
                    })?;
                    ::core::result::Result::Ok(__kernel_output_0)
                }
            }
            .to_string(),
        );

        // The call receives the prefetched values last, and several results are returned as a tuple.
        assert_eq!(
            mapped_generator().generate_callable(&mapped_function(), false).to_string(),
            quote! {
                #[allow(clippy::cloned_ref_to_slice_refs)]
                pub fn update<__KernelValue: kernels::KernelCall>(
                    left: &__KernelValue,
                    offset: &__KernelValue,
                    state: &__KernelValue
                ) -> ::core::result::Result<
                    (__KernelValue, __KernelValue),
                    kernels::__private::core::ProgramError
                > {
                    let __kernel_left_type = kernels::__private::core::Typed::r#type(left)
                        .into_owned()
                        .with_sharding(::core::option::Option::<kernels::__private::core::Sharding>::None)
                        .map_err(kernels::__private::core::TypeError::from)?;
                    let __kernel_offset_type = kernels::__private::core::Typed::r#type(offset)
                        .into_owned()
                        .with_sharding(::core::option::Option::<kernels::__private::core::Sharding>::None)
                        .map_err(kernels::__private::core::TypeError::from)?;
                    let __kernel_state_type = kernels::__private::core::Typed::r#type(state)
                        .into_owned()
                        .with_sharding(::core::option::Option::<kernels::__private::core::Sharding>::None)
                        .map_err(kernels::__private::core::TypeError::from)?;
                    let __kernel_definition = update::definition(
                        &__kernel_left_type,
                        &__kernel_offset_type,
                        &__kernel_state_type
                    )
                    .map_err(kernels::__private::core::ProgramError::custom)?;
                    let __kernel_outputs = <__KernelValue as kernels::KernelCall>::call_kernel(
                        &__kernel_definition,
                        &[left.clone(), state.clone(), offset.clone()],
                    )?;
                    let [__kernel_output_0, __kernel_output_1] =
                        <[__KernelValue; 2] as ::core::convert::TryFrom<_>>::try_from(
                            __kernel_outputs,
                        ).map_err(|__kernel_outputs| kernels::__private::core::ProgramError::InvalidOutputCount {
                            expected: 2,
                            actual: __kernel_outputs.len(),
                        })?;
                    ::core::result::Result::Ok((__kernel_output_0, __kernel_output_1))
                }
            }
            .to_string(),
        );
    }

    #[test]
    fn test_kernel_code_generator_generate_definition() {
        // The module keeps only the `#[cfg]` attributes of the kernel function, and the shape requirement is checked
        // after the input types.
        let mut generator = generator();
        generator.requirement = Some(parse_quote!(left.shape()[0] == indices.shape()[0]));
        let rows = input_extent("left", 0);
        let count = input_extent("indices", 0);
        let (_, operation) = generator.generate_operation().unwrap();
        let (module_documentation, definition_documentation) = definition_documentation("gather");
        let companion = generator.generate_callable(&function(), true);
        assert_eq!(
            generator.generate_definition(&function()).unwrap().to_string(),
            quote! {
                #[doc = #module_documentation]
                #[cfg(feature = "kernels")]
                pub mod gather {
                    #[allow(unused_imports)]
                    use super::*;

                    #companion

                    #[doc = #definition_documentation]
                    #[allow(clippy::cloned_ref_to_slice_refs, clippy::needless_question_mark)]
                    pub fn definition(
                        left: &kernels::__private::core::ArrayType,
                        indices: &kernels::__private::core::ArrayType
                    ) -> ::core::result::Result<kernels::KernelDefinition, kernels::KernelError> {
                        if left.data_type() != kernels::__private::core::DataType::F32
                            || left.rank() != 2usize
                        {
                            return ::core::result::Result::Err(kernels::KernelError::Type(
                                kernels::__private::core::TypeError::invalid(
                                    "kernel input `left` requires data type `F32` and rank `2`"
                                ),
                            ));
                        }
                        if indices.data_type() != kernels::__private::core::DataType::I32
                            || indices.rank() != 1usize
                        {
                            return ::core::result::Result::Err(kernels::KernelError::Type(
                                kernels::__private::core::TypeError::invalid(
                                    "kernel input `indices` requires data type `I32` and rank `1`"
                                ),
                            ));
                        }
                        if !(#rows? == #count?) {
                            return ::core::result::Result::Err(kernels::KernelError::Type(
                                kernels::__private::core::TypeError::invalid(
                                    "kernel shape requirement is not satisfied"
                                ),
                            ));
                        }
                        let __kernel_output_type = kernels::__private::core::ArrayType::new_static(
                            kernels::__private::core::DataType::F32,
                            [#count?, 32]
                        )
                        .with_memory(left.memory());
                        let __kernel_operation = #operation;
                        kernels::__private::trace_kernel(
                            __kernel_operation,
                            |(__kernel_references, __kernel_coordinates, __kernel_prefetched)| {
                                let __kernel_context = __kernel_references[0].context().clone();
                                #[allow(unused_variables)]
                                let left = __kernel_references[0usize].clone();
                                #[allow(unused_variables)]
                                let indices = __kernel_references[1usize].clone();
                                #[allow(unused_variables)]
                                let output = __kernel_references[2usize].clone();
                                ::core::result::Result::Ok(())
                            },
                        )
                    }
                }
            }
            .to_string(),
        );
    }

    #[test]
    fn test_kernel_code_generator_generate_definition_mapped() {
        // Every argument is checked and every output type is constructed, and the grid coordinates and prefetched
        // values are bound after the references.
        let generator = mapped_generator();
        let (_, operation) = generator.generate_operation().unwrap();
        let (module_documentation, definition_documentation) = definition_documentation("update");
        let companion = generator.generate_callable(&mapped_function(), true);
        let rows = input_extent("left", 0);
        let check = |name: &str, kind: &str, data_type: &str, rank: usize| {
            let name = format_ident!("{}", name);
            let message = format!("kernel {kind} `{name}` requires data type `{data_type}` and rank `{rank}`");
            let data_type = format_ident!("{}", data_type);
            quote! {
                if #name.data_type() != kernels::__private::core::DataType::#data_type
                    || #name.rank() != #rank
                {
                    return ::core::result::Result::Err(kernels::KernelError::Type(
                        kernels::__private::core::TypeError::invalid(#message),
                    ));
                }
            }
        };
        let checks = [check("left", "input", "F32", 2), check("offset", "prefetch", "I32", 0)];
        let checks = checks.into_iter().chain([check("state", "inout", "F32", 1)]);
        assert_eq!(
            generator.generate_definition(&mapped_function()).unwrap().to_string(),
            quote! {
                #[doc = #module_documentation]
                pub mod update {
                    #[allow(unused_imports)]
                    use super::*;

                    #companion

                    #[doc = #definition_documentation]
                    #[allow(clippy::cloned_ref_to_slice_refs, clippy::needless_question_mark)]
                    pub fn definition(
                        left: &kernels::__private::core::ArrayType,
                        offset: &kernels::__private::core::ArrayType,
                        state: &kernels::__private::core::ArrayType
                    ) -> ::core::result::Result<kernels::KernelDefinition, kernels::KernelError> {
                        #(#checks)*
                        let __kernel_output_type = kernels::__private::core::ArrayType::new_static(
                            kernels::__private::core::DataType::I32,
                            [#rows?]
                        )
                        .with_memory(left.memory());
                        let __kernel_operation = #operation;
                        kernels::__private::trace_kernel(
                            __kernel_operation,
                            |(__kernel_references, __kernel_coordinates, __kernel_prefetched)| {
                                let __kernel_context = __kernel_references[0].context().clone();
                                #[allow(unused_variables)]
                                let left = __kernel_references[0usize].clone();
                                #[allow(unused_variables)]
                                let state = __kernel_references[1usize].clone();
                                #[allow(unused_variables)]
                                let output = __kernel_references[2usize].clone();
                                #[allow(unused_variables)]
                                let i = __kernel_coordinates[0usize].clone();
                                #[allow(unused_variables)]
                                let k = __kernel_coordinates[1usize].clone();
                                #[allow(unused_variables)]
                                let offset = __kernel_prefetched[0usize].clone();
                                ::core::result::Result::Ok(())
                            },
                        )
                    }
                }
            }
            .to_string(),
        );
    }

    #[test]
    fn test_kernel_code_generator_generate_operation() {
        assert_eq!(
            generator().generate_operation().unwrap().1.to_string(),
            quote! {
                kernels::KernelCallOperation::from_tiled_output(
                    &[left.clone(), indices.clone()],
                    __kernel_output_type,
                    2usize,
                    ([8, 32]).to_vec(),
                    kernels::BoundaryPolicy::Masked,
                )?
            }
            .to_string(),
        );

        // Kernels without a grid, block windows, and `prefetch` parameters run one program over whole arrays.
        let mut generator = generator();
        generator.parameters[2].window = Window::WholeArray;
        assert_eq!(
            generator.generate_operation().unwrap().1.to_string(),
            quote!({
                let __kernel_parameters = ::std::vec![
                    kernels::KernelParameter::whole_array(left.clone(), kernels::KernelParameterAccess::ReadOnly)?,
                    kernels::KernelParameter::whole_array(indices.clone(), kernels::KernelParameterAccess::ReadOnly)?,
                    kernels::KernelParameter::whole_array(
                        __kernel_output_type,
                        kernels::KernelParameterAccess::WriteOnly
                    )?
                ];
                kernels::KernelCallOperation::new(kernels::Grid::new(::std::vec![])?, __kernel_parameters)?
            })
            .to_string(),
        );

        // Every other kernel constructs a mapped call over its grid.
        let generator = mapped_generator();
        let blocks = generator.generate_size(&parse_quote!(left.shape()[0].div_ceil(8)), None).unwrap();
        assert_eq!(
            generator.generate_operation().unwrap().1.to_string(),
            quote! {
                kernels::KernelCallOperation::from_windows(
                    kernels::Grid::new(::std::vec![
                        kernels::GridAxis::new(
                            kernels::__private::core::Dimension::Static(#blocks),
                            kernels::GridExecution::Parallel,
                        )
                        .with_name("i")?,
                        kernels::GridAxis::new(
                            kernels::__private::core::Dimension::Static(4),
                            kernels::GridExecution::Sequential,
                        )
                        .with_name("k")?
                    ])?,
                    ::std::vec![
                        (
                            left.clone(),
                            kernels::KernelParameterAccess::ReadOnly,
                            kernels::ParameterWindow::BlockIndices {
                                block_shape: ([8, 32]).to_vec(),
                                boundary: kernels::BoundaryPolicy::Masked,
                                indices: ::std::vec![
                                    kernels::MappingExpression::GridCoordinate(0usize),
                                    kernels::MappingExpression::GridCoordinate(1usize)
                                ],
                            }
                        ),
                        (
                            state.clone(),
                            kernels::KernelParameterAccess::ReadWrite,
                            kernels::ParameterWindow::ElementStarts {
                                block_shape: ([8]).to_vec(),
                                boundary: kernels::BoundaryPolicy::InBounds,
                                starts: ::std::vec![
                                    kernels::MappingExpression::Prefetch(0usize)
                                        + kernels::MappingExpression::GridCoordinate(0usize)
                                            * kernels::MappingExpression::Constant(8)
                                ],
                            }
                        ),
                        (
                            __kernel_output_type,
                            kernels::KernelParameterAccess::WriteOnly,
                            kernels::ParameterWindow::BlockIndices {
                                block_shape: ([8]).to_vec(),
                                boundary: kernels::BoundaryPolicy::InBounds,
                                indices: ::std::vec![kernels::MappingExpression::GridCoordinate(0usize)],
                            }
                        )
                    ],
                    ::std::vec![offset.clone()],
                )?
            }
            .to_string(),
        );
    }

    #[test]
    fn test_kernel_code_generator_generate_statement() {
        let generator = generator();
        let mut scope = scope();
        let mut statement = |statement| {
            generator
                .generate_statement(&statement, &mut scope)
                .map(|statement| statement.to_string())
                .map_err(|error| error.to_string())
        };

        // Expression statements, assignments, and compound assignments.
        let output = scoped(quote!(output.clone()));
        let accumulator = scoped(quote!(accumulator.clone()));
        let store = scoped(quote!(
            kernels::__private::core::ReferenceWrite::write(&(#output), &(#accumulator))?
        ));
        assert_eq!(statement(parse_quote!(output.store(accumulator);)), Ok(quote!(#store;).to_string()));
        let left = scoped(quote!(left.clone()));
        let load = scoped(quote!(kernels::__private::core::ReferenceRead::read(&(#left))?));
        assert_eq!(statement(parse_quote!(accumulator = left.load();)), Ok(quote!(accumulator = #load;).to_string()));
        let quotient = scoped(quote!(<_ as kernels::__private::core::Div>::div(&(#accumulator), &(#load))?));
        assert_eq!(
            statement(parse_quote!(accumulator /= left.load();)),
            Ok(quote!(accumulator = #quotient;).to_string())
        );

        // The right-hand side input of a compound assignment keeps its grouping, whatever the precedence of its
        // operator.
        assert_eq!(
            statement(parse_quote!(accumulator *= left.load() + left.load();)),
            statement(parse_quote!(accumulator = accumulator * (left.load() + left.load());)),
        );
        assert_ne!(
            statement(parse_quote!(accumulator *= left.load() + left.load();)),
            statement(parse_quote!(accumulator = accumulator * left.load() + left.load();)),
        );
        for (compound, expanded) in [
            (parse_quote!(accumulator += left.load();), parse_quote!(accumulator = accumulator + (left.load());)),
            (parse_quote!(accumulator -= left.load();), parse_quote!(accumulator = accumulator - (left.load());)),
            (parse_quote!(accumulator %= left.load();), parse_quote!(accumulator = accumulator % (left.load());)),
            (parse_quote!(accumulator &= left.load();), parse_quote!(accumulator = accumulator & (left.load());)),
            (parse_quote!(accumulator |= left.load();), parse_quote!(accumulator = accumulator | (left.load());)),
            (parse_quote!(accumulator ^= left.load();), parse_quote!(accumulator = accumulator ^ (left.load());)),
        ] {
            assert_eq!(statement(compound), Ok(statement(expanded).unwrap()));
        }
        let comparison = scoped(quote! {
            <_ as kernels::__private::core::Compare>::compare(
                &(#accumulator), &(#load), kernels::__private::core::ComparisonDirection::Equal,
            )?
        });
        assert_eq!(statement(parse_quote!(accumulator == left.load();)), Ok(quote!(#comparison;).to_string()));

        // Parentheses and forwarded expressions do not change a statement into a value expression.
        for expression in [
            quote!(accumulator = left.load()),
            quote!(accumulator += left.load()),
            quote!(if true {
                output.store(accumulator);
            }),
            quote!(for index in 0..1 {
                accumulator += left.load();
            }),
        ] {
            let expected = statement(parse_quote!(#expression;)).unwrap();
            assert_eq!(statement(parse_quote!((#expression);)), Ok(expected.clone()));
            assert_eq!(statement(syn::Stmt::Expr(invisible_group(expression), Some(Default::default()))), Ok(expected));
        }

        // Unsupported statements and assignment targets.
        assert_eq!(
            statement(parse_quote!(println!("{}", 1);)).unwrap_err(),
            "kernel statements cannot contain items or macros",
        );
        assert_eq!(
            statement(parse_quote!(output.data = left.load();)).unwrap_err(),
            "kernel assignment requires a local name",
        );
        assert_eq!(
            statement(parse_quote!(left = accumulator;)).unwrap_err(),
            "cannot assign to immutable kernel binding `left`",
        );
        assert_eq!(statement(parse_quote!(missing = left;)).unwrap_err(), "unknown kernel binding `missing`");
        assert_eq!(
            statement(parse_quote!(__kernel_context = left;)).unwrap_err(),
            "unknown kernel binding `__kernel_context`",
        );
    }

    #[test]
    fn test_kernel_code_generator_generate_tile_coordinates() {
        let generator = generator();
        let mut scope = Scope::new(vec![Binding::parameter(format_ident!("output"), 2)]);
        assert_eq!(
            generator
                .generate_statement(&parse_quote!(let [row, column] = output.tile_index();), &mut scope)
                .unwrap()
                .to_string(),
            quote! {
                if __kernel_coordinates.len() != 2usize {
                    return ::core::result::Result::Err(kernels::__private::core::TypeError::invalid(
                        "tile coordinate binding count must equal grid rank",
                    ).into());
                }
                let row = __kernel_coordinates[0usize].clone();
                let column = __kernel_coordinates[1usize].clone();
            }
            .to_string(),
        );
        assert_eq!(
            scope
                .bindings
                .iter()
                .map(|binding| (binding.name.to_string(), binding.kind == ValueKind::Dimension))
                .collect::<Vec<_>>(),
            vec![("output".to_string(), false), ("row".to_string(), true), ("column".to_string(), true)],
        );

        // Tile coordinates must be fresh immutable names of a tiled output that are bound outside staged regions.
        let error =
            |statement, scope: &mut Scope| generator.generate_statement(&statement, scope).unwrap_err().to_string();
        assert_eq!(
            error(parse_quote!(let [row] = output.tile_index();), &mut scope),
            "kernel tile coordinates cannot shadow an existing binding",
        );
        assert_eq!(
            error(parse_quote!(let [mut depth] = output.tile_index();), &mut scope),
            "kernel tile coordinates cannot be mutable",
        );
        assert_eq!(
            error(parse_quote!(let [depth] = output.tile_index();), &mut scope.region()),
            "tile coordinates must be bound outside loops and conditionals",
        );
        assert_eq!(
            error(parse_quote!(let [depth] = output.shape();), &mut scope),
            "tile coordinates require a tiled output",
        );
        assert_eq!(
            error(parse_quote!(let [depth] = coordinates;), &mut scope),
            "kernel destructuring only supports tile coordinates",
        );
        assert_eq!(
            error(parse_quote!(let [depth, ..] = output.tile_index();), &mut scope),
            "tile coordinates require named bindings",
        );
        let mut untiled = generator;
        untiled.parameters[2].window = Window::WholeArray;
        assert_eq!(
            untiled
                .generate_statement(&parse_quote!(let [depth] = output.tile_index();), &mut scope)
                .unwrap_err()
                .to_string(),
            "tile coordinates require a tiled output",
        );
    }

    #[test]
    fn test_kernel_code_generator_generate_local() {
        let generator = generator();
        let mut scope = scope();
        let left = scoped(quote!(left.clone()));
        let load = scoped(quote!(kernels::__private::core::ReferenceRead::read(&(#left))?));
        assert_eq!(
            generator
                .generate_statement(&parse_quote!(let mut row = left.load();), &mut scope)
                .unwrap()
                .to_string(),
            quote!(let mut row = #load;).to_string(),
        );
        assert!(matches!(scope.bindings.last(), Some(Binding { name, mutable: true, .. }) if name == "row"));

        // Static metadata is evaluated even for views that are never accessed.
        assert_eq!(
            generator
                .generate_statement(&parse_quote!(let tiles = left.tiles([8, 32]).pad(0.0);), &mut scope)
                .unwrap()
                .to_string(),
            quote! {
                let __kernel_tiles_shape: &[::core::primitive::usize] = &([8, 32])[..];
                let __kernel_tiles_padding: ::core::primitive::f32 = 0.0;
            }
            .to_string(),
        );
        assert!(scope.tile(&format_ident!("tiles")).is_some());
        assert_eq!(
            generator
                .generate_statement(&parse_quote!(let head = left.slice([0..1, ..]);), &mut scope)
                .unwrap()
                .to_string(),
            quote! {
                let __kernel_head_ranges_0: &[::core::option::Option<::core::ops::Range<::core::primitive::usize>>] =
                    &[::core::option::Option::Some(0..1), ::core::option::Option::None];
            }
            .to_string(),
        );
        let head = generator.generate_reference_target(&parse_quote!(head), &scope).unwrap();
        assert_eq!(head.kind, ValueKind::Parameter(0));
        assert_eq!(
            head.tokens.to_string(),
            quote!(kernels::KernelReferenceTarget::slice_ranges(&left, __kernel_head_ranges_0)?).to_string(),
        );

        // Slices of mutable locals bind the reference that the local names at the declaration to a hidden immutable
        // binding, which the slice accesses and staged regions carry.
        generator.generate_statement(&parse_quote!(let mut source = indices;), &mut scope).unwrap();
        assert_eq!(
            generator
                .generate_statement(&parse_quote!(let saved = source.slice([0..1]);), &mut scope)
                .unwrap()
                .to_string(),
            quote! {
                let __kernel_saved_source = source.clone();
                let __kernel_saved_ranges_0: &[::core::option::Option<::core::ops::Range<::core::primitive::usize>>] =
                    &[::core::option::Option::Some(0..1)];
            }
            .to_string(),
        );
        let saved = generator.generate_reference_target(&parse_quote!(saved), &scope).unwrap();
        assert_eq!(saved.kind, ValueKind::Parameter(1));
        assert_eq!(
            saved.tokens.to_string(),
            quote!(kernels::KernelReferenceTarget::slice_ranges(&__kernel_saved_source, __kernel_saved_ranges_0)?)
                .to_string(),
        );
        assert!(matches!(
            scope.bindings.last(),
            Some(Binding { name, mutable: false, kind: ValueKind::Parameter(1), .. })
                if name == "__kernel_saved_source",
        ));

        let error = |statement| generator.generate_statement(&statement, &mut scope.clone()).unwrap_err().to_string();
        assert_eq!(error(parse_quote!(let row = left.load();)), "kernel locals cannot shadow an existing binding");
        assert_eq!(error(parse_quote!(let tiles = left.load();)), "kernel locals cannot shadow an existing binding");
        assert_eq!(error(parse_quote!(let head = left.load();)), "kernel locals cannot shadow an existing binding");
        assert_eq!(error(parse_quote!(let mut tail = left.slice([0..1, ..]);)), "kernel views cannot be mutable",);
        assert_eq!(
            error(parse_quote!(let __kernel_row = left.load();)),
            "kernel locals cannot use the reserved `__kernel_` prefix, `ref`, or subpatterns",
        );
        assert_eq!(
            error(parse_quote!(let (first, second) = left.load();)),
            "kernel tuple results require a function call"
        );
        assert_eq!(error(parse_quote!(let value;)), "kernel locals require an initializer");
        assert_eq!(error(parse_quote!(let value = left.load() else { return; };)), "kernel `let else` is unsupported");

        // The annotation `Dimension` supplies the kind of a value and is not part of the generated code.
        assert_eq!(
            generator
                .generate_statement(&parse_quote!(let mut size: self::Dimension = 1;), &mut scope)
                .unwrap()
                .to_string(),
            {
                let one = scoped_dimension(1);
                quote!(let mut size = #one;).to_string()
            },
        );
        assert!(matches!(
            scope.bindings.last(),
            Some(Binding { name, mutable: true, kind: ValueKind::Dimension, .. }) if name == "size",
        ));
        for (statement, message) in [
            (parse_quote!(let other: Array = accumulator;), "kernel locals only accept the type `Dimension`"),
            (parse_quote!(let (a, b): (Dimension, Dimension) = f(size);), "unsupported kernel local pattern"),
            (
                parse_quote!(#[specialize] let (a, b) = if true { f(size) } else { g(size) };),
                "`#[specialize]` requires a named local initialized by an `if` expression",
            ),
            (parse_quote!(let storage: Dimension = scratch::<i32>([]);), "expected a kernel dimension"),
            (parse_quote!(size = left;), "expected a kernel dimension"),
        ] {
            assert_eq!(generator.generate_statement(&statement, &mut scope).unwrap_err().to_string(), message);
        }
    }

    #[test]
    fn test_kernel_code_generator_generate_value() {
        assert_eq!(
            generator().generate_value(&parse_quote!(left), &scope()).unwrap().tokens.to_string(),
            scoped(quote!(left.clone())).to_string(),
        );
    }

    #[test]
    fn test_kernel_code_generator_generate_unscoped_value() {
        let generator = generator();
        let mut scope = scope();
        generator
            .generate_statement(&parse_quote!(let tiles = left.tiles([8, 32]).pad(0.0);), &mut scope)
            .unwrap();
        generator.generate_statement(&parse_quote!(let head = left.slice([.., ..]);), &mut scope).unwrap();
        let value = |expression| {
            generator
                .generate_unscoped_value(&expression, &scope)
                .map(|value| value.tokens.to_string())
                .map_err(|error| error.to_string())
        };

        // Bindings, parenthesized and forwarded expressions, value-producing `if` expressions, and literals.
        assert_eq!(value(parse_quote!(accumulator)), Ok(quote!(accumulator.clone()).to_string()));
        assert_eq!(value(parse_quote!((accumulator))), Ok(quote!(accumulator.clone()).to_string()));
        assert_eq!(value(invisible_group(quote!(accumulator))), Ok(quote!(accumulator.clone()).to_string()));
        assert_eq!(
            generator
                .generate_value(&parse_quote!(if indices.load() { left } else { accumulator }), &scope)
                .unwrap()
                .kind,
            ValueKind::Unknown,
        );
        assert_eq!(
            value(parse_quote!(if indices.load() {
                left
            })),
            Err("kernel `if` expressions require an `else` branch".to_string()),
        );
        assert_eq!(
            value(parse_quote!(if indices.load() {
                left;
            } else {
                accumulator
            })),
            Err("kernel `if` expression branches must end with a value".to_string()),
        );
        assert_eq!(
            value(parse_quote!(2.0f32)),
            Ok(quote! {
                __kernel_context.lift(kernels::__private::core::ArrayIrValue::Array(
                    kernels::__private::core::Array::scalar(2.0f32)?
                ))?
            }
            .to_string()),
        );

        // Operators and casts are dispatched to their own lowerings.
        assert_eq!(
            value(parse_quote!(left < accumulator)),
            Ok(generator.generate_comparison(&parse_quote!(left < accumulator), &scope).unwrap().to_string()),
        );
        assert_eq!(
            value(parse_quote!(left % accumulator)),
            Ok(generator
                .generate_arithmetic(&parse_quote!(left % accumulator), &scope, false)
                .unwrap()
                .tokens
                .to_string()),
        );
        assert_eq!(
            value(parse_quote!(-left)),
            Ok(generator.generate_unary(&parse_quote!(-left), &scope).unwrap().to_string()),
        );
        assert_eq!(
            value(parse_quote!(left as f32)),
            Ok(generator.generate_cast(&parse_quote!(left as f32), &scope).unwrap().to_string()),
        );

        // Reserved names, views outside their accesses, and host Rust expressions are rejected.
        let error = |expression| value(expression).unwrap_err();
        assert_eq!(error(parse_quote!(__kernel_context)), "kernel bodies cannot use reserved `__kernel_` names");
        assert_eq!(error(parse_quote!(tiles)), "tile views require a load or store");
        assert_eq!(error(parse_quote!(head)), VIEW_ACCESSES_ERROR);
        assert_eq!(error(parse_quote!(HOST)), "unknown kernel binding `HOST`");
        assert_eq!(error(parse_quote!("text")), "unsupported kernel expression");
        assert_eq!(error(parse_quote!(loop {})), "kernel loops require a bounded half-open range");
        assert_eq!(error(parse_quote!(left?)), "unsupported kernel expression");
    }

    #[test]
    fn test_kernel_code_generator_generate_call() {
        let generator = generator();
        let scope = scope();
        let call = |expression| {
            generator
                .generate_unscoped_value(&expression, &scope)
                .map(|call| call.tokens.to_string())
                .map_err(|error| error.to_string())
        };
        let count = input_extent("__kernel_indices_metadata", 0);
        let extent = quote!(#count.map_err(kernels::__private::core::ProgramError::custom)?);
        assert_eq!(
            call(parse_quote!(zeros::<Element>([8, indices.shape()[0]]))),
            Ok(quote!(kernels::KernelContextExtension::zeros::<Element>(&__kernel_context, [8, #extent])?).to_string()),
        );
        assert_eq!(
            call(parse_quote!(ones::<f32>([8]))),
            Ok(quote!(kernels::KernelContextExtension::ones::<f32>(&__kernel_context, [8])?).to_string()),
        );
        assert_eq!(
            call(parse_quote!(full([8], -2.0f32))),
            Ok(quote!(kernels::KernelContextExtension::full(&__kernel_context, [8], -2.0f32)?).to_string()),
        );
        assert_eq!(
            call(parse_quote!(full::<f32>([8], 2.0))),
            Ok(quote!(kernels::KernelContextExtension::full::<f32>(&__kernel_context, [8], 2.0)?).to_string()),
        );
        assert_eq!(
            call(parse_quote!(scalar::<u32>(indices.shape()[0]))),
            Ok(quote!(kernels::KernelContextExtension::scalar::<u32>(&__kernel_context, #extent)?).to_string()),
        );
        assert_eq!(
            call(parse_quote!(iota::<i32>(indices.shape()[0]))),
            Ok(quote!(kernels::KernelContextExtension::iota::<i32>(&__kernel_context, [#extent], 0)?).to_string()),
        );
        assert_eq!(
            call(parse_quote!(iota_nd::<i32>([4, indices.shape()[0]], 1))),
            Ok(quote!(kernels::KernelContextExtension::iota::<i32>(&__kernel_context, [4, #extent], 1)?).to_string()),
        );
        assert_eq!(
            call(parse_quote!(iota_nd::<i32>([4], accumulator))).unwrap_err(),
            "staged kernel binding cannot be used as static shape metadata",
        );
        assert_eq!(
            call(parse_quote!(concatenate([left], 1 + accumulator))).unwrap_err(),
            "staged kernel binding cannot be used as static shape metadata",
        );
        assert_eq!(
            call(parse_quote!(full::<::core::primitive::i32>([8], 2))),
            Ok(quote!(kernels::KernelContextExtension::full::<::core::primitive::i32>(&__kernel_context, [8], 2)?)
                .to_string()),
        );
        let converted = generator.generate_converted_scalar(&quote!(bf16), &parse_quote!(0.5));
        assert_eq!(
            call(parse_quote!(full::<bf16>([8], 0.5))),
            Ok(quote!(kernels::KernelContextExtension::full::<bf16>(&__kernel_context, [8], #converted)?).to_string()),
        );
        assert_eq!(
            call(parse_quote!(concatenate([], 0))).unwrap_err(),
            "kernel `concatenate` requires at least one input",
        );
        assert_eq!(
            call(parse_quote!(concatenate(left, 0))).unwrap_err(),
            "kernel `concatenate` requires an explicit array of inputs",
        );
        assert_eq!(
            call(parse_quote!(scratch::<f32>([8]))),
            Ok(quote!(kernels::KernelContextExtension::scratch::<f32>(
                &__kernel_context,
                [8],
                ::core::mem::align_of::<f32>()
            )?)
            .to_string()),
        );
        assert_eq!(
            call(parse_quote!(scratch_aligned::<f32>([8], 64))),
            Ok(quote!(kernels::KernelContextExtension::scratch::<f32>(&__kernel_context, [8], 64)?).to_string()),
        );
        let indices = scoped(quote!(indices.clone()));
        let left = scoped(quote!(left.clone()));
        let accumulator = scoped(quote!(accumulator.clone()));
        assert_eq!(
            call(parse_quote!(select(indices, left, accumulator))),
            Ok(quote!({
                let __kernel_predicate = #indices;
                <_ as kernels::__private::core::Select>::select(
                    &__kernel_predicate,
                    &(#left),
                    &(#accumulator)
                )?
            })
            .to_string()),
        );

        // An unsuffixed literal value input of `select` takes the type of the other value input, which is lowered
        // before the literal and after the predicate.
        let zero = scoped_input_literal("FloatingPoint", quote!("0.0"));
        let selection = with_input(
            left.clone(),
            quote!(<_ as kernels::__private::core::Select>::select(
                &__kernel_predicate,
                &(#zero),
                &(__kernel_input)
            )?),
        );
        assert_eq!(
            call(parse_quote!(select(indices, 0.0, left))),
            Ok(quote!({
                let __kernel_predicate = #indices;
                #selection
            })
            .to_string()),
        );

        let error = |expression| call(expression).unwrap_err().to_string();
        assert_eq!(error(parse_quote!((helpers)([8]))), "unknown kernel constructor `helpers`");
        assert_eq!(error(parse_quote!((left.load())([8]))), "kernel helpers require a function path");
        assert_eq!(
            error(parse_quote!(helpers::zeros::<f32>([8]))),
            "kernel functions require staged values as arguments"
        );
        assert!(call(parse_quote!(arange::<f32>(8))).is_ok());
        assert_eq!(error(parse_quote!(zeros::<f32>([8], [8]))), "kernel `zeros` takes 1 argument but received 2");
        assert_eq!(error(parse_quote!(select(left))), "kernel `select` takes 3 arguments but received 1");
        assert_eq!(error(parse_quote!(zeros([8]))), "kernel `zeros` requires one explicit element type");
        assert_eq!(error(parse_quote!(scalar(1))), "kernel `scalar` requires one explicit element type");
        assert_eq!(error(parse_quote!(scalar::<_>(1))), "kernel `scalar` requires one explicit element type");
        assert_eq!(error(parse_quote!(scalar::<i32>(1, 2))), "kernel `scalar` takes 1 argument but received 2");
        assert_eq!(error(parse_quote!(scalar::<i32>([1]))), "unsupported shape metadata expression");
        assert_eq!(error(parse_quote!(scalar::<i32>(true))), "unsupported shape metadata expression");
        assert_eq!(error(parse_quote!(scalar::<u32>(left.load()))), "unsupported shape metadata expression");
        assert_eq!(
            error(parse_quote!(scalar::<i32>(indices.shape()[0].max(1 + accumulator)))),
            "staged kernel binding cannot be used as static shape metadata",
        );
        assert_eq!(error(parse_quote!(zeros::<'static>([8]))), "kernel `zeros` requires one element type");
        assert_eq!(error(parse_quote!(scratch::<f32, f64>([8]))), "kernel `scratch` requires one element type");
        assert_eq!(
            error(parse_quote!(select::<bool>(indices, left, accumulator))),
            "kernel `select` does not take an element type",
        );
        assert_eq!(error(parse_quote!(full([8], left))), "kernel fill values require a scalar literal");
    }

    #[test]
    fn test_kernel_code_generator_generate_arithmetic() {
        let generator = generator();
        let arithmetic = |expression| {
            let syn::Expr::Binary(binary) = expression else { panic!("expected a binary expression") };
            generator
                .generate_arithmetic(&binary, &scope(), false)
                .map(|arithmetic| arithmetic.tokens.to_string())
                .map_err(|error| error.to_string())
        };
        let left = scoped(quote!(left.clone()));
        let accumulator = scoped(quote!(accumulator.clone()));
        let core = quote!(kernels::__private::core);
        for (expression, function) in [
            (parse_quote!(left + accumulator), quote!(<_ as #core::Add>::add)),
            (parse_quote!(left - accumulator), quote!(<_ as #core::Sub>::sub)),
            (parse_quote!(left * accumulator), quote!(<_ as #core::Mul>::mul)),
            (parse_quote!(left / accumulator), quote!(<_ as #core::Div>::div)),
            (parse_quote!(left % accumulator), quote!(<_ as #core::Rem>::rem)),
            (parse_quote!(left & accumulator), quote!(<_ as #core::And>::and)),
            (parse_quote!(left | accumulator), quote!(<_ as #core::Or>::or)),
            (parse_quote!(left ^ accumulator), quote!(<_ as #core::Xor>::xor)),
            (parse_quote!(left << accumulator), quote!(<_ as #core::Shift>::shift_left)),
            (parse_quote!(left >> accumulator), quote!(<_ as #core::Shift>::shift_right)),
        ] {
            assert_eq!(arithmetic(expression), Ok(quote!(#function(&(#left), &(#accumulator))?).to_string()));
        }

        // Unsuffixed literals take the type of the other input, which is evaluated first, and other literals keep their
        // own types.
        let two = scoped_input_literal("FloatingPoint", quote!("2.0"));
        let product = quote!(<_ as #core::Mul>::mul(&(__kernel_input), &(#two))?);
        assert_eq!(arithmetic(parse_quote!(left * 2.0)), Ok(with_input(left.clone(), product).to_string()));
        let negative_one = scoped_input_literal("Integer", quote!("-1"));
        let difference = quote!(<_ as #core::Sub>::sub(&(#negative_one), &(__kernel_input))?);
        assert_eq!(arithmetic(parse_quote!((-1) - left)), Ok(with_input(left.clone(), difference).to_string()));
        let two = scoped_literal(quote!(2.0f64));
        assert_eq!(
            arithmetic(parse_quote!(left * 2.0f64)),
            Ok(quote!(<_ as #core::Mul>::mul(&(#left), &(#two))?).to_string()),
        );
        let integer = scoped_literal(quote!(2));
        let float = scoped_literal(quote!(2.0));
        assert_eq!(
            arithmetic(parse_quote!(2 * 2.0)),
            Ok(quote!(<_ as #core::Mul>::mul(&(#integer), &(#float))?).to_string()),
        );

        // Short-circuiting operators are rejected, because both sides of a staged predicate are evaluated.
        assert_eq!(
            arithmetic(parse_quote!(left && accumulator)).unwrap_err(),
            "use `&` instead of `&&`, because kernel predicates are staged values",
        );
        assert_eq!(
            arithmetic(parse_quote!(left || accumulator)).unwrap_err(),
            "use `|` instead of `||`, because kernel predicates are staged values",
        );
        assert_eq!(
            arithmetic(parse_quote!(left += accumulator)).unwrap_err(),
            "unsupported kernel arithmetic operator",
        );
    }

    #[test]
    fn test_kernel_code_generator_generate_binary() {
        // A dimension input paired with an integer literal uses a dimension constant on either side.
        let generator = mapped_generator();
        let scope = mapped_scope();
        let coordinate = scoped(quote!(i.clone()));
        let constant = scoped_dimension(1);
        let core = quote!(kernels::__private::core);
        for (expression, expected) in [
            (parse_quote!(i + 1), quote!(<_ as #core::Add>::add(&(#coordinate), &(#constant))?)),
            (parse_quote!(i + (0x01_i16)), quote!(<_ as #core::Add>::add(&(#coordinate), &(#constant))?)),
            (parse_quote!(1 - i), quote!(<_ as #core::Sub>::sub(&(#constant), &(#coordinate))?)),
            (parse_quote!(i * 1), quote!(<_ as #core::Mul>::mul(&(#coordinate), &(#constant))?)),
            (parse_quote!(i / 1), quote!(<_ as #core::Div>::div(&(#coordinate), &(#constant))?)),
            (parse_quote!(i % 1), quote!(<_ as #core::Rem>::rem(&(#coordinate), &(#constant))?)),
            (parse_quote!(i.minimum(1)), quote!(<_ as #core::Minimum>::minimum(&(#coordinate), &(#constant))?)),
            (parse_quote!(i.maximum(1)), quote!(<_ as #core::Maximum>::maximum(&(#coordinate), &(#constant))?)),
            (
                parse_quote!(i.saturating_sub(1)),
                quote!(<_ as #core::SaturatingSub>::saturating_sub(&(#coordinate), &(#constant))?),
            ),
        ] {
            let value = generator.generate_unscoped_value(&expression, &scope).unwrap();
            assert_eq!(value.kind, ValueKind::Dimension);
            assert_eq!(value.tokens.to_string(), expected.to_string());
        }
        for expression in [parse_quote!(i + 1typo), parse_quote!((1typo) - i), parse_quote!(i.minimum(1typo))] {
            let error = generator.generate_unscoped_value(&expression, &scope).unwrap_err();
            assert_eq!(error.to_string(), "invalid kernel integer suffix `typo`");
        }

        // Static expressions on either side become constant dimensions as well, but only next to a dimension.
        let size = scoped(quote! {
            __kernel_context.lift(#core::ArrayIrValue::Dimension(#core::DimensionValue::constant(WIDTH)?,))?
        });
        for (expression, expected) in [
            (parse_quote!(i * WIDTH), quote!(<_ as #core::Mul>::mul(&(#coordinate), &(#size))?)),
            (parse_quote!(WIDTH - i), quote!(<_ as #core::Sub>::sub(&(#size), &(#coordinate))?)),
        ] {
            let value = generator.generate_unscoped_value(&expression, &scope).unwrap();
            assert_eq!(value.kind, ValueKind::Dimension);
            assert_eq!(value.tokens.to_string(), expected.to_string());
        }

        for expression in [parse_quote!(offset + WIDTH), parse_quote!(WIDTH + offset), parse_quote!(WIDTH + 1)] {
            let error = generator.generate_unscoped_value(&expression, &scope).unwrap_err();
            assert_eq!(error.to_string(), "unknown kernel binding `WIDTH`");
        }
    }

    #[test]
    fn test_kernel_code_generator_generate_dimension() {
        let generator = mapped_generator();
        let scope = mapped_scope();
        let dimension = |expression| {
            generator
                .generate_dimension(&expression, &scope)
                .map(|value| (value.tokens.to_string(), value.kind))
                .map_err(|error| error.to_string())
        };

        assert_eq!(dimension(parse_quote!(1u8)), Ok((scoped_dimension(1).to_string(), ValueKind::Dimension)));
        assert_eq!(dimension(parse_quote!(i)), Ok((scoped(quote!(i.clone())).to_string(), ValueKind::Dimension)));

        let checked =
            scoped(quote!(kernels::__private::kernel_dimension_input(&__kernel_context, offset.clone())?.into_value()));
        assert_eq!(dimension(parse_quote!(offset)), Ok((checked.to_string(), ValueKind::Dimension)));
        assert_eq!(dimension(parse_quote!(left)), Err("expected a kernel dimension".to_owned()));
    }

    #[test]
    fn test_kernel_code_generator_generate_tile_index() {
        let generator = mapped_generator();
        let scope = mapped_scope();
        for expression in [parse_quote!(0u32), parse_quote!(WIDTH / 2), parse_quote!(i + 1)] {
            assert_eq!(generator.generate_tile_index(&expression, &scope).unwrap().kind, ValueKind::Dimension);
        }

        // Scalar indices preserve wrapping arithmetic and the full unsigned range.
        for expression in [parse_quote!(offset), parse_quote!(200u8 + 60u8), parse_quote!(0xffff_ffff_ffff_ffffu64)] {
            let index = generator.generate_tile_index(&expression, &scope).unwrap();
            let scalar = generator.generate_value(&expression, &scope).unwrap();
            assert_eq!(index.kind, ValueKind::ArrayOrDimension);
            assert_eq!(index.tokens.to_string(), scalar.tokens.to_string());
        }
    }

    #[test]
    fn test_kernel_code_generator_generate_comparison() {
        let generator = mapped_generator();
        let comparison = |expression| {
            let syn::Expr::Binary(binary) = expression else { panic!("expected a binary expression") };
            generator
                .generate_comparison(&binary, &mapped_scope())
                .map(|comparison| comparison.to_string())
                .map_err(|error| error.to_string())
        };
        let state = scoped(quote!(state.clone()));
        let k = scoped(quote!(k.clone()));
        let zero = scoped_input_literal("Integer", quote!("0"));
        assert_eq!(
            comparison(parse_quote!(state >= 0)),
            Ok(with_input(
                state.clone(),
                quote! {
                    <_ as kernels::__private::core::Compare>::compare(
                        &(__kernel_input),
                        &(#zero),
                        kernels::__private::core::ComparisonDirection::GreaterThanOrEqual,
                    )?
                },
            )
            .to_string()),
        );

        // Comparing a grid coordinate with an integer literal compares a dimension value with a constant. A literal on
        // the left reverses the comparison direction.
        let dimension = |direction: TokenStream, constant: usize| {
            quote! {
                kernels::KernelContextExtension::compare_dimension(
                    &__kernel_context,
                    &(#k),
                    kernels::__private::core::ComparisonDirection::#direction,
                    #constant,
                )?
            }
            .to_string()
        };
        assert_eq!(comparison(parse_quote!(k == 0)), Ok(dimension(quote!(Equal), 0)));
        assert_eq!(comparison(parse_quote!(k != 1)), Ok(dimension(quote!(NotEqual), 1)));
        assert_eq!(comparison(parse_quote!(k < 2)), Ok(dimension(quote!(LessThan), 2)));
        assert_eq!(comparison(parse_quote!(2 < k)), Ok(dimension(quote!(GreaterThan), 2)));
        assert_eq!(comparison(parse_quote!(3 <= k)), Ok(dimension(quote!(GreaterThanOrEqual), 3)));
        assert_eq!(comparison(parse_quote!(3 > k)), Ok(dimension(quote!(LessThan), 3)));
        assert_eq!(comparison(parse_quote!(3usize >= k)), Ok(dimension(quote!(LessThanOrEqual), 3)));
        assert_eq!(comparison(parse_quote!((0b1_1u8) >= k)), Ok(dimension(quote!(LessThanOrEqual), 3)));

        let extent = input_extent("__kernel_left_metadata", 0);
        let expected = quote! {
            kernels::KernelContextExtension::compare_dimension(
                &__kernel_context,
                &(#k),
                kernels::__private::core::ComparisonDirection::LessThan,
                #extent.map_err(kernels::__private::core::ProgramError::custom)?,
            )?
        };
        assert_eq!(comparison(parse_quote!(left.shape()[0] > k)), Ok(expected.to_string()));

        for expression in [parse_quote!(k == 1typo), parse_quote!(1typo < k)] {
            assert_eq!(comparison(expression).unwrap_err(), "invalid kernel integer suffix `typo`");
        }
        let i = scoped(quote!(i.clone()));
        assert_eq!(
            comparison(parse_quote!(k == i)),
            Ok(quote! {
                <_ as kernels::__private::core::Compare>::compare(
                    &(#k),
                    &(#i),
                    kernels::__private::core::ComparisonDirection::Equal,
                )?
            }
            .to_string()),
        );
        assert_eq!(comparison(parse_quote!(k + i)).unwrap_err(), "unsupported kernel comparison operator");
    }

    #[test]
    fn test_kernel_code_generator_generate_unary() {
        let generator = generator();
        let unary = |expression| {
            let syn::Expr::Unary(unary) = expression else { panic!("expected a unary expression") };
            generator
                .generate_unary(&unary, &scope())
                .map(|unary| unary.to_string())
                .map_err(|error| error.to_string())
        };
        let left = scoped(quote!(left.clone()));
        assert_eq!(
            unary(parse_quote!(-left)),
            Ok(quote!(<_ as kernels::__private::core::Neg>::neg(&(#left))?).to_string())
        );
        assert_eq!(
            unary(parse_quote!(!left)),
            Ok(quote!(<_ as kernels::__private::core::Not>::not(&(#left))?).to_string())
        );
        assert_eq!(
            unary(parse_quote!(-128i8)),
            Ok(quote! {
                __kernel_context.lift(kernels::__private::core::ArrayIrValue::Array(
                    kernels::__private::core::Array::scalar(-128i8)?
                ))?
            }
            .to_string()),
        );
        let one = scoped_literal(quote!(1u8));
        assert_eq!(
            unary(parse_quote!(-1u8)),
            Ok(quote!(<_ as kernels::__private::core::Neg>::neg(&(#one))?).to_string())
        );
        assert_eq!(unary(parse_quote!(*left)).unwrap_err(), "unsupported kernel unary operator");
    }

    #[test]
    fn test_kernel_code_generator_generate_cast() {
        let generator = generator();
        let cast = |expression| {
            let syn::Expr::Cast(cast) = expression else { panic!("expected a cast") };
            generator
                .generate_cast(&cast, &scope())
                .map(|cast| cast.to_string())
                .map_err(|error| error.to_string())
        };
        let convert = |value: TokenStream, target: TokenStream| {
            quote! {
                kernels::__private::core::ConvertElementType::convert_element_type(&(#value), #target,)?
            }
            .to_string()
        };
        let data_type = |variant: TokenStream| quote!(kernels::__private::core::DataType::#variant);
        let left = scoped(quote!(left.clone()));
        assert_eq!(cast(parse_quote!(left as bool)), Ok(convert(left.clone(), data_type(quote!(Boolean)))));
        assert_eq!(cast(parse_quote!(left as bf16)), Ok(convert(left.clone(), data_type(quote!(BF16)))));
        assert_eq!(
            cast(parse_quote!(left as (std::primitive::i32))),
            Ok(convert(left.clone(), data_type(quote!(I32))))
        );
        assert_eq!(cast(parse_quote!(left as Complex<f32>)), Ok(convert(left.clone(), data_type(quote!(C64)))));
        assert_eq!(cast(parse_quote!(left as Complex<f64>)), Ok(convert(left, data_type(quote!(C128)))));
        assert_eq!(
            cast(parse_quote!(left as Complex<::core::primitive::f32>)),
            cast(parse_quote!(left as Complex<f32>))
        );

        // Unsuffixed literals are converted once from their spelling. Suffixed literals keep their own type.
        let literal = |literal: TokenStream, target: TokenStream| {
            quote! {
                __kernel_context.lift(kernels::__private::core::ArrayIrValue::Array(
                    kernels::KernelFill::into_scalar(
                        kernels::__private::ScalarLiteral::#literal,
                        kernels::__private::core::DataType::#target,
                    )?
                ))?
            }
            .to_string()
        };
        assert_eq!(cast(parse_quote!(-0.1 as f32)), Ok(literal(quote!(FloatingPoint("-0.1")), quote!(F32))));
        assert_eq!(cast(parse_quote!(0x1_0000_0000 as i64)), Ok(literal(quote!(Integer("4294967296")), quote!(I64))));
        assert_eq!(
            cast(parse_quote!(0.1f64 as f32)),
            Ok(convert(scoped_literal(quote!(0.1f64)), data_type(quote!(F32))))
        );

        // A dimension is first converted to an `i64` array. Only a different target requires a second conversion.
        let coordinate = scoped(quote!(i.clone()));
        let scalar = quote!(<_ as kernels::__private::core::DimensionToScalar>::to_scalar(&(#coordinate))?);
        let pointer_type = quote!(if ::core::primitive::usize::BITS == 64 {
            kernels::__private::core::DataType::U64
        } else {
            kernels::__private::core::DataType::U32
        });
        let dimension_cast = |cast| mapped_generator().generate_cast(&cast, &mapped_scope()).unwrap().to_string();
        assert_eq!(dimension_cast(parse_quote!(i as i64)), scalar.to_string());
        assert_eq!(dimension_cast(parse_quote!(i as i32)), convert(scalar.clone(), data_type(quote!(I32))));
        assert_eq!(dimension_cast(parse_quote!(i as usize)), convert(scalar, pointer_type));
        assert_eq!(cast(parse_quote!(left as usize)).unwrap_err(), "kernel casts require a Rust scalar element type");
        assert_eq!(
            cast(parse_quote!(left as Complex<i32>)).unwrap_err(),
            "kernel casts require a Rust scalar element type",
        );
        assert_eq!(
            cast(parse_quote!(left as std::f32)).unwrap_err(),
            "kernel casts require a Rust scalar element type",
        );
    }

    #[test]
    fn test_kernel_code_generator_generate_provenance_scope() {
        assert_eq!(
            generator().generate_provenance_scope(Span::call_site(), &scope()).to_string(),
            provenance().to_string(),
        );
    }

    #[test]
    fn test_kernel_parser_new() {
        let KernelParser { kernels, inline, inline_helpers, batch, extension, requirement, grid, errors } =
            KernelParser::new(quote!());
        assert!(!inline);
        assert!(inline_helpers.is_empty());
        assert!(batch.is_none());
        assert!(errors.is_empty());
        assert_eq!(kernels.to_compact_string(), "::ryft::kernels");
        assert!(extension.is_none());
        assert!(requirement.is_none());
        assert!(grid.is_none());

        let KernelParser { kernels, extension, requirement, grid, errors, .. } = KernelParser::new(quote!(
            crate = "::kernels_alias",
            extension = ::backend::Operation,
            requires = left.shape()[0] == right.shape()[0],
            grid(i = left.shape()[0], j = parallel(2), k = sequential(left.shape()[1].div_ceil(8)))
        ));
        assert!(errors.is_empty());
        assert_eq!(kernels.to_compact_string(), "::kernels_alias");
        assert_eq!(extension.unwrap().to_compact_string(), "::backend::Operation");
        assert_eq!(requirement.unwrap().to_compact_string(), "left.shape()[0]==right.shape()[0]");
        assert_eq!(
            grid.unwrap()
                .iter()
                .map(|axis| {
                    let GridExtent::Static(extent) = &axis.extent else { panic!("expected a static extent") };
                    (axis.name.to_string(), extent.to_compact_string(), axis.sequential)
                })
                .collect::<Vec<_>>(),
            vec![
                ("i".to_string(), "left.shape()[0]".to_string(), false),
                ("j".to_string(), "2".to_string(), false),
                ("k".to_string(), "left.shape()[1].div_ceil(8)".to_string(), true),
            ],
        );

        let error = |attributes| KernelParser::new(attributes).errors[0].to_string();
        assert_eq!(error(quote!(crate = "a", crate = "b")), "duplicate ryft attribute `crate`");
        assert_eq!(
            error(quote!(extension = self::First, extension = self::Second)),
            "duplicate ryft attribute `extension`",
        );
        assert_eq!(
            error(quote!(extension = "Operation")),
            "kernel `extension` requires an operation family \
             type path",
        );
        assert_eq!(error(quote!(requires = true, requires = false)), "duplicate ryft attribute `requires`");
        assert_eq!(error(quote!(crate = kernels)), "expected ryft `crate` attribute to be a string: `crate = \"...\"`");
        assert_eq!(error(quote!(batch)), "expected `batch(name, ...)`");
        assert_eq!(error(quote!(batch(x::field))), "kernel `batch` requires argument names");
        assert_eq!(error(quote!(batch(0))), "kernel `batch` requires argument names");
        assert_eq!(
            error(quote!(unknown = [1])),
            "unsupported `kernel` argument `unknown` (expected `crate = \"...\"`, `inline`, `inline(...)`, \
            `batch(...)`, `extension = ...`, `requires = ...`, or `grid(...)`)",
        );
        assert_eq!(error(quote!(grid(i = 1), grid(j = 1))), "duplicate ryft attribute `grid`");
        assert_eq!(error(quote!(grid(i = 1, i = 2))), "kernel grid axis names must be unique");
        assert_eq!(error(quote!(grid(i = 1, r#i = 2))), "kernel grid axis names must be unique");
        assert_eq!(error(quote!(grid(axes::i = 1))), "kernel grid axes require a name");
        assert_eq!(error(quote!(grid(type = 1))), "kernel grid axes require a name");
        assert_eq!(
            error(quote!(grid(task = sequential(cyclic(2, 4))))),
            "kernel `cyclic` already specifies parallel workers and sequential rounds",
        );
        assert_eq!(
            error(quote!(grid(row = sequential(grouped(8, 2))))),
            "kernel `grouped` requires a parallel grid axis",
        );
        let grid = KernelParser::new(quote!(grid(r#type = 1))).grid;
        assert_eq!(grid.unwrap()[0].name, "r#type");
        assert_eq!(
            error(quote!(grid(__kernel_i = 1))),
            "kernel grid axis names cannot use the reserved `__kernel_` prefix",
        );
    }

    #[test]
    fn test_grid_extent_parse() {
        for expression in [parse_quote!(cyclic()), parse_quote!(cyclic(2)), parse_quote!(cyclic(1, 2, 3, 4))] {
            let error = GridExtent::parse(expression).err().unwrap();
            assert_eq!(
                error.to_string(),
                "kernel `cyclic` requires worker and round counts and an optional chunk size",
            );
        }
        for expression in [parse_quote!(grouped()), parse_quote!(grouped(2)), parse_quote!(grouped(1, 2, 3))] {
            let error = GridExtent::parse(expression).err().unwrap();
            assert_eq!(error.to_string(), "kernel `grouped` requires an extent and a group size");
        }
        for expression in [parse_quote!(prefetch(count)), parse_quote!(prefetch(count, 1, 2))] {
            let error = GridExtent::parse(expression).err().unwrap();
            assert_eq!(error.to_string(), "kernel `prefetch` requires a parameter name and a maximum extent");
        }
        let error = GridExtent::parse(parse_quote!(prefetch(count + 1, 4))).err().unwrap();
        assert_eq!(error.to_string(), "expected the name of a `#[prefetch]` parameter");
        for expression in [
            parse_quote!(symbolic()),
            parse_quote!(symbolic(x, y)),
            parse_quote!(symbolic(self::rows)),
            parse_quote!(symbolic(self)),
            parse_quote!(symbolic(x + 1)),
        ] {
            let error = GridExtent::parse(expression).err().unwrap();
            assert_eq!(error.to_string(), "kernel `symbolic` requires one dimension variable name");
        }
        for expression in [
            parse_quote!(symbolic(__KernelValue)),
            parse_quote!(symbolic(r#__kernel_context)),
            parse_quote!(symbolic(definition)),
        ] {
            let error = GridExtent::parse(expression).err().unwrap();
            assert_eq!(error.to_string(), "symbolic grid extents cannot use generated kernel names");
        }
    }

    #[test]
    fn test_kernel_parser_add_error_and_combined_error() {
        let mut parser = KernelParser::new(quote!());
        assert!(parser.combined_error().is_none());
        let parameter = quote!(input);
        parser.add_error(&parameter, format_args!("invalid {parameter}"));
        parser.add_error(quote!(output), "invalid output");
        assert_eq!(
            parser.combined_error().unwrap().into_compile_error().to_string(),
            quote!(::core::compile_error! { "invalid input" } ::core::compile_error! { "invalid output" }).to_string(),
        );
        assert!(parser.combined_error().is_none());
    }

    #[test]
    fn test_kernel_parser_extract_code_generator() {
        // The invalid output must not cause a second diagnostic about a missing result.
        let function = parse_quote! {
            async fn invalid(
                #[input(data_type = I32)] input: &Array,
                #[output(data_type = I32)] output: &mut Array,
            ) {}
        };
        let parser = KernelParser::new(quote!(grid(i = 1, i = 2)));
        let errors = parser.extract_code_generator(&function).err().unwrap();
        assert_eq!(
            errors.into_iter().map(|error| error.to_string()).collect::<Vec<_>>(),
            vec![
                "kernel grid axis names must be unique",
                "kernel functions must be safe, synchronous, and return through output parameters",
                "kernel `input` and `inout` parameters require `rank` metadata",
                "kernel outputs require `shape` metadata",
            ],
        );
    }

    #[test]
    fn test_kernel_parser_extract_code_generator_peer() {
        let function = parse_quote! {
            fn paired(
                #[input(data_type = F32, rank = 1)] local: &Array,
                #[input(peer = local)] remote: &Array,
                #[output(data_type = F32, shape = [4])] output: &mut Array,
            ) {}
        };
        for attributes in [quote!(grid(i = symbolic(rows))), quote!(batch(local))] {
            let error = KernelParser::new(attributes).extract_code_generator(&function).err().unwrap();
            assert_eq!(error.to_string(), "peer bindings cannot be combined with `batch` or symbolic grid axes");
        }

        let invalid_source = "`peer` must name an earlier local `input`";
        let invalid_access = "peer kernels do not accept `inout` or `prefetch` parameters";
        for (extra, expected) in [
            (quote!(#[input(peer = remote)] chained: &Array), invalid_source),
            (quote!(#[input(peer = output)] from_result: &Array), invalid_source),
            (quote!(#[input(peer = unknown)] missing: &Array), invalid_source),
            (
                quote!(#[input(gather = remote, chunk_elements = 2)] chained: &Array),
                "`gather` must name an earlier local `input`",
            ),
            (quote!(#[input(sum = remote)] chained: &Array), "`sum` must name an earlier local `input`"),
            (quote!(#[inout(data_type = F32, rank = 1)] state: &mut Array), invalid_access),
            (quote!(#[prefetch(data_type = I32)] count: &Array), invalid_access),
        ] {
            let mut invalid = function.clone();
            invalid.sig.inputs.push(parse_quote!(#extra));
            let error = KernelParser::new(quote!()).extract_code_generator(&invalid).err().unwrap();
            assert_eq!(error.to_string(), expected);
        }

        let mut duplicate = function;
        duplicate.sig.inputs.push(parse_quote!(#[input(gather = local)] first: &Array));
        duplicate.sig.inputs.push(parse_quote!(#[input(gather = local, ranks = 4)] second: &Array));
        let error = KernelParser::new(quote!()).extract_code_generator(&duplicate).err().unwrap();
        assert_eq!(error.to_string(), "only one kernel input can be gathered");
    }

    #[test]
    fn test_kernel_parser_batch() {
        let function = mapped_function();
        let generator = KernelParser::new(quote!(batch(offset, r#left,), grid(i = 3, k = sequential(4))))
            .extract_code_generator(&function)
            .unwrap();
        assert_eq!(generator.batch.iter().map(ToString::to_string).collect::<Vec<_>>(), ["offset", "left"]);
        assert_eq!(
            generator.arguments().map(|parameter| parameter.name.to_string()).collect::<Vec<_>>(),
            ["left", "offset", "state"],
        );
        assert_eq!(
            generator.generate_callable(&function, false).to_string(),
            KernelParser::new(quote!(grid(i = 3, k = sequential(4))))
                .extract_code_generator(&function)
                .unwrap()
                .generate_callable(&function, false)
                .to_string(),
        );
    }

    #[test]
    fn test_kernel_parser_validate_signature() {
        assert!(KernelParser::validate_signature(&function().sig, false).is_ok());
        for signature in [
            parse_quote!(const fn invalid()),
            parse_quote!(async fn invalid()),
            parse_quote!(unsafe fn invalid()),
            parse_quote!(extern "C" fn invalid()),
            parse_quote!(fn invalid(...)),
            parse_quote!(fn invalid() -> u32),
        ] {
            assert_eq!(
                KernelParser::validate_signature(&signature, false).unwrap_err().to_string(),
                "kernel functions must be safe, synchronous, and return through output parameters",
            );
        }
    }

    #[test]
    fn test_kernel_parser_validate_body() {
        // Outer attributes belong to the generated items. Body attributes other than kernel directives are rejected.
        assert!(KernelParser::validate_body(&function()).is_ok());
        for function in [
            parse_quote!(
                fn invalid() {
                    #![allow(unused)]
                    output.store(input.load());
                }
            ),
            parse_quote!(
                fn invalid() {
                    for index in 0..1 {
                        #[cfg(any())]
                        output.store(input.load());
                    }
                }
            ),
        ] {
            assert_eq!(
                KernelParser::validate_body(&function).unwrap_err().to_string(),
                "kernel body attributes are unsupported",
            );
        }
        for statement in [
            quote!(callback!();),
            quote!(let value = zeros::<element!()>([1]);),
            quote!(output.store(left.dot::<element!()>(right));),
        ] {
            let function = parse_quote!(fn invalid() { #statement });
            assert_eq!(
                KernelParser::validate_body(&function).unwrap_err().to_string(),
                "kernel body macros are unsupported"
            );
        }
    }

    #[test]
    fn test_kernel_parser_validate_body_while() {
        let bound = "use a single `#[bound(...)]` on a `while` loop";
        let pipeline = "kernel `while` pipelines require `#[pipeline(stages = N)]`";
        for (attributes, expected) in [
            (quote!(#[bound]), bound),
            (quote!(#[bound = 2]), bound),
            (quote!(#[bound(1, 2)]), "kernel `#[bound(...)]` requires one static extent"),
            (quote!(#[bound(8)] #[pipeline(stages = 2)] #[bound(4)]), bound),
            (quote!(#[bound(size!())]), "kernel body macros are unsupported"),
            (quote!(#[bound(#[cfg(any())] 3)]), "kernel body attributes are unsupported"),
            (quote!(#[bound(8)] #[pipeline()]), pipeline),
            (quote!(#[bound(8)] #[pipeline(8)]), pipeline),
            (quote!(#[bound(8)] #[pipeline(8, stages = 2)]), pipeline),
            (quote!(#[bound(8)] #[pipeline(window = 2)]), pipeline),
            (quote!(#[bound(8)] #[pipeline(stages = 2, results = 1)]), pipeline),
            (quote!(#[bound(8)] #[pipeline(stages = 2, stages = 3)]), pipeline),
            (quote!(#[pipeline(stages = size!())] #[bound(8)]), "kernel body macros are unsupported"),
            (
                quote!(#[pipeline(stages = 2)] #[bound(8)] #[pipeline(stages = 3)]),
                "use a single `#[pipeline(...)]` on a tile `for` loop or a bounded `while` loop",
            ),
        ] {
            let function = parse_quote! {
                fn example() {
                    #attributes
                    while running {}
                }
            };
            assert_eq!(KernelParser::validate_body(&function).unwrap_err().to_string(), expected);
        }
    }

    #[test]
    fn test_kernel_parser_extract_parameters() {
        assert_eq!(
            parameters(mapped_function().sig)
                .iter()
                .map(|parameter| (parameter.name.to_string(), parameter.access, parameter.data_type.to_string()))
                .collect::<Vec<_>>(),
            vec![
                ("left".to_string(), Access::Input, "F32".to_string()),
                ("offset".to_string(), Access::Prefetch, "I32".to_string()),
                ("state".to_string(), Access::Inout, "F32".to_string()),
                ("output".to_string(), Access::Output, "I32".to_string()),
            ],
        );

        // Kernels may have several results, which may all be `inout` parameters.
        assert_eq!(
            parameters(parse_quote!(fn valid(
                #[output(data_type = F32, shape = [1])] first: &mut Array,
                #[output(data_type = F32, shape = [1])] second: &mut Array,
            )))
            .len(),
            2,
        );
        assert_eq!(
            parameters(parse_quote!(fn valid(
                #[inout(data_type = F32, rank = 1)] state: &mut Array,
            )))
            .len(),
            1,
        );

        let error = |signature| {
            let mut parser = KernelParser::new(quote!());
            parser.extract_parameters(&signature);
            assert_eq!(parser.errors.len(), 1);
            parser.errors[0].to_string()
        };
        assert_eq!(error(parse_quote!(fn invalid(&self))), "kernel functions cannot take `self`");
        assert_eq!(
            error(parse_quote!(fn invalid(
                #[input(data_type = F32, rank = 1)] value: &Array,
                #[output(data_type = F32, shape = [1])] value: &mut Array,
            ))),
            "kernel parameter names must be unique",
        );
        assert_eq!(
            error(parse_quote!(fn invalid(
                #[input(data_type = F32, rank = 1)] input: &Array,
                #[prefetch(data_type = I32)] offset: &Array,
            ))),
            "kernels require at least one `output` or `inout` parameter",
        );
    }

    #[test]
    fn test_kernel_parser_extract_parameter() {
        let output = parameter(parse_quote!(
            #[output(data_type = U8, shape = [4], tile = [2], boundary = in_bounds)] output: &mut Array
        ));
        assert_eq!(output.access, Access::Output);
        assert!(matches!(output.shape, ShapeAnnotation::Shape(_)));
        assert!(matches!(output.window, Window::Tiled(Tiling { boundary: Boundary::InBounds, .. })));
        let state = parameter(parse_quote!(
            #[inout(data_type = I32, rank = 1, block = [2], start = [i], boundary = masked)] state: &mut Array
        ));
        assert_eq!(state.access, Access::Inout);
        assert!(matches!(state.shape, ShapeAnnotation::Rank(1)));
        assert!(matches!(state.window, Window::Block(Block { boundary: Boundary::Masked, starts: true, .. })));
        let offset = parameter(parse_quote!(#[prefetch(data_type = I32)] offset: &Array));
        assert_eq!(offset.access, Access::Prefetch);
        assert!(matches!(offset.shape, ShapeAnnotation::Rank(0)));
        assert!(matches!(offset.window, Window::WholeArray));

        let input = parameter(parse_quote!(#[input(data_type = F32, rank = (0o2_u16))] input: &Array));
        assert!(matches!(input.shape, ShapeAnnotation::Rank(2)));
        assert_eq!(
            parameter_error(parse_quote!(#[input(data_type = F32, rank = 1typo)] input: &Array)),
            "invalid kernel integer suffix `typo`",
        );
        assert_eq!(
            parameter_error(parse_quote!(#[input(data_type = F32, rank = -1)] input: &Array)),
            "kernel parameter ranks must be integer literals",
        );

        // Patterns and types.
        assert_eq!(
            parameter_error(parse_quote!(#[input(data_type = F32, rank = 1)] (left, right): &Array)),
            "kernel parameters require a name",
        );
        assert_eq!(
            parameter_error(parse_quote!(#[input(data_type = F32, rank = 1)] __kernel_input: &Array)),
            "kernel parameter names cannot use the reserved `__kernel_` prefix",
        );
        for argument in [
            parse_quote!(#[input(data_type = F32, rank = 1)] ref input: &Array),
            parse_quote!(#[input(data_type = F32, rank = 1)] mut input: &Array),
            parse_quote!(#[output(data_type = F32, shape = [1])] mut output: &mut Array),
            parse_quote!(#[input(data_type = F32, rank = 1)] input @ _: &Array),
        ] {
            assert_eq!(parameter_error(argument), "kernel parameter bindings cannot use `ref`, `mut`, or subpatterns");
        }
        assert_eq!(
            parameter_error(parse_quote!(#[input(data_type = F32, rank = 1)] input: Array)),
            "kernel parameters must use `&Array` or `&mut Array`",
        );
        assert_eq!(
            parameter_error(parse_quote!(#[input(data_type = F32, rank = 1)] input: &'a Array)),
            "kernel parameter references do not accept explicit lifetimes",
        );
        for argument in [
            parse_quote!(#[input(data_type = F32, rank = 1)] input: &Array<f32>),
            parse_quote!(#[input(data_type = F32, rank = 1)] input: &Types<f32>::Array),
        ] {
            assert_eq!(parameter_error(argument), "kernel parameters must use the canonical non-generic `Array`");
        }
        for argument in [
            parse_quote!(#[input(data_type = F32, rank = 1)] input: &mut Array),
            parse_quote!(#[prefetch(data_type = I32)] offset: &mut Array),
            parse_quote!(#[output(data_type = F32, shape = [1])] output: &Array),
            parse_quote!(#[inout(data_type = F32, rank = 1)] state: &Array),
        ] {
            assert_eq!(
                parameter_error(argument),
                "kernel `input` and `prefetch` parameters must use `&Array`, and kernel `output` and `inout` \
                parameters must use `&mut Array`",
            );
        }

        // Annotations.
        assert_eq!(
            parameter_error(parse_quote!(input: &Array)),
            "each kernel parameter requires exactly one `input`, `output`, `inout`, or `prefetch` annotation",
        );
        assert_eq!(
            parameter_error(parse_quote!(#[inputs(data_type = F32, rank = 1)] input: &Array)),
            "expected an `input`, `output`, `inout`, or `prefetch` annotation",
        );
        assert_eq!(
            parameter_error(parse_quote!(#[input(data_type = F32, data_type = F64, rank = 1)] input: &Array)),
            "duplicate ryft attribute `data_type`",
        );
        assert_eq!(
            parameter_error(parse_quote!(#[input(data_type = F32, rank = 1, shape = [1])] input: &Array)),
            "`shape` and `tile` metadata are only supported for kernel outputs",
        );
        assert_eq!(
            parameter_error(parse_quote!(#[output(data_type = F32, rank = 1, shape = [1])] output: &mut Array)),
            "kernel outputs take their rank from their `shape`",
        );
        assert_eq!(
            parameter_error(parse_quote!(#[prefetch(data_type = I32, rank = 0)] offset: &Array)),
            "unsupported `prefetch` metadata `rank` (expected `data_type`)",
        );
        assert_eq!(
            parameter_error(parse_quote!(#[input(data_type = F32, rank = 1, layout = row_major)] input: &Array)),
            "unsupported `input` metadata `layout` (expected `data_type`, `rank`, `block`, `index`, `start`, or \
             `boundary`)",
        );
        assert_eq!(
            parameter_error(parse_quote!(#[input(layout = row_major)] input: &Array)),
            "unsupported `input` metadata `layout` (expected `data_type`, `rank`, `peer`, `gather`, `sum`, `block`, \
             `index`, `start`, or `boundary`)",
        );
        assert_eq!(
            parameter_error(parse_quote!(#[input(peer = x, layout = row_major)] remote: &Array)),
            "unsupported `input` metadata `layout` (expected `ranks`, `chunk_elements`, `block`, `index`, `start`, or \
             `boundary`)",
        );

        // Metadata values.
        assert_eq!(
            parameter_error(parse_quote!(#[input(data_type = I32, rank = 1, chunk_elements = 4)] input: &Array)),
            "`chunk_elements` requires a peer input",
        );
        assert_eq!(
            parameter_error(parse_quote!(#[input(peer = x, chunk_elements = 1, chunk_elements = 2)] input: &Array)),
            "duplicate ryft attribute `chunk_elements`",
        );
        assert_eq!(
            parameter_error(parse_quote!(#[input(peer = x, rank = 1)] remote: &Array)),
            "a peer input inherits `data_type` and `rank` from its source",
        );
        for parameter in [
            parse_quote!(#[input(peer = x, gather = x, chunk_elements = 2)] gathered: &Array),
            parse_quote!(#[input(sum = x, peer = x)] total: &Array),
            parse_quote!(#[input(gather = x, sum = x)] total: &Array),
        ] {
            assert_eq!(parameter_error(parameter), "a kernel input accepts only one of `peer`, `gather`, or `sum`");
        }
        assert_eq!(
            parameter_error(parse_quote!(#[output(gather = x)] gathered: &mut Array)),
            "only kernel inputs accept `gather`",
        );
        assert_eq!(
            parameter_error(parse_quote!(#[output(sum = x)] total: &mut Array)),
            "only kernel inputs accept `sum`",
        );
        assert_eq!(
            parameter_error(parse_quote!(#[input(chunk_elements = 8, sum = x)] total: &Array)),
            "`sum` does not accept `chunk_elements`",
        );
        assert_eq!(
            parameter_error(parse_quote!(#[input(data_type = I32, rank = 1, ranks = 4)] local: &Array)),
            "`ranks` requires `peer`, `gather`, or `sum`",
        );
        assert_eq!(
            parameter_error(parse_quote!(#[output(data_type = I32, shape = [1], ranks = 4)] output: &mut Array)),
            "output `ranks` requires `peer` or `multicast`",
        );
        assert_eq!(
            parameter_error(parse_quote!(#[output(peer, multicast)] output: &mut Array)),
            "a kernel output cannot combine `peer` and `multicast`",
        );
        assert_eq!(
            parameter_error(parse_quote!(#[input(multicast)] input: &Array)),
            "only kernel outputs accept `multicast`",
        );
        assert_eq!(
            parameter_error(parse_quote!(#[output(multicast = true)] output: &mut Array)),
            "output `multicast` is a flag and takes no value",
        );
        assert_eq!(
            parameter_error(parse_quote!(#[input(gather = x, ranks = 2, ranks = 4)] gathered: &Array)),
            "duplicate ryft attribute `ranks`",
        );
        assert_eq!(
            parameter_error(parse_quote!(#[output(peer = x)] output: &mut Array)),
            "output `peer` is a flag and takes no value",
        );
        assert_eq!(
            parameter_error(parse_quote!(#[output(peer, peer)] output: &mut Array)),
            "duplicate ryft attribute `peer`",
        );
        assert_eq!(
            parameter_error(parse_quote!(#[inout(peer)] value: &mut Array)),
            "only kernel inputs and outputs accept `peer`",
        );
        assert_eq!(
            parameter_error(parse_quote!(#[input(rank = 1)] input: &Array)),
            "kernel parameters require `data_type` metadata",
        );
        assert_eq!(
            parameter_error(parse_quote!(#[input(data_type = DataType::F32, rank = 1)] input: &Array)),
            "kernel data types must be `DataType` variants or declared element type parameters",
        );
        assert_eq!(
            parameter_error(parse_quote!(#[inout(data_type = F32)] state: &mut Array)),
            "kernel `input` and `inout` parameters require `rank` metadata",
        );
        assert_eq!(
            parameter_error(parse_quote!(#[input(data_type = F32, rank = RANK)] input: &Array)),
            "kernel parameter ranks must be integer literals",
        );
        assert_eq!(
            parameter_error(parse_quote!(#[output(data_type = F32)] output: &mut Array)),
            "kernel outputs require `shape` metadata",
        );
    }

    #[test]
    fn test_kernel_parser_extract_window() {
        let annotation: syn::Attribute = parse_quote!(#[input(data_type = F32, rank = 2)]);
        let window = |tile, block, index, start, boundary| {
            KernelParser::extract_window(&annotation, tile, block, index, start, boundary)
        };
        assert!(matches!(window(None, None, None, None, None), Ok(Window::WholeArray)));
        assert!(matches!(
            window(Some(parse_quote!([2])), None, None, None, Some(parse_quote!(masked))),
            Ok(Window::Tiled(Tiling { boundary: Boundary::Masked, .. })),
        ));
        let Ok(Window::Block(block)) =
            window(None, Some(parse_quote!([2, 4])), Some(parse_quote!([i, k + 1])), None, None)
        else {
            panic!("expected a block window");
        };
        assert_eq!(block.shape.to_compact_string(), "[2,4]");
        assert_eq!(block.boundary, Boundary::InBounds);
        assert_eq!(
            block.expressions.iter().map(TokensHelpers::to_compact_string).collect::<Vec<_>>(),
            vec!["i", "k+1"],
        );
        assert!(!block.starts);
        assert!(matches!(
            window(None, Some(parse_quote!([2])), None, Some(parse_quote!([i])), Some(parse_quote!(masked))),
            Ok(Window::Block(Block { boundary: Boundary::Masked, starts: true, .. })),
        ));

        let error = |tile, block, index, start, boundary| {
            window(tile, block, index, start, boundary).err().unwrap().to_string()
        };
        assert_eq!(
            error(None, None, None, None, Some(parse_quote!(BoundaryPolicy::Masked))),
            "unsupported kernel boundary policy (expected `masked` or `in_bounds`)",
        );
        assert_eq!(
            error(Some(parse_quote!([2])), Some(parse_quote!([2])), None, None, Some(parse_quote!(masked))),
            "output `tile` metadata cannot be combined with `block`, `index`, or `start` metadata",
        );
        assert_eq!(
            error(Some(parse_quote!([2])), None, None, None, None),
            "output tiling requires explicit `tile` and `boundary` metadata",
        );
        assert_eq!(
            error(None, None, Some(parse_quote!([i])), None, None),
            "`index`, `start`, and `boundary` metadata require `block` metadata",
        );
        assert_eq!(
            error(None, None, None, None, Some(parse_quote!(masked))),
            "`index`, `start`, and `boundary` metadata require `block` metadata",
        );
        assert_eq!(
            error(None, Some(parse_quote!(BLOCK)), Some(parse_quote!([i])), None, None),
            "kernel `block` metadata requires an array",
        );
        assert_eq!(
            error(None, Some(parse_quote!([2])), Some(parse_quote!([i])), Some(parse_quote!([i])), None),
            "kernel windows take either `index` or `start` metadata",
        );
        assert_eq!(
            error(None, Some(parse_quote!([2])), None, None, None),
            "kernel `block` metadata requires `index` or `start` metadata",
        );
        assert_eq!(
            error(None, Some(parse_quote!([2])), Some(parse_quote!(indices)), None, None),
            "kernel `index` and `start` metadata require arrays",
        );
        assert_eq!(
            error(None, Some(parse_quote!([2, 2])), None, Some(parse_quote!([i])), None),
            "kernel `start` metadata requires one expression per `block` extent",
        );
    }

    #[test]
    fn test_kernel_parser_validate_grid() {
        let grid = |attributes| {
            let parser = KernelParser::new(attributes);
            assert!(parser.errors.is_empty(), "{:?}", parser.errors);
            parser.grid
        };
        let mapped = parameters(mapped_function().sig);
        let tiled = parameters(function().sig);
        let generics = syn::Generics::default();
        let axes = grid(quote!(grid(i = 2, k = 2)));
        assert!(KernelParser::validate_grid(axes.as_deref(), &mapped, &generics).is_ok());
        assert!(KernelParser::validate_grid(None, &tiled, &generics).is_ok());

        let error = |grid: Option<Vec<GridAxis>>, parameters: &[Parameter]| {
            KernelParser::validate_grid(grid.as_deref(), parameters, &generics).unwrap_err().to_string()
        };
        assert_eq!(
            error(grid(quote!(grid(i = 2, state = 2))), &mapped),
            "kernel grid axis names cannot collide with parameter names",
        );
        assert_eq!(error(grid(quote!(grid(i = 2))), &tiled), "`grid` cannot be combined with output `tile` metadata");
        for signature in [
            parse_quote!(fn invalid(
                #[output(data_type = F32, shape = [4], tile = [2], boundary = masked)] first: &mut Array,
                #[output(data_type = F32, shape = [4])] second: &mut Array,
            )),
            parse_quote!(fn invalid(
                #[prefetch(data_type = I32)] offset: &Array,
                #[output(data_type = F32, shape = [4], tile = [2], boundary = masked)] output: &mut Array,
            )),
            parse_quote!(fn invalid(
                #[input(data_type = F32, rank = 1, block = [2], index = [0])] input: &Array,
                #[output(data_type = F32, shape = [4], tile = [2], boundary = masked)] output: &mut Array,
            )),
        ] {
            assert_eq!(
                error(None, &parameters(signature)),
                "output `tile` metadata requires a single result, whole array inputs, and no `prefetch` parameters",
            );
        }
    }

    #[test]
    fn test_parameter_is_result() {
        assert_eq!(
            mapped_generator().parameters.iter().map(Parameter::is_result).collect::<Vec<_>>(),
            vec![false, false, true, true],
        );
    }

    #[test]
    fn test_parameter_boundary() {
        assert_eq!(
            mapped_generator().parameters.iter().map(Parameter::boundary).collect::<Vec<_>>(),
            vec![Boundary::Masked, Boundary::InBounds, Boundary::InBounds, Boundary::InBounds],
        );
        assert_eq!(generator().parameters[2].boundary(), Boundary::Masked);
    }

    #[test]
    fn test_parameter_element_type() {
        let core = quote!(core);
        let parameter = |data_type| Parameter {
            name: format_ident!("input"),
            access: Access::Input,
            peer: None,
            peer_ranks: None,
            data_type: format_ident!("{data_type}"),
            generic_element: false,
            shape: ShapeAnnotation::Rank(1),
            window: Window::WholeArray,
        };
        let element = |data_type| parameter(data_type).element_type(&core).unwrap().to_compact_string();
        assert_eq!(element("F32"), "::core::primitive::f32");
        assert_eq!(element("Boolean"), "::core::primitive::bool");
        assert_eq!(element("BF16"), "core::bf16");
        assert_eq!(element("C64"), "core::Complex<::core::primitive::f32>");
        assert_eq!(element("C128"), "core::Complex<::core::primitive::f64>");
        assert_eq!(
            parameter("Token").element_type(&core).unwrap_err().to_string(),
            "kernel fill literals require a data type with a Rust scalar element type",
        );
    }

    #[test]
    fn test_access_generate() {
        let kernels = parse_quote!(kernels);
        assert_eq!(
            [Access::Input, Access::Output, Access::Inout, Access::Prefetch]
                .map(|access| access.generate(&kernels).to_string()),
            [
                quote!(kernels::KernelParameterAccess::ReadOnly).to_string(),
                quote!(kernels::KernelParameterAccess::WriteOnly).to_string(),
                quote!(kernels::KernelParameterAccess::ReadWrite).to_string(),
                quote!(kernels::KernelParameterAccess::ReadOnly).to_string(),
            ],
        );
    }

    #[test]
    fn test_boundary_generate() {
        let kernels = parse_quote!(kernels);
        assert_eq!(
            Boundary::Masked.generate(&kernels).to_string(),
            quote!(kernels::BoundaryPolicy::Masked).to_string(),
        );
        assert_eq!(
            Boundary::InBounds.generate(&kernels).to_string(),
            quote!(kernels::BoundaryPolicy::InBounds).to_string(),
        );
    }

    #[test]
    fn test_scope_region() {
        let scope = scope();
        assert!(scope.captures.is_none());
        let region = scope.region();
        assert!(region.captures.is_some());
        assert_eq!(region.bindings.len(), scope.bindings.len());
    }

    #[test]
    fn test_scope_binding() {
        let scope = mapped_scope();
        assert_eq!(scope.binding(&format_ident!("r#state")).unwrap().kind, ValueKind::Parameter(2));
        assert_eq!(scope.binding(&format_ident!("i")).unwrap().kind, ValueKind::Dimension);
        assert_eq!(scope.binding(&format_ident!("offset")).unwrap().kind, ValueKind::ArrayOrDimension);
        assert!(scope.binding(&format_ident!("missing")).is_none());
    }

    #[test]
    fn test_scope_view() {
        let mut scope = scope();
        generator().generate_statement(&parse_quote!(let head = left.slice([.., ..]);), &mut scope).unwrap();
        assert!(scope.view(&format_ident!("head")).is_some());
        assert!(scope.view(&format_ident!("r#head")).is_some());
        assert!(scope.view(&format_ident!("left")).is_none());
    }

    #[test]
    fn test_scope_validate_new_name() {
        let mut scope = scope();
        generator().generate_statement(&parse_quote!(let head = left.slice([.., ..]);), &mut scope).unwrap();
        let pattern = |tokens| match syn::Pat::parse_single.parse2(tokens).unwrap() {
            syn::Pat::Ident(pattern) => pattern,
            _ => panic!("expected an identifier pattern"),
        };
        assert_eq!(scope.validate_new_name(&pattern(quote!(mut row)), "locals", true).unwrap(), "row");
        assert_eq!(
            scope.validate_new_name(&pattern(quote!(mut row)), "loop indices", false).unwrap_err().to_string(),
            "kernel loop indices cannot be mutable",
        );
        assert_eq!(
            scope.validate_new_name(&pattern(quote!(ref row)), "locals", true).unwrap_err().to_string(),
            "kernel locals cannot use the reserved `__kernel_` prefix, `ref`, or subpatterns",
        );
        assert_eq!(
            scope.validate_new_name(&pattern(quote!(accumulator)), "locals", true).unwrap_err().to_string(),
            "kernel locals cannot shadow an existing binding",
        );
        assert_eq!(
            scope.validate_new_name(&pattern(quote!(head)), "locals", true).unwrap_err().to_string(),
            "kernel locals cannot shadow an existing binding",
        );

        // Raw spellings name the same bindings and the same reserved names as ordinary spellings.
        assert_eq!(
            scope.validate_new_name(&pattern(quote!(r#accumulator)), "locals", true).unwrap_err().to_string(),
            "kernel locals cannot shadow an existing binding",
        );
        assert_eq!(
            scope.validate_new_name(&pattern(quote!(r#head)), "locals", true).unwrap_err().to_string(),
            "kernel locals cannot shadow an existing binding",
        );
        assert_eq!(
            scope
                .validate_new_name(&pattern(quote!(r#__kernel_values)), "locals", true)
                .unwrap_err()
                .to_string(),
            "kernel locals cannot use the reserved `__kernel_` prefix, `ref`, or subpatterns",
        );
    }

    #[test]
    fn test_is_scalar_literal() {
        assert!(is_scalar_literal(&parse_quote!(1.5f32)));
        assert!(is_scalar_literal(&parse_quote!(-1)));
        assert!(is_scalar_literal(&invisible_group(quote!(true))));
        assert!(!is_scalar_literal(&parse_quote!(-left)));
        assert!(!is_scalar_literal(&parse_quote!([1])));
        assert!(!is_scalar_literal(&parse_quote!("1")));
        assert!(!is_scalar_literal(&parse_quote!('a')));
        assert!(!is_scalar_literal(&parse_quote!(-false)));
    }

    #[test]
    fn test_scalar_type_name() {
        for element in [parse_quote!(i32), parse_quote!((::core::primitive::i32)), parse_quote!(std::primitive::i32)] {
            assert_eq!(scalar_type_name(&element).unwrap(), "i32");
        }
        for element in [parse_quote!(other::i32), parse_quote!(std::i32), parse_quote!(core::primitive::bf16)] {
            assert!(scalar_type_name(&element).is_none());
        }
    }

    #[test]
    fn test_unsuffixed_literal() {
        let float = |spelling: &str| Some(("FloatingPoint", spelling.to_string()));
        assert_eq!(unsuffixed_literal(&parse_quote!(1.5)), float("1.5"));
        assert_eq!(unsuffixed_literal(&parse_quote!(-(1_000.25e-3))), float("-1000.25e-3"));
        assert_eq!(unsuffixed_literal(&invisible_group(quote!(2.))), float("2."));
        assert_eq!(unsuffixed_literal(&parse_quote!(1.5f32)), None);

        // An integer literal is spelled in base 10 and is not limited to any Rust integer type.
        let integer = |spelling: &str| Some(("Integer", spelling.to_string()));
        assert_eq!(unsuffixed_literal(&parse_quote!(-1)), integer("-1"));
        assert_eq!(unsuffixed_literal(&parse_quote!((3_000_000_000))), integer("3000000000"));
        assert_eq!(unsuffixed_literal(&parse_quote!(0x10)), integer("16"));
        assert_eq!(
            unsuffixed_literal(&parse_quote!(340282366920938463463374607431768211456)),
            integer("340282366920938463463374607431768211456"),
        );
        assert_eq!(unsuffixed_literal(&parse_quote!(1u8)), None);
        assert_eq!(unsuffixed_literal(&parse_quote!(true)), None);
        assert_eq!(unsuffixed_literal(&parse_quote!(-left)), None);
    }

    #[test]
    fn test_unparen() {
        assert_eq!(unparen(&invisible_group(quote!((left)))).to_compact_string(), "left");
        assert_eq!(unparen(&parse_quote!((left + right) * value)).to_compact_string(), "(left+right)*value");
    }

    #[test]
    fn test_unparen_type() {
        let group = Group::new(Delimiter::None, quote!((i32)));
        let element = parse_quote!((#group));
        assert_eq!(unparen_type(&element).to_compact_string(), "i32");
        assert_eq!(unparen_type(&parse_quote!((i32,))).to_compact_string(), "(i32,)");
    }

    #[test]
    fn test_identifier() {
        assert_eq!(identifier(&invisible_group(quote!(left))).unwrap(), "left");
        assert_eq!(identifier(&parse_quote!((left))).unwrap(), "left");
        assert_eq!(identifier(&parse_quote!(self::left)), None);
        assert_eq!(identifier(&parse_quote!(left.load())), None);
    }

    #[test]
    fn test_is_reserved() {
        assert!(is_reserved(&format_ident!("__kernel_values")));
        assert!(is_reserved(&format_ident!("r#__kernel_values")));
        assert!(!is_reserved(&format_ident!("r#kernel_values")));
    }
}
