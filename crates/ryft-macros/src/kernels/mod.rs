use std::cell::Cell;
use std::fmt::Display;

use proc_macro2::{Literal, Span, TokenStream};
use quote::{ToTokens, format_ident, quote, quote_spanned};
use syn::ext::IdentExt;
use syn::parse::Parser;
use syn::spanned::Spanned;
use syn::visit::Visit;
use syn::visit_mut::VisitMut;

use crate::helpers::attributes::Attribute;
use crate::helpers::idents::same_name;
use crate::helpers::symbols::Symbol;
use crate::helpers::tokens::TokensHelpers;
use crate::kernels::views::{TileView, View};

mod functions;
mod generics;
mod views;

const CRATE_ARGUMENT: Symbol = Symbol::new("crate");
const EXTENSION_ARGUMENT: Symbol = Symbol::new("extension");
const REQUIRES_ARGUMENT: Symbol = Symbol::new("requires");
const GRID_ARGUMENT: Symbol = Symbol::new("grid");

const INPUT_ANNOTATION: Symbol = Symbol::new("input");
const OUTPUT_ANNOTATION: Symbol = Symbol::new("output");
const INOUT_ANNOTATION: Symbol = Symbol::new("inout");
const PREFETCH_ANNOTATION: Symbol = Symbol::new("prefetch");

const DATA_TYPE_METADATA: Symbol = Symbol::new("data_type");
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

/// Elementwise unary capability functions of kernel body values (e.g., `value.exp()`), each paired with the
/// corresponding value capability in `ryft-core`.
const UNARY_FUNCTIONS: [(&str, &str); 18] = [
    ("abs", "Abs"),
    ("ceil", "Ceil"),
    ("conjugate", "Conjugate"),
    ("cos", "Cos"),
    ("erf", "Erf"),
    ("exp", "Exp"),
    ("exp_m1", "ExpM1"),
    ("floor", "Floor"),
    ("ln_1p", "Ln1p"),
    ("log", "Log"),
    ("logistic", "Logistic"),
    ("round", "Round"),
    ("rsqrt", "Rsqrt"),
    ("sign", "Sign"),
    ("sin", "Sin"),
    ("sqrt", "Sqrt"),
    ("tan", "Tan"),
    ("tanh", "Tanh"),
];

/// Binary capability functions on kernel body values (e.g., `left.max(right)`) and the input kinds they accept.
const BINARY_FUNCTIONS: [(&str, BinaryFunction); 7] = [
    ("atan2", BinaryFunction::Array("Atan2")),
    ("complex", BinaryFunction::Array("Complex")),
    ("log_add_exp", BinaryFunction::Array("LogAddExp")),
    ("max", BinaryFunction::ArrayOrDimension("Max")),
    ("min", BinaryFunction::ArrayOrDimension("Min")),
    ("pow", BinaryFunction::Pow),
    ("saturating_sub", BinaryFunction::ArrayOrDimension("SaturatingSub")),
];

/// Reduction capability functions of kernel body values (e.g., `value.reduce_max([0])`), each paired with the
/// `ReductionKind` variant that they stage. `sum` is the shorter spelling of `reduce_sum`.
const REDUCTION_FUNCTIONS: [(&str, &str); 9] = [
    ("sum", "Sum"),
    ("reduce_sum", "Sum"),
    ("reduce_product", "Product"),
    ("reduce_mean", "Mean"),
    ("reduce_log_sum_exp", "LogSumExp"),
    ("reduce_max", "Max"),
    ("reduce_min", "Min"),
    ("reduce_any", "Any"),
    ("reduce_all", "All"),
];

/// Diagnostic for every use of a kernel view other than one of its reference accesses.
const VIEW_ACCESSES_ERROR: &str = "kernel views only support the accesses `load`, `load_or`, `load_where`, `store`, \
    `store_where`, `swap`, `swap_where`, `accumulate`, `atomic_accumulate`, and `atomic_accumulate_where`";

/// Generates the definition module for the [`kernel`](crate::kernel) attribute and a callable for kernels that omit
/// `extension`. The generator holds the validated parameter annotations and grid. It evaluates shape metadata from
/// the argument types in `definition` and lowers the body into staging calls, tracking the visible bindings in a
/// [`Scope`] for each region.
pub(crate) struct KernelCodeGenerator {
    /// [`syn::Path`] of the kernel namespace (i.e., `::ryft::kernels` unless overridden by the `crate = "..."`
    /// argument), through which generated code names the kernel API.
    kernels: syn::Path,

    /// Path of `ryft-core`, which generated code reaches through the hidden `__private::core` re-export of the kernel
    /// namespace, because a re-exported procedural attribute cannot see the path through which it was invoked.
    core: TokenStream,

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

    /// Unique scratch origins within this expansion. Aliases carried into a nested region receive distinct input
    /// atoms even when they still refer to the same allocation.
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
    ///         let __kernel_input_metadata = input;
    ///         ::ryft::kernels::KernelDefinition::trace_with_prefetch(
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
            extension: None,
            generics: syn::Generics::default(),
            requirement,
            grid,
            parameters,
            next_scratch: Cell::new(0),
        }
    }

    /// Generates the definition in a child module. The portable `KernelCall` boundary accepts only the default
    /// operation family, so kernels that select a family explicitly expose the definition alone.
    fn generate(attributes: TokenStream, item: TokenStream) -> syn::Result<TokenStream> {
        let mut function = syn::parse2::<syn::ItemFn>(item)?;
        let mut generator = KernelParser::new(attributes).extract_code_generator(&function)?;
        let callable = generator.extension.is_none().then(|| generator.generate_callable(&function));
        generator.rebase_definition_paths(&mut function.block);
        let definition = generator.generate_definition(&function)?;
        Ok(quote!(#callable #definition))
    }

    /// Adjusts paths from the annotated function for use one module deeper in the generated definition. The callable
    /// stays in the original module, so its code must be generated before this step.
    fn rebase_definition_paths(&mut self, block: &mut syn::Block) {
        /// Rewrites explicit `self` and `super` prefixes. The definition module imports unqualified names from its
        /// parent with `use super::*`.
        struct DefinitionPaths;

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
                self.visit_qualified_path(&mut expression.qself, &mut expression.path);
            }

            fn visit_path_mut(&mut self, path: &mut syn::Path) {
                syn::visit_mut::visit_path_mut(self, path);
                if path.leading_colon.is_none()
                    && let Some(first) = path.segments.first_mut()
                {
                    if first.ident == "self" {
                        first.ident = syn::Ident::new("super", first.ident.span());
                    } else if first.ident == "super" {
                        let span = first.ident.span();
                        path.segments.insert(0, syn::parse_quote_spanned!(span=> super));
                    }
                }
            }

            fn visit_type_path_mut(&mut self, r#type: &mut syn::TypePath) {
                self.visit_qualified_path(&mut r#type.qself, &mut r#type.path);
            }
        }

        let Self { kernels, core, extension, requirement, grid, parameters, .. } = self;
        DefinitionPaths.visit_path_mut(kernels);
        DefinitionPaths.visit_generics_mut(&mut self.generics);
        *core = quote!(#kernels::__private::core);

        if let Some(extension) = extension {
            DefinitionPaths.visit_path_mut(extension);
        }

        if let Some(requirement) = requirement {
            DefinitionPaths.visit_expr_mut(requirement);
        }

        for axis in grid.iter_mut().flatten() {
            DefinitionPaths.visit_expr_mut(&mut axis.extent);
        }

        for parameter in parameters {
            if let ShapeAnnotation::Shape(shape) = &mut parameter.shape {
                DefinitionPaths.visit_expr_mut(shape);
            }
            match &mut parameter.window {
                Window::WholeArray => {}
                Window::Tiled(tiling) => DefinitionPaths.visit_expr_mut(&mut tiling.tile),
                Window::Block(block) => {
                    DefinitionPaths.visit_expr_mut(&mut block.shape);
                    for expression in &mut block.expressions {
                        DefinitionPaths.visit_expr_mut(expression);
                    }
                }
            }
        }

        DefinitionPaths.visit_block_mut(block);
    }

    /// Returns the [`Parameter`]s that are arguments of the kernel callable and of the `definition` function (i.e.,
    /// every parameter except the `output` parameters), in declaration order.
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

    /// Returns the output [`Parameter`] whose window is tiled through the `tile` shorthand, if there is one.
    fn tiled_output(&self) -> Option<&Parameter> {
        self.parameters.iter().find(|parameter| matches!(parameter.window, Window::Tiled(_)))
    }

    /// Generates the functional callable of the kernel, which keeps the name, visibility, and attributes of the kernel
    /// function, takes the kernel arguments as values of any `KernelCall` type, builds the kernel definition for their
    /// types without their shardings, and invokes or stages it through `KernelCall::call_kernel`. Kernel parameter
    /// types are physical because a kernel runs on one device, so the placement of the arguments belongs to the call,
    /// which receives the `input` and `inout` arguments in declaration order followed by the `prefetch` arguments,
    /// each with its own sharding. The callable returns its one result directly and several results as a tuple, in
    /// the declaration order of the `output` and `inout` parameters. It allows the Clippy lint that passing a single
    /// cloned argument triggers.
    fn generate_callable(&self, function: &syn::ItemFn) -> TokenStream {
        let Self { kernels, core, .. } = self;

        // The lint attribute of the generated function goes below its documentation and above its other attributes.
        let (documentation, attributes): (Vec<_>, Vec<_>) =
            function.attrs.iter().partition(|attribute| attribute.path().is_ident("doc"));
        let visibility = &function.vis;
        let name = &function.sig.ident;
        let parameters = self.generics.params.iter();
        let (_, specialization, constraints) = self.generics.split_for_impl();
        let specialization = specialization.as_turbofish();
        let arguments = self.arguments().map(|parameter| &parameter.name).collect::<Vec<_>>();
        let types = arguments.iter().map(|argument| format_ident!("__kernel_{}_type", argument)).collect::<Vec<_>>();
        let inputs = self
            .arguments()
            .filter(|parameter| parameter.access != Access::Prefetch)
            .chain(self.prefetches())
            .map(|parameter| &parameter.name);
        let count = self.parameters.iter().filter(|parameter| parameter.is_result()).count();

        // Destructure the owned outputs in declaration order. Converting the vector to an array checks its length
        // and moves each result once, even for kernels with many outputs.
        let outputs = (0..count).map(|index| format_ident!("__kernel_output_{index}")).collect::<Vec<_>>();
        let (result, results) = if let [output] = outputs.as_slice() {
            (quote!(__KernelValue), quote!(#output))
        } else {
            let types = (0..count).map(|_| quote!(__KernelValue));
            (quote!((#(#types),*)), quote!((#(#outputs),*)))
        };

        let count = Literal::usize_unsuffixed(count);

        quote! {
            #(#documentation)*
            #[allow(clippy::cloned_ref_to_slice_refs)]
            #(#attributes)*
            #visibility fn #name<#(#parameters,)* __KernelValue: #kernels::KernelCall>(#(#arguments: &__KernelValue),*)
                -> ::core::result::Result<#result, #core::ProgramError>
            #constraints
            {
                #(
                    let #types = #core::Typed::r#type(#arguments)
                        .into_owned()
                        .with_sharding(::core::option::Option::<#core::Sharding>::None)
                        .map_err(#core::TypeError::from)?;
                )*

                let __kernel_definition = #name::definition #specialization(#(&#types),*)
                    .map_err(#core::ProgramError::custom)?;

                let __kernel_outputs = <__KernelValue as #kernels::KernelCall>::call_kernel(
                    &__kernel_definition,
                    &[#(#inputs.clone()),*],
                )?;

                let [#(#outputs),*] = <[__KernelValue; #count] as ::core::convert::TryFrom<_>>::try_from(
                    __kernel_outputs,
                ).map_err(|__kernel_outputs| #core::ProgramError::InvalidOutputCount {
                    expected: #count,
                    actual: __kernel_outputs.len(),
                })?;

                ::core::result::Result::Ok(#results)
            }
        }
    }

    /// Generates the definition module of the kernel, which has the name and visibility of the kernel function and
    /// the `#[cfg]` attributes that select it. Its `definition` function validates the argument types against their
    /// annotations and the shape requirement, builds the kernel call operation for the grid and the parameter
    /// annotations, and traces the lowered kernel body, in which the parameter names are bound to their references
    /// and prefetched values and the grid axis names to the grid coordinates. The module imports the items of its
    /// parent, so that paths in the kernel (e.g., a relative kernel namespace path or an element type in `zeros::<T>`)
    /// resolve as they would next to the function. The `definition` function allows the Clippy lints that the
    /// uniform lowering triggers (e.g., `Ok(value?)` in the provenance scopes of fallible expressions).
    fn generate_definition(&self, function: &syn::ItemFn) -> syn::Result<TokenStream> {
        let (generics, _, constraints) = self.generics.split_for_impl();
        let Self { kernels, core, .. } = self;
        let visibility = &function.vis;
        let name = &function.sig.ident;
        // Without a callable the module owns the kernel documentation and `definition` is the only function
        // that can receive the remaining attributes (e.g., `#[allow(...)]`, `#[deprecated]`, and `#[inline]`).
        let (module_attributes, definition_attributes): (Vec<_>, Vec<_>) = function
            .attrs
            .iter()
            .filter(|attribute| self.extension.is_some() || attribute.path().is_ident("cfg"))
            .partition(|attribute| attribute.path().is_ident("cfg") || attribute.path().is_ident("doc"));
        let extension = self.extension.as_ref().map(|path| quote!(<#path>));
        let module_documentation = if self.extension.is_some() {
            format!(" Definition of the `{name}` kernel for verification and compilation with its operation family.")
        } else {
            format!(
                " Definition of the `{name}` kernel, which can be inspected, verified, and compiled independently of \
                the `{name}` kernel function.",
            )
        };

        let definition_documentation = format!(
            " Builds the definition of the `{name}` kernel from the argument types in declaration order.\n\n\
            # Errors\n\n\
            Returns a `KernelError` if the types or shapes violate the kernel annotations, the grid or windows \
            are invalid, or tracing the body fails.",
        );

        let arguments = self.arguments().map(|parameter| &parameter.name).collect::<Vec<_>>();
        let metadata =
            arguments.iter().map(|argument| format_ident!("__kernel_{}_metadata", argument)).collect::<Vec<_>>();

        let checks = self.arguments().map(|parameter| {
            let Parameter { name, access, data_type, shape, .. } = parameter;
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
            .map(|requirement| self.generate_shape(requirement, false))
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
                let shape = self.generate_shape(shape, false)?;
                let memory = memory_source.map(|argument| quote!(.with_memory(#argument.memory())));
                Ok(quote! {
                    let #r#type =
                        #core::ArrayType::new_static(#data_type, #shape)#memory;
                })
            })
            .collect::<syn::Result<Vec<_>>>()?;

        let operation = self.generate_operation()?;
        let reference_parameters = self
            .parameters
            .iter()
            .enumerate()
            .filter(|(_, parameter)| parameter.access != Access::Prefetch)
            .collect::<Vec<_>>();
        let references = reference_parameters.iter().map(|(_, parameter)| &parameter.name).collect::<Vec<_>>();
        let reference_indices = 0..references.len();
        let axes = self.axes().iter().map(|axis| &axis.name).collect::<Vec<_>>();
        let axis_indices = 0..axes.len();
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

        Ok(quote! {
            #[doc = #module_documentation]
            #(#module_attributes)*
            #visibility mod #name {
                #[allow(unused_imports)]
                use super::*;

                #[doc = #definition_documentation]
                #[allow(clippy::cloned_ref_to_slice_refs, clippy::needless_question_mark)]
                #(#definition_attributes)*
                pub fn definition #generics(#(#arguments: &#core::ArrayType),*)
                    -> ::core::result::Result<#kernels::KernelDefinition #extension, #kernels::KernelError>
                #constraints
                {
                    #(#checks)*
                    #requirement
                    #(#output_types)*
                    let __kernel_operation = #operation;
                    #(let #metadata = #arguments;)*
                    #kernels::KernelDefinition::trace_with_prefetch(
                        __kernel_operation,
                        |(__kernel_references, __kernel_coordinates, __kernel_prefetched)| {
                            use #core::Context as _;

                            let __kernel_context = __kernel_references[0].context().clone();

                            #(
                                #[allow(unused_variables)]
                                let #references = __kernel_references[#reference_indices].clone();
                            )*

                            #(
                                #[allow(unused_variables)]
                                let #axes = __kernel_coordinates[#axis_indices].clone();
                            )*

                            #(
                                #[allow(unused_variables)]
                                let #prefetches = __kernel_prefetched[#prefetch_indices].clone();
                            )*

                            #body

                            ::core::result::Result::Ok(())
                        },
                    )
                }
            }
        })
    }

    /// Generates the kernel call operation. For a tiled output, `KernelCallOperation::from_tiled_output` constructs
    /// a parallel grid over the output tiles with whole array inputs. A kernel without a grid, block windows, or
    /// `prefetch` parameters runs a single program over whole arrays. Every other kernel constructs its call with
    /// `KernelCallOperation::from_windows` over its grid, with one window per reference parameter and the types
    /// of its `prefetch` parameters. The generated expression uses the `definition` function parameters and the
    /// `__kernel_<output>_type` bindings.
    fn generate_operation(&self) -> syn::Result<TokenStream> {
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
            let tile = self.generate_shape(tile, false)?;
            let boundary = boundary.generate(kernels);
            return Ok(quote!(
                #kernels::KernelCallOperation::from_tiled_output(
                    &[#(#inputs.clone()),*],
                    #output_type,
                    #output_index,
                    (#tile).to_vec(),
                    #boundary,
                )?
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
            return Ok(quote!({
                let __kernel_parameters = ::std::vec![#(#parameters),*];
                #kernels::KernelCallOperation::new(#kernels::Grid::new(::std::vec![])?, __kernel_parameters)?
            }));
        }

        let core = &self.core;
        let axes = self
            .axes()
            .iter()
            .map(|GridAxis { name, extent, sequential }| {
                let extent = self.generate_shape(extent, false)?;
                let execution = if *sequential { quote!(Sequential) } else { quote!(Parallel) };
                let name = name.unraw().to_string();
                Ok(quote! {
                    #kernels::GridAxis::new(
                        #core::Dimension::Static(#extent),
                        #kernels::GridExecution::#execution,
                    )
                    .with_name(#name)?
                })
            })
            .collect::<syn::Result<Vec<_>>>()?;

        let parameters = self
            .references()
            .map(|parameter| {
                let r#type = r#type(parameter);
                let access = parameter.access.generate(kernels);
                let window = match &parameter.window {
                    Window::WholeArray => quote!(#kernels::ParameterWindow::WholeArray),
                    Window::Tiled(_) => unreachable!(),
                    Window::Block(Block { shape, boundary, expressions, starts }) => {
                        let shape = self.generate_shape(shape, false)?;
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

        Ok(quote! {
            #kernels::KernelCallOperation::from_windows(
                #kernels::Grid::new(::std::vec![#(#axes),*])?,
                ::std::vec![#(#parameters),*],
                ::std::vec![#(#prefetches.clone()),*],
            )?
        })
    }

    /// Generates the `MappingExpression` of one block index or element start of a parameter window, which consists
    /// of grid axis names, `prefetch` parameter names, integer literals, and shape metadata (e.g., named constants),
    /// combined with `+`, `-`, `*`, `/`, `%`, `min`, `max`, and `saturating_sub`. Integer literals and shape metadata
    /// become constants.
    fn generate_mapping(&self, expression: &syn::Expr) -> syn::Result<TokenStream> {
        let kernels = &self.kernels;
        let name = identifier(expression);
        match expression {
            syn::Expr::Paren(syn::ExprParen { expr, .. }) | syn::Expr::Group(syn::ExprGroup { expr, .. }) => {
                let expression = self.generate_mapping(expr)?;
                Ok(quote!((#expression)))
            }
            syn::Expr::Path(_)
                if let Some(axis) =
                    name.as_ref().and_then(|name| self.axes().iter().position(|axis| same_name(&axis.name, name))) =>
            {
                Ok(quote!(#kernels::MappingExpression::GridCoordinate(#axis)))
            }
            syn::Expr::Path(_)
                if let Some(prefetch) = name
                    .as_ref()
                    .and_then(|name| self.prefetches().position(|parameter| same_name(&parameter.name, name))) =>
            {
                Ok(quote!(#kernels::MappingExpression::Prefetch(#prefetch)))
            }
            syn::Expr::Binary(binary) => {
                if !matches!(
                    binary.op,
                    syn::BinOp::Add(_)
                        | syn::BinOp::Sub(_)
                        | syn::BinOp::Mul(_)
                        | syn::BinOp::Div(_)
                        | syn::BinOp::Rem(_)
                ) {
                    return Err(syn::Error::new_spanned(binary.op, "unsupported kernel mapping operator"));
                }
                let left = self.generate_mapping(&binary.left)?;
                let right = self.generate_mapping(&binary.right)?;
                let operator = &binary.op;
                Ok(quote!(#left #operator #right))
            }
            syn::Expr::MethodCall(call)
                if ["min", "max", "saturating_sub"].iter().any(|method| call.method == method)
                    && call.args.len() == 1
                    && call.turbofish.is_none() =>
            {
                let receiver = self.generate_mapping(&call.receiver)?;
                let argument = self.generate_mapping(&call.args[0])?;
                let method = &call.method;
                Ok(quote!(#receiver.#method(#argument)))
            }
            _ => {
                let constant = self.generate_shape(expression, false)?;
                Ok(quote!(#kernels::MappingExpression::Constant(#constant)))
            }
        }
    }

    /// Generates the evaluation of a shape metadata expression, which consists of integer literals, path constants,
    /// arrays, argument extents written as `argument.shape()[axis]`, integer arithmetic (`+`, `-`, `*`, `/`, `%`,
    /// `div_ceil`, `min`, `max`, and `saturating_sub`), comparisons, and logical conjunctions and disjunctions.
    /// Argument extents are read from the argument types, and every axis must be an integer literal below the
    /// declared rank of its argument. Arithmetic that overflows or divides by zero returns an error.
    ///
    /// # Parameters
    ///
    ///   - `expression`: Shape metadata expression to evaluate.
    ///   - `traced`: Indicates whether the expression is evaluated inside the traced kernel body, where the argument
    ///     types are bound to `__kernel_<argument>_metadata` because the argument names are bound to references, and
    ///     where errors are converted into `ProgramError`s. Otherwise, the expression is evaluated in the
    ///     `definition` function.
    fn generate_shape(&self, expression: &syn::Expr, traced: bool) -> syn::Result<TokenStream> {
        self.generate_shape_expression(expression, traced, None)
    }

    /// When lifting a scalar, each subexpression must compute a static `usize`. Check staged bindings here so
    /// the diagnostic points at the offending name even inside a nested arithmetic expression.
    fn generate_shape_expression(
        &self,
        expression: &syn::Expr,
        traced: bool,
        scalar_scope: Option<&Scope>,
    ) -> syn::Result<TokenStream> {
        let Self { kernels, core, .. } = self;
        let generate = |input| self.generate_shape_expression(input, traced, scalar_scope);
        match expression {
            syn::Expr::Lit(literal)
                if matches!(literal.lit, syn::Lit::Int(_))
                    || (scalar_scope.is_none() && matches!(literal.lit, syn::Lit::Bool(_))) =>
            {
                Ok(quote!(#literal))
            }
            syn::Expr::Path(syn::ExprPath { qself: None, path, .. }) => {
                if let Some(name) = path.get_ident() {
                    if is_reserved(name) {
                        return Err(syn::Error::new_spanned(
                            name,
                            "kernel shape metadata cannot use reserved `__kernel_` names",
                        ));
                    }

                    if self.parameters.iter().any(|parameter| same_name(&parameter.name, name)) {
                        return Err(syn::Error::new_spanned(
                            name,
                            "kernel parameter cannot be used directly as shape metadata, so use `input.shape()[axis]`",
                        ));
                    }

                    if self.axes().iter().any(|axis| same_name(&axis.name, name)) {
                        return Err(syn::Error::new_spanned(
                            name,
                            "kernel grid coordinate cannot be used as static shape metadata",
                        ));
                    }

                    if let Some(scope) = scalar_scope
                        && scope.contains(name)
                    {
                        return Err(syn::Error::new_spanned(
                            name,
                            "staged kernel binding cannot be used as static shape metadata",
                        ));
                    }
                }

                Ok(quote!(#path))
            }
            syn::Expr::Array(array) if scalar_scope.is_none() => {
                let elements = array.elems.iter().map(generate).collect::<syn::Result<Vec<_>>>()?;
                Ok(quote!([#(#elements),*]))
            }
            syn::Expr::Paren(syn::ExprParen { expr, .. }) | syn::Expr::Group(syn::ExprGroup { expr, .. }) => {
                let expression = generate(expr)?;
                Ok(quote!((#expression)))
            }
            syn::Expr::Binary(binary) => {
                let left = generate(&binary.left)?;
                let right = generate(&binary.right)?;
                let operator = &binary.op;

                // Unsigned division and remainder can only fail on a zero divisor. Select the checked operation and
                // its diagnostic here, leaving comparisons and short-circuiting Boolean operators intact.
                let (method, failure) = match operator {
                    syn::BinOp::Add(_) => (quote!(checked_add), "overflows"),
                    syn::BinOp::Sub(_) => (quote!(checked_sub), "overflows"),
                    syn::BinOp::Mul(_) => (quote!(checked_mul), "overflows"),
                    syn::BinOp::Div(_) => (quote!(checked_div), "divides by zero"),
                    syn::BinOp::Rem(_) => (quote!(checked_rem), "divides by zero"),
                    syn::BinOp::Eq(_)
                    | syn::BinOp::Ne(_)
                    | syn::BinOp::Lt(_)
                    | syn::BinOp::Le(_)
                    | syn::BinOp::Gt(_)
                    | syn::BinOp::Ge(_)
                    | syn::BinOp::And(_)
                    | syn::BinOp::Or(_)
                        if scalar_scope.is_none() =>
                    {
                        return Ok(quote!(#left #operator #right));
                    }
                    _ => return Err(syn::Error::new_spanned(operator, "unsupported shape metadata operator")),
                };

                let message =
                    format!("kernel shape metadata arithmetic `{{}} {} {{}}` {}", operator.to_token_stream(), failure);

                // Evaluate both inputs once, in order, even when the diagnostic needs their values.
                let result = quote!({
                    let (__kernel_left, __kernel_right) = (#left, #right);
                    ::core::primitive::usize::#method(__kernel_left, __kernel_right).ok_or_else(|| {
                        #kernels::KernelError::Type(#core::TypeError::invalid(
                            ::std::format!(#message, __kernel_left, __kernel_right),
                        ))
                    })
                });

                Ok(self.generate_shape_result(result, traced))
            }
            syn::Expr::Index(index) => self.generate_shape_extent(index, traced),
            syn::Expr::MethodCall(call)
                if call.method == "div_ceil" && call.args.len() == 1 && call.turbofish.is_none() =>
            {
                let extent = generate(&call.receiver)?;
                let divisor = generate(&call.args[0])?;
                let result = quote! {
                    match (#extent, #divisor) {
                        (_, 0) => ::core::result::Result::Err(#kernels::KernelError::Type(
                            #core::TypeError::invalid(
                                "kernel shape ceiling division requires a positive divisor",
                            ),
                        )),
                        (__kernel_extent, __kernel_divisor) => ::core::result::Result::Ok(
                            ::core::primitive::usize::div_ceil(__kernel_extent, __kernel_divisor),
                        ),
                    }
                };
                Ok(self.generate_shape_result(result, traced))
            }
            syn::Expr::MethodCall(call)
                if (call.method == "min" || call.method == "max")
                    && call.args.len() == 1
                    && call.turbofish.is_none() =>
            {
                let left = generate(&call.receiver)?;
                let right = generate(&call.args[0])?;
                let method = &call.method;
                Ok(quote!(<::core::primitive::usize as ::core::cmp::Ord>::#method(#left, #right)))
            }
            syn::Expr::MethodCall(call)
                if call.method == "saturating_sub" && call.args.len() == 1 && call.turbofish.is_none() =>
            {
                let left = generate(&call.receiver)?;
                let right = generate(&call.args[0])?;
                Ok(quote!(::core::primitive::usize::saturating_sub(#left, #right)))
            }
            _ => Err(syn::Error::new_spanned(expression, "unsupported shape metadata expression")),
        }
    }

    /// Generates the evaluation of an argument extent written as `argument.shape()[axis]` in shape metadata.
    /// Refer to [`KernelCodeGenerator::generate_shape`] for more information.
    fn generate_shape_extent(&self, index: &syn::ExprIndex, traced: bool) -> syn::Result<TokenStream> {
        let Self { kernels, core, .. } = self;
        let syn::Expr::MethodCall(call) = unparen(&index.expr) else {
            return Err(syn::Error::new_spanned(index, "shape metadata requires `input.shape()[axis]`"));
        };

        if call.method != "shape" || !call.args.is_empty() || call.turbofish.is_some() {
            return Err(syn::Error::new_spanned(call, "unsupported shape metadata call"));
        }

        let Some(name) = identifier(&call.receiver) else {
            return Err(syn::Error::new_spanned(&call.receiver, "shape metadata requires an input name"));
        };

        let Some(argument) = self.arguments().find(|parameter| same_name(&parameter.name, &name)) else {
            return Err(syn::Error::new_spanned(&call.receiver, "unknown shape metadata input"));
        };

        let ShapeAnnotation::Rank(rank) = argument.shape else { unreachable!() };
        let syn::Expr::Lit(syn::ExprLit { lit: syn::Lit::Int(axis), .. }) = unparen(&index.index) else {
            return Err(syn::Error::new_spanned(&index.index, "shape axis must be an integer literal"));
        };

        let axis = axis.base10_parse::<usize>()?;
        if axis >= rank {
            return Err(syn::Error::new_spanned(
                &index.index,
                format!("shape axis `{axis}` is out of bounds for kernel input `{name}` with rank `{rank}`"),
            ));
        }

        // The generated definition checks the actual rank against the declared rank before evaluating any shape
        // expression. Only the selected axis needs a static extent, even when other axes are dynamic.
        let input = if traced { format_ident!("__kernel_{}_metadata", name) } else { name };
        let result = quote! {
            #input.shape().dimensions()[#axis].value().ok_or_else(|| {
                #kernels::KernelError::Type(#core::TypeError::invalid(
                    "kernel shape metadata requires a static axis extent",
                ))
            })
        };

        Ok(self.generate_shape_result(result, traced))
    }

    /// Propagates a shape metadata error as a `KernelError` in the definition or as a `ProgramError` in a traced body.
    fn generate_shape_result(&self, result: TokenStream, traced: bool) -> TokenStream {
        let core = &self.core;
        if traced { quote!(#result.map_err(#core::ProgramError::custom)?) } else { quote!(#result?) }
    }

    /// Generates the lowering of the provided kernel body statements, which declare their bindings in `scope`.
    fn generate_statements(&self, statements: &[syn::Stmt], scope: &mut Scope) -> syn::Result<TokenStream> {
        statements.iter().map(|statement| self.generate_statement(statement, scope)).collect()
    }

    /// Generates the lowering of one kernel body statement, which may declare bindings in `scope`.
    fn generate_statement(&self, statement: &syn::Stmt, scope: &mut Scope) -> syn::Result<TokenStream> {
        let expression = match statement {
            syn::Stmt::Local(local @ syn::Local { pat: syn::Pat::Slice(pattern), .. }) => {
                return self.generate_tile_coordinates(local, pattern, scope);
            }
            syn::Stmt::Local(local) => return self.generate_local(local, scope),
            syn::Stmt::Expr(expression, _) => expression,
            _ => return Err(syn::Error::new_spanned(statement, "kernel statements cannot contain items or macros")),
        };

        match unparen(expression) {
            syn::Expr::Call(call) if call.args.iter().any(|arg| matches!(unparen(arg), syn::Expr::Reference(_))) => {
                let effect = self.generate_call(call, scope, 0)?.tokens;
                let effect = self.generate_scoped_value(expression.span(), effect);
                return Ok(quote!(#effect;));
            }
            syn::Expr::Assign(assignment) => {
                return self.generate_assignment(&assignment.left, &assignment.right, scope);
            }
            syn::Expr::ForLoop(loop_expression) => return self.generate_loop(loop_expression, scope),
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

        if scope.region {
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

    /// Generates a staged local or a view. Static bounds, tile shapes, and padding are evaluated once when the view
    /// is declared. Accesses still use the original reference so that subsequent writes remain visible.
    fn generate_local(&self, local: &syn::Local, scope: &mut Scope) -> syn::Result<TokenStream> {
        let Some(initializer) = &local.init else {
            return Err(syn::Error::new_spanned(local, "kernel locals require an initializer"));
        };

        if initializer.diverge.is_some() {
            return Err(syn::Error::new_spanned(local, "kernel `let else` is unsupported"));
        }

        let pattern = match &local.pat {
            syn::Pat::Ident(pattern) => pattern,
            syn::Pat::Tuple(tuple) => return self.generate_tuple_local(tuple, &initializer.expr, scope),
            _ => return Err(syn::Error::new_spanned(&local.pat, "unsupported kernel local pattern")),
        };

        if let syn::Expr::MethodCall(call) = unparen(&initializer.expr)
            && (call.method == "pad" || call.method == "tiles" || views::is_view(&initializer.expr))
        {
            return self.declare_view(pattern, &initializer.expr, scope);
        }

        let name = scope.validate_new_name(pattern, "locals", true)?.clone();
        let value = self.generate_value(&initializer.expr, scope)?;
        scope
            .bindings
            .push(Binding { name, mutable: pattern.mutability.is_some(), assigned: false, kind: value.kind });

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
        let value = self.generate_value(value, scope)?;
        scope.bindings[index].assigned = true;
        scope.bindings[index].kind = value.kind;
        let name = &scope.bindings[index].name;
        Ok(quote!(#name = #value;))
    }

    /// Generates the lowering of `for index in start..end { ... }`, where `start` and `end` are shape metadata, into
    /// a staged `while` loop with a signed 64-bit scalar index. The loop carries every binding of `scope`, and the
    /// enclosing scope takes the final values of locals assigned by the loop body.
    fn generate_loop(&self, loop_expression: &syn::ExprForLoop, scope: &mut Scope) -> syn::Result<TokenStream> {
        let kernels = &self.kernels;
        let syn::Pat::Ident(index) = loop_expression.pat.as_ref() else {
            return Err(syn::Error::new_spanned(&loop_expression.pat, "kernel range loops require a named index"));
        };

        let syn::Expr::Range(range) = unparen(&loop_expression.expr) else {
            return Err(syn::Error::new_spanned(
                &loop_expression.expr,
                "kernel loops require a bounded half-open range",
            ));
        };

        let (Some(start), Some(end)) = (&range.start, &range.end) else {
            return Err(syn::Error::new_spanned(range, "kernel loops require both range bounds"));
        };

        if !matches!(range.limits, syn::RangeLimits::HalfOpen(_)) || loop_expression.label.is_some() {
            return Err(syn::Error::new_spanned(loop_expression, "kernel loops require an unlabeled half-open range"));
        }

        let start = self.generate_shape(start, true)?;
        let end = self.generate_shape(end, true)?;
        let index = scope.validate_new_name(index, "loop indices", false)?.clone();
        let initialization = scope.generate_initialization();

        let mut region = scope.region();
        region.bindings.push(Binding::local(index.clone(), false));
        let body = self.generate_statements(&loop_expression.body.stmts, &mut region)?;
        let restoration = scope.generate_restoration(&region, None);
        let names = scope.bindings.iter().map(|binding| &binding.name).collect::<Vec<_>>();
        let provenance = self.generate_provenance_scope(loop_expression.span());

        Ok(quote! {
            let __kernel_carried = __kernel_context.invoke_with_provenance_scope(#provenance, || {
                #kernels::KernelContextExtension::for_loop(
                    &__kernel_context,
                    #start..#end,
                    ::std::vec![#(#names.clone()),*],
                    |#index, __kernel_values| {
                        let __kernel_context = #index.context().clone();
                        #initialization
                        #body
                        ::core::result::Result::Ok(::std::vec![#(#names.clone()),*])
                    },
                )
            })?;

            #restoration
        })
    }

    /// Generates the lowering of `if predicate { ... } else { ... }`, where `predicate` is a staged boolean value, into
    /// a staged condition. Both branches carry every binding of `scope`. Locals assigned in either branch take the
    /// values of the selected branch after the condition. `else if` branches are lowered as nested conditions.
    fn generate_condition(&self, condition: &syn::ExprIf, scope: &mut Scope) -> syn::Result<TokenStream> {
        let core = &self.core;
        let predicate = self.generate_value(&condition.cond, scope)?;
        let initialization = scope.generate_initialization();

        let mut then_region = scope.region();
        let then_body = self.generate_statements(&condition.then_branch.stmts, &mut then_region)?;

        let mut else_region = scope.region();
        let else_body = match &condition.else_branch {
            None => TokenStream::new(),
            Some((_, branch)) => match branch.as_ref() {
                syn::Expr::Block(block) => self.generate_statements(&block.block.stmts, &mut else_region)?,
                syn::Expr::If(condition) => self.generate_condition(condition, &mut else_region)?,
                _ => {
                    return Err(syn::Error::new_spanned(branch, "kernel else branches require a block or conditional"));
                }
            },
        };

        let restoration = scope.generate_restoration(&then_region, Some(&else_region));
        let names = scope.bindings.iter().map(|binding| &binding.name).collect::<Vec<_>>();
        let provenance = self.generate_provenance_scope(condition.span());

        Ok(quote! {
            let __kernel_predicate = #predicate;
            let __kernel_carried = __kernel_context.invoke_with_provenance_scope(#provenance, || {
                #core::Condition::condition(
                    &__kernel_predicate,
                    |__kernel_values| {
                        let __kernel_context = __kernel_values[0].context().clone();
                        #initialization
                        #then_body
                        ::core::result::Result::Ok(::std::vec![#(#names.clone()),*])
                    },
                    |__kernel_values| {
                        let __kernel_context = __kernel_values[0].context().clone();
                        #initialization
                        #else_body
                        ::core::result::Result::Ok(::std::vec![#(#names.clone()),*])
                    },
                    ::std::vec![#(#names.clone()),*],
                )
            })?;

            #restoration
        })
    }

    /// Generates a staged condition for an `if` expression. Each branch returns only its trailing value, so bindings
    /// from the enclosing scope are immutable in these branches. An `else if` is itself a nested condition.
    fn generate_value_condition(&self, condition: &syn::ExprIf, scope: &Scope) -> syn::Result<GeneratedValue> {
        let core = &self.core;
        let Some((_, else_branch)) = &condition.else_branch else {
            return Err(syn::Error::new_spanned(condition, "kernel `if` expressions require an `else` branch"));
        };

        let predicate = self.generate_value(&condition.cond, scope)?;
        let mut branch_base = scope.region();

        for binding in &mut branch_base.bindings {
            binding.mutable = false;
        }

        let names = branch_base.bindings.iter().map(|binding| &binding.name).collect::<Vec<_>>();
        let initialization = branch_base.generate_initialization();
        let then_body = self.generate_value_block(&condition.then_branch, &branch_base)?;
        let else_body = match else_branch.as_ref() {
            syn::Expr::Block(block) => self.generate_value_block(&block.block, &branch_base)?,
            syn::Expr::If(nested) => {
                let nested = self.generate_value_condition(nested, &branch_base)?;
                let tokens = quote! {
                    let __kernel_result = #nested;
                    ::core::result::Result::Ok(::std::vec![__kernel_result])
                };
                GeneratedValue { tokens, kind: nested.kind }
            }
            _ => {
                return Err(syn::Error::new_spanned(
                    else_branch,
                    "kernel else branches require a block or conditional",
                ));
            }
        };

        let tokens = quote! {
            {
                let __kernel_predicate = #predicate;
                #core::Condition::condition(
                    &__kernel_predicate,
                    |__kernel_values| {
                        let __kernel_context = __kernel_values[0].context().clone();
                        #initialization
                        #then_body
                    },
                    |__kernel_values| {
                        let __kernel_context = __kernel_values[0].context().clone();
                        #initialization
                        #else_body
                    },
                    ::std::vec![#(#names.clone()),*],
                )?.remove(0)
            }
        };

        Ok(GeneratedValue { tokens, kind: then_body.kind.merge(else_body.kind) })
    }

    /// Generates the lowering of one branch block of a value-producing `if` expression, which may declare local
    /// bindings and must end with a trailing value expression.
    fn generate_value_block(&self, block: &syn::Block, scope: &Scope) -> syn::Result<GeneratedValue> {
        let Some((syn::Stmt::Expr(tail, None), statements)) = block.stmts.split_last() else {
            return Err(syn::Error::new_spanned(block, "kernel `if` expression branches must end with a value"));
        };
        let mut branch_scope = scope.clone();
        let statements = self.generate_statements(statements, &mut branch_scope)?;
        let result = self.generate_value(tail, &branch_scope)?;
        let tokens = quote! {
            #statements
            let __kernel_result = #result;
            ::core::result::Result::Ok(::std::vec![__kernel_result])
        };
        Ok(GeneratedValue { tokens, kind: result.kind })
    }

    /// Generates the lowering of a kernel body expression into the staged value that it computes, under a provenance
    /// scope that records the source location of the expression.
    fn generate_value(&self, expression: &syn::Expr, scope: &Scope) -> syn::Result<GeneratedValue> {
        let value = self.generate_unscoped_value(expression, scope)?;
        let tokens = self.generate_scoped_value(expression.span(), value.tokens);
        Ok(GeneratedValue { tokens, kind: value.kind })
    }

    /// Generates the lowering of a kernel body expression without the provenance scope that
    /// [`KernelCodeGenerator::generate_value`] adds. The supported expressions are bindings, parenthesized
    /// expressions, value-producing `if` expressions, capability calls (e.g., `load`, `store`, `dot`, `exp`, and tile
    /// view loads), helper calls (e.g., `zeros::<T>(shape)` and `select(mask, on_true, on_false)`), arithmetic, logic,
    /// comparisons, negation, casts, and literals.
    fn generate_unscoped_value(&self, expression: &syn::Expr, scope: &Scope) -> syn::Result<GeneratedValue> {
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
                let Some(binding) = scope.binding(name) else {
                    return Err(syn::Error::new_spanned(name, format!("unknown kernel binding `{name}`")));
                };
                return Ok(GeneratedValue { tokens: quote!(#name.clone()), kind: binding.kind });
            }
            syn::Expr::If(condition) => return self.generate_value_condition(condition, scope),
            syn::Expr::MethodCall(call) => return self.generate_method_call(call, scope),
            syn::Expr::Call(call) => return self.generate_call(call, scope, 1),
            syn::Expr::Binary(binary) => match binary.op {
                syn::BinOp::Eq(_)
                | syn::BinOp::Ne(_)
                | syn::BinOp::Lt(_)
                | syn::BinOp::Le(_)
                | syn::BinOp::Gt(_)
                | syn::BinOp::Ge(_) => self.generate_comparison(binary, scope)?,
                _ => return self.generate_arithmetic(binary, scope),
            },
            syn::Expr::Unary(unary) => self.generate_unary(unary, scope)?,
            syn::Expr::Cast(cast) => self.generate_cast(cast, scope)?,
            syn::Expr::Lit(literal) if is_scalar_literal(expression) => quote! {
                __kernel_context.lift(#core::ArrayIrValue::Array(#core::Array::scalar(#literal)?))?
            },
            syn::Expr::Loop(_) | syn::Expr::While(_) => {
                return Err(syn::Error::new_spanned(expression, "kernel loops require a bounded half-open range"));
            }
            _ => return Err(syn::Error::new_spanned(expression, "unsupported kernel expression")),
        };

        Ok(GeneratedValue { tokens, kind: ValueKind::Other })
    }

    /// Validates a call against the supported functions and their argument counts. A [`TileView`] or [`View`]
    /// represents a selection, so an access through one generates its reference directly. Binary math functions
    /// share the dimension and scalar literal rules of arithmetic operators.
    fn generate_method_call(&self, call: &syn::ExprMethodCall, scope: &Scope) -> syn::Result<GeneratedValue> {
        let name = call.method.to_string();
        if let Some(view) = identifier(&call.receiver).and_then(|name| scope.tile(&name)) {
            let tokens = self.generate_tile_access(call, view, scope)?;
            return Ok(GeneratedValue { tokens, kind: ValueKind::Other });
        }

        let Some((method, arity)) = KernelMethod::parse(&name) else {
            return Err(syn::Error::new_spanned(call, "unsupported kernel capability call"));
        };

        if let Some(arguments) = &call.turbofish
            && method != KernelMethod::Capability(Capability::Dot)
        {
            return Err(syn::Error::new_spanned(
                arguments,
                format!("kernel capability `{name}` does not accept explicit generic arguments"),
            ));
        }

        // Only `dot` accepts named options after its single positional input.
        let has_options = method == KernelMethod::Capability(Capability::Dot) && call.args.len() > arity;
        if call.args.len() != arity && !has_options {
            let unit = if arity == 1 { "argument" } else { "arguments" };
            return Err(syn::Error::new_spanned(
                call,
                format!("kernel capability `{name}` takes {arity} {unit} but received {}", call.args.len()),
            ));
        }

        let view = views::is_view(&call.receiver)
            || identifier(&call.receiver).is_some_and(|name| scope.view(&name).is_some());
        let tokens = match (method, view) {
            (KernelMethod::Reference(access), _) => {
                let receiver = self.generate_reference_target(&call.receiver, scope)?;
                self.generate_reference_access(call, access, receiver, scope)?
            }
            (KernelMethod::View, _) | (_, true) => return Err(syn::Error::new_spanned(call, VIEW_ACCESSES_ERROR)),
            (KernelMethod::Binary(function), false) => {
                return self.generate_binary((&name, function), &call.receiver, &call.args[0], scope);
            }
            (KernelMethod::Capability(capability), false) => {
                let receiver = self.generate_value(&call.receiver, scope)?;
                self.generate_capability(call, capability, receiver, scope)?
            }
        };

        Ok(GeneratedValue { tokens, kind: ValueKind::Other })
    }

    /// Lowers an access to a whole reference or a slice. The functions of `KernelContextExtension` use
    /// `KernelReferenceTarget` for both, so they handle placement, masks, and view transforms in the same way.
    /// In particular, the increment must finish evaluating before the accumulation reads the previous value.
    fn generate_reference_access(
        &self,
        call: &syn::ExprMethodCall,
        access: ReferenceAccess,
        receiver: GeneratedValue,
        scope: &Scope,
    ) -> syn::Result<TokenStream> {
        let Self { kernels, core, .. } = self;
        let parameter = receiver.kind.parameter(&self.parameters);
        if access == ReferenceAccess::Load
            && let Some(parameter) = parameter
            && parameter.boundary() == Boundary::Masked
        {
            return Err(syn::Error::new_spanned(
                &call.method,
                format!(
                    "`load` cannot read the padding of the masked window of `{}`, so use `load_or(fill)` instead",
                    parameter.name,
                ),
            ));
        }

        let value = |index: usize| self.generate_value(&call.args[index], scope);

        // The access converts its fill to the referent's element type. Preserve the spelling of an unsuffixed literal
        // until that type is known, including for scratch references and slices.
        let masked = |function: &str, arguments: &[GeneratedValue], fill: &syn::Expr| -> syn::Result<TokenStream> {
            if !is_scalar_literal(fill) {
                return Err(syn::Error::new_spanned(fill, "kernel fill values require a scalar literal"));
            }

            let function = format_ident!("{function}");

            if let Some(parameter) = parameter {
                // Reports a parameter whose data type has no scalar elements where the fill is written.
                parameter.element_type(core)?;
            }

            let fill = self.generate_fill_literal(fill);

            Ok(quote! {
                #kernels::KernelContextExtension::#function(
                    &__kernel_context, &(#receiver), #(&(#arguments),)* #fill
                )?
            })
        };

        match access {
            ReferenceAccess::Load => Ok(quote!(#core::ReferenceRead::read(&(#receiver))?)),
            ReferenceAccess::LoadOr => masked("masked_load_or", &[], &call.args[0]),
            ReferenceAccess::LoadWhere => masked("masked_load", &[value(0)?], &call.args[1]),
            ReferenceAccess::Store => {
                let value = value(0)?;
                Ok(quote!(#core::ReferenceWrite::write(&(#receiver), &(#value))?))
            }
            ReferenceAccess::StoreWhere => {
                let (value, mask) = (value(0)?, value(1)?);
                Ok(quote! {
                    #kernels::KernelContextExtension::masked_store(
                        &__kernel_context, &(#receiver), &(#value), &(#mask)
                    )?
                })
            }
            ReferenceAccess::Swap => {
                let value = value(0)?;
                Ok(quote!(#core::ReferenceSwap::swap(&(#receiver), &(#value))?))
            }
            ReferenceAccess::SwapWhere => masked("masked_swap", &[value(0)?, value(1)?], &call.args[2]),
            ReferenceAccess::Accumulate => {
                let value = value(0)?;
                let boundary = parameter.map_or(Boundary::InBounds, Parameter::boundary).generate(kernels);
                Ok(quote! {
                    #kernels::KernelContextExtension::accumulate(
                        &__kernel_context, &(#receiver), &(#value), #boundary
                    )?
                })
            }
            ReferenceAccess::AtomicAccumulate => {
                let value = value(0)?;
                Ok(quote!(#core::ReferenceAtomicAddUpdate::atomic_add_update(&(#receiver), &(#value))?))
            }
            ReferenceAccess::AtomicAccumulateWhere => {
                let (value, mask) = (value(0)?, value(1)?);
                Ok(quote! {
                    #kernels::KernelContextExtension::masked_atomic_accumulate(
                        &__kernel_context, &(#receiver), &(#value), &(#mask)
                    )?
                })
            }
        }
    }

    /// Generates a capability call on a staged value after checking its arity and lowering its receiver once.
    /// Only the reference accesses handled by [`Self::generate_reference_access`] also accept a slice.
    fn generate_capability(
        &self,
        call: &syn::ExprMethodCall,
        capability: Capability,
        receiver: GeneratedValue,
        scope: &Scope,
    ) -> syn::Result<TokenStream> {
        let Self { kernels, core, .. } = self;
        match capability {
            Capability::WindowMask => {
                Ok(quote!(#kernels::KernelContextExtension::window_mask(&__kernel_context, &(#receiver))?))
            }
            Capability::CopyTo => {
                let target = self.generate_value(&call.args[0], scope)?;
                Ok(quote!(#kernels::KernelContextExtension::async_copy(&__kernel_context, &(#receiver), &(#target))?))
            }
            Capability::Wait => Ok(quote!(#kernels::KernelContextExtension::wait(&__kernel_context, &(#receiver))?)),
            Capability::Dot => self.generate_dot(call, receiver, scope),
            Capability::ArgMax => {
                let axis = unparen(&call.args[0]);
                let magnitude = match axis {
                    syn::Expr::Unary(syn::ExprUnary { op: syn::UnOp::Neg(_), expr, .. }) => expr.as_ref(),
                    _ => axis,
                };
                if !is_integer_literal(magnitude) {
                    return Err(syn::Error::new_spanned(axis, "kernel `argmax` requires an integer literal axis"));
                }
                Ok(quote!(#core::ArgMax::argmax(&(#receiver), #axis)?))
            }
            Capability::Reshape | Capability::Broadcast => {
                // Stage explicit shape operations even when the requested transformation is an identity. The
                // corresponding value capabilities can elide these instructions from the kernel body.
                let shape = self.generate_shape(&call.args[0], true)?;
                let (message, operation) = if capability == Capability::Reshape {
                    let operation = quote! {
                        #core::ArrayOperation::Reshape(#core::ReshapeOperation::new(
                            __kernel_array_type.shape().clone(),
                            __kernel_shape,
                        ))
                    };
                    ("kernel `reshape` requires an array input", operation)
                } else {
                    let axes = extract_literal_axes(&call.args[1], "broadcast axes")?;
                    let operation = quote! {
                        #core::ArrayOperation::Broadcast(#core::BroadcastOperation::new(
                            #core::ArrayType::new_static(__kernel_array_type.data_type(), __kernel_shape)
                                .with_memory(__kernel_array_type.memory()),
                            ::std::vec![#(#axes),*],
                        ))
                    };
                    ("kernel `broadcast` requires an array input", operation)
                };
                Ok(quote!({
                    let __kernel_value = #receiver;
                    let __kernel_value_type = #core::Typed::r#type(&__kernel_value);
                    let #core::ArrayIrType::Array(__kernel_array_type) = __kernel_value_type.as_ref() else {
                        return ::core::result::Result::Err(#core::TypeError::invalid(#message).into());
                    };
                    let __kernel_shape: &[::core::primitive::usize] = &#shape;
                    __kernel_context.bind(#operation, ::std::vec![], &[__kernel_value])?.remove(0)
                }))
            }
            Capability::Transpose | Capability::Reverse => {
                let (name, operation) = if capability == Capability::Transpose {
                    let operation = quote! {
                        #core::ArrayOperation::Transpose(#core::TransposeOperation::new(__kernel_axes))
                    };
                    ("transpose axes", operation)
                } else {
                    let operation = quote! {
                        #core::ArrayOperation::Reverse(#core::ReverseOperation::new(__kernel_axes))
                    };
                    ("reverse axes", operation)
                };
                let axes = extract_literal_axes(&call.args[0], name)?;
                Ok(quote!({
                    let __kernel_axes: &[::core::primitive::usize] = &[#(#axes),*];
                    __kernel_context.bind(#operation, ::std::vec![], &[#receiver])?.remove(0)
                }))
            }
            Capability::Clamp => {
                let minimum = self.generate_value(&call.args[0], scope)?;
                let maximum = self.generate_value(&call.args[1], scope)?;
                // Evaluate the receiver first. The capability orders the operation inputs as lower, value, upper.
                Ok(self.generate_inputs(
                    [(&call.receiver, receiver), (&call.args[0], minimum), (&call.args[1], maximum)],
                    |[value, minimum, maximum]| {
                        quote!(<_ as #core::Clamp>::clamp(&(#value), &(#minimum), &(#maximum))?)
                    },
                ))
            }
            Capability::RoundWithMethod => {
                let argument = unparen(&call.args[0]);
                let syn::Expr::Path(syn::ExprPath { qself: None, path, .. }) = argument else {
                    return Err(syn::Error::new_spanned(
                        argument,
                        "kernel rounding methods require a path to a `RoundingMethod` value",
                    ));
                };
                Ok(quote!(<_ as #core::Round>::round_with_method(&(#receiver), #path)?))
            }
            Capability::Unary(capability) => {
                let capability = format_ident!("{capability}");
                let method = &call.method;
                Ok(quote!(<_ as #core::#capability>::#method(&(#receiver))?))
            }
            Capability::Reduction { kind, keep_dimensions } => {
                self.generate_reduction(receiver, kind, &call.args[0], keep_dimensions)
            }
        }
    }

    /// Lowers `left.dot::<T>(right, ...)`. The optional element type selects accumulation and result types, while
    /// `contracting`, `batch`, and `precision` independently configure the contraction. Only the two inputs are staged.
    /// Core validates the paired axes and the algorithm against the traced input types.
    fn generate_dot(
        &self,
        call: &syn::ExprMethodCall,
        left: GeneratedValue,
        scope: &Scope,
    ) -> syn::Result<TokenStream> {
        /// Extracts the pair of literal axis lists for one dimension option, preserving the pairing order.
        fn axes(expression: &syn::Expr, kind: &str) -> syn::Result<(Vec<usize>, Vec<usize>)> {
            match unparen(expression) {
                syn::Expr::Tuple(pair) if pair.elems.len() == 2 => {
                    Ok((extract_literal_axes(&pair.elems[0], kind)?, extract_literal_axes(&pair.elems[1], kind)?))
                }
                _ => Err(syn::Error::new_spanned(expression, format!("kernel {kind} require a pair of axis arrays"))),
            }
        }

        let core = &self.core;
        if matches!(unparen(&call.args[0]), syn::Expr::Assign(_)) {
            return Err(syn::Error::new_spanned(
                &call.args[0],
                "kernel `dot` requires a right-hand side before options",
            ));
        }

        let right = self.generate_value(&call.args[0], scope)?;
        let accumulation_type = match &call.turbofish {
            None => None,
            Some(arguments)
                if arguments.args.len() == 1
                    && let Some(syn::GenericArgument::Type(element)) = arguments.args.first()
                    && !matches!(unparen_type(element), syn::Type::Infer(_)) =>
            {
                let element = unparen_type(element);
                Some(quote!(<#element as #core::ArrayElement>::data_type()))
            }
            Some(arguments) => {
                return Err(syn::Error::new_spanned(
                    arguments,
                    "kernel `dot` accepts a single explicit accumulation element type, as in `dot::<f32>`",
                ));
            }
        };

        if call.args.len() == 1 {
            return Ok(match accumulation_type {
                None => quote!(#core::Dot::dot(&(#left), &(#right), &#core::DotDimensionNumbers::matmul())?),
                Some(element) => quote! {
                    #core::Dot::dot_with_accumulation_type(
                        &(#left),
                        &(#right),
                        &#core::DotDimensionNumbers::matmul(),
                        #element,
                    )?
                },
            });
        }

        let mut contracting = None;
        let mut batch = None;
        let mut precision = None;
        for option in call.args.iter().skip(1) {
            let syn::Expr::Assign(option) = unparen(option) else {
                return Err(syn::Error::new_spanned(option, "kernel `dot` options require `name = value`"));
            };

            let Some(name) = identifier(&option.left) else {
                return Err(syn::Error::new_spanned(&option.left, "expected a kernel `dot` option name"));
            };

            let target = match name.to_string().as_str() {
                "contracting" => &mut contracting,
                "batch" => &mut batch,
                "precision" => &mut precision,
                _ => return Err(syn::Error::new_spanned(&name, format!("unknown kernel `dot` option `{name}`"))),
            };

            if target.replace(unparen(&option.right)).is_some() {
                return Err(syn::Error::new_spanned(&name, format!("duplicate kernel `dot` option `{name}`")));
            }
        }

        let dimensions = if contracting.is_none() && batch.is_none() {
            quote!(#core::DotDimensionNumbers::matmul())
        } else {
            let (left_contracting, right_contracting) = match contracting {
                Some(value) => axes(value, "`dot` contracting axes")?,
                None => (vec![1], vec![0]),
            };

            let (left_batch, right_batch) = match batch {
                Some(value) => axes(value, "`dot` batch axes")?,
                None => (vec![], vec![]),
            };

            quote! {
                #core::DotDimensionNumbers::new(
                    ::std::vec![#(#left_contracting),*],
                    ::std::vec![#(#right_contracting),*],
                    ::std::vec![#(#left_batch),*],
                    ::std::vec![#(#right_batch),*],
                )
            }
        };

        let precision = match precision {
            None => quote!(#core::DotPrecision::default()),
            Some(syn::Expr::Path(path)) => {
                if let Some(segment) = path.path.segments.iter().find(|segment| is_reserved(&segment.ident)) {
                    return Err(syn::Error::new_spanned(
                        &segment.ident,
                        "kernel bodies cannot use reserved `__kernel_` names",
                    ));
                }
                quote!(::core::convert::Into::<#core::DotPrecision>::into(#path))
            }
            Some(value) => return Err(syn::Error::new_spanned(value, "kernel `dot` precision requires a path")),
        };

        let accumulation_type = match accumulation_type {
            None => quote!(::core::option::Option::None),
            Some(element) => quote!(::core::option::Option::Some(#element)),
        };

        Ok(quote! {
            #core::Dot::dot_with_configuration(
                &(#left), &(#right), &#dimensions, #precision, #accumulation_type, ::core::option::Option::None,
            )?
        })
    }

    /// Reduces `receiver` over the literal `axes`. A reduction with the `_keep_dims` suffix restores each reduced
    /// dimension at extent 1 so the result broadcasts against the original input.
    fn generate_reduction(
        &self,
        receiver: GeneratedValue,
        kind: &str,
        axes: &syn::Expr,
        keep_dimensions: bool,
    ) -> syn::Result<TokenStream> {
        let core = &self.core;
        let axes = extract_literal_axes(axes, "reduction axes")?;
        let kind = format_ident!("{kind}");
        let input = if keep_dimensions { quote!(__kernel_value) } else { receiver.tokens.clone() };

        // An empty reduction still stages the requested operation and, for `_keep_dims`, its identity reshape.
        // The value capabilities can elide both when their input and output types agree.
        let reduction = if axes.is_empty() {
            quote! {
                __kernel_context.bind(
                    #core::ArrayOperation::Reduce(#core::ReduceOperation::new(
                        ::std::vec![],
                        #core::ReductionKind::#kind,
                    )),
                    ::std::vec![],
                    ::core::slice::from_ref(&(#input)),
                )?.remove(0)
            }
        } else {
            quote!(<_ as #core::Reduce>::reduce(&(#input), &[#(#axes),*], #core::ReductionKind::#kind)?)
        };

        if !keep_dimensions {
            return Ok(reduction);
        }

        // A successful reduction has checked each axis against the input rank. Restore those dimensions at extent one
        // and preserve the remaining dimensions, including any symbolic extents.
        let reshape = if axes.is_empty() {
            quote! {
                __kernel_context.bind(
                    #core::ArrayOperation::Reshape(#core::ReshapeOperation::new(
                        __kernel_input_type.shape().clone(),
                        __kernel_input_type.shape().clone(),
                    )),
                    ::std::vec![],
                    &[__kernel_reduced],
                )?.remove(0)
            }
        } else {
            quote! {
                let mut __kernel_dimensions = __kernel_input_type.shape().dimensions().to_vec();
                #(__kernel_dimensions[#axes] = #core::Dimension::Static(1);)*
                <_ as #core::Reshape>::reshape(&__kernel_reduced, #core::Shape::new(__kernel_dimensions))?
            }
        };

        Ok(quote!({
            let __kernel_value = #receiver;
            let __kernel_value_type = #core::Typed::r#type(&__kernel_value);
            let #core::ArrayIrType::Array(__kernel_input_type) = __kernel_value_type.as_ref() else {
                return ::core::result::Result::Err(#core::TypeError::invalid(
                    "kernel reduction requires an array input",
                ).into());
            };
            let __kernel_reduced = #reduction;
            #reshape
        }))
    }

    /// Generates an ordinary Rust call or one of the built-in functions recognized by its unqualified name (i.e.,
    /// `zeros::<T>(shape)`, `ones::<T>(shape)`, `full(shape, literal)`, `scalar::<T>(size)`, `iota::<T>(extent)`,
    /// `iota_nd::<T>(shape, axis)`, `scratch::<T>(shape)`, `scratch_aligned::<T>(shape, alignment)`,
    /// `concatenate([inputs], axis)`, and `select(mask, on_true, on_false)`). Shapes, extents, axes, and alignments
    /// are shape metadata, `T` is the element type, and `full` may also name its element type explicitly (e.g.,
    /// `full::<f32>(shape, 0.5)`) instead of taking it from its literal. `iota` counts along the only axis of a
    /// vector, `iota_nd` counts along the selected axis of a tile, and `scratch` uses the natural alignment of `T`.
    fn generate_call(&self, call: &syn::ExprCall, scope: &Scope, results: usize) -> syn::Result<GeneratedValue> {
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

        if results != 1 {
            return Err(syn::Error::new_spanned(name, format!("kernel `{name}` produces a single value")));
        }
        if call.args.len() != arity {
            let unit = if arity == 1 { "argument" } else { "arguments" };
            return Err(syn::Error::new_spanned(
                call,
                format!("kernel `{name}` takes {arity} {unit} but received {}", call.args.len()),
            ));
        }

        let element = match &segment.arguments {
            syn::PathArguments::None => None,
            arguments if matches!(helper, Helper::Concatenate | Helper::Select) => {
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

        if element.is_none() && !matches!(helper, Helper::Full | Helper::Concatenate | Helper::Select) {
            return Err(syn::Error::new_spanned(call, format!("kernel `{name}` requires one explicit element type")));
        }

        let mut kind = ValueKind::Other;
        let tokens = match helper {
            Helper::Zeros | Helper::Ones => {
                let shape = self.generate_shape(&call.args[0], true)?;
                quote!(#kernels::KernelContextExtension::#name::<#element>(&__kernel_context, #shape)?)
            }
            Helper::Full => {
                let shape = self.generate_shape(&call.args[0], true)?;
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
                let value = self.generate_shape_expression(&call.args[0], true, Some(scope))?;
                quote!(#kernels::KernelContextExtension::scalar::<#element>(&__kernel_context, #value)?)
            }
            Helper::Iota => {
                let extent = self.generate_shape(&call.args[0], true)?;
                quote!(#kernels::KernelContextExtension::iota::<#element>(&__kernel_context, [#extent], 0)?)
            }
            Helper::IotaNd => {
                let shape = self.generate_shape(&call.args[0], true)?;
                let axis = self.generate_shape(&call.args[1], true)?;
                quote!(#kernels::KernelContextExtension::iota::<#element>(&__kernel_context, #shape, #axis)?)
            }
            Helper::Scratch | Helper::ScratchAligned => {
                let index = self.next_scratch.get();
                self.next_scratch.set(index + 1);
                kind = ValueKind::Scratch(index);
                let shape = self.generate_shape(&call.args[0], true)?;
                let alignment = match call.args.get(1) {
                    Some(alignment) => self.generate_shape(alignment, true)?,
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
                let axis = self.generate_shape(&call.args[1], true)?;

                // Kernel concatenation has a static result extent and validates the axis even for a single input.
                // The mixed array IR capability computes an extent and skips a singleton concatenation.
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

    /// Generates the lowering of `left op right`, where `op` is one of `+`, `-`, `*`, `/`, `%`, `&`, `|`, and `^`, into
    /// the corresponding elementwise array operation or checked dimension operation when an input is a first-class
    /// `Dimension`. `&&` and `||` are rejected, because both inputs of a staged predicate are always evaluated.
    fn generate_arithmetic(&self, binary: &syn::ExprBinary, scope: &Scope) -> syn::Result<GeneratedValue> {
        let function = match binary.op {
            syn::BinOp::Add(_) => ("add", BinaryFunction::ArrayOrDimension("Add")),
            syn::BinOp::Sub(_) => ("sub", BinaryFunction::ArrayOrDimension("Sub")),
            syn::BinOp::Mul(_) => ("mul", BinaryFunction::ArrayOrDimension("Mul")),
            syn::BinOp::Div(_) => ("div", BinaryFunction::ArrayOrDimension("Div")),
            syn::BinOp::Rem(_) => ("rem", BinaryFunction::ArrayOrDimension("Rem")),
            syn::BinOp::BitAnd(_) => ("and", BinaryFunction::Array("And")),
            syn::BinOp::BitOr(_) => ("or", BinaryFunction::Array("Or")),
            syn::BinOp::BitXor(_) => ("xor", BinaryFunction::Array("Xor")),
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
        self.generate_binary(function, &binary.left, &binary.right, scope)
    }

    /// Lowers a binary operator or math function. Grid and tile coordinates use checked dimension operations with other
    /// dimensions or integer literals. All other inputs use the corresponding elementwise array operation.
    fn generate_binary(
        &self,
        (method, binary): (&str, BinaryFunction),
        left: &syn::Expr,
        right: &syn::Expr,
        scope: &Scope,
    ) -> syn::Result<GeneratedValue> {
        let left_value = self.generate_value(left, scope)?;
        let right_value = self.generate_value(right, scope)?;
        let core = &self.core;
        let kinds = (left_value.kind, right_value.kind);
        let (capability, dimension) = match binary {
            BinaryFunction::Array(name) => (name, false),
            BinaryFunction::ArrayOrDimension(name) => {
                let dimension = match kinds {
                    (ValueKind::Dimension, ValueKind::Dimension) => true,
                    (ValueKind::Dimension, _) => is_integer_literal(right),
                    (_, ValueKind::Dimension) => is_integer_literal(left),
                    _ => false,
                };
                (name, dimension)
            }
            BinaryFunction::Pow if kinds == (ValueKind::Dimension, ValueKind::Dimension) => {
                // Bind the array operation directly so that it reports the usual type error.
                let tokens = quote! {
                    __kernel_context.bind(
                        #core::ArrayOperation::Pow(#core::PowOperation::new()),
                        ::std::vec![],
                        &[#left_value, #right_value],
                    )?.remove(0)
                };
                return Ok(GeneratedValue { tokens, kind: ValueKind::Other });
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
            let left = self.generate_dimension_input(left, left_value)?;
            let right = self.generate_dimension_input(right, right_value)?;
            return Ok(GeneratedValue { tokens: generate([left, right]), kind: ValueKind::Dimension });
        }

        let tokens = self.generate_inputs([(left, left_value), (right, right_value)], generate);

        Ok(GeneratedValue { tokens, kind: ValueKind::Other })
    }

    /// Generates the lowering of an input to a `Dimension` operation, lifting integer literals directly as
    /// `DimensionValue` constants rather than rank-0 arrays.
    fn generate_dimension_input(&self, expression: &syn::Expr, value: GeneratedValue) -> syn::Result<TokenStream> {
        let core = &self.core;
        if let syn::Expr::Lit(syn::ExprLit { lit: syn::Lit::Int(constant), .. }) = unparen(expression) {
            let constant = constant.base10_parse::<usize>()?;
            let value = quote! {
                __kernel_context.lift(#core::ArrayIrValue::Dimension(
                    #core::DimensionValue::constant(#constant)?,
                ))?
            };
            return Ok(self.generate_scoped_value(expression.span(), value));
        }
        Ok(value.tokens)
    }

    /// Generates the lowering of `left op right`, where `op` is one of `==`, `!=`, `<`, `<=`, `>`, and `>=`, into a
    /// comparison through the `Compare` capability. A dimension expression compared with an integer literal on either
    /// side is compared as a dimension with a constant through `compare_dimension` (e.g., `k == 0`), which is the form
    /// of the first step predicates that kernel initialization recognizes.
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

        let left = self.generate_value(&binary.left, scope)?;
        let right = self.generate_value(&binary.right, scope)?;

        let constant = |expression: &syn::Expr| match unparen(expression) {
            syn::Expr::Lit(syn::ExprLit { lit: syn::Lit::Int(constant), .. }) => Some(constant.base10_parse::<usize>()),
            _ => None,
        };

        let dimension = match (constant(&binary.left), constant(&binary.right)) {
            (None, Some(constant)) if left.kind == ValueKind::Dimension => Some((&left, direction, constant?)),
            (Some(constant), None) if right.kind == ValueKind::Dimension => Some((&right, mirrored, constant?)),
            _ => None,
        };

        if let Some((value, direction, constant)) = dimension {
            let direction = format_ident!("{}", direction);
            return Ok(quote! {
                #kernels::KernelContextExtension::compare_dimension(
                    &__kernel_context,
                    &(#value),
                    #core::ComparisonDirection::#direction,
                    #constant,
                )?
            });
        }

        let direction = format_ident!("{}", direction);

        Ok(self.generate_inputs([(&binary.left, left), (&binary.right, right)], |[left, right]| {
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

        // Keep the sign on a signed integer literal. Its magnitude alone can exceed the type's maximum
        // (e.g., `128i8` in `-128i8`). Unsigned negation still uses the staged wrapping operation.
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
    /// converts its spelling directly to `data_type`, using the same rounding as an input or a masked fill.
    /// Every other literal keeps its own type.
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
    /// input takes its element type and memory placement from the first such input. Bind that input exactly once
    /// before generating the literals, so that effectful inputs keep their relative evaluation order. Passing each
    /// literal by its spelling avoids rounding through `f64` or restricting an integer to the range of `i32`.
    fn generate_inputs<const N: usize>(
        &self,
        inputs: [(&syn::Expr, GeneratedValue); N],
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
            self.generate_scoped_value(expression.span(), value)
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
    fn generate_scoped_value(&self, span: Span, value: TokenStream) -> TokenStream {
        let core = &self.core;
        let provenance = self.generate_provenance_scope(span);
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
    fn generate_provenance_scope(&self, span: Span) -> TokenStream {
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

    /// Explicit operation family for the kernel definition, if provided.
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
    /// argument selects the kernel namespace (defaulting to `::ryft::kernels`), `extension` selects an operation
    /// family, `requires` sets a shape constraint, and `grid(...)` declares the grid axes. Each [`GridAxis`] has a
    /// unique name and is written as `name = extent`, `name = parallel(extent)`, or `name = sequential(extent)`, where
    /// `extent` is shape metadata. Argument errors are collected for [`Self::extract_code_generator`] to report
    /// alongside errors in the function.
    fn new(attributes: TokenStream) -> Self {
        let mut kernels = Attribute::<syn::Path>::new(CRATE_ARGUMENT);
        let mut extension = None;
        let mut requirement = Attribute::<syn::Expr>::new(REQUIRES_ARGUMENT);
        let mut grid = None::<Vec<GridAxis>>;
        let parser = syn::meta::parser(|meta| match &meta.path {
            path if path == &CRATE_ARGUMENT => kernels.set(&meta),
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
                    let (sequential, extent) = match unparen(&extent) {
                        syn::Expr::Call(call) if call.args.len() == 1 => match identifier(&call.func) {
                            Some(execution) if execution == "sequential" => (true, call.args[0].clone()),
                            Some(execution) if execution == "parallel" => (false, call.args[0].clone()),
                            _ => (false, extent),
                        },
                        _ => (false, extent),
                    };

                    axes.push(GridAxis { name, extent, sequential });

                    Ok(())
                })?;

                grid = Some(axes);

                Ok(())
            }
            _ => Err(meta.error(format_args!(
                "unsupported `kernel` argument `{}` (expected `crate = \"...\"`, `extension = ...`, `requires = ...`, \
                or `grid(...)`)",
                meta.path.to_compact_string(),
            ))),
        });

        let errors = parser.parse2(attributes).err().into_iter().collect();

        Self {
            kernels: kernels.get().unwrap_or_else(|| syn::parse_quote!(::ryft::kernels)),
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
        self.errors.extend(Self::validate_signature(&function.sig).err());
        let parameters = self.extract_parameters(&function.sig);
        self.validate_generics(&function.sig, &parameters);
        self.errors.extend(Self::validate_body(function).err());

        // An invalid annotation can hide a result or a grid axis. Only check relationships between declarations
        // once all of them have been parsed, to avoid spurious errors about missing or incompatible parameters.
        if let Some(error) = self.combined_error() {
            return Err(error);
        }

        Self::validate_grid(self.grid.as_deref(), &parameters)?;

        let mut generator = KernelCodeGenerator::new(self.kernels, self.requirement, self.grid, parameters);
        generator.generics = function.sig.generics.clone();
        generator.extension = self.extension;
        Ok(generator)
    }

    /// Validates that the kernel function is safe, synchronous, and returns nothing because its results are written
    /// through its `output` and `inout` parameters. [`Self::validate_generics`] checks the specialization parameters.
    fn validate_signature(signature: &syn::Signature) -> syn::Result<()> {
        if signature.asyncness.is_some()
            || !matches!(signature.safety, syn::Safety::Default)
            || signature.constness.is_some()
            || signature.abi.is_some()
            || signature.variadic.is_some()
            || !matches!(signature.output, syn::ReturnType::Default)
        {
            return Err(syn::Error::new_spanned(
                signature,
                "kernel functions must be safe, synchronous, and return through output parameters",
            ));
        }
        Ok(())
    }

    /// Rejects body attributes and macros before rebasing paths. Attributes cannot retain their meaning on staged
    /// expressions, and relative paths inside macro tokens would resolve in the generated definition module.
    fn validate_body(function: &syn::ItemFn) -> syn::Result<()> {
        /// Visits nested syntax, including type arguments that lowering otherwise passes through to Rust.
        #[derive(Default)]
        struct BodyValidator {
            /// First unsupported construct encountered in the body.
            error: Option<syn::Error>,
        }

        impl<'ast> Visit<'ast> for BodyValidator {
            fn visit_attribute(&mut self, attribute: &'ast syn::Attribute) {
                self.error.get_or_insert_with(|| {
                    syn::Error::new_spanned(attribute, "kernel body attributes are unsupported")
                });
            }

            fn visit_macro(&mut self, invocation: &'ast syn::Macro) {
                self.error
                    .get_or_insert_with(|| syn::Error::new_spanned(invocation, "kernel body macros are unsupported"));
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

            match Self::extract_parameter(argument, &signature.generics) {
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

    /// Extracts one kernel [`Parameter`] from a parameter of the kernel function, which must be a named `&Array` with
    /// an `#[input(...)]` or `#[prefetch(...)]` annotation, or a named `&mut Array` with an `#[output(...)]` or
    /// `#[inout(...)]` annotation.
    fn extract_parameter(argument: &syn::PatType, generics: &syn::Generics) -> syn::Result<Parameter> {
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

        let syn::Type::Reference(reference) = unparen_type(&argument.ty) else {
            return Err(syn::Error::new_spanned(&argument.ty, "kernel parameters must use `&Array` or `&mut Array`"));
        };

        if reference.lifetime.is_some() {
            return Err(syn::Error::new_spanned(
                reference,
                "kernel parameter references do not accept explicit lifetimes",
            ));
        }

        let is_array = matches!(
            unparen_type(&reference.elem),
            syn::Type::Path(syn::TypePath { qself: None, path, .. })
                if path.segments.last().is_some_and(|segment| segment.ident == "Array")
                    && path.segments.iter().all(|segment| segment.arguments.is_none())
        );
        if !is_array {
            return Err(syn::Error::new_spanned(
                &reference.elem,
                "kernel parameters must use the canonical non-generic `Array`",
            ));
        }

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
        let mut rank = Attribute::<syn::Expr>::new(RANK_METADATA);
        let mut shape = Attribute::<syn::Expr>::new(SHAPE_METADATA);
        let mut tile = Attribute::<syn::Expr>::new(TILE_METADATA);
        let mut boundary = Attribute::<syn::Expr>::new(BOUNDARY_METADATA);
        let mut block = Attribute::<syn::Expr>::new(BLOCK_METADATA);
        let mut index = Attribute::<syn::Expr>::new(INDEX_METADATA);
        let mut start = Attribute::<syn::Expr>::new(START_METADATA);
        annotation.parse_nested_meta(|meta| match &meta.path {
            path if path == &DATA_TYPE_METADATA => data_type.set(&meta),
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
                let supported = if is_output {
                    "`data_type`, `shape`, `tile`, `block`, `index`, `start`, or `boundary`"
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

        let name = pattern.ident.clone();
        let data_type = data_type
            .get()
            .ok_or_else(|| syn::Error::new_spanned(annotation, "kernel parameters require `data_type` metadata"))?;
        let (data_type, generic_element) = generics::parse_data_type(&data_type, generics)?;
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
                let syn::Expr::Lit(syn::ExprLit { lit: syn::Lit::Int(rank), .. }) = unparen(&rank) else {
                    return Err(syn::Error::new_spanned(rank, "kernel parameter ranks must be integer literals"));
                };
                ShapeAnnotation::Rank(rank.base10_parse()?)
            }
        };

        let window =
            Self::extract_window(annotation, tile.get(), block.get(), index.get(), start.get(), boundary.get())?;

        Ok(Parameter { name, access, data_type, generic_element, shape, window })
    }

    /// Extracts the [`Window`] of a kernel parameter from the `tile`, `block`, `index`, `start`, and `boundary`
    /// metadata of its `annotation`. A `tile` requires an explicit `boundary` and excludes the other metadata.
    /// A `block` array requires exactly one of the `index` and `start` arrays, whose length must equal that of
    /// the `block` array, and `boundary` defaults to `in_bounds`. Without either, the window is the whole array.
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

    /// Validates the combination of the grid and the parameters of a kernel. Grid axis names cannot collide with
    /// parameter names, because both are bound in the kernel body, and an output `tile` is the shorthand for a parallel
    /// grid that is inferred from the single result of the kernel, so it cannot be combined with a `grid(...)`
    /// argument, other results, `prefetch` parameters, or input windows.
    fn validate_grid(grid: Option<&[GridAxis]>, parameters: &[Parameter]) -> syn::Result<()> {
        for axis in grid.unwrap_or_default() {
            if parameters.iter().any(|parameter| same_name(&parameter.name, &axis.name)) {
                return Err(syn::Error::new_spanned(
                    &axis.name,
                    "kernel grid axis names cannot collide with parameter names",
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

    /// Indicates whether the expressions are element starts (i.e., `start` metadata) rather than block indices
    /// (i.e., `index` metadata).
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

    /// Shape metadata expression for the extent of the axis.
    extent: syn::Expr,

    /// Indicates whether the axis is sequential (i.e., `sequential(extent)`) rather than parallel.
    sequential: bool,
}

/// Lexical scope of a kernel body, which tracks the bindings that staged loops and conditions carry and the tile and
/// slice views that can be accessed. Scopes of nested regions are copies, so that their declarations do not leak out
/// of them.
#[derive(Clone)]
struct Scope {
    /// [`Binding`]s that are visible in this scope, in declaration order.
    bindings: Vec<Binding>,

    /// [`TileView`]s that are visible in this scope.
    tiles: Vec<TileView>,

    /// Named [`View`]s that are visible in this scope.
    views: Vec<(syn::Ident, View)>,

    /// Indicates whether this scope belongs to the region of a staged loop or condition.
    region: bool,
}

impl Scope {
    /// Creates a new top-level [`Scope`] with the provided [`Binding`]s.
    fn new(bindings: Vec<Binding>) -> Self {
        Self { bindings, tiles: Vec::new(), views: Vec::new(), region: false }
    }

    /// Returns a copy of this [`Scope`] for the region of a staged loop or condition.
    fn region(&self) -> Self {
        // An assignment before the region does not imply that the region itself updates the binding.
        let mut region = Self { region: true, ..self.clone() };
        for binding in &mut region.bindings {
            binding.assigned = false;
        }
        region
    }

    /// Looks up a staged binding, treating raw identifiers and their ordinary spellings as the same name.
    fn binding(&self, name: &syn::Ident) -> Option<&Binding> {
        self.bindings.iter().find(|binding| same_name(&binding.name, name))
    }

    /// Returns the [`TileView`] named `name` in this [`Scope`], if there is one.
    fn tile(&self, name: &syn::Ident) -> Option<&TileView> {
        self.tiles.iter().find(|tile| same_name(tile.name(), name))
    }

    /// Returns the [`View`] named `name` in this [`Scope`], if there is one.
    fn view(&self, name: &syn::Ident) -> Option<&View> {
        self.views.iter().find(|(view, _)| same_name(view, name)).map(|(_, view)| view)
    }

    /// Returns whether a staged binding or a view already occupies `name` in this scope.
    fn contains(&self, name: &syn::Ident) -> bool {
        self.binding(name).is_some() || self.tile(name).is_some() || self.view(name).is_some()
    }

    /// Validates that `pattern` declares a new name in this [`Scope`] and returns that name. New names cannot use the
    /// reserved prefix of generated identifiers, bind by reference, have subpatterns, or shadow other [`Binding`]s or
    /// views, because staged regions carry bindings by name, and they can be mutable only if `mutable` is `true`.
    /// The provided `kind` (e.g., `"locals"`) names the declared bindings in diagnostics.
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
        let index = self.bindings.iter().position(|binding| same_name(&binding.name, &name));
        match index {
            Some(index) if self.bindings[index].mutable => Ok(index),
            None if self.tile(&name).is_none() && self.view(&name).is_none() => {
                Err(syn::Error::new_spanned(target, format!("unknown kernel binding `{name}`")))
            }
            _ => Err(syn::Error::new_spanned(target, format!("cannot assign to immutable kernel binding `{name}`"))),
        }
    }

    /// Generates the declarations that bind every [`Binding`] of this [`Scope`] to the corresponding region argument
    /// in `__kernel_values` at the start of a staged region.
    fn generate_initialization(&self) -> TokenStream {
        let declarations = self.bindings.iter().enumerate().map(|(index, Binding { name, mutable, .. })| {
            let mutability = mutable.then(|| quote!(mut));
            quote!(#[allow(unused_variables, unused_mut)] let #mutability #name = __kernel_values[#index].clone();)
        });
        quote!(#(#declarations)*)
    }

    /// Restores only locals assigned in a region and records these assignments in the enclosing scope. Each region
    /// inherits the enclosing bindings in order and appends its own locals. A condition merges the two branches,
    /// whereas a loop merges its body with the incoming values because it may run zero times.
    fn generate_restoration(&mut self, region: &Self, alternative: Option<&Self>) -> TokenStream {
        let mut assignments = TokenStream::new();
        for (index, binding) in self.bindings.iter_mut().enumerate() {
            let first = &region.bindings[index];
            let second = alternative.map(|scope| &scope.bindings[index]);
            if first.assigned || second.is_some_and(|other| other.assigned) {
                binding.assigned = true;
                binding.kind = first.kind.merge(second.map_or(binding.kind, |other| other.kind));
                let name = &binding.name;
                assignments.extend(quote!(#name = __kernel_carried[#index].clone();));
            }
        }
        assignments
    }
}

/// Binding of a kernel body to a staged value (e.g., a parameter reference, a grid coordinate, a loop index,
/// or a local).
#[derive(Clone)]
struct Binding {
    /// Name of the binding.
    name: syn::Ident,

    /// Whether the current scope permits assignments to this binding.
    mutable: bool,

    /// Whether an assignment to this binding occurs in the current scope or one of its nested regions.
    assigned: bool,

    /// Information used when lowering accesses to this binding and operations on its value.
    kind: ValueKind,
}

impl Binding {
    /// Creates a local [`Binding`] that neither aliases a parameter nor holds a dimension.
    fn local(name: syn::Ident, mutable: bool) -> Self {
        Self { name, mutable, assigned: false, kind: ValueKind::Other }
    }

    /// Creates an immutable [`Binding`] for the reference parameter at `index` in [`KernelCodeGenerator::parameters`].
    fn parameter(name: syn::Ident, index: usize) -> Self {
        Self { name, mutable: false, assigned: false, kind: ValueKind::Parameter(index) }
    }

    /// Creates an immutable [`Binding`] for a grid or tile coordinate.
    fn dimension(name: syn::Ident) -> Self {
        Self { name, mutable: false, assigned: false, kind: ValueKind::Dimension }
    }
}

/// Code for one staged expression and the information its consumers need before tracing determines its type.
/// Keeping these together lets a branch return a local alias without leaking the local into the enclosing scope.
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

    /// Grid or tile coordinate, or a dimension computed from one.
    Dimension,

    /// A value that requires no special handling (e.g., an array).
    Other,
}

impl ValueKind {
    /// Returns the parameter whose window this value accesses, if known.
    fn parameter(self, parameters: &[Parameter]) -> Option<&Parameter> {
        match self {
            Self::Parameter(index) => Some(&parameters[index]),
            Self::Scratch(_) | Self::Dimension | Self::Other => None,
        }
    }

    /// Returns the information common to both incoming values at a control flow join.
    fn merge(self, other: Self) -> Self {
        if self == other { self } else { Self::Other }
    }
}

/// Classification of a kernel method by the receiver and argument handling its lowering requires.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum KernelMethod {
    Reference(ReferenceAccess),
    View,
    Binary(BinaryFunction),
    Capability(Capability),
}

impl KernelMethod {
    /// Returns the lowering and argument count for a supported method. A tile view has its own `load([indices])`
    /// syntax, which is checked separately because its argument count differs from a reference load.
    fn parse(name: &str) -> Option<(Self, usize)> {
        Some(match name {
            "load" => (Self::Reference(ReferenceAccess::Load), 0),
            "load_or" => (Self::Reference(ReferenceAccess::LoadOr), 1),
            "load_where" => (Self::Reference(ReferenceAccess::LoadWhere), 2),
            "store" => (Self::Reference(ReferenceAccess::Store), 1),
            "store_where" => (Self::Reference(ReferenceAccess::StoreWhere), 2),
            "swap" => (Self::Reference(ReferenceAccess::Swap), 1),
            "swap_where" => (Self::Reference(ReferenceAccess::SwapWhere), 3),
            "accumulate" => (Self::Reference(ReferenceAccess::Accumulate), 1),
            "atomic_accumulate" => (Self::Reference(ReferenceAccess::AtomicAccumulate), 1),
            "atomic_accumulate_where" => (Self::Reference(ReferenceAccess::AtomicAccumulateWhere), 2),
            "slice" => (Self::View, 1),
            "index" | "dynamic_index" => (Self::View, 2),
            _ if let Some(&(_, function)) = BINARY_FUNCTIONS.iter().find(|(method, _)| *method == name) => {
                (Self::Binary(function), 1)
            }
            "window_mask" => (Self::Capability(Capability::WindowMask), 0),
            "copy_to" => (Self::Capability(Capability::CopyTo), 1),
            "wait" => (Self::Capability(Capability::Wait), 0),
            "dot" => (Self::Capability(Capability::Dot), 1),
            "argmax" => (Self::Capability(Capability::ArgMax), 1),
            "reshape" => (Self::Capability(Capability::Reshape), 1),
            "transpose" => (Self::Capability(Capability::Transpose), 1),
            "broadcast" => (Self::Capability(Capability::Broadcast), 2),
            "reverse" => (Self::Capability(Capability::Reverse), 1),
            "clamp" => (Self::Capability(Capability::Clamp), 2),
            "round_with_method" => (Self::Capability(Capability::RoundWithMethod), 1),
            _ if let Some((_, capability)) = UNARY_FUNCTIONS.iter().find(|(function, _)| *function == name) => {
                (Self::Capability(Capability::Unary(capability)), 0)
            }
            _ => {
                let reduction = name.strip_suffix("_keep_dims");
                let function = reduction.unwrap_or(name);
                let (_, kind) = REDUCTION_FUNCTIONS.iter().find(|(name, _)| *name == function)?;
                (Self::Capability(Capability::Reduction { kind, keep_dimensions: reduction.is_some() }), 1)
            }
        })
    }
}

/// Methods that apply to both whole references and slices.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ReferenceAccess {
    Load,
    LoadOr,
    LoadWhere,
    Store,
    StoreWhere,
    Swap,
    SwapWhere,
    Accumulate,
    AtomicAccumulate,
    AtomicAccumulateWhere,
}

/// How a binary operator or function dispatches to its `ryft-core` capability. Dimension operations lift integer
/// literals as dimensions and propagate that kind to subsequent expressions. Powers need a separate rule because
/// kernels require array inputs even though the core `Pow` capability also accepts a pair of dimensions.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum BinaryFunction {
    Array(&'static str),
    ArrayOrDimension(&'static str),
    Pow,
}

/// Methods on staged values whose receivers are evaluated before their arguments.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Capability {
    WindowMask,
    CopyTo,
    Wait,
    Dot,
    ArgMax,
    Reshape,
    Transpose,
    Broadcast,
    Reverse,
    Clamp,
    RoundWithMethod,
    Unary(&'static str),
    Reduction { kind: &'static str, keep_dimensions: bool },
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

/// Returns `true` if `expression` is a non-negative integer literal.
fn is_integer_literal(expression: &syn::Expr) -> bool {
    matches!(unparen(expression), syn::Expr::Lit(syn::ExprLit { lit: syn::Lit::Int(_), .. }))
}

/// Extracts an explicit array of `usize` integer literals from `expression`, naming `kind` in diagnostics.
fn extract_literal_axes(expression: &syn::Expr, kind: &str) -> syn::Result<Vec<usize>> {
    let syn::Expr::Array(axes) = unparen(expression) else {
        return Err(syn::Error::new_spanned(expression, format!("kernel {kind} require an array of integer literals")));
    };
    axes.elems
        .iter()
        .map(|axis| match unparen(axis) {
            syn::Expr::Lit(syn::ExprLit { lit: syn::Lit::Int(axis), .. })
                if matches!(
                    axis.suffix(),
                    "" | "i8"
                        | "i16"
                        | "i32"
                        | "i64"
                        | "i128"
                        | "isize"
                        | "u8"
                        | "u16"
                        | "u32"
                        | "u64"
                        | "u128"
                        | "usize"
                ) =>
            {
                axis.base10_parse::<usize>()
            }
            _ => Err(syn::Error::new_spanned(axis, format!("kernel {kind} require integer literals"))),
        })
        .collect()
}

/// Returns the unqualified scalar name or the primitive named through `core::primitive` or `std::primitive`.
/// Arbitrary paths ending in a primitive name may refer to a different type.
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
/// `expression` if it is an integer or floating-point literal without a type suffix, which may be negated. The
/// spelling has no digit separators and starts with `-` when the literal is negated. An integer literal is spelled in
/// base 10 whatever its radix, and it may exceed every Rust integer type, because the element type that it takes is
/// only known where the kernel is staged.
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
    fn mapped_generator() -> KernelCodeGenerator {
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
    fn mapped_scope() -> Scope {
        Scope::new(vec![
            Binding::parameter(format_ident!("left"), 0),
            Binding::parameter(format_ident!("state"), 2),
            Binding::parameter(format_ident!("output"), 3),
            Binding::dimension(format_ident!("i")),
            Binding::dimension(format_ident!("k")),
            Binding::local(format_ident!("offset"), false),
        ])
    }

    /// Lowers a capability call in the scope of [`mapped_function`], preserving the complete expansion or diagnostic.
    fn mapped_call(expression: syn::Expr) -> Result<String, String> {
        mapped_generator()
            .generate_unscoped_value(&expression, &mapped_scope())
            .map(|value| value.tokens.to_string())
            .map_err(|error| error.to_string())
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
    fn provenance() -> TokenStream {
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

    /// Returns the lowering of the unsuffixed literal with spelling `literal` of the provided `kind` (i.e., `Integer`
    /// or `FloatingPoint`), which takes the type of the other input of its operation, under the provenance scope of
    /// its expression.
    fn scoped_input_literal(kind: &str, literal: TokenStream) -> TokenStream {
        let kind = format_ident!("{kind}");
        scoped(quote! {
            __kernel_context.lift(kernels::__private::core::ArrayIrValue::Array(
                kernels::__private::ScalarLiteral::#kind(#literal).into_scalar_for_type(&__kernel_input_type)?
            ))?
        })
    }

    /// Returns `operation` evaluated after the input `input`, whose type the unsuffixed literals of `operation`
    /// take.
    fn with_input(input: TokenStream, operation: TokenStream) -> TokenStream {
        quote!({
            let __kernel_input = #input;
            let __kernel_input_type =
                kernels::__private::core::Typed::r#type(&__kernel_input).into_owned();
            #operation
        })
    }

    /// Returns `tokens` wrapped in the invisible group that declarative macros wrap around forwarded fragments.
    fn invisible_group(tokens: TokenStream) -> syn::Expr {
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
        KernelParser::extract_parameter(&argument, &syn::Generics::default()).err().unwrap().to_string()
    }

    /// Returns the [`Parameter`] that is extracted from `argument`.
    fn parameter(argument: syn::FnArg) -> Parameter {
        let syn::FnArg::Typed(argument) = argument else { panic!("expected a typed function argument") };
        KernelParser::extract_parameter(&argument, &syn::Generics::default()).unwrap()
    }

    #[test]
    fn test_kernel_code_generator_generate_kernel_impl() {
        let extent = input_extent("input", 0);
        let input = scoped(quote!(input.clone()));
        let output = scoped(quote!(output.clone()));
        let load = scoped(quote!(kernels::__private::core::ReferenceRead::read(&(#input))?));
        let store = scoped(quote!(kernels::__private::core::ReferenceWrite::write(&(#output), &(#load))?));
        let (module_documentation, definition_documentation) = definition_documentation("copy");
        assert_eq!(
            KernelCodeGenerator::generate_kernel_impl(
                quote!(crate = "kernels"),
                quote! {
                    pub fn copy(
                        #[input(data_type = F32, rank = 1)] input: &Array,
                        #[output(data_type = F32, shape = [input.shape()[0]])] output: &mut Array,
                    ) {
                        output.store(input.load());
                    }
                },
            )
            .to_string(),
            quote! {
                #[allow(clippy::cloned_ref_to_slice_refs)]
                pub fn copy<__KernelValue: kernels::KernelCall>(input: &__KernelValue)
                    -> ::core::result::Result<__KernelValue, kernels::__private::core::ProgramError>
                {
                    let __kernel_input_type = kernels::__private::core::Typed::r#type(input)
                        .into_owned()
                        .with_sharding(::core::option::Option::<kernels::__private::core::Sharding>::None)
                        .map_err(kernels::__private::core::TypeError::from)?;
                    let __kernel_definition = copy::definition(&__kernel_input_type)
                        .map_err(kernels::__private::core::ProgramError::custom)?;
                    let __kernel_outputs = <__KernelValue as kernels::KernelCall>::call_kernel(
                        &__kernel_definition,
                        &[input.clone()],
                    )?;
                    let [__kernel_output_0] = <[__KernelValue; 1] as ::core::convert::TryFrom<_>>::try_from(
                        __kernel_outputs,
                    ).map_err(|__kernel_outputs| kernels::__private::core::ProgramError::InvalidOutputCount {
                        expected: 1,
                        actual: __kernel_outputs.len(),
                    })?;
                    ::core::result::Result::Ok(__kernel_output_0)
                }

                #[doc = #module_documentation]
                pub mod copy {
                    #[allow(unused_imports)]
                    use super::*;

                    #[doc = #definition_documentation]
                    #[allow(clippy::cloned_ref_to_slice_refs, clippy::needless_question_mark)]
                    pub fn definition(input: &kernels::__private::core::ArrayType)
                        -> ::core::result::Result<kernels::KernelDefinition, kernels::KernelError>
                    {
                        if input.data_type() != kernels::__private::core::DataType::F32
                            || input.rank() != 1usize
                        {
                            return ::core::result::Result::Err(kernels::KernelError::Type(
                                kernels::__private::core::TypeError::invalid(
                                    "kernel input `input` requires data type `F32` and rank `1`"
                                ),
                            ));
                        }
                        let __kernel_output_type = kernels::__private::core::ArrayType::new_static(
                            kernels::__private::core::DataType::F32,
                            [#extent?]
                        )
                        .with_memory(input.memory());
                        let __kernel_operation = {
                            let __kernel_parameters = ::std::vec![
                                kernels::KernelParameter::whole_array(
                                    input.clone(),
                                    kernels::KernelParameterAccess::ReadOnly
                                )?,
                                kernels::KernelParameter::whole_array(
                                    __kernel_output_type,
                                    kernels::KernelParameterAccess::WriteOnly
                                )?
                            ];
                            kernels::KernelCallOperation::new(kernels::Grid::new(::std::vec![])?, __kernel_parameters)?
                        };
                        let __kernel_input_metadata = input;
                        kernels::KernelDefinition::trace_with_prefetch(
                            __kernel_operation,
                            |(__kernel_references, __kernel_coordinates, __kernel_prefetched)| {
                                use kernels::__private::core::Context as _;
                                let __kernel_context = __kernel_references[0].context().clone();
                                #[allow(unused_variables)]
                                let input = __kernel_references[0usize].clone();
                                #[allow(unused_variables)]
                                let output = __kernel_references[1usize].clone();
                                #store;
                                ::core::result::Result::Ok(())
                            },
                        )
                    }
                }
            }
            .to_string(),
        );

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
        });
        generator.rebase_definition_paths(&mut body);
        assert_eq!(generator.kernels.to_compact_string(), "super::super::kernels");
        assert_eq!(generator.core.to_compact_string(), "super::super::kernels::__private::core");
        assert_eq!(generator.requirement.as_ref().unwrap().to_compact_string(), "super::WIDTH==crate::WIDTH");
        assert_eq!(generator.axes()[0].extent.to_compact_string(), "super::super::COUNT");
        let output = &generator.parameters[0];
        let ShapeAnnotation::Shape(shape) = &output.shape else { panic!("expected an output shape") };
        let Window::Block(block) = &output.window else { panic!("expected a block window") };
        assert_eq!(shape.to_compact_string(), "[super::super::WIDTH]");
        assert_eq!(block.shape.to_compact_string(), "[super::SIZE]");
        assert_eq!(block.expressions[0].to_compact_string(), "i+super::super::OFFSET");
        let expected: syn::Block = parse_quote!({
            output.store(zeros::<super::Element>([super::super::SIZE]));
            output.store(zeros::<<super::Marker as super::super::Types>::Element>([]));
        });
        assert_eq!(body.to_compact_string(), expected.to_compact_string());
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
    fn test_kernel_code_generator_tiled_output() {
        assert_eq!(generator().tiled_output().unwrap().name, "output");
        assert!(mapped_generator().tiled_output().is_none());
    }

    #[test]
    fn test_kernel_code_generator_generate_callable() {
        assert_eq!(
            generator().generate_callable(&function()).to_string(),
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
            mapped_generator().generate_callable(&mapped_function()).to_string(),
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
        let operation = generator.generate_operation().unwrap();
        let (module_documentation, definition_documentation) = definition_documentation("gather");
        assert_eq!(
            generator.generate_definition(&function()).unwrap().to_string(),
            quote! {
                #[doc = #module_documentation]
                #[cfg(feature = "kernels")]
                pub mod gather {
                    #[allow(unused_imports)]
                    use super::*;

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
                        let __kernel_left_metadata = left;
                        let __kernel_indices_metadata = indices;
                        kernels::KernelDefinition::trace_with_prefetch(
                            __kernel_operation,
                            |(__kernel_references, __kernel_coordinates, __kernel_prefetched)| {
                                use kernels::__private::core::Context as _;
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
        let operation = generator.generate_operation().unwrap();
        let (module_documentation, definition_documentation) = definition_documentation("update");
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
                        let __kernel_left_metadata = left;
                        let __kernel_offset_metadata = offset;
                        let __kernel_state_metadata = state;
                        kernels::KernelDefinition::trace_with_prefetch(
                            __kernel_operation,
                            |(__kernel_references, __kernel_coordinates, __kernel_prefetched)| {
                                use kernels::__private::core::Context as _;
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
            generator().generate_operation().unwrap().to_string(),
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
            generator.generate_operation().unwrap().to_string(),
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
        let blocks = generator.generate_shape(&parse_quote!(left.shape()[0].div_ceil(8)), false).unwrap();
        assert_eq!(
            generator.generate_operation().unwrap().to_string(),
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
    fn test_kernel_code_generator_generate_mapping() {
        let generator = mapped_generator();
        let mapping = |expression| {
            generator
                .generate_mapping(&expression)
                .map(|mapping| mapping.to_string())
                .map_err(|error| error.to_string())
        };

        // Grid coordinates, prefetched values, and constants combine through operators and functions.
        let columns = input_extent("left", 1);
        assert_eq!(
            mapping(parse_quote!((k % 2).max(offset).saturating_sub(i / 2).min(left.shape()[1]))),
            Ok(quote! {
                (kernels::MappingExpression::GridCoordinate(1usize) % kernels::MappingExpression::Constant(2))
                    .max(kernels::MappingExpression::Prefetch(0usize))
                    .saturating_sub(
                        kernels::MappingExpression::GridCoordinate(0usize) / kernels::MappingExpression::Constant(2)
                    )
                    .min(kernels::MappingExpression::Constant(#columns?))
            }
            .to_string()),
        );
        assert_eq!(
            mapping(invisible_group(quote!(i - 1))),
            Ok(quote! {
                (kernels::MappingExpression::GridCoordinate(0usize) - kernels::MappingExpression::Constant(1))
            }
            .to_string()),
        );

        // Names other than grid axes and prefetched values are shape metadata, such as named constants.
        assert_eq!(
            mapping(parse_quote!(i * BLOCK + self::OFFSET)),
            Ok(quote! {
                kernels::MappingExpression::GridCoordinate(0usize) * kernels::MappingExpression::Constant(BLOCK)
                    + kernels::MappingExpression::Constant(self::OFFSET)
            }
            .to_string()),
        );

        let error = |expression| mapping(expression).unwrap_err();
        assert_eq!(
            error(parse_quote!(state + 1)),
            "kernel parameter cannot be used directly as shape metadata, so use `input.shape()[axis]`",
        );
        assert_eq!(error(parse_quote!(i << 1)), "unsupported kernel mapping operator");
        assert_eq!(error(parse_quote!(i.pow(2))), "unsupported shape metadata expression");
    }

    #[test]
    fn test_kernel_code_generator_generate_shape() {
        let generator = generator();
        let shape = |expression, traced| {
            generator
                .generate_shape(&expression, traced)
                .map(|shape| shape.to_string())
                .map_err(|error| error.to_string())
        };

        // The definition reads the argument type directly. Guard the divisor before calling `usize::div_ceil`.
        let columns = input_extent("left", 1);
        assert_eq!(
            shape(parse_quote!([left.shape()[1].div_ceil(32), (8)]), false),
            Ok(quote!([
                match (#columns?, 32) {
                    (_, 0) => ::core::result::Result::Err(kernels::KernelError::Type(
                        kernels::__private::core::TypeError::invalid(
                            "kernel shape ceiling division requires a positive divisor",
                        ),
                    )),
                    (__kernel_extent, __kernel_divisor) => ::core::result::Result::Ok(
                        ::core::primitive::usize::div_ceil(__kernel_extent, __kernel_divisor),
                    ),
                }?,
                (8)
            ])
            .to_string()),
        );
        assert_eq!(shape(invisible_group(quote!(32)), false), Ok(quote!((32)).to_string()));

        // Inside the traced body the argument names refer to references. Read their metadata bindings and convert
        // errors to `ProgramError`s without evaluating the right-hand side of a short-circuiting operator eagerly.
        let rows = input_extent("__kernel_left_metadata", 0);
        let count = input_extent("__kernel_indices_metadata", 0);
        assert_eq!(
            shape(parse_quote!(left.shape()[0] == indices.shape()[0] && true), true),
            Ok(quote! {
                #rows.map_err(kernels::__private::core::ProgramError::custom)?
                    == #count.map_err(kernels::__private::core::ProgramError::custom)?
                    && true
            }
            .to_string()),
        );

        // Each nested arithmetic expression occurs once, including when its result is part of a diagnostic.
        let checked = |left: TokenStream, method: TokenStream, right: TokenStream, message: &str| {
            quote!({
                let (__kernel_left, __kernel_right) = (#left, #right);
                ::core::primitive::usize::#method(__kernel_left, __kernel_right).ok_or_else(|| {
                    kernels::KernelError::Type(kernels::__private::core::TypeError::invalid(
                        ::std::format!(#message, __kernel_left, __kernel_right),
                    ))
                })
            })
        };
        let extent = input_extent("left", 0);
        let product = checked(
            quote!(#extent?),
            quote!(checked_mul),
            quote!(2),
            "kernel shape metadata arithmetic `{} * {}` overflows",
        );
        let sum = checked(
            quote!(#product?),
            quote!(checked_add),
            quote!(BLOCK),
            "kernel shape metadata arithmetic `{} + {}` overflows",
        );
        assert_eq!(
            shape(parse_quote!((left.shape()[0] * 2 + BLOCK).min(64).max(1).saturating_sub(0)), false),
            Ok(quote! {
                ::core::primitive::usize::saturating_sub(
                    <::core::primitive::usize as ::core::cmp::Ord>::max(
                        <::core::primitive::usize as ::core::cmp::Ord>::min((#sum?), 64),
                        1
                    ),
                    0
                )
            }
            .to_string()),
        );
        let difference = checked(
            quote!(#rows.map_err(kernels::__private::core::ProgramError::custom)?),
            quote!(checked_sub),
            quote!(1),
            "kernel shape metadata arithmetic `{} - {}` overflows",
        );
        assert_eq!(
            shape(parse_quote!(left.shape()[0] - 1), true),
            Ok(quote!(#difference.map_err(kernels::__private::core::ProgramError::custom)?).to_string()),
        );

        // Shape metadata rejects arbitrary calls and axes outside the declared argument ranks.
        let error = |expression| shape(expression, false).unwrap_err().to_string();
        assert_eq!(error(invisible_group(quote!(host_callback()))), "unsupported shape metadata expression");
        assert_eq!(error(parse_quote!(1.25)), "unsupported shape metadata expression");
        assert_eq!(error(parse_quote!(left.shape()[0] << 1)), "unsupported shape metadata operator");
        assert_eq!(
            error(parse_quote!(left)),
            "kernel parameter cannot be used directly as shape metadata, so use `input.shape()[axis]`",
        );
        assert_eq!(error(parse_quote!(left[0])), "shape metadata requires `input.shape()[axis]`");
        assert_eq!(error(parse_quote!(left.shape::<usize>()[0])), "unsupported shape metadata call");
        assert_eq!(error(parse_quote!(left.dims()[0])), "unsupported shape metadata call");
        assert_eq!(error(parse_quote!(inputs[0].shape()[0])), "shape metadata requires an input name");
        assert_eq!(error(parse_quote!(output.shape()[0])), "unknown shape metadata input");
        assert_eq!(error(parse_quote!(left.shape()[axis])), "shape axis must be an integer literal");
        assert_eq!(
            error(parse_quote!(indices.shape()[1])),
            "shape axis `1` is out of bounds for kernel input `indices` with rank `1`",
        );
        assert_eq!(
            mapped_generator().generate_shape(&parse_quote!(k), false).unwrap_err().to_string(),
            "kernel grid coordinate cannot be used as static shape metadata",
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
        assert_eq!(
            generator
                .generate_statement(&parse_quote!(let saved = accumulator.slice([0..1]);), &mut scope)
                .unwrap()
                .to_string(),
            quote! {
                let __kernel_saved_source = accumulator.clone();
                let __kernel_saved_ranges_0: &[::core::option::Option<::core::ops::Range<::core::primitive::usize>>] =
                    &[::core::option::Option::Some(0..1)];
            }
            .to_string(),
        );
        let saved = generator.generate_reference_target(&parse_quote!(saved), &scope).unwrap();
        assert_eq!(saved.kind, ValueKind::Other);
        assert_eq!(
            saved.tokens.to_string(),
            quote!(kernels::KernelReferenceTarget::slice_ranges(&__kernel_saved_source, __kernel_saved_ranges_0)?)
                .to_string(),
        );
        assert!(matches!(
            scope.bindings.last(),
            Some(Binding { name, mutable: false, kind: ValueKind::Other, .. }) if name == "__kernel_saved_source",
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
    }

    #[test]
    fn test_kernel_code_generator_generate_loop() {
        let generator = generator();
        let blocks = generator.generate_shape(&parse_quote!(left.shape()[1].div_ceil(32)), true).unwrap();
        let provenance = provenance();
        let left = scoped(quote!(left.clone()));
        let load = scoped(quote!(kernels::__private::core::ReferenceRead::read(&(#left))?));
        assert_eq!(
            generator
                .generate_statement(
                    &parse_quote! {
                        for depth in 0..left.shape()[1].div_ceil(32) {
                            accumulator = left.load();
                        }
                    },
                    &mut scope(),
                )
                .unwrap()
                .to_string(),
            quote! {
                let __kernel_carried = __kernel_context.invoke_with_provenance_scope(#provenance, || {
                    kernels::KernelContextExtension::for_loop(
                        &__kernel_context,
                        0..#blocks,
                        ::std::vec![left.clone(), indices.clone(), output.clone(), accumulator.clone()],
                        |depth, __kernel_values| {
                            let __kernel_context = depth.context().clone();
                            #[allow(unused_variables, unused_mut)]
                            let left = __kernel_values[0usize].clone();
                            #[allow(unused_variables, unused_mut)]
                            let indices = __kernel_values[1usize].clone();
                            #[allow(unused_variables, unused_mut)]
                            let output = __kernel_values[2usize].clone();
                            #[allow(unused_variables, unused_mut)]
                            let mut accumulator = __kernel_values[3usize].clone();
                            accumulator = #load;
                            ::core::result::Result::Ok(::std::vec![
                                left.clone(),
                                indices.clone(),
                                output.clone(),
                                accumulator.clone()
                            ])
                        },
                    )
                })?;
                accumulator = __kernel_carried[3usize].clone();
            }
            .to_string(),
        );

        let error = |statement| generator.generate_statement(&statement, &mut scope()).unwrap_err().to_string();
        assert_eq!(error(parse_quote!(for (row, column) in 0..1 {})), "kernel range loops require a named index");
        assert_eq!(error(parse_quote!(for depth in depths {})), "kernel loops require a bounded half-open range");
        assert_eq!(error(parse_quote!(for depth in 0.. {})), "kernel loops require both range bounds");
        assert_eq!(error(parse_quote!(for depth in 0..=1 {})), "kernel loops require an unlabeled half-open range");
        assert_eq!(
            error(parse_quote!('outer: for depth in 0..1 {})),
            "kernel loops require an unlabeled half-open range",
        );
        assert_eq!(error(parse_quote!(for left in 0..1 {})), "kernel loop indices cannot shadow an existing binding");
        assert_eq!(error(parse_quote!(for mut depth in 0..1 {})), "kernel loop indices cannot be mutable");
    }

    #[test]
    fn test_kernel_code_generator_generate_condition() {
        let generator = generator();
        let provenance = provenance();
        let indices = scoped(quote!(indices.clone()));
        let predicate = scoped(quote!(kernels::__private::core::ReferenceRead::read(&(#indices))?));
        let left = scoped(quote!(left.clone()));
        let load = scoped(quote!(kernels::__private::core::ReferenceRead::read(&(#left))?));
        let initialization = quote! {
            let __kernel_context = __kernel_values[0].context().clone();
            #[allow(unused_variables, unused_mut)]
            let left = __kernel_values[0usize].clone();
            #[allow(unused_variables, unused_mut)]
            let indices = __kernel_values[1usize].clone();
            #[allow(unused_variables, unused_mut)]
            let output = __kernel_values[2usize].clone();
            #[allow(unused_variables, unused_mut)]
            let mut accumulator = __kernel_values[3usize].clone();
        };
        let results = quote! {
            ::core::result::Result::Ok(::std::vec![left.clone(), indices.clone(), output.clone(), accumulator.clone()])
        };
        assert_eq!(
            generator
                .generate_statement(
                    &parse_quote!(if indices.load() {
                        accumulator = left.load();
                    }),
                    &mut scope()
                )
                .unwrap()
                .to_string(),
            quote! {
                let __kernel_predicate = #predicate;
                let __kernel_carried = __kernel_context.invoke_with_provenance_scope(#provenance, || {
                    kernels::__private::core::Condition::condition(
                        &__kernel_predicate,
                        |__kernel_values| {
                            #initialization
                            accumulator = #load;
                            #results
                        },
                        |__kernel_values| {
                            #initialization
                            #results
                        },
                        ::std::vec![left.clone(), indices.clone(), output.clone(), accumulator.clone()],
                    )
                })?;
                accumulator = __kernel_carried[3usize].clone();
            }
            .to_string(),
        );

        // `else if` branches are lowered as nested conditions, and the locals of a branch are not visible outside it.
        let mut scope = scope();
        let nested = parse_quote! {
            if indices.load() { let row = left.load(); } else if left.load() { let row = left.load(); }
        };
        let condition = generator.generate_statement(&nested, &mut scope).unwrap();
        assert_eq!(condition.to_string().matches("Condition :: condition").count(), 2);
        assert!(scope.binding(&format_ident!("row")).is_none());
        assert_eq!(
            generator.generate_value(&parse_quote!(row), &scope).unwrap_err().to_string(),
            "unknown kernel binding `row`",
        );
    }

    #[test]
    fn test_kernel_code_generator_generate_value_condition() {
        let generator = mapped_generator();
        let mut scope = mapped_scope();
        generator
            .generate_statement(
                &parse_quote! {
                    let target = if i == 0 {
                        let first = left;
                        first
                    } else if i == 1 {
                        left
                    } else {
                        (left)
                    };
                },
                &mut scope,
            )
            .unwrap();
        assert_eq!(scope.binding(&format_ident!("target")).unwrap().kind, ValueKind::Parameter(0));
        assert_eq!(
            generator.generate_value(&parse_quote!(target.load()), &scope).unwrap_err().to_string(),
            "`load` cannot read the padding of the masked window of `left`, so use `load_or(fill)` instead",
        );
        assert_eq!(
            generator.generate_value(&parse_quote!(first), &scope).unwrap_err().to_string(),
            "unknown kernel binding `first`",
        );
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
            ValueKind::Other,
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
            Ok(generator.generate_arithmetic(&parse_quote!(left % accumulator), &scope).unwrap().tokens.to_string()),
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
    fn test_kernel_code_generator_generate_method_call() {
        // Calls on slices are slice accesses.
        assert_eq!(
            mapped_call(parse_quote!(state.slice([0..4]).load())),
            Ok(quote! {
                kernels::__private::core::ReferenceRead::read(
                    &(kernels::KernelReferenceTarget::slice_ranges(&state, &[::core::option::Option::Some(0..4)])?)
                )?
            }
            .to_string()),
        );
        assert_eq!(
            mapped_call(parse_quote!(left.slice([.., 0..8]).load())),
            Err("`load` cannot read the padding of the masked window of `left`, so use `load_or(fill)` instead"
                .to_string()),
        );

        // Parenthesized receivers and local parameter aliases preserve parameter provenance.
        assert_eq!(mapped_call(parse_quote!((left).load_or(-1.0))), mapped_call(parse_quote!(left.load_or(-1.0))));
        let generator = mapped_generator();
        let mut aliased = mapped_scope();
        let alias = scoped(quote!(alias.clone()));
        let state = scoped(quote!(state.clone()));
        generator.generate_statement(&parse_quote!(let alias = left;), &mut aliased).unwrap();
        assert_eq!(
            generator
                .generate_unscoped_value(&parse_quote!(alias.accumulate(state)), &aliased)
                .unwrap()
                .tokens
                .to_string(),
            quote! {
                kernels::KernelContextExtension::accumulate(
                    &__kernel_context, &(#alias), &(#state), kernels::BoundaryPolicy::Masked
                )?
            }
            .to_string(),
        );
        assert_eq!(
            generator.generate_unscoped_value(&parse_quote!(alias.load()), &aliased).unwrap_err().to_string(),
            "`load` cannot read the padding of the masked window of `left`, so use `load_or(fill)` instead",
        );

        let error = |expression| mapped_call(expression).unwrap_err();
        assert_eq!(
            error(parse_quote!(left.load::<f32>())),
            "kernel capability `load` does not accept explicit generic arguments",
        );
        for expression in [
            // Rustfmt removes an empty generic argument list inside `parse_quote!`.
            syn::parse_str("left.dot::<>(state)").unwrap(),
            parse_quote!(left.dot::<f32, f64>(state)),
            parse_quote!(left.dot::<4>(state)),
            parse_quote!(left.dot::<_>(state)),
        ] {
            assert_eq!(
                error(expression),
                "kernel `dot` accepts a single explicit accumulation element type, as in `dot::<f32>`",
            );
        }
        assert_eq!(error(parse_quote!(left.softplus())), "unsupported kernel capability call");
        for expression in [
            parse_quote!(left.argmax(state)),
            parse_quote!(left.argmax(-state)),
            parse_quote!(left.argmax([0])),
            parse_quote!(left.argmax(1.0)),
        ] {
            assert_eq!(error(expression), "kernel `argmax` requires an integer literal axis");
        }
        assert_eq!(
            error(parse_quote!(left.round_with_method(choose_method()))),
            "kernel rounding methods require a path to a `RoundingMethod` value",
        );
        assert_eq!(error(parse_quote!(left.load(0))), "kernel capability `load` takes 0 arguments but received 1");
        assert_eq!(error(parse_quote!(left.max())), "kernel capability `max` takes 1 argument but received 0");
        assert_eq!(
            error(parse_quote!(left.load())),
            "`load` cannot read the padding of the masked window of `left`, so use `load_or(fill)` instead",
        );
        assert_eq!(error(parse_quote!(left.load_or(state))), "kernel fill values require a scalar literal");
        assert_eq!(error(parse_quote!(left.slice([.., 0..8]))), VIEW_ACCESSES_ERROR);
        assert_eq!(error(parse_quote!(left.sum(axes))), "kernel reduction axes require an array of integer literals");
        assert_eq!(error(parse_quote!(left.reduce_max([axis]))), "kernel reduction axes require integer literals");
    }

    #[test]
    fn test_kernel_code_generator_generate_reference_access() {
        let left = scoped(quote!(left.clone()));
        let state = scoped(quote!(state.clone()));
        let output = scoped(quote!(output.clone()));
        let offset = scoped(quote!(offset.clone()));

        // Reference accesses, where accumulation takes the boundary policy of its window. The fill of a masked access
        // is generated alike for a parameter (i.e., `left`) and for every other receiver (i.e., `offset`). An
        // unsuffixed fill is passed by its spelling, and every other fill has its own type.
        assert_eq!(
            mapped_call(parse_quote!(state.load())),
            Ok(quote!(kernels::__private::core::ReferenceRead::read(&(#state))?).to_string()),
        );
        let literal = |kind: &str, spelling: &str| {
            let kind = format_ident!("{kind}");
            quote!(kernels::__private::ScalarLiteral::#kind(#spelling))
        };
        let fill = literal("FloatingPoint", "-1.0");
        assert_eq!(
            mapped_call(parse_quote!(left.load_or(-1.0))),
            Ok(quote!(kernels::KernelContextExtension::masked_load_or(&__kernel_context, &(#left), #fill)?)
                .to_string()),
        );
        let fill = literal("Integer", "0");
        assert_eq!(
            mapped_call(parse_quote!(left.load_where(offset, 0))),
            Ok(quote!(kernels::KernelContextExtension::masked_load(&__kernel_context, &(#left), &(#offset), #fill)?)
                .to_string()),
        );
        let fill = literal("FloatingPoint", "-0.5");
        assert_eq!(
            mapped_call(parse_quote!(offset.load_where(state, -0.5))),
            Ok(quote!(kernels::KernelContextExtension::masked_load(&__kernel_context, &(#offset), &(#state), #fill)?)
                .to_string()),
        );
        assert_eq!(
            mapped_call(parse_quote!(left.load_or(0i32))),
            Ok(quote!(kernels::KernelContextExtension::masked_load_or(&__kernel_context, &(#left), 0i32)?).to_string()),
        );
        assert_eq!(
            mapped_call(parse_quote!(offset.load_or(0i32))),
            Ok(quote!(kernels::KernelContextExtension::masked_load_or(&__kernel_context, &(#offset), 0i32)?)
                .to_string()),
        );
        assert_eq!(
            mapped_call(parse_quote!(output.store(state))),
            Ok(quote!(kernels::__private::core::ReferenceWrite::write(&(#output), &(#state))?).to_string()),
        );
        assert_eq!(
            mapped_call(parse_quote!(output.store_where(state, offset))),
            Ok(quote! {
                kernels::KernelContextExtension::masked_store(
                    &__kernel_context, &(#output), &(#state), &(#offset)
                )?
            }
            .to_string()),
        );
        let fill = literal("FloatingPoint", "1.5");
        assert_eq!(
            mapped_call(parse_quote!(state.swap_where(output, offset, 1.5))),
            Ok(quote! {
                kernels::KernelContextExtension::masked_swap(
                    &__kernel_context, &(#state), &(#output), &(#offset), #fill
                )?
            }
            .to_string()),
        );
        assert_eq!(
            mapped_call(parse_quote!(left.window_mask())),
            Ok(quote!(kernels::KernelContextExtension::window_mask(&__kernel_context, &(#left))?).to_string()),
        );
        assert_eq!(
            mapped_call(parse_quote!(left.accumulate(state))),
            Ok(quote! {
                kernels::KernelContextExtension::accumulate(
                    &__kernel_context, &(#left), &(#state), kernels::BoundaryPolicy::Masked
                )?
            }
            .to_string()),
        );
        assert_eq!(
            mapped_call(parse_quote!(offset.accumulate(state))),
            Ok(quote! {
                kernels::KernelContextExtension::accumulate(
                    &__kernel_context, &(#offset), &(#state), kernels::BoundaryPolicy::InBounds
                )?
            }
            .to_string()),
        );
        assert_eq!(
            mapped_call(parse_quote!(state.atomic_accumulate(output))),
            Ok(quote! {
                kernels::__private::core::ReferenceAtomicAddUpdate::atomic_add_update(
                    &(#state),
                    &(#output)
                )?
            }
            .to_string()),
        );

        assert_eq!(
            mapped_call(parse_quote!(state.swap(output))),
            Ok(quote!(kernels::__private::core::ReferenceSwap::swap(&(#state), &(#output))?).to_string()),
        );
        assert_eq!(
            mapped_call(parse_quote!(state.atomic_accumulate_where(output, offset))),
            Ok(quote! {
                kernels::KernelContextExtension::masked_atomic_accumulate(
                    &__kernel_context, &(#state), &(#output), &(#offset)
                )?
            }
            .to_string()),
        );

        // Extended scalar types support the same fills as primitive types, but tokens cannot be filled.
        let scope = mapped_scope();
        let mut half = mapped_generator();
        half.parameters[2].data_type = format_ident!("BF16");
        for expression in [parse_quote!(state.load()), parse_quote!(state.load_or(0.0))] {
            let actual = half.generate_unscoped_value(&expression, &scope).unwrap();
            assert_eq!(actual.tokens.to_string(), mapped_call(expression).unwrap());
        }
        half.parameters[2].data_type = format_ident!("Token");
        assert_eq!(
            half.generate_unscoped_value(&parse_quote!(state.load_or(0.0)), &scope).unwrap_err().to_string(),
            "kernel fill literals require a data type with a Rust scalar element type",
        );
    }

    #[test]
    fn test_kernel_code_generator_generate_reference_access_tiled_store() {
        // Stores into a tiled output write the complete window of the current program through the same reference
        // write as stores elsewhere.
        let generator = generator();
        let scope = scope();
        let output = scoped(quote!(output.clone()));
        let left = scoped(quote!(left.clone()));
        let accumulator = scoped(quote!(accumulator.clone()));
        assert_eq!(
            generator
                .generate_unscoped_value(&parse_quote!(output.store(accumulator)), &scope)
                .unwrap()
                .tokens
                .to_string(),
            quote!(kernels::__private::core::ReferenceWrite::write(&(#output), &(#accumulator))?).to_string(),
        );
        assert_eq!(
            generator
                .generate_unscoped_value(&parse_quote!(left.store(accumulator)), &scope)
                .unwrap()
                .tokens
                .to_string(),
            quote!(kernels::__private::core::ReferenceWrite::write(&(#left), &(#accumulator))?).to_string(),
        );
    }

    #[test]
    fn test_kernel_code_generator_generate_reference_access_slice() {
        let generator = generator();
        let mut scope = scope();
        generator.generate_statement(&parse_quote!(let head = left.slice([..]);), &mut scope).unwrap();
        let access = |expression| {
            generator
                .generate_unscoped_value(&expression, &scope)
                .map(|access| access.tokens.to_string())
                .map_err(|error| error.to_string())
        };
        let reference = quote!(kernels::KernelReferenceTarget::slice_ranges(&left, __kernel_head_ranges_0)?);
        let accumulator = scoped(quote!(accumulator.clone()));
        assert_eq!(
            access(parse_quote!(head.load())),
            Ok(quote!(kernels::__private::core::ReferenceRead::read(&(#reference))?).to_string()),
        );
        assert_eq!(
            access(parse_quote!(head.store(accumulator))),
            Ok(quote! {
                kernels::__private::core::ReferenceWrite::write(&(#reference), &(#accumulator))?
            }
            .to_string()),
        );
        assert_eq!(
            access(parse_quote!(head.accumulate(accumulator))),
            Ok(quote! {
                kernels::KernelContextExtension::accumulate(
                    &__kernel_context, &(#reference), &(#accumulator), kernels::BoundaryPolicy::InBounds
                )?
            }
            .to_string()),
        );
        assert_eq!(
            access(parse_quote!(head.atomic_accumulate(accumulator))),
            Ok(quote! {
                kernels::__private::core::ReferenceAtomicAddUpdate::atomic_add_update(
                    &(#reference),
                    &(#accumulator)
                )?
            }
            .to_string()),
        );
        let fill = quote!(kernels::__private::ScalarLiteral::Integer("-1"));
        assert_eq!(
            access(parse_quote!(head.load_or(-1))),
            Ok(quote!(kernels::KernelContextExtension::masked_load_or(&__kernel_context, &(#reference), #fill)?)
                .to_string()),
        );
        let mask = scoped(quote!(indices.clone()));
        assert_eq!(
            access(parse_quote!(head.store_where(accumulator, indices))),
            Ok(quote! {
                kernels::KernelContextExtension::masked_store(
                    &__kernel_context, &(#reference), &(#accumulator), &(#mask)
                )?
            }
            .to_string()),
        );
        assert_eq!(
            access(parse_quote!(head.atomic_accumulate_where(accumulator, indices))),
            Ok(quote! {
                kernels::KernelContextExtension::masked_atomic_accumulate(
                    &__kernel_context, &(#reference), &(#accumulator), &(#mask)
                )?
            }
            .to_string()),
        );
        assert_eq!(access(parse_quote!(head.window_mask())).unwrap_err(), VIEW_ACCESSES_ERROR);
        assert_eq!(access(parse_quote!(head.copy_to(left))).unwrap_err(), VIEW_ACCESSES_ERROR);
    }

    #[test]
    fn test_kernel_code_generator_generate_capability() {
        let left = scoped(quote!(left.clone()));
        let state = scoped(quote!(state.clone()));
        let output = scoped(quote!(output.clone()));
        let offset = scoped(quote!(offset.clone()));

        // Asynchronous copies and their completion.
        assert_eq!(
            mapped_call(parse_quote!(left.copy_to(state))),
            Ok(quote!(kernels::KernelContextExtension::async_copy(&__kernel_context, &(#left), &(#state))?)
                .to_string()),
        );
        assert_eq!(
            mapped_call(parse_quote!(offset.wait())),
            Ok(quote!(kernels::KernelContextExtension::wait(&__kernel_context, &(#offset))?).to_string()),
        );

        assert_eq!(
            mapped_call(parse_quote!(left.dot(state))),
            Ok(quote! {
                kernels::__private::core::Dot::dot(
                    &(#left), &(#state), &kernels::__private::core::DotDimensionNumbers::matmul()
                )?
            }
            .to_string()),
        );

        // Resolve the accumulation type in the kernel's module so that type aliases also work.
        assert_eq!(
            mapped_call(parse_quote!(left.dot::<Element>(state))),
            Ok(quote! {
                kernels::__private::core::Dot::dot_with_accumulation_type(
                    &(#left),
                    &(#state),
                    &kernels::__private::core::DotDimensionNumbers::matmul(),
                    <Element as kernels::__private::core::ArrayElement>::data_type(),
                )?
            }
            .to_string()),
        );

        assert_eq!(
            mapped_call(parse_quote!(left.exp_m1())),
            Ok(quote!(<_ as kernels::__private::core::ExpM1>::exp_m1(&(#left))?).to_string()),
        );
        assert_eq!(
            mapped_call(parse_quote!(left.conjugate())),
            Ok(quote!(<_ as kernels::__private::core::Conjugate>::conjugate(&(#left))?).to_string()),
        );
        assert_eq!(
            mapped_call(parse_quote!(left.complex(state))),
            Ok(quote!(<_ as kernels::__private::core::operations::Complex>::complex(&(#left), &(#state))?).to_string()),
        );
        assert_eq!(
            mapped_call(parse_quote!(left.argmax(-1))),
            Ok(quote!(kernels::__private::core::ArgMax::argmax(&(#left), -1)?).to_string()),
        );
        assert_eq!(
            mapped_call(parse_quote!(left.log_add_exp(state))),
            Ok(quote!(<_ as kernels::__private::core::LogAddExp>::log_add_exp(&(#left), &(#state))?).to_string()),
        );

        assert_eq!(
            mapped_call(parse_quote!(left.clamp(state, output))),
            Ok(quote!(<_ as kernels::__private::core::Clamp>::clamp(&(#left), &(#state), &(#output))?).to_string()),
        );
        assert_eq!(
            mapped_call(parse_quote!(left.saturating_sub(state))),
            Ok(quote!(<_ as kernels::__private::core::SaturatingSub>::saturating_sub(&(#left), &(#state))?)
                .to_string()),
        );

        // Unsuffixed literal arguments of elementwise capabilities take the type of the receiver.
        let zero = scoped_input_literal("FloatingPoint", quote!("0.0"));
        let maximum = quote!(<_ as kernels::__private::core::Max>::max(&(__kernel_input), &(#zero))?);
        assert_eq!(mapped_call(parse_quote!(state.max(0.0))), Ok(with_input(state, maximum).to_string()));

        // Reshape and broadcast shapes are metadata. Axis lists must be literal even for static metadata.
        assert_eq!(
            mapped_call(parse_quote!(left.reshape(shape()))).unwrap_err(),
            "unsupported shape metadata expression"
        );
        assert_eq!(
            mapped_call(parse_quote!(left.transpose([0, axis]))).unwrap_err(),
            "kernel transpose axes require integer literals"
        );
        assert_eq!(
            mapped_call(parse_quote!(left.reverse([axis]))).unwrap_err(),
            "kernel reverse axes require integer literals"
        );
        assert_eq!(
            mapped_call(parse_quote!(state.broadcast([8, 4], [axis]))).unwrap_err(),
            "kernel broadcast axes require integer literals"
        );
    }

    #[test]
    fn test_kernel_code_generator_generate_dot() {
        let left = scoped(quote!(left.clone()));
        let state = scoped(quote!(state.clone()));
        let core = quote!(kernels::__private::core);

        // The named options can occur in any order. Axis lists preserve pair order and remain host metadata.
        assert_eq!(
            mapped_call(parse_quote!(left.dot::<Element>(
                state,
                precision = policy::HIGH,
                batch = ([0], [1]),
                contracting = ([2, 1], [0, 3]),
            ))),
            Ok(quote! {
                #core::Dot::dot_with_configuration(
                    &(#left),
                    &(#state),
                    &#core::DotDimensionNumbers::new(
                        ::std::vec![2usize, 1usize],
                        ::std::vec![0usize, 3usize],
                        ::std::vec![0usize],
                        ::std::vec![1usize],
                    ),
                    ::core::convert::Into::<#core::DotPrecision>::into(policy::HIGH),
                    ::core::option::Option::Some(<Element as #core::ArrayElement>::data_type()),
                    ::core::option::Option::None,
                )?
            }
            .to_string()),
        );
        assert_eq!(
            mapped_call(parse_quote!(left.dot(state, batch = ([2], [2])))),
            mapped_call(parse_quote!(left.dot(state, contracting = ([1], [0]), batch = ([2], [2])))),
        );
        assert_eq!(
            mapped_call(parse_quote!(left.dot(state, contracting = ([], [])))),
            Ok(quote! {
                #core::Dot::dot_with_configuration(
                    &(#left),
                    &(#state),
                    &#core::DotDimensionNumbers::new(::std::vec![], ::std::vec![], ::std::vec![], ::std::vec![],),
                    #core::DotPrecision::default(),
                    ::core::option::Option::None,
                    ::core::option::Option::None,
                )?
            }
            .to_string()),
        );
    }

    #[test]
    fn test_kernel_code_generator_generate_dot_invalid_options() {
        let error = |expression| mapped_call(expression).unwrap_err();
        assert_eq!(error(parse_quote!(left.dot())), "kernel capability `dot` takes 1 argument but received 0",);
        assert_eq!(
            error(parse_quote!(left.dot(precision = HIGH))),
            "kernel `dot` requires a right-hand side before options",
        );
        assert_eq!(error(parse_quote!(left.dot(state, HIGH))), "kernel `dot` options require `name = value`");
        assert_eq!(
            error(parse_quote!(left.dot(state, config.precision = HIGH))),
            "expected a kernel `dot` option name",
        );
        assert_eq!(
            error(parse_quote!(left.dot(state, precision = choose()))),
            "kernel `dot` precision requires a path",
        );
        assert_eq!(
            error(parse_quote!(left.dot(state, precision = __kernel_context))),
            "kernel bodies cannot use reserved `__kernel_` names",
        );
        assert_eq!(
            error(parse_quote!(left.dot(state, contracting = [0, 0]))),
            "kernel `dot` contracting axes require a pair of axis arrays",
        );
        assert_eq!(
            error(parse_quote!(left.dot(state, batch = (0, [0])))),
            "kernel `dot` batch axes require an array of integer literals",
        );
        assert_eq!(
            error(parse_quote!(left.dot(state, contracting = ([1oops], [0])))),
            "kernel `dot` contracting axes require integer literals",
        );
        assert_eq!(
            error(parse_quote!(left.dot(state, contracting = ([axis], [0])))),
            "kernel `dot` contracting axes require integer literals",
        );
        assert_eq!(
            error(parse_quote!(left.dot(state, batch = ([0], [-1])))),
            "kernel `dot` batch axes require integer literals",
        );
        assert_eq!(
            error(parse_quote!(left.dot(state, batching = ([0], [0])))),
            "unknown kernel `dot` option `batching`",
        );
        assert_eq!(
            error(parse_quote!(left.dot(state, precision = HIGH, precision = LOW))),
            "duplicate kernel `dot` option `precision`",
        );
    }

    #[test]
    fn test_kernel_code_generator_generate_reduction() {
        let left = scoped(quote!(left.clone()));
        let reduction = |kind: TokenStream| {
            quote! {
                <_ as kernels::__private::core::Reduce>::reduce(
                    &(#left), &[0usize, 1usize], kernels::__private::core::ReductionKind::#kind
                )?
            }
            .to_string()
        };
        assert_eq!(mapped_call(parse_quote!(left.sum([0, 1]))), Ok(reduction(quote!(Sum))));
        assert_eq!(mapped_call(parse_quote!(left.reduce_sum([0, 1]))), Ok(reduction(quote!(Sum))));
        assert_eq!(mapped_call(parse_quote!(left.reduce_log_sum_exp([0, 1]))), Ok(reduction(quote!(LogSumExp))));
        assert_eq!(mapped_call(parse_quote!(left.reduce_all([0, 1]))), Ok(reduction(quote!(All))));
        assert_eq!(
            mapped_call(parse_quote!(left.sum_keep_dims([1]))).unwrap(),
            mapped_call(parse_quote!(left.reduce_sum_keep_dims([1]))).unwrap(),
        );
        assert_ne!(
            mapped_call(parse_quote!(left.reduce_max_keep_dims([1]))).unwrap(),
            mapped_call(parse_quote!(left.reduce_max([1]))).unwrap(),
        );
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
                .generate_arithmetic(&binary, &scope())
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
        ] {
            assert_eq!(arithmetic(expression), Ok(quote!(#function(&(#left), &(#accumulator))?).to_string()));
        }

        // Unsuffixed literals take the type of the other input, which is evaluated first, and other literals keep
        // their own types.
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
            arithmetic(parse_quote!(left << accumulator)).unwrap_err(),
            "unsupported kernel arithmetic operator",
        );
    }

    #[test]
    fn test_kernel_code_generator_generate_binary() {
        // A dimension input paired with an integer literal uses a dimension constant on either side.
        let generator = mapped_generator();
        let scope = mapped_scope();
        let coordinate = scoped(quote!(i.clone()));
        let constant = scoped(quote! {
            __kernel_context.lift(kernels::__private::core::ArrayIrValue::Dimension(
                kernels::__private::core::DimensionValue::constant(1usize)?,
            ))?
        });
        let core = quote!(kernels::__private::core);
        for (expression, expected) in [
            (parse_quote!(i + 1), quote!(<_ as #core::Add>::add(&(#coordinate), &(#constant))?)),
            (parse_quote!(1 - i), quote!(<_ as #core::Sub>::sub(&(#constant), &(#coordinate))?)),
            (parse_quote!(i * 1), quote!(<_ as #core::Mul>::mul(&(#coordinate), &(#constant))?)),
            (parse_quote!(i / 1), quote!(<_ as #core::Div>::div(&(#coordinate), &(#constant))?)),
            (parse_quote!(i % 1), quote!(<_ as #core::Rem>::rem(&(#coordinate), &(#constant))?)),
            (parse_quote!(i.min(1)), quote!(<_ as #core::Min>::min(&(#coordinate), &(#constant))?)),
            (parse_quote!(i.max(1)), quote!(<_ as #core::Max>::max(&(#coordinate), &(#constant))?)),
            (
                parse_quote!(i.saturating_sub(1)),
                quote!(<_ as #core::SaturatingSub>::saturating_sub(&(#coordinate), &(#constant))?),
            ),
        ] {
            let value = generator.generate_unscoped_value(&expression, &scope).unwrap();
            assert_eq!(value.kind, ValueKind::Dimension);
            assert_eq!(value.tokens.to_string(), expected.to_string());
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

        // Comparing a grid coordinate with an integer literal compares a dimension value with a constant. A literal
        // on the left reverses the comparison direction.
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
        assert_eq!(generator().generate_provenance_scope(Span::call_site()).to_string(), provenance().to_string());
    }

    #[test]
    fn test_kernel_parser_new() {
        let KernelParser { kernels, extension, requirement, grid, errors } = KernelParser::new(quote!());
        assert!(errors.is_empty());
        assert_eq!(kernels.to_compact_string(), "::ryft::kernels");
        assert!(extension.is_none());
        assert!(requirement.is_none());
        assert!(grid.is_none());

        let KernelParser { kernels, extension, requirement, grid, errors } = KernelParser::new(quote!(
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
                .map(|axis| (axis.name.to_string(), axis.extent.to_compact_string(), axis.sequential))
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
        assert_eq!(
            error(quote!(schedule = [1])),
            "unsupported `kernel` argument `schedule` (expected `crate = \"...\"`, `extension = ...`, \
            `requires = ...`, or `grid(...)`)",
        );
        assert_eq!(error(quote!(grid(i = 1), grid(j = 1))), "duplicate ryft attribute `grid`");
        assert_eq!(error(quote!(grid(i = 1, i = 2))), "kernel grid axis names must be unique");
        assert_eq!(error(quote!(grid(i = 1, r#i = 2))), "kernel grid axis names must be unique");
        assert_eq!(error(quote!(grid(axes::i = 1))), "kernel grid axes require a name");
        assert_eq!(error(quote!(grid(type = 1))), "kernel grid axes require a name");
        let grid = KernelParser::new(quote!(grid(r#type = 1))).grid;
        assert_eq!(grid.unwrap()[0].name, "r#type");
        assert_eq!(
            error(quote!(grid(__kernel_i = 1))),
            "kernel grid axis names cannot use the reserved `__kernel_` prefix",
        );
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
    fn test_kernel_parser_validate_signature() {
        assert!(KernelParser::validate_signature(&function().sig).is_ok());
        for signature in [
            parse_quote!(const fn invalid()),
            parse_quote!(async fn invalid()),
            parse_quote!(unsafe fn invalid()),
            parse_quote!(extern "C" fn invalid()),
            parse_quote!(fn invalid(...)),
            parse_quote!(fn invalid() -> u32),
        ] {
            assert_eq!(
                KernelParser::validate_signature(&signature).unwrap_err().to_string(),
                "kernel functions must be safe, synchronous, and return through output parameters",
            );
        }
    }

    #[test]
    fn test_kernel_parser_validate_body() {
        // Outer attributes belong to the generated items. Inner attributes and attributes on statements are rejected.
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

        // Metadata values.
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
        assert!(KernelParser::validate_grid(grid(quote!(grid(i = 2, k = 2))).as_deref(), &mapped).is_ok());
        assert!(KernelParser::validate_grid(None, &tiled).is_ok());

        let error = |grid: Option<Vec<GridAxis>>, parameters: &[Parameter]| {
            KernelParser::validate_grid(grid.as_deref(), parameters).unwrap_err().to_string()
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
        assert!(!scope.region);
        let region = scope.region();
        assert!(region.region);
        assert_eq!(region.bindings.len(), scope.bindings.len());
    }

    #[test]
    fn test_scope_binding() {
        let scope = mapped_scope();
        assert_eq!(scope.binding(&format_ident!("r#state")).unwrap().kind, ValueKind::Parameter(2));
        assert_eq!(scope.binding(&format_ident!("i")).unwrap().kind, ValueKind::Dimension);
        assert_eq!(scope.binding(&format_ident!("offset")).unwrap().kind, ValueKind::Other);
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
    fn test_scope_generate_initialization() {
        assert_eq!(
            Scope::new(vec![
                Binding::local(format_ident!("left"), false),
                Binding::local(format_ident!("accumulator"), true),
            ])
            .generate_initialization()
            .to_string(),
            quote! {
                #[allow(unused_variables, unused_mut)]
                let left = __kernel_values[0usize].clone();
                #[allow(unused_variables, unused_mut)]
                let mut accumulator = __kernel_values[1usize].clone();
            }
            .to_string(),
        );
    }

    #[test]
    fn test_scope_generate_restoration() {
        let mut scope = scope();
        scope.bindings[3].assigned = true;
        let mut first = scope.region();
        let mut second = first.clone();
        assert!(scope.generate_restoration(&first, Some(&second)).is_empty());

        // Only the second branch assigns the local. Its nested assignments also reach the enclosing scope.
        let mut nested = second.region();
        nested.bindings[3].assigned = true;
        nested.bindings.push(Binding::local(format_ident!("inner"), false));
        let expected = quote!(accumulator = __kernel_carried[3usize].clone();).to_string();
        assert_eq!(second.generate_restoration(&nested, None).to_string(), expected);
        assert_eq!(scope.generate_restoration(&first, Some(&second)).to_string(), expected);
        assert!(scope.binding(&format_ident!("inner")).is_none());

        first.bindings[3].assigned = true;
        first.bindings[3].kind = ValueKind::Parameter(0);
        second.bindings[3].kind = ValueKind::Parameter(0);
        assert_eq!(scope.generate_restoration(&first, Some(&second)).to_string(), expected);
        assert_eq!(scope.bindings[3].kind, ValueKind::Parameter(0));

        // A loop may execute zero times, so a different source in the body cannot replace the initial source.
        first.bindings[3].kind = ValueKind::Parameter(1);
        assert_eq!(scope.generate_restoration(&first, None).to_string(), expected);
        assert_eq!(scope.bindings[3].kind, ValueKind::Other);
    }

    #[test]
    fn test_kernel_method_parse() {
        assert_eq!(KernelMethod::parse("load"), Some((KernelMethod::Reference(ReferenceAccess::Load), 0)));
        assert_eq!(KernelMethod::parse("store_where"), Some((KernelMethod::Reference(ReferenceAccess::StoreWhere), 2)));
        assert_eq!(KernelMethod::parse("swap_where"), Some((KernelMethod::Reference(ReferenceAccess::SwapWhere), 3)));
        assert_eq!(KernelMethod::parse("slice"), Some((KernelMethod::View, 1)));
        assert_eq!(KernelMethod::parse("index"), Some((KernelMethod::View, 2)));
        assert_eq!(KernelMethod::parse("dynamic_index"), Some((KernelMethod::View, 2)));
        assert_eq!(KernelMethod::parse("copy_to"), Some((KernelMethod::Capability(Capability::CopyTo), 1)));
        for (name, function) in BINARY_FUNCTIONS {
            assert_eq!(KernelMethod::parse(name), Some((KernelMethod::Binary(function), 1)));
        }
        for (name, capability) in UNARY_FUNCTIONS {
            assert_eq!(KernelMethod::parse(name), Some((KernelMethod::Capability(Capability::Unary(capability)), 0)));
        }
        for (name, kind) in REDUCTION_FUNCTIONS {
            for (suffix, keep_dimensions) in [("", false), ("_keep_dims", true)] {
                assert_eq!(
                    KernelMethod::parse(&format!("{name}{suffix}")),
                    Some((KernelMethod::Capability(Capability::Reduction { kind, keep_dimensions }), 1)),
                );
            }
        }
        for unsupported in ["tile_index", "neg", "sum_keep_dims_keep_dims", "max_keep_dims"] {
            assert_eq!(KernelMethod::parse(unsupported), None);
        }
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
