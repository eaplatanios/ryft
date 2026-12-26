//! Inline kernels use the body language of an ordinary kernel but stage directly into a caller's trace. Only projected
//! arrays and dimensions cross this boundary. The first input supplies the active context, including inside a nested
//! region. Helpers that use operations from a specific family can require that family without fixing the context.

use proc_macro2::TokenStream;
use quote::quote;

use crate::helpers::idents::same_name;
use crate::kernels::{Binding, KernelCodeGenerator, KernelParser, Scope, ValueKind, unparen, unparen_type};

impl KernelParser {
    /// Checks that the signature only uses arrays and dimensions and collects the bindings. No launch metadata is
    /// involved, and all paths stay relative to the containing module because an inline helper generates just one
    /// function.
    pub(super) fn extract_inline(mut self, function: &syn::ItemFn) -> syn::Result<KernelCodeGenerator> {
        let signature = &function.sig;
        if let Some(grid) = self.grid.take() {
            let name = grid.first().map_or(&signature.ident, |axis| &axis.name);
            self.add_error(name, "inline kernel functions cannot declare a grid");
        }

        if let Some(requirement) = self.requirement.take() {
            self.add_error(requirement, "inline kernel functions cannot declare `requires`");
        }

        if let Some((path, _)) = self.batch.take() {
            self.add_error(path, "inline kernel functions cannot declare `batch`");
        }

        if let Some(schedule) = self.schedule.take() {
            self.add_error(schedule.function, "inline kernel functions cannot declare `schedule`");
        }

        if signature.inputs.is_empty() {
            self.add_error(
                &signature.ident,
                "inline kernel functions require at least one `&Array` or `&Dimension` input",
            );
        }

        let mut inputs = Vec::<Binding>::new();
        for argument in &signature.inputs {
            let syn::FnArg::Typed(argument) = argument else {
                self.add_error(argument, "kernel functions cannot take `self`");
                continue;
            };

            if let Some(attribute) = argument.attrs.first() {
                self.add_error(attribute, "inline kernel inputs do not accept annotations");
                continue;
            }

            match Self::extract_binding(argument, true) {
                Ok((name, reference)) => {
                    if inputs.iter().any(|input| same_name(&input.name, name)) {
                        self.add_error(name, "kernel parameter names must be unique");
                    }

                    inputs.push(if Self::is_marker(&reference.elem, "Dimension") {
                        Binding::dimension(name.clone())
                    } else {
                        Binding::local(name.clone(), false)
                    });
                }
                Err(error) => self.errors.push(error),
            }
        }

        self.validate_generics(signature, inputs.iter().map(|input| &input.name));
        self.errors.extend(Self::validate_body(function).err());
        if let Some(error) = self.combined_error() {
            return Err(error);
        }

        let mut generator = KernelCodeGenerator::new(self.kernels, None, None, Vec::new());
        generator.generics = signature.generics.clone();
        generator.inline = Some(inputs);
        generator.inline_helpers = self.inline_helpers;
        generator.extension = self.extension;
        Ok(generator)
    }
}

impl KernelCodeGenerator {
    /// Generates a fallible helper with the same projected arguments as an ordinary Rust helper. The helper infers the
    /// caller's `KernelExtension` family unless `extension = E` fixes it. It checks inputs even for direct calls from
    /// Rust and keeps their metadata available to nested shape expressions.
    pub(super) fn generate_inline(&self, function: &syn::ItemFn, inputs: &[Binding]) -> syn::Result<TokenStream> {
        let Self { kernels, core, .. } = self;
        let name = &function.sig.ident;
        let visibility = &function.vis;
        let attributes = &function.attrs;
        let first = &inputs[0].name;
        let parameters = self.generics.params.iter();
        let constraints = self.generics.where_clause.iter().flat_map(|clause| &clause.predicates);

        let family = self.extension.as_ref().map_or_else(|| quote!(__KernelExtension), |path| quote!(#path));
        let family_parameter = self.extension.is_none().then(|| quote!(, __KernelExtension));
        let family_bound = self.extension.is_none().then(|| {
            quote!(
                __KernelExtension: #kernels::KernelExtension,
            )
        });

        let array = quote!(#core::ProjectedValue<#core::ArrayType, #core::Tracer<__KernelContext>>);
        let dimension = quote!(#core::ProjectedValue<#core::DimensionType, #core::Tracer<__KernelContext>>);

        let syn::ReturnType::Type(_, output) = &function.sig.output else {
            return Err(syn::Error::new_spanned(
                name,
                "inline kernel functions require an `Array` or `Dimension` result",
            ));
        };

        let Some((syn::Stmt::Expr(tail, None), statements)) = function.block.stmts.split_last() else {
            return Err(syn::Error::new_spanned(
                &function.block,
                "inline kernel functions require a trailing expression",
            ));
        };

        let mut scope = Scope::new(inputs.to_vec());
        let body = self.generate_statements(statements, &mut scope)?;
        let result = |expression: &syn::Expr, r#type: &syn::Type| -> syn::Result<(&TokenStream, TokenStream)> {
            if KernelParser::is_marker(r#type, "Dimension") {
                let value = self.generate_dimension(expression, &scope)?;
                let value = quote!(#kernels::__private::kernel_dimension_input(&__kernel_context, #value)?);
                return Ok((&dimension, value));
            }

            let value = self.generate_value(expression, &scope)?;
            if !matches!(value.kind, ValueKind::ArrayOrDimension | ValueKind::Unknown) {
                return Err(syn::Error::new_spanned(
                    expression,
                    "inline kernel results declared as `Array` must be arrays",
                ));
            }

            Ok((&array, quote!(#kernels::__private::kernel_input(&__kernel_context, #value)?)))
        };

        let is_result =
            |r#type: &syn::Type| ["Array", "Dimension"].iter().any(|name| KernelParser::is_marker(r#type, name));
        let (result_type, value) = match unparen_type(output) {
            syn::Type::Tuple(types) if types.elems.len() >= 2 && types.elems.iter().all(is_result) => {
                let syn::Expr::Tuple(tuple) = unparen(tail) else {
                    return Err(syn::Error::new_spanned(tail, "expected a tuple of inline kernel results"));
                };

                if tuple.elems.len() != types.elems.len() {
                    return Err(syn::Error::new_spanned(
                        tuple,
                        "inline kernel result count does not match the signature",
                    ));
                }

                let (types, values) = tuple
                    .elems
                    .iter()
                    .zip(&types.elems)
                    .map(|(expression, r#type)| result(expression, r#type))
                    .collect::<syn::Result<(Vec<_>, Vec<_>)>>()?;

                (quote!((#(#types),*)), quote!((#(#values),*)))
            }
            r#type if is_result(r#type) => {
                let (r#type, value) = result(tail, r#type)?;
                (r#type.clone(), value)
            }
            _ => {
                return Err(syn::Error::new_spanned(
                    output,
                    "inline kernel functions must return `Array`, `Dimension` or a flat tuple of them",
                ));
            }
        };

        let names = inputs.iter().map(|input| &input.name).collect::<Vec<_>>();
        let input_types =
            inputs.iter().map(|input| if input.kind == ValueKind::Dimension { &dimension } else { &array });

        let metadata = self.generate_metadata_bindings(&scope);
        let context_import = scope.context_import(core);

        // Array arithmetic aligns manual variation using named axes, and staged branches need capture placement even
        // inside a nested region. Both capabilities are available on a kernel's outer and nested contexts.
        Ok(quote! {
            #(#attributes)*
            #[allow(clippy::cloned_ref_to_slice_refs, clippy::needless_question_mark)]
            #visibility fn #name<#(#parameters,)* __KernelContext #family_parameter>(#(#names: &#input_types),*)
                -> ::core::result::Result<#result_type, #core::ProgramError>
            where
                __KernelContext: #core::StagingContext<
                    Type = #core::ArrayIrType,
                    Constant = #core::ArrayIrValue<#core::Array>,
                    Operation = #kernels::KernelOperation<#family>,
                > + #core::NamedAxes + #core::CapturePlacementContext,
                #family_bound
                #(#constraints,)*
            {
                #context_import

                let __kernel_context = #first.value().context().clone();

                #metadata

                #(
                    #[allow(unused_variables)]
                    let #names = #kernels::__private::kernel_output(&__kernel_context, #names.clone())?;
                )*

                #body

                ::core::result::Result::Ok(#value)
            }
        })
    }
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;
    use syn::parse_quote;
    use syn::punctuated::Punctuated;

    use crate::kernels::tests::{scoped, scoped_dimension};

    use super::*;

    #[test]
    fn test_kernel_parser_extract_inline() {
        let function = parse_quote! {
            fn shift<T: ArrayElement, const WIDTH: usize>(x: &Array, y: &self::Array) -> Array {
                x + y + scalar::<T>(WIDTH)
            }
        };
        let generator = KernelParser::new(quote!(inline)).extract_inline(&function).unwrap();
        let inputs = vec![Binding::local(parse_quote!(x), false), Binding::local(parse_quote!(y), false)];
        assert_eq!(generator.inline, Some(inputs));
        assert_eq!(generator.generics, function.sig.generics);
        assert!(generator.parameters.is_empty());
        assert!(generator.grid.is_none());
        assert!(generator.extension.is_none());
        assert!(generator.requirement.is_none());

        let function = parse_quote!(
            fn shift(x: &Array, i: &Dimension) -> Dimension {
                i
            }
        );
        let generator = KernelParser::new(quote!(inline)).extract_inline(&function).unwrap();
        let inputs = vec![Binding::local(parse_quote!(x), false), Binding::dimension(parse_quote!(i))];
        assert_eq!(generator.inline, Some(inputs));
    }

    #[test]
    fn test_kernel_parser_extract_inline_names() {
        let function = parse_quote! {
            fn invalid<r#__KernelExtension: ArrayElement>(x: &Array, r#x: &Array, __kernel_context: &Array) -> Array {
                x
            }
        };
        let error = KernelParser::new(quote!(inline)).extract_inline(&function).err().unwrap();
        assert_eq!(
            error.into_iter().map(|error| error.to_string()).collect::<Vec<_>>(),
            [
                "kernel parameter names must be unique",
                "kernel parameter names cannot use the reserved `__kernel_` prefix",
                "inline kernel generic parameters cannot shadow the generated context or family",
            ],
        );
    }

    #[test]
    fn test_kernel_code_generator_generate_inline() {
        let output = KernelCodeGenerator::generate(
            quote!(inline, crate = "self::alias"),
            quote! {
                #[inline]
                #[doc = "Pair"]
                pub(super) fn pair<T, const N: usize>(x: &Array) -> (Array, Array)
                where T: super::ArrayElement {
                    (x, ones::<T>([N]))
                }
            },
        )
        .unwrap();

        // Parsing the complete output as one function also rules out a launch or a definition module.
        let helper: syn::ItemFn = syn::parse2(output).unwrap();
        assert_eq!(helper.vis, parse_quote!(pub(super)));
        assert_eq!(helper.attrs[0], parse_quote!(#[inline]));
        assert_eq!(helper.attrs[1], parse_quote!(#[doc = "Pair"]));
        let core = quote!(self::alias::__private::core);
        let array = quote!(#core::ProjectedValue<#core::ArrayType, #core::Tracer<__KernelContext>>);
        let signature: syn::Signature = parse_quote!(
            fn pair<T, const N: usize, __KernelContext, __KernelExtension>(x: &#array)
                -> ::core::result::Result<(#array, #array), #core::ProgramError>
            where
                __KernelContext: #core::StagingContext<
                    Type = #core::ArrayIrType,
                    Constant = #core::ArrayIrValue<#core::Array>,
                    Operation = self::alias::KernelOperation<__KernelExtension>,
                > + #core::NamedAxes + #core::CapturePlacementContext,
                __KernelExtension: self::alias::KernelExtension,
                T: super::ArrayElement,
        );
        assert_eq!(helper.sig, signature);
    }

    #[test]
    fn test_kernel_code_generator_generate_inline_dimensions() {
        let output = KernelCodeGenerator::generate(
            quote!(inline, crate = "kernels"),
            quote!(
                fn shift(i: &Dimension, x: &Array) -> (Dimension, Array, Dimension) {
                    (i, x, 1)
                }
            ),
        )
        .unwrap();
        let helper: syn::ItemFn = syn::parse2(output).unwrap();

        let core = quote!(kernels::__private::core);
        let array = quote!(#core::ProjectedValue<#core::ArrayType, #core::Tracer<__KernelContext>>);
        let dimension = quote!(#core::ProjectedValue<#core::DimensionType, #core::Tracer<__KernelContext>>);
        let inputs: Punctuated<syn::FnArg, syn::Token![,]> = parse_quote!(i: &#dimension, x: &#array);
        assert_eq!(helper.sig.inputs, inputs);
        assert_eq!(
            helper.sig.output,
            parse_quote!(-> ::core::result::Result<(#dimension, #array, #dimension), #core::ProgramError>),
        );

        let Some(syn::Stmt::Expr(result, None)) = helper.block.stmts.last() else { panic!("expected a result") };
        let [i, x, one] = [scoped(quote!(i.clone())), scoped(quote!(x.clone())), scoped_dimension(1)];
        assert_eq!(
            result,
            &parse_quote! {
                ::core::result::Result::Ok((
                    kernels::__private::kernel_dimension_input(&__kernel_context, #i)?,
                    kernels::__private::kernel_input(&__kernel_context, #x)?,
                    kernels::__private::kernel_dimension_input(&__kernel_context, #one)?
                ))
            },
        );
    }

    #[test]
    fn test_kernel_code_generator_generate_inline_extension() {
        let output = KernelCodeGenerator::generate(
            quote!(inline, extension = super::Family, crate = "self::alias"),
            quote! {
                #[inline]
                pub(crate) fn product<T: super::ArrayElement>(x: &Array, y: &Array) -> Array {
                    self::multiply::<T>(x, y)
                }
            },
        )
        .unwrap();
        let helper: syn::ItemFn = syn::parse2(output).unwrap();
        assert_eq!(helper.vis, parse_quote!(pub(crate)));
        assert_eq!(helper.attrs[0], parse_quote!(#[inline]));
        let core = quote!(self::alias::__private::core);
        let array = quote!(#core::ProjectedValue<#core::ArrayType, #core::Tracer<__KernelContext>>);
        let signature: syn::Signature = parse_quote!(
            fn product<T: super::ArrayElement, __KernelContext>(x: &#array, y: &#array)
                -> ::core::result::Result<#array, #core::ProgramError>
            where
                __KernelContext: #core::StagingContext<
                    Type = #core::ArrayIrType,
                    Constant = #core::ArrayIrValue<#core::Array>,
                    Operation = self::alias::KernelOperation<super::Family>,
                > + #core::NamedAxes + #core::CapturePlacementContext,
        );
        assert_eq!(helper.sig, signature);
    }

    #[test]
    fn test_kernel_code_generator_generate_inline_context_import() {
        let imports = |body: TokenStream| {
            let output = KernelCodeGenerator::generate(
                quote!(inline, crate = "kernels"),
                quote!(fn transform(x: &Array) -> Array { #body }),
            )
            .unwrap();
            let helper: syn::ItemFn = syn::parse2(output).unwrap();
            helper
                .block
                .stmts
                .into_iter()
                .filter_map(|statement| match statement {
                    syn::Stmt::Item(syn::Item::Use(import)) => Some(import),
                    _ => None,
                })
                .collect::<Vec<_>>()
        };

        assert!(imports(quote!(x.exp())).is_empty());
        assert!(imports(quote!(for i in 0..2 {} x)).is_empty());
        assert!(imports(quote!(#[unroll] for i in 0..2 { x.exp(); } x)).is_empty());
        assert!(imports(quote!(#[specialize] if true { x.exp(); } x)).is_empty());

        let expected: [syn::ItemUse; 1] = [parse_quote!(
            use kernels::__private::core::Context as _;
        )];
        assert_eq!(imports(quote!(if x > 0 { x } else { -x })), expected);
        assert_eq!(imports(quote!(#[bound(2)] while x > 0 {} x)), expected);
        assert_eq!(imports(quote!(for i in 0..2 { if i != 1 { x.exp(); } } x)), expected);
    }

    #[test]
    fn test_kernel_code_generator_generate_inline_invalid_results() {
        for result in [quote!(()), quote!((Array,)), quote!(&Array), quote!((Array, usize)), quote!(Array<f32>)] {
            let error = KernelCodeGenerator::generate(quote!(inline), quote!(fn invalid(x: &Array) -> #result { x }))
                .unwrap_err();
            assert_eq!(
                error.to_string(),
                "inline kernel functions must return `Array`, `Dimension` or a flat tuple of them",
            );
        }

        for (result, value, message) in [
            (quote!(Array), quote!(i), "inline kernel results declared as `Array` must be arrays"),
            (quote!(Dimension), quote!(scratch::<i32>([])), "expected a kernel dimension"),
            (quote!(Dimension), quote!(i.shape()[0]), "unknown shape metadata input"),
        ] {
            let function = quote!(fn invalid(i: &Dimension) -> #result { #value });
            assert_eq!(KernelCodeGenerator::generate(quote!(inline), function).unwrap_err().to_string(), message);
        }
    }
}
