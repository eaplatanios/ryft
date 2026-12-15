//! Inline kernels use the body language of an ordinary kernel but stage directly into a caller's trace. Only projected
//! arrays cross this boundary. The first input supplies the active context, including inside a nested region.
//! Helpers that use operations from a specific family can require that family without fixing the context.

use proc_macro2::TokenStream;
use quote::quote;

use crate::helpers::idents::same_name;
use crate::kernels::{Binding, KernelCodeGenerator, KernelParser, Scope, ValueKind, unparen, unparen_type};

impl KernelParser {
    /// Checks the array-only signature and collects the bindings. No launch metadata is involved, and all paths stay
    /// relative to the containing module because an inline helper generates just one function.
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

        if signature.inputs.is_empty() {
            self.add_error(&signature.ident, "inline kernel functions require at least one `&Array` input");
        }

        let mut inputs = Vec::new();
        for argument in &signature.inputs {
            let syn::FnArg::Typed(argument) = argument else {
                self.add_error(argument, "kernel functions cannot take `self`");
                continue;
            };

            if let Some(attribute) = argument.attrs.first() {
                self.add_error(attribute, "inline kernel inputs do not accept annotations");
                continue;
            }

            match Self::extract_array_binding(argument, true) {
                Ok((name, _)) => {
                    if inputs.iter().any(|input| same_name(input, name)) {
                        self.add_error(name, "kernel parameter names must be unique");
                    }
                    inputs.push(name.clone());
                }
                Err(error) => self.errors.push(error),
            }
        }

        self.validate_generics(signature, inputs.iter());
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
    /// Generates a fallible helper with the same projected array arguments as an ordinary Rust helper. The helper
    /// infers the caller's `KernelExtension` family unless `extension = E` fixes it. It checks inputs even for direct
    /// calls from Rust and keeps their metadata available to nested shape expressions.
    pub(super) fn generate_inline(&self, function: &syn::ItemFn, inputs: &[syn::Ident]) -> syn::Result<TokenStream> {
        let Self { kernels, core, .. } = self;
        let name = &function.sig.ident;
        let visibility = &function.vis;
        let attributes = &function.attrs;
        let first = &inputs[0];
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

        let syn::ReturnType::Type(_, output) = &function.sig.output else {
            return Err(syn::Error::new_spanned(name, "inline kernel functions require an array result"));
        };

        let Some((syn::Stmt::Expr(tail, None), statements)) = function.block.stmts.split_last() else {
            return Err(syn::Error::new_spanned(
                &function.block,
                "inline kernel functions require a trailing expression",
            ));
        };

        let mut scope = Scope::new(inputs.iter().map(|name| Binding::local(name.clone(), false)).collect());
        let body = self.generate_statements(statements, &mut scope)?;
        let result = |expression: &syn::Expr| -> syn::Result<TokenStream> {
            let value = self.generate_value(expression, &scope)?;
            if value.kind != ValueKind::Other {
                return Err(syn::Error::new_spanned(expression, "inline kernel results must be arrays"));
            }
            Ok(quote!(#kernels::__private::kernel_input(&__kernel_context, #value)?))
        };

        let (result_type, value) = match unparen_type(output) {
            syn::Type::Tuple(types) if types.elems.len() >= 2 && types.elems.iter().all(KernelParser::is_array) => {
                let syn::Expr::Tuple(tuple) = unparen(tail) else {
                    return Err(syn::Error::new_spanned(tail, "expected a tuple of inline kernel results"));
                };

                if tuple.elems.len() != types.elems.len() {
                    return Err(syn::Error::new_spanned(
                        tuple,
                        "inline kernel result count does not match the signature",
                    ));
                }

                let types = types.elems.iter().map(|_| &array);
                let values = tuple.elems.iter().map(result).collect::<syn::Result<Vec<_>>>()?;

                (quote!((#(#types),*)), quote!((#(#values),*)))
            }
            element if KernelParser::is_array(element) => (array.clone(), result(tail)?),
            _ => {
                return Err(syn::Error::new_spanned(
                    output,
                    "inline kernel functions must return `Array` or a flat tuple of arrays",
                ));
            }
        };

        let metadata = self.generate_metadata_bindings(&scope);
        let context_import = scope.context_import(core);

        // Array arithmetic aligns manual variation using named axes, and staged branches need capture placement even
        // inside a nested region. Both capabilities are available on a kernel's outer and nested contexts.
        Ok(quote! {
            #(#attributes)*
            #[allow(clippy::cloned_ref_to_slice_refs, clippy::needless_question_mark)]
            #visibility fn #name<#(#parameters,)* __KernelContext #family_parameter>(#(#inputs: &#array),*)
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
                    let #inputs = #kernels::__private::kernel_output(&__kernel_context, #inputs.clone())?;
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

    use super::*;

    #[test]
    fn test_kernel_parser_extract_inline() {
        let function = parse_quote! {
            fn shift<T: ArrayElement, const WIDTH: usize>(x: &Array, y: &self::Array) -> Array {
                x + y + scalar::<T>(WIDTH)
            }
        };
        let generator = KernelParser::new(quote!(inline)).extract_inline(&function).unwrap();
        assert_eq!(generator.inline, Some(vec![parse_quote!(x), parse_quote!(y)]));
        assert_eq!(generator.generics, function.sig.generics);
        assert!(generator.parameters.is_empty());
        assert!(generator.grid.is_none());
        assert!(generator.extension.is_none());
        assert!(generator.requirement.is_none());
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
            assert_eq!(error.to_string(), "inline kernel functions must return `Array` or a flat tuple of arrays");
        }
    }
}
