//! Validation and element type selection for kernels specialized by static sizes and array element types.
//! The callable forwards the parameters in declaration order. The definition alone uses the rebased trait paths.

use proc_macro2::TokenStream;
use quote::quote;
use syn::ext::IdentExt;
use syn::visit_mut::VisitMut;

use crate::helpers::idents::{IdentHelpers, same_name};

use super::{ELEMENT_TYPES, EXTENSION_ARGUMENT, KernelParser, Parameter, identifier, is_reserved, scalar_type_name};

/// A caller's explicit choice to infer the generated arguments of one inline helper.
pub(super) struct InlineHelper {
    /// Complete path to the function, rebased with the body when generating a definition module.
    path: syn::Path,

    /// A helper with a fixed operation family has only the context left to infer.
    extension: bool,
}

impl InlineHelper {
    /// Parses `inline_helpers(scale, math::shift, extension(product))`. The paths refer to the names visible at the
    /// call site, so a renamed import needs no information about its original declaration.
    pub(super) fn parse(meta: &syn::meta::ParseNestedMeta<'_>) -> syn::Result<Vec<Self>> {
        let mut helpers = Vec::<Self>::new();

        let mut add = |path: syn::Path, extension| {
            if helpers.iter().any(|helper| helper.matches(&path)) {
                return Err(syn::Error::new_spanned(path, "duplicate kernel inline helper path"));
            }
            if let Some(segment) = path.segments.iter().find(|segment| is_reserved(&segment.ident)) {
                return Err(syn::Error::new_spanned(
                    &segment.ident,
                    "kernel inline helper paths cannot use reserved `__kernel_` names",
                ));
            }
            helpers.push(Self { path, extension });
            Ok(())
        };

        meta.parse_nested_meta(|helper| {
            if helper.path == EXTENSION_ARGUMENT && helper.input.peek(syn::token::Paren) {
                helper.parse_nested_meta(|typed| add(typed.path, true))
            } else {
                add(helper.path, false)
            }
        })?;

        Ok(helpers)
    }

    /// Whether the helper fixes its operation family, leaving only the context for Rust to infer.
    pub(super) fn has_fixed_extension(&self) -> bool {
        self.extension
    }

    /// Applies the same path adjustments as the calls in the generated definition module.
    pub(super) fn rebase_path(&mut self, paths: &mut impl VisitMut) {
        paths.visit_path_mut(&mut self.path);
    }

    /// Compares complete paths, ignoring raw identifier escapes and the generic arguments of the final segment.
    pub(super) fn matches(&self, path: &syn::Path) -> bool {
        self.path.leading_colon.is_some() == path.leading_colon.is_some()
            && self.path.segments.len() == path.segments.len()
            && self.path.segments.iter().zip(&path.segments).enumerate().all(|(index, (expected, actual))| {
                (actual.arguments.is_none() || index + 1 == path.segments.len())
                    && same_name(&expected.ident, &actual.ident)
            })
    }
}

impl KernelParser {
    /// Accepts `const BLOCK: usize` and element types with one `ArrayElement` bound, either inline or in a
    /// `where` clause. Rust resolves the trait paths and checks the concrete arguments of a specialization.
    pub(super) fn validate_generics<'a>(
        &mut self,
        signature: &syn::Signature,
        parameters: impl Clone + Iterator<Item = &'a syn::Ident>,
    ) {
        let generics = &signature.generics;
        let mut names = Vec::new();
        let mut elements = Vec::new();
        for parameter in &generics.params {
            let (name, attributes) = match parameter {
                syn::GenericParam::Lifetime(lifetime) => {
                    self.add_error(lifetime, "kernel functions cannot declare lifetime parameters");
                    continue;
                }
                syn::GenericParam::Type(element) => {
                    if let Some((_, default)) = &element.default {
                        self.add_error(default, "kernel type parameters cannot have defaults");
                    }

                    if !element.bounds.is_empty() && !is_element_bound(&element.bounds) {
                        self.add_error(&element.bounds, "kernel type parameters require a single `ArrayElement` bound");
                    }

                    elements.push((&element.ident, !element.bounds.is_empty()));
                    (&element.ident, &element.attrs)
                }
                syn::GenericParam::Const(size) => {
                    if let Some((_, default)) = &size.default {
                        self.add_error(default, "kernel const parameters cannot have defaults");
                    }

                    if scalar_type_name(&size.ty).is_none_or(|name| name != "usize") {
                        self.add_error(&size.ty, "kernel const parameters must have type `usize`");
                    }

                    (&size.ident, &size.attrs)
                }
            };

            if let Some(attribute) = attributes.first() {
                self.add_error(attribute, "kernel generic parameter attributes are unsupported");
            }

            let name = name.unraw();
            if is_reserved(&name) || name == "__KernelValue" {
                self.add_error(&name, "kernel generic parameters cannot use `__KernelValue` or the `__kernel_` prefix");
            } else if self.inline && (name == "__KernelContext" || name == "__KernelExtension") {
                self.add_error(&name, "inline kernel generic parameters cannot shadow the generated context or family");
            } else if same_name(&name, &signature.ident) || name == "definition" {
                self.add_error(
                    &name,
                    "kernel generic parameters cannot shadow the kernel or its `definition` function",
                );
            } else if is_data_type(&name)
                || ELEMENT_TYPES.iter().any(|(_, scalar, _)| name == scalar)
                || matches!(name.to_string().as_str(), "Array" | "ArrayElement" | "Complex" | "usize")
            {
                self.add_error(&name, "kernel generic parameters cannot shadow built-in types");
            } else if names.contains(&name) {
                self.add_error(&name, "kernel generic parameter names must be unique");
            } else if parameters.clone().any(|parameter| same_name(parameter, &name))
                || self.grid.iter().flatten().any(|axis| same_name(&axis.name, &name))
            {
                self.add_error(&name, "kernel generic parameters cannot shadow kernel parameters or grid axes");
            }

            names.push(name);
        }

        for predicate in generics.where_clause.iter().flat_map(|clause| &clause.predicates) {
            if let syn::WherePredicate::Type(predicate) = predicate
                && predicate.lifetimes.is_none()
                && predicate.attrs.is_empty()
                && let Some(name) = predicate.bounded_ty.ident()
                && let Some((_, bounded)) = elements.iter_mut().find(|(element, _)| same_name(element, name))
            {
                if *bounded || !is_element_bound(&predicate.bounds) {
                    self.add_error(predicate, "kernel type parameters require a single `ArrayElement` bound");
                }

                *bounded = true;
            } else {
                self.add_error(predicate, "kernel `where` clauses may only bound declared element type parameters");
            }
        }

        for (name, bounded) in elements {
            if !bounded {
                self.add_error(name, "kernel type parameters require a single `ArrayElement` bound");
            }
        }
    }
}

impl Parameter {
    /// Resolves the element data type for argument validation and output construction.
    pub(super) fn generate_data_type(&self, core: &TokenStream) -> TokenStream {
        let name = &self.data_type;
        if self.generic_element {
            quote!(<#name as #core::ArrayElement>::data_type())
        } else {
            quote!(#core::DataType::#name)
        }
    }
}

/// Returns the identifier in `data_type = ...` and whether it names a type parameter.
pub(super) fn parse_data_type(expression: &syn::Expr, generics: &syn::Generics) -> syn::Result<(syn::Ident, bool)> {
    if let Some(name) = identifier(expression) {
        if is_data_type(&name.unraw()) {
            return Ok((name.unraw(), false));
        }

        if generics.type_params().any(|element| same_name(&element.ident, &name)) {
            return Ok((name, true));
        }
    }

    Err(syn::Error::new_spanned(
        expression,
        "kernel data types must be `DataType` variants or declared element type parameters",
    ))
}

/// Recognizes the scalar table, complex numbers and types without ordinary scalar representations.
fn is_data_type(name: &syn::Ident) -> bool {
    ELEMENT_TYPES.iter().any(|(variant, _, _)| name == variant)
        || matches!(name.to_string().as_str(), "C64" | "C128" | "Token" | "Zero")
}

/// Recognizes an unmodified, possibly qualified `ArrayElement` bound.
fn is_element_bound(bounds: &syn::punctuated::Punctuated<syn::TypeParamBound, syn::Token![+]>) -> bool {
    let Some(syn::TypeParamBound::Trait(bound)) = bounds.first() else { return false };
    bounds.len() == 1
        && bound.lifetimes.is_none()
        && bound.maybe.is_none()
        && bound.modifiers.require_empty().is_ok()
        && bound.path.segments.iter().all(|segment| segment.arguments.is_none())
        && bound.path.segments.last().is_some_and(|segment| segment.ident == "ArrayElement")
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;
    use syn::parse_quote;

    use crate::helpers::tokens::TokensHelpers;
    use crate::kernels::KernelCodeGenerator;

    use super::*;

    /// Returns the ordered generic diagnostics independently of the body and parameter annotations.
    fn errors(signature: syn::Signature) -> Vec<String> {
        let mut parser = KernelParser::new(quote!());
        parser.validate_generics(&signature, std::iter::empty());
        parser.errors.into_iter().map(|error| error.to_string()).collect()
    }

    #[test]
    fn test_inline_helper_parse() {
        let parser = KernelParser::new(quote!(inline_helpers(scale, math::shift, extension(self::first, second))));
        assert!(parser.errors.is_empty());
        let paths = parser.inline_helpers.iter().map(|helper| helper.path.to_compact_string()).collect::<Vec<_>>();
        assert_eq!(paths, ["scale", "math::shift", "self::first", "second"]);
        let fixed = parser.inline_helpers.iter().map(InlineHelper::has_fixed_extension).collect::<Vec<_>>();
        assert_eq!(fixed, [false, false, true, true]);

        let repeated = KernelParser::new(quote!(inline_helpers(scale, extension(r#scale))));
        assert_eq!(repeated.errors[0].to_string(), "duplicate kernel inline helper path");
        let reserved = KernelParser::new(quote!(inline_helpers(math::r#__kernel_scale)));
        assert_eq!(reserved.errors[0].to_string(), "kernel inline helper paths cannot use reserved `__kernel_` names");
    }

    #[test]
    fn test_inline_helper_matches() {
        let helper = InlineHelper { path: parse_quote!(math::scale), extension: false };
        assert!(helper.matches(&parse_quote!(math::scale::<f32, 4>)));
        assert!(helper.matches(&parse_quote!(r#math::r#scale)));
        assert!(!helper.matches(&parse_quote!(scale)));
        assert!(!helper.matches(&parse_quote!(::math::scale)));
        assert!(!helper.matches(&parse_quote!(self::math::scale)));
        assert!(!helper.matches(&parse_quote!(other::scale)));
        assert!(!helper.matches(&parse_quote!(math::<f32>::scale::<4>)));
    }

    #[test]
    fn test_kernel_parser_validate_generics() {
        assert!(errors(parse_quote!(fn valid())).is_empty());
        assert!(errors(parse_quote!(fn valid<const WIDTH: ::core::primitive::usize>())).is_empty());
        assert!(
            errors(parse_quote!(
                fn valid<T: self::ArrayElement, const BLOCK: usize, U>() where U: super::types::ArrayElement
            ))
            .is_empty(),
        );
        assert_eq!(
            errors(parse_quote!(fn invalid<'a, T = f32, const BLOCK: u32 = 1>())),
            [
                "kernel functions cannot declare lifetime parameters",
                "kernel type parameters cannot have defaults",
                "kernel const parameters cannot have defaults",
                "kernel const parameters must have type `usize`",
                "kernel type parameters require a single `ArrayElement` bound",
            ],
        );
        assert_eq!(
            errors(parse_quote!(fn invalid<#[cfg(any())] T: ArrayElement>())),
            ["kernel generic parameter attributes are unsupported"],
        );
    }

    #[test]
    fn test_kernel_parser_validate_generics_bounds() {
        for signature in [
            parse_quote!(fn invalid<T>()),
            parse_quote!(fn invalid<T: Clone>()),
            parse_quote!(fn invalid<T: ?ArrayElement>()),
            parse_quote!(fn invalid<T: ArrayElement<f32>>()),
            parse_quote!(fn invalid<T: ArrayElement + Clone>()),
            parse_quote!(fn invalid<T>() where T: Clone),
            parse_quote!(fn invalid<T: ArrayElement>() where T: ArrayElement),
        ] {
            assert_eq!(errors(signature), ["kernel type parameters require a single `ArrayElement` bound"]);
        }
        for signature in [
            parse_quote!(fn invalid() where Array: Clone),
            parse_quote!(fn invalid<const N: usize>() where N: ArrayElement),
            parse_quote!(fn invalid<T: ArrayElement>() where T::Item: ArrayElement),
        ] {
            assert_eq!(errors(signature), ["kernel `where` clauses may only bound declared element type parameters"],);
        }
    }

    #[test]
    fn test_kernel_parser_validate_generics_names() {
        for signature in [
            parse_quote!(fn invalid<__KernelValue: ArrayElement>()),
            parse_quote!(fn invalid<const r#__kernel_context: usize>()),
        ] {
            assert_eq!(
                errors(signature),
                ["kernel generic parameters cannot use `__KernelValue` or the `__kernel_` prefix"],
            );
        }
        for signature in
            [parse_quote!(fn invalid<invalid: ArrayElement>()), parse_quote!(fn invalid<const definition: usize>())]
        {
            assert_eq!(
                errors(signature),
                ["kernel generic parameters cannot shadow the kernel or its `definition` function"]
            );
        }
        for signature in [
            parse_quote!(fn invalid<F32: ArrayElement>()),
            parse_quote!(fn invalid<r#bf16: ArrayElement>()),
            parse_quote!(fn invalid<Complex: ArrayElement>()),
            parse_quote!(fn invalid<Array: ArrayElement>()),
            parse_quote!(fn invalid<const usize: usize>()),
        ] {
            assert_eq!(errors(signature), ["kernel generic parameters cannot shadow built-in types"]);
        }
        assert_eq!(
            errors(parse_quote!(fn invalid<T: ArrayElement, const r#T: usize>())),
            ["kernel generic parameter names must be unique"],
        );
        let function = parse_quote! {
            fn invalid<const output: usize, const i: usize>(
                #[output(data_type = I32, shape = [2])] output: &mut Array,
            ) {}
        };
        let error = KernelParser::new(quote!(grid(i = 2))).extract_code_generator(&function).err().unwrap();
        assert_eq!(
            error.into_iter().map(|error| error.to_string()).collect::<Vec<_>>(),
            ["kernel generic parameters cannot shadow kernel parameters or grid axes"; 2],
        );
    }

    #[test]
    fn test_parameter_generate_data_type() {
        let function = parse_quote! {
            fn cast<T: ArrayElement>(
                #[input(data_type = T, rank = 1)] input: &Array,
                #[output(data_type = F32, shape = [2])] output: &mut Array,
            ) {}
        };
        let generator = KernelParser::new(quote!(crate = "alias")).extract_code_generator(&function).unwrap();
        let core = &generator.core;
        let input = &generator.parameters[0];
        let output = &generator.parameters[1];
        assert_eq!(
            input.generate_data_type(core).to_string(),
            quote!(<T as alias::__private::core::ArrayElement>::data_type()).to_string(),
        );
        assert_eq!(output.generate_data_type(core).to_compact_string(), "alias::__private::core::DataType::F32");
        assert_eq!(input.element_type(core).unwrap().to_compact_string(), "T");
        assert!(!input.is_primitive_element());
    }

    #[test]
    fn test_parse_data_type() {
        let signature: syn::Signature = parse_quote!(fn kernel<T: ArrayElement, const N: usize>());
        let parse = |expression| parse_data_type(&expression, &signature.generics);
        assert_eq!(parse(parse_quote!(T)).unwrap(), (parse_quote!(T), true));
        assert_eq!(parse(parse_quote!(r#T)).unwrap(), (parse_quote!(r#T), true));
        for name in ELEMENT_TYPES.iter().map(|(name, _, _)| *name).chain(["C64", "C128", "Zero", "Token"]) {
            let identifier: syn::Ident = syn::parse_str(name).unwrap();
            assert_eq!(parse(parse_quote!(#identifier)).unwrap(), (identifier, false));
        }
        for expression in [parse_quote!(N), parse_quote!(U), parse_quote!(f32), parse_quote!(types::T)] {
            assert_eq!(
                parse(expression).unwrap_err().to_string(),
                "kernel data types must be `DataType` variants or declared element type parameters",
            );
        }
    }

    #[test]
    fn test_kernel_code_generator_generate_specialization() {
        let output = KernelCodeGenerator::generate(
            quote!(crate = "alias"),
            quote! {
                fn convert<T: self::ArrayElement, const N: usize, U>(
                    #[input(data_type = T, rank = 1)] input: &Array,
                    #[output(data_type = U, shape = [N])] output: &mut Array,
                ) where U: super::ArrayElement {
                    output.store(input.load() as U);
                }
            },
        )
        .unwrap();
        let file = syn::parse2::<syn::File>(output).unwrap();
        let [syn::Item::Fn(callable), syn::Item::Mod(module)] = file.items.as_slice() else { panic!() };
        let signature: syn::Signature = parse_quote!(
            fn convert<T: self::ArrayElement, const N: usize, U, __KernelValue: alias::KernelCall>(
                input: &__KernelValue
            )
                -> ::core::result::Result<__KernelValue, alias::__private::core::ProgramError>
            where U: super::ArrayElement
        );
        assert_eq!(callable.sig, signature);
        let statement: syn::Stmt = parse_quote! {
            let __kernel_definition = convert::definition::<T, N, U>(&__kernel_input_type)
                .map_err(alias::__private::core::ProgramError::custom)?;
        };
        assert_eq!(callable.block.stmts[1], statement);

        let (_, items) = module.content.as_ref().unwrap();
        let syn::Item::Fn(definition) = items.last().unwrap() else { panic!() };
        let signature: syn::Signature = parse_quote!(
            fn definition<T: super::ArrayElement, const N: usize, U>(input: &alias::__private::core::ArrayType)
                -> ::core::result::Result<alias::KernelDefinition, alias::KernelError>
            where U: super::super::ArrayElement
        );
        assert_eq!(definition.sig, signature);
    }
}
