//! Ordinary Rust functions invoked while tracing a kernel. The call site determines how to check the results.
//! Rust resolves the function and checks its signature without the macro having to inspect its definition.

use proc_macro2::{Span, TokenStream};
use quote::{format_ident, quote, quote_spanned};
use syn::spanned::Spanned;

use crate::helpers::idents::same_name;
use crate::kernels::views::is_view;

use super::{
    Access, Binding, Boundary, GeneratedValue, KernelCodeGenerator, Scope, ValueKind, identifier, is_reserved, unparen,
};

/// Result contract imposed by the surrounding kernel syntax.
pub(super) enum CallResults {
    /// Validate and discard either unit or one staged value.
    Statement,

    /// Use one array or dimension as a staged expression.
    Single,

    /// Check every tuple member, including discarded ones. Each flag marks a target declared as a dimension.
    Tuple(Vec<bool>),
}

impl KernelCodeGenerator {
    /// Generates a call that introduces fresh bindings. Collect the names before extending the scope so the initializer
    /// sees only the bindings that precede the declaration.
    pub(super) fn generate_tuple_local(
        &self,
        tuple: &syn::PatTuple,
        value: &syn::Expr,
        scope: &mut Scope,
    ) -> syn::Result<TokenStream> {
        let mut bindings = Vec::<Binding>::new();
        for pattern in &tuple.elems {
            let pattern = match pattern {
                syn::Pat::Wild(_) => continue,
                syn::Pat::Ident(pattern) => pattern,
                _ => return Err(syn::Error::new_spanned(pattern, "kernel tuple bindings require names or `_`")),
            };
            let name = scope.validate_new_name(pattern, "locals", true)?;
            if bindings.iter().any(|binding| same_name(&binding.name, name)) {
                return Err(syn::Error::new_spanned(name, format!("duplicate kernel tuple binding `{name}`")));
            }
            bindings.push(Binding::local(name.clone(), pattern.mutability.is_some()));
        }

        let result = self.generate_tuple(tuple.span(), vec![false; tuple.elems.len()], value, scope)?;
        scope.bindings.extend(bindings);

        Ok(quote!(let #tuple = #result;))
    }

    /// Generates a simultaneous update of mutable locals and records which results must return from a staged region.
    pub(super) fn generate_tuple_assignment(
        &self,
        tuple: &syn::ExprTuple,
        value: &syn::Expr,
        scope: &mut Scope,
    ) -> syn::Result<TokenStream> {
        let mut indices = Vec::new();
        let mut dimensions = vec![false; tuple.elems.len()];
        for (position, target) in tuple.elems.iter().enumerate() {
            if matches!(unparen(target), syn::Expr::Infer(_)) {
                continue;
            }

            let index = scope.assignment_index(target)?;
            if indices.contains(&index) {
                return Err(syn::Error::new_spanned(target, "duplicate kernel tuple assignment target"));
            }

            dimensions[position] = scope.bindings[index].declared_dimension;
            indices.push(index);
        }

        let result = self.generate_tuple(tuple.span(), dimensions, value, scope)?;
        for index in indices {
            let binding = &mut scope.bindings[index];
            binding.assigned = true;
            if !binding.declared_dimension {
                binding.kind = ValueKind::ArrayOrDimension;
            }
        }

        Ok(quote!(#tuple = #result;))
    }

    /// Generates the right-hand side of a tuple binding or assignment under the call's source location.
    fn generate_tuple(
        &self,
        target: Span,
        dimensions: Vec<bool>,
        value: &syn::Expr,
        scope: &Scope,
    ) -> syn::Result<TokenStream> {
        if dimensions.len() < 2 {
            return Err(syn::Error::new(target, "kernel tuples require at least two results"));
        }

        let syn::Expr::Call(call) = unparen(value) else {
            return Err(syn::Error::new_spanned(value, "kernel tuple results require a function call"));
        };

        let result = self.generate_call(call, scope, CallResults::Tuple(dimensions))?;
        Ok(self.generate_scoped_value(value.span(), result.tokens, scope))
    }

    /// Supplies inferred arguments only for a path listed by this caller with explicit author arguments.
    /// Ordinary Rust helpers and calls without a turbofish go through Rust's usual inference unchanged.
    fn inline_helper_path(&self, path: &syn::Path) -> Option<syn::Path> {
        let helper = self.inline_helpers.iter().find(|helper| helper.matches(path))?;
        let mut path = path.clone();
        let last = path.segments.last_mut()?;
        let syn::PathArguments::AngleBracketed(arguments) = &mut last.arguments else { return None };
        let span = arguments.args.last()?.span();
        arguments.args.push(syn::parse_quote_spanned!(span=> _));
        if !helper.has_fixed_extension() {
            arguments.args.push(syn::parse_quote_spanned!(span=> _));
        }
        Some(path)
    }

    /// Calls a Rust function once with borrowed projected arrays and dimensions. Evaluate the arguments in order, then
    /// check every result before destructuring it, even when the caller discards the whole call or an individual tuple
    /// member. A checked result is an array or dimension, but the macro cannot see which one the function returns.
    pub(super) fn generate_function(
        &self,
        path: &syn::Path,
        call: &syn::ExprCall,
        scope: &Scope,
        results: CallResults,
    ) -> syn::Result<GeneratedValue> {
        if let Some(segment) = path.segments.iter().find(|segment| is_reserved(&segment.ident)) {
            return Err(syn::Error::new_spanned(&segment.ident, "kernel bodies cannot use reserved `__kernel_` names"));
        }

        let specialized = self.inline_helper_path(path);
        let path = specialized.as_ref().unwrap_or(path);
        let bare = path.segments.first().filter(|_| path.leading_colon.is_none() && path.segments.len() == 1);
        let function = if let Some(segment) = bare {
            let name = &segment.ident;
            if scope.contains(name) {
                return Err(syn::Error::new_spanned(
                    name,
                    format!("kernel binding `{name}` hides the function, use `self::{name}` to call it"),
                ));
            }

            if self.shadows_parent_item(name, Some(scope)) { quote!(super::#path) } else { quote!(#path) }
        } else {
            quote!(#path)
        };

        let core = &self.core;
        let kernels = &self.kernels;
        let mut arguments = Vec::new();
        let mut references = Vec::new();
        let mut inputs = TokenStream::new();
        for (index, argument) in call.args.iter().enumerate() {
            // A qualified constant selects a policy while tracing. Bare names still refer to staged bindings.
            if let syn::Expr::Path(option) = unparen(argument)
                && option.path.segments.len() > 1
            {
                let option = self.generate_option_path(option, scope)?;
                arguments.push(quote_spanned!(argument.span()=> const { #option }));
                continue;
            }

            let name = format_ident!("__kernel_input_{index}", span = argument.span());
            if let syn::Expr::Reference(reference) = unparen(argument) {
                let mutability = reference.mutability;
                let handle = self.generate_borrow(reference, scope)?;
                inputs.extend(quote!(let #mutability #name = #handle;));
                arguments.push(quote!(&#mutability #name));
                references.push(name);
                continue;
            }

            if let syn::Expr::Array(array) = unparen(argument) {
                // A literal with a borrow groups handles for the helper. Keep every handle in the call's alias check.
                if array.elems.iter().any(|element| matches!(unparen(element), syn::Expr::Reference(_))) {
                    let start = references.len();
                    for (position, element) in array.elems.iter().enumerate() {
                        let reference = match unparen(element) {
                            syn::Expr::Reference(reference) if reference.mutability.is_none() => reference,
                            _ => {
                                return Err(syn::Error::new_spanned(
                                    element,
                                    "kernel helper reference arrays require shared borrows such as `&input`",
                                ));
                            }
                        };
                        let name = format_ident!("__kernel_input_{index}_{position}", span = element.span());
                        let handle = self.generate_borrow(reference, scope)?;
                        inputs.extend(quote!(let #name = #handle;));
                        references.push(name);
                    }

                    let elements = &references[start..];
                    arguments.push(quote_spanned!(argument.span()=> [#(&#elements),*]));
                    continue;
                }

                if let Some(segment) = bare {
                    let name = &segment.ident;
                    return Err(syn::Error::new_spanned(name, format!("unknown kernel constructor `{name}`")));
                }
                return Err(syn::Error::new_spanned(argument, "kernel functions require staged values as arguments"));
            }

            if is_view(argument)
                || identifier(argument).is_some_and(|name| scope.tile(&name).is_some() || scope.view(&name).is_some())
            {
                return Err(syn::Error::new_spanned(
                    argument,
                    "kernel helper arguments must borrow views explicitly, as in `&view`",
                ));
            }

            let value = self.generate_value(argument, scope)?;
            let projection = match value.kind {
                ValueKind::Dimension => quote!(kernel_dimension_input),
                ValueKind::ArrayOrDimension | ValueKind::Unknown => quote!(kernel_input),
                kind => return Err(self.invalid_function_argument(argument, kind)),
            };

            inputs.extend(quote!(let #name = #kernels::__private::#projection(&__kernel_context, #value)?;));
            arguments.push(quote_spanned!(argument.span()=> &#name));
        }

        if inputs.is_empty() {
            return Err(syn::Error::new_spanned(path, "kernel functions require at least one staged argument"));
        }

        if references.len() > 1 {
            inputs.extend(quote!(#kernels::__private::KernelReference::validate_aliases(&[#(&#references),*])?;));
        }

        let invocation = quote_spanned!(call.span()=> #function(#(#arguments),*));

        // Bind each result at the call so Rust points to the helper when its return type is incompatible.
        let result = format_ident!("__kernel_output_0", span = call.span());
        let (unpack, values) = match results {
            CallResults::Statement => (
                quote!(#result),
                quote!(#kernels::__private::KernelStatementResult::discard(#result, &__kernel_context)?),
            ),
            CallResults::Single => {
                (quote!(#result), quote!(#kernels::__private::kernel_output(&__kernel_context, #result)?))
            }
            CallResults::Tuple(dimensions) => {
                let names = (0..dimensions.len())
                    .map(|index| format_ident!("__kernel_output_{index}", span = call.span()))
                    .collect::<Vec<_>>();
                let unpack = quote_spanned!(call.span()=> (#(#names),*));
                let values = names.iter().zip(dimensions).map(|(name, dimension)| {
                    let value = quote!(#kernels::__private::kernel_output(&__kernel_context, #name)?);
                    if dimension {
                        quote!(#kernels::__private::kernel_dimension_input(&__kernel_context, #value)?.into_value())
                    } else {
                        value
                    }
                });
                (unpack, quote!((#(#values),*)))
            }
        };

        let tokens = quote!({
            #inputs
            let __kernel_result: ::core::result::Result<_, #core::ProgramError> = #invocation;
            let #unpack = __kernel_result?;
            #values
        });

        Ok(GeneratedValue { tokens, kind: ValueKind::ArrayOrDimension })
    }

    /// Captures a reference selection for the duration of one function call. Parameter and scratch indices occupy
    /// disjoint ranges. A reference with no known origin could lose its access policy or alias another argument.
    fn generate_borrow(&self, reference: &syn::ExprReference, scope: &Scope) -> syn::Result<TokenStream> {
        let kernels = &self.kernels;
        let writable = reference.mutability.is_some();
        let target = self.generate_reference_target(&reference.expr, scope)?;
        let (identity, boundary) = match target.kind {
            ValueKind::Parameter(index) => {
                let parameter = &self.parameters[index];
                if writable && !parameter.is_result() {
                    return Err(syn::Error::new_spanned(
                        reference,
                        format!("cannot mutably borrow kernel input `{}`", parameter.name),
                    ));
                }
                (index, parameter.boundary())
            }
            ValueKind::Scratch(index) => (self.parameters.len() + index, Boundary::InBounds),
            ValueKind::Token | ValueKind::Dimension | ValueKind::ArrayOrDimension | ValueKind::Unknown => {
                return Err(self.invalid_function_argument(&reference.expr, target.kind));
            }
        };

        let boundary = boundary.generate(kernels);
        let tiles = identifier(&reference.expr).and_then(|name| scope.tile(&name)).map(|view| view.generate_metadata());

        Ok(quote! {
            #kernels::__private::KernelReference::new(&__kernel_context, &(#target), #boundary, #writable)?
                .with_identity(#identity) #tiles
        })
    }

    /// Diagnoses an unborrowed reference or an argument that cannot be borrowed. Values of unknown origin
    /// may still be arrays, so only an explicit borrow rejects them before runtime projection.
    fn invalid_function_argument(&self, argument: &syn::Expr, kind: ValueKind) -> syn::Error {
        let message = match (kind, identifier(argument)) {
            (ValueKind::Parameter(index), name) => {
                let parameter = &self.parameters[index];
                let name = name.as_ref().unwrap_or(&parameter.name);
                if parameter.access == Access::Output {
                    format!("kernel helper argument is an output reference, borrow it with `&mut {name}`")
                } else {
                    let load = if parameter.boundary() == Boundary::Masked { "load_or(fill)" } else { "load()" };
                    format!("kernel helper argument is a reference, use `{name}.{load}` or borrow it with `&{name}`")
                }
            }
            (ValueKind::Scratch(_), Some(name)) => {
                format!("kernel helper argument is a scratch reference, borrow it with `&{name}` or `&mut {name}`")
            }
            (ValueKind::Scratch(_), None) => {
                "bind the scratch allocation and pass `&scratch` or `&mut scratch`".to_owned()
            }
            (ValueKind::Token, Some(token)) => {
                format!("a copy token is not a kernel helper argument, complete the copy with `{token}.wait()`")
            }
            (ValueKind::Token, None) => "complete the copy with `.wait()` before calling a helper".to_owned(),
            (ValueKind::Dimension | ValueKind::ArrayOrDimension | ValueKind::Unknown, _) => {
                "kernel borrows require a parameter, scratch allocation, or view".to_owned()
            }
        };
        syn::Error::new_spanned(argument, message)
    }
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;
    use syn::parse_quote;

    use crate::kernels::KernelParser;
    use crate::kernels::tests::{generator, mapped_generator, mapped_scope, scope, scoped};

    use super::*;

    #[test]
    fn test_kernel_code_generator_generate_tuple_local() {
        let generator = generator();
        let mut scope = scope();
        let statement = parse_quote!(let (mut first, _, second) = pair(accumulator););
        generator.generate_statement(&statement, &mut scope).unwrap();
        assert!(scope.binding(&format_ident!("first")).unwrap().mutable);
        assert!(!scope.binding(&format_ident!("second")).unwrap().mutable);
        let error = |statement| generator.generate_statement(&statement, &mut scope.clone()).unwrap_err().to_string();
        assert_eq!(error(parse_quote!(let (x,) = pair(first);)), "kernel tuples require at least two results");
        assert_eq!(error(parse_quote!(let (a, _) = pair(a);)), "unknown kernel binding `a`");
        assert_eq!(error(parse_quote!(let (a, r#a) = pair(first);)), "duplicate kernel tuple binding `r#a`");
        assert_eq!(error(parse_quote!(let (_, x) = zeros::<i32>([]);)), "kernel `zeros` produces a single value");
    }

    #[test]
    fn test_kernel_code_generator_generate_tuple_assignment() {
        let generator = generator();
        let mut scope = scope().region();
        let statement = parse_quote!(let mut previous = accumulator;);
        generator.generate_statement(&statement, &mut scope).unwrap();
        let statement = parse_quote!((previous, _, accumulator) = rotate(accumulator, previous););
        let tokens = generator.generate_statement(&statement, &mut scope).unwrap().to_string();
        assert_eq!(tokens.matches("rotate").count(), 1);
        assert_eq!(tokens.matches(":: kernel_output (").count(), 3);
        assert!(scope.binding(&format_ident!("previous")).unwrap().assigned);
        assert!(scope.binding(&format_ident!("accumulator")).unwrap().assigned);
        let statement = parse_quote!((previous, r#previous) = pair(previous););
        assert_eq!(
            generator.generate_statement(&statement, &mut scope).unwrap_err().to_string(),
            "duplicate kernel tuple assignment target",
        );
    }

    #[test]
    fn test_kernel_code_generator_inline_helper_path() {
        let mut generator = generator();
        generator.inline_helpers =
            KernelParser::new(quote!(inline_helpers(scale, self::math::shift, extension(super::product))))
                .inline_helpers;
        let specialize = |path| generator.inline_helper_path(&path);
        assert_eq!(specialize(parse_quote!(scale::<f32, 4>)), Some(parse_quote!(scale::<f32, 4, _, _>)));
        assert_eq!(specialize(parse_quote!(self::math::shift::<N>)), Some(parse_quote!(self::math::shift::<N, _, _>)));
        assert_eq!(specialize(parse_quote!(super::product::<T>)), Some(parse_quote!(super::product::<T, _>)));
        assert_eq!(specialize(parse_quote!(scale)), None);
        assert_eq!(specialize(parse_quote!(self::scale::<i32, 2, _, _>)), None);
        assert_eq!(specialize(parse_quote!(math::shift::<N>)), None);
        assert_eq!(specialize(parse_quote!(ordinary::<V>)), None);

        generator.rebase_definition_paths(&mut parse_quote!({}));
        assert_eq!(
            generator.inline_helper_path(&parse_quote!(super::math::shift::<N>)),
            Some(parse_quote!(super::math::shift::<N, _, _>)),
        );
        assert_eq!(
            generator.inline_helper_path(&parse_quote!(super::super::product::<T>)),
            Some(parse_quote!(super::super::product::<T, _>)),
        );
    }

    #[test]
    fn test_kernel_code_generator_generate_function() {
        let generator = generator();
        let scope = scope();
        let call =
            |expression| generator.generate_unscoped_value(&expression, &scope).map(|value| value.tokens.to_string());
        let definition = call(parse_quote!(definition(accumulator))).unwrap();
        assert!(definition.contains("super :: definition"));
        let qualified = call(parse_quote!(self::zeros(accumulator))).unwrap();
        assert!(qualified.contains("self :: zeros"));
        let raw = call(parse_quote!(r#zeros::<f32>([]))).unwrap();
        assert!(raw.contains("KernelContextExtension :: zeros"));
        assert_eq!(
            call(parse_quote!(empty())).unwrap_err().to_string(),
            "kernel functions require at least one staged argument",
        );
        assert_eq!(
            call(parse_quote!(helper(Policy::Default))).unwrap_err().to_string(),
            "kernel functions require at least one staged argument",
        );
    }

    #[test]
    fn test_kernel_code_generator_function_input_kinds() {
        let generator = generator();
        let mut scope = scope();
        generator.generate_statement(&parse_quote!(let temp = scratch::<f32>([1]);), &mut scope).unwrap();
        generator
            .generate_statement(&parse_quote!(let pending = left.copy_to(output);), &mut scope)
            .unwrap();
        let error = |expression| generator.generate_unscoped_value(&expression, &scope).unwrap_err().to_string();
        assert_eq!(
            error(parse_quote!(helper(left))),
            "kernel helper argument is a reference, use `left.load()` or borrow it with `&left`",
        );
        assert_eq!(
            error(parse_quote!(helper(output))),
            "kernel helper argument is an output reference, borrow it with `&mut output`",
        );
        assert_eq!(
            error(parse_quote!(helper(temp))),
            "kernel helper argument is a scratch reference, borrow it with `&temp` or `&mut temp`",
        );
        assert_eq!(
            error(parse_quote!(helper(pending))),
            "a copy token is not a kernel helper argument, complete the copy with `pending.wait()`",
        );

        let shared = "kernel helper reference arrays require shared borrows such as `&input`";
        assert_eq!(error(parse_quote!(helper([&mut output]))), shared);
        assert_eq!(error(parse_quote!(helper([left.load(), &left]))), shared);
        assert_eq!(error(parse_quote!(self::helper([]))), "kernel functions require staged values as arguments");

        // The projection of each argument follows its kind. The result can be either an array or a dimension.
        let expression = parse_quote!(helper(offset, i, Policy::Default));
        let value = mapped_generator().generate_unscoped_value(&expression, &mapped_scope()).unwrap();
        let offset = scoped(quote!(offset.clone()));
        let coordinate = scoped(quote!(i.clone()));
        assert_eq!(value.kind, ValueKind::ArrayOrDimension);
        assert_eq!(
            value.tokens.to_string(),
            quote!({
                let __kernel_input_0 = kernels::__private::kernel_input(&__kernel_context, #offset)?;
                let __kernel_input_1 = kernels::__private::kernel_dimension_input(&__kernel_context, #coordinate)?;
                let __kernel_result: ::core::result::Result<_, kernels::__private::core::ProgramError>
                    = helper(&__kernel_input_0, &__kernel_input_1, const { Policy::Default });
                let __kernel_output_0 = __kernel_result?;
                kernels::__private::kernel_output(&__kernel_context, __kernel_output_0)?
            })
            .to_string(),
        );
    }

    #[test]
    fn test_kernel_code_generator_generate_function_statement() {
        let generator = generator();
        let mut scope = scope();
        let mut statement = |input| generator.generate_statement(&input, &mut scope).map(|tokens| tokens.to_string());
        let value = scoped(quote!(accumulator.clone()));
        let call = scoped(quote!({
            let __kernel_input_0 = kernels::__private::kernel_input(&__kernel_context, #value)?;
            let __kernel_result: ::core::result::Result<_, kernels::__private::core::ProgramError>
                = self::zeros(&__kernel_input_0);
            let __kernel_output_0 = __kernel_result?;
            kernels::__private::KernelStatementResult::discard(__kernel_output_0, &__kernel_context)?
        }));
        assert_eq!(statement(parse_quote!(self::zeros(accumulator);)).unwrap(), quote!(#call;).to_string());
        let builtin = scoped(quote!(kernels::KernelContextExtension::zeros::<f32>(&__kernel_context, [])?));
        assert_eq!(statement(parse_quote!(zeros::<f32>([]);)).unwrap(), quote!(#builtin;).to_string());
        assert_eq!(
            statement(parse_quote!(zeros::<f32>();)).unwrap_err().to_string(),
            "kernel `zeros` takes 1 argument but received 0",
        );
    }

    #[test]
    fn test_kernel_code_generator_generate_borrow() {
        let generator = generator();
        let scope = scope();
        let borrow = |value| generator.generate_borrow(&value, &scope).map(|value| value.to_string());
        assert!(borrow(parse_quote!(&left)).unwrap().contains("BoundaryPolicy :: InBounds"));
        assert!(borrow(parse_quote!(&mut output)).unwrap().contains("BoundaryPolicy :: Masked"));
        assert_eq!(
            borrow(parse_quote!(&mut left)).unwrap_err().to_string(),
            "cannot mutably borrow kernel input `left`"
        );
        assert_eq!(
            borrow(parse_quote!(&accumulator)).unwrap_err().to_string(),
            "kernel borrows require a parameter, scratch allocation, or view",
        );
    }
}
