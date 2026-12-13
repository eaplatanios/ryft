//! Ordinary Rust functions invoked while tracing a kernel. The call site determines how to check the results.
//! Rust resolves the function and checks its signature without the macro having to inspect its definition.

use proc_macro2::{Span, TokenStream};
use quote::{format_ident, quote, quote_spanned};
use syn::ext::IdentExt;
use syn::spanned::Spanned;

use crate::helpers::idents::same_name;

use super::{
    Binding, Boundary, GeneratedValue, KernelCodeGenerator, Scope, ValueKind, identifier, is_reserved, unparen,
};

/// Result contract imposed by the surrounding kernel syntax.
pub(super) enum CallResults {
    /// Validate and discard either unit or one array.
    Statement,

    /// Use one array as a staged expression.
    Single,

    /// Destructure a flat tuple of arrays, including any discarded members.
    Tuple(usize),
}

impl KernelCodeGenerator {
    /// Generates a call that introduces fresh array bindings. Collect the names before extending the scope so the
    /// initializer sees only the bindings that precede the declaration.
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

        let result = self.generate_tuple(tuple.span(), tuple.elems.len(), value, scope)?;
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
        for target in &tuple.elems {
            if matches!(unparen(target), syn::Expr::Infer(_)) {
                continue;
            }

            let index = scope.assignment_index(target)?;
            if indices.contains(&index) {
                return Err(syn::Error::new_spanned(target, "duplicate kernel tuple assignment target"));
            }

            indices.push(index);
        }

        let result = self.generate_tuple(tuple.span(), tuple.elems.len(), value, scope)?;
        for index in indices {
            scope.bindings[index].assigned = true;
            scope.bindings[index].kind = ValueKind::Other;
        }

        Ok(quote!(#tuple = #result;))
    }

    /// Generates the right-hand side of a tuple binding or assignment under the call's source location.
    fn generate_tuple(
        &self,
        target: Span,
        results: usize,
        value: &syn::Expr,
        scope: &Scope,
    ) -> syn::Result<TokenStream> {
        if results < 2 {
            return Err(syn::Error::new(target, "kernel tuples require at least two results"));
        }

        let syn::Expr::Call(call) = unparen(value) else {
            return Err(syn::Error::new_spanned(value, "kernel tuple results require a function call"));
        };

        let result = self.generate_call(call, scope, CallResults::Tuple(results))?;
        Ok(self.generate_scoped_value(value.span(), result.tokens))
    }

    /// Calls a Rust function once with borrowed projected arrays. Evaluate the arguments in order, then check every
    /// result before destructuring it, even when the caller discards the whole call or an individual tuple member.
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

        if call.args.is_empty() {
            return Err(syn::Error::new_spanned(path, "kernel functions require at least one staged argument"));
        }

        let bare = path.segments.first().filter(|_| path.leading_colon.is_none() && path.segments.len() == 1);
        let function = if let Some(segment) = bare {
            let name = &segment.ident;
            if scope.contains(name) {
                return Err(syn::Error::new_spanned(
                    name,
                    format!("kernel binding `{name}` hides the function, use `self::{name}` to call it"),
                ));
            }

            // Only the generated definition module introduces a function that can hide this glob import.
            if self.inline.is_none() && name.unraw() == "definition" { quote!(super::#path) } else { quote!(#path) }
        } else {
            quote!(#path)
        };

        let core = &self.core;
        let kernels = &self.kernels;
        let mut arguments = Vec::new();
        let mut references = Vec::new();
        let mut inputs = TokenStream::new();
        for (index, argument) in call.args.iter().enumerate() {
            let name = format_ident!("__kernel_input_{index}", span = argument.span());
            if let syn::Expr::Reference(reference) = unparen(argument) {
                let mutability = reference.mutability;
                let handle = self.generate_borrow(reference, scope)?;
                inputs.extend(quote!(let #mutability #name = #handle;));
                arguments.push(quote!(&#mutability #name));
                references.push(name);
                continue;
            }

            if matches!(unparen(argument), syn::Expr::Array(_)) {
                if let Some(segment) = bare {
                    let name = &segment.ident;
                    return Err(syn::Error::new_spanned(name, format!("unknown kernel constructor `{name}`")));
                }
                return Err(syn::Error::new_spanned(argument, "kernel functions require staged values as arguments"));
            }

            let value = self.generate_value(argument, scope)?;
            inputs.extend(quote!(let #name = #kernels::__private::kernel_input(&__kernel_context, #value)?;));
            arguments.push(quote_spanned!(argument.span()=> &#name));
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
            CallResults::Tuple(count) => {
                let names = (0..count)
                    .map(|index| format_ident!("__kernel_output_{index}", span = call.span()))
                    .collect::<Vec<_>>();
                let unpack = quote_spanned!(call.span()=> (#(#names),*));
                (unpack, quote!((#(#kernels::__private::kernel_output(&__kernel_context, #names)?),*)))
            }
        };

        let tokens = quote!({
            #inputs
            let __kernel_result: ::core::result::Result<_, #core::ProgramError> = #invocation;
            let #unpack = __kernel_result?;
            #values
        });

        Ok(GeneratedValue { tokens, kind: ValueKind::Other })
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
            ValueKind::Token | ValueKind::Dimension | ValueKind::Other => {
                return Err(syn::Error::new_spanned(
                    reference,
                    "kernel borrows require a parameter, scratch allocation, or view",
                ));
            }
        };

        let boundary = boundary.generate(kernels);
        let tiles = identifier(&reference.expr).and_then(|name| scope.tile(&name)).map(|view| view.generate_metadata());

        Ok(quote! {
            #kernels::__private::KernelReference::new(&__kernel_context, &(#target), #boundary, #writable)?
                .with_identity(#identity) #tiles
        })
    }
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;
    use syn::parse_quote;

    use crate::kernels::tests::{generator, scope, scoped};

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
