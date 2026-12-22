use proc_macro2::TokenStream;
use quote::quote;

use super::{GeneratedValue, KernelCodeGenerator, Scope, ValueKind};

/// Accepts a single `#[specialize]`, `#[unroll]`, `#[unroll(...)]`, `#[bound(...)]` or `#[pipeline(...)]`.
/// The body validator rejects all subsequent attributes, including a duplicate of the first.
pub(super) fn has_directive(statement: &syn::Stmt) -> bool {
    let (attributes, expected) = match statement {
        syn::Stmt::Local(local) => (&local.attrs, "specialize"),
        syn::Stmt::Expr(syn::Expr::If(condition), _) => (&condition.attrs, "specialize"),
        syn::Stmt::Expr(syn::Expr::ForLoop(loop_expression), _) => {
            let pipeline = loop_expression.attrs.first().is_some_and(|attribute| attribute.path().is_ident("pipeline"));
            (&loop_expression.attrs, if pipeline { "pipeline" } else { "unroll" })
        }
        syn::Stmt::Expr(syn::Expr::While(loop_expression), _) => (&loop_expression.attrs, "bound"),
        _ => return false,
    };
    attributes.first().is_some_and(|attribute| {
        matches!(attribute.style, syn::AttrStyle::Outer)
            && attribute.path().is_ident(expected)
            && match &attribute.meta {
                syn::Meta::Path(_) => matches!(expected, "specialize" | "unroll"),
                syn::Meta::List(list) => {
                    matches!(expected, "unroll" | "bound" | "pipeline")
                        && matches!(list.delimiter, syn::MacroDelimiter::Paren(_))
                }
                syn::Meta::NameValue(_) => false,
            }
    })
}

impl KernelCodeGenerator {
    /// Emits a Rust conditional so only the selected branch stages instructions. Each `else if` belongs to the same
    /// specialized conditional. Both branches can modify mutable locals from the enclosing scope.
    pub(super) fn generate_specialized_condition(
        &self,
        condition: &syn::ExprIf,
        scope: &mut Scope,
        returns_value: bool,
    ) -> syn::Result<GeneratedValue> {
        let predicate = self.generate_predicate(&condition.cond, Some(scope))?;
        let mut then_scope = scope.specialized();
        let mut else_scope = scope.specialized();
        let then_body = self.generate_specialized_block(&condition.then_branch, &mut then_scope, returns_value)?;
        let (otherwise, kind) = match &condition.else_branch {
            None if returns_value => {
                return Err(syn::Error::new_spanned(condition, "kernel `if` expressions require an `else` branch"));
            }
            None => (TokenStream::new(), then_body.kind),
            Some((_, branch)) => {
                let body = match branch.as_ref() {
                    syn::Expr::Block(block) => {
                        self.generate_specialized_block(&block.block, &mut else_scope, returns_value)?
                    }
                    syn::Expr::If(nested) => {
                        self.generate_specialized_condition(nested, &mut else_scope, returns_value)?
                    }
                    _ => {
                        return Err(syn::Error::new_spanned(
                            branch,
                            "kernel else branches require a block or conditional",
                        ));
                    }
                };
                (quote!(else { #body }), then_body.kind.merge(body.kind))
            }
        };

        scope.merge_assignments(&then_scope, Some(&else_scope));
        let tokens = quote!({
            let __kernel_predicate = #predicate;
            if __kernel_predicate { #then_body } #otherwise
        });
        Ok(GeneratedValue { tokens, kind })
    }

    /// Emits the statements of a branch, including a trailing staged value for specialized `let` bindings. A branch
    /// without a value has no kind that a consumer could use.
    fn generate_specialized_block(
        &self,
        block: &syn::Block,
        scope: &mut Scope,
        returns_value: bool,
    ) -> syn::Result<GeneratedValue> {
        if !returns_value {
            let tokens = self.generate_statements(&block.stmts, scope)?;
            return Ok(GeneratedValue { tokens, kind: ValueKind::Unknown });
        }
        let Some((syn::Stmt::Expr(tail, None), statements)) = block.stmts.split_last() else {
            return Err(syn::Error::new_spanned(block, "kernel `if` expression branches must end with a value"));
        };
        let statements = self.generate_statements(statements, scope)?;
        let result = self.generate_static_output(tail, scope)?;
        Ok(GeneratedValue { tokens: quote!(#statements #result), kind: result.kind })
    }

    /// An allocation or copy is local to one execution of a static block. Reject known resources at their source and
    /// check the tracer type when a staged join could have erased the origin of a reference.
    pub(super) fn generate_static_output(&self, expression: &syn::Expr, scope: &Scope) -> syn::Result<GeneratedValue> {
        let kernels = &self.kernels;
        let value = self.generate_value(expression, scope)?;
        match value.kind {
            ValueKind::Dimension | ValueKind::ArrayOrDimension => Ok(value),
            ValueKind::Unknown => {
                let tokens = quote!(#kernels::__private::kernel_static_output(&__kernel_context, #value)?);
                Ok(GeneratedValue { tokens, kind: ValueKind::ArrayOrDimension })
            }
            ValueKind::Parameter(_) | ValueKind::Scratch(_) | ValueKind::Token => Err(syn::Error::new_spanned(
                expression,
                "only staged arrays and dimensions can leave a specialized branch or unrolled iteration",
            )),
        }
    }

    /// Emits one Rust loop whose host index can be used in static metadata. Charge each entered iteration, including
    /// nested loops and loops inside helpers, before executing its body.
    pub(super) fn generate_unrolled_loop(
        &self,
        loop_expression: &syn::ExprForLoop,
        scope: &mut Scope,
    ) -> syn::Result<TokenStream> {
        let kernels = &self.kernels;
        let (index, start, end) = self.loop_range(loop_expression, scope)?;
        let mut body_scope = scope.specialized();
        body_scope.static_indices.push(index.clone());
        let body = self.generate_statements(&loop_expression.body.stmts, &mut body_scope)?;
        scope.merge_assignments(&body_scope, None);
        Ok(quote!({
            let __kernel_range: ::core::ops::Range<::core::primitive::usize> = #start..#end;
            for #index in __kernel_range {
                let _ = #index;
                #kernels::__private::kernel_unroll_iteration()?;
                #body
            }
        }))
    }
}

impl Scope {
    /// A static block has independent local bindings and assignments but shares the surrounding region's captures.
    pub(super) fn specialized(&self) -> Self {
        let mut scope = Self { static_boundary: self.bindings.len(), ..self.clone() };
        for binding in &mut scope.bindings {
            binding.assigned = false;
        }
        scope
    }
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;
    use quote::format_ident;
    use syn::parse_quote;

    use crate::kernels::KernelParser;
    use crate::kernels::tests::{generator, mapped_generator, mapped_scope, scope, scoped};

    use super::*;

    #[test]
    fn test_has_directive() {
        for statement in [
            parse_quote!(
                #[specialize]
                if true {}
            ),
            parse_quote!(#[specialize] let selected = if true { 1 } else { 0 };),
            parse_quote!(
                #[unroll]
                for i in 0..2 {}
            ),
            parse_quote!(
                #[unroll(2)]
                for i in 0..5 {}
            ),
            parse_quote!(
                #[pipeline(8)]
                for (_, tile) in input {}
            ),
            parse_quote!(
                #[bound(input.shape()[0])]
                while running {}
            ),
        ] {
            assert!(has_directive(&statement));
            assert!(KernelParser::validate_body(&parse_quote!(fn example() { #statement })).is_ok());
        }

        for statement in [
            parse_quote!(
                #[unroll]
                if true {}
            ),
            parse_quote!(
                #[unroll = 2]
                for i in 0..2 {}
            ),
            parse_quote!(
                #[unroll[2]]
                for i in 0..2 {}
            ),
            parse_quote!(
                #[pipeline]
                for (_, tile) in input {}
            ),
            parse_quote!(
                #[pipeline(8)]
                while running {}
            ),
            parse_quote!(
                #[specialize]
                for i in 0..2 {}
            ),
            parse_quote!(#[specialize] value = 1;),
            parse_quote!(
                #[bound]
                while true {}
            ),
            parse_quote!(
                #[bound = 2]
                while true {}
            ),
            parse_quote!(
                #[bound(2)]
                for i in 0..2 {}
            ),
        ] {
            assert!(!has_directive(&statement));
            assert!(KernelParser::validate_body(&parse_quote!(fn example() { #statement })).is_err());
        }

        // A directive exempts only its own attribute. Nested expressions and later attributes are still validated.
        let error = |function| KernelParser::validate_body(&function).unwrap_err().to_string();
        assert_eq!(
            error(parse_quote!(
                fn example() {
                    #[pipeline(1, 2)]
                    for (_, tile) in input {}
                }
            )),
            "kernel `#[pipeline(...)]` requires one static extent",
        );
        for (options, expected) in [
            (quote!(), "kernel `#[pipeline(...)]` requires one static extent"),
            (quote!(4, depth = 2), "expected `window`, `stages` or `results` in kernel pipeline"),
            (quote!(4, window = 2, window = 3), "duplicate kernel pipeline option `window`"),
            (quote!(4, stages = 1, stages = 2), "duplicate kernel pipeline option `stages`"),
            (quote!(4, window = size!()), "kernel body macros are unsupported"),
            (quote!(4, results = 1 + size!()), "kernel body macros are unsupported"),
            (quote!(4, stages = 1 + size!()), "kernel body macros are unsupported"),
            (
                quote!(
                    4,
                    stages = #[cfg(any())]
                    2
                ),
                "kernel body attributes are unsupported",
            ),
        ] {
            assert_eq!(
                error(parse_quote!(
                    fn example() {
                        #[pipeline(#options)]
                        for (_, tile) in input {}
                    }
                )),
                expected,
            );
        }
        assert_eq!(
            error(parse_quote!(
                fn example() {
                    #[unroll(2)]
                    #[pipeline(8)]
                    for (_, tile) in input {}
                }
            )),
            "use a single `#[pipeline(...)]` on a `for` loop",
        );
        assert_eq!(
            error(parse_quote!(
                fn example() {
                    #[unroll(2)]
                    #[unroll]
                    for i in 0..2 {}
                }
            )),
            "use a single `#[unroll]` or `#[unroll(...)]` on a `for` loop",
        );
        assert_eq!(
            error(parse_quote!(
                fn example() {
                    #[specialize]
                    if true {
                        #[cfg(feature = "x")]
                        let hidden = 0;
                    }
                }
            )),
            "kernel body attributes are unsupported",
        );
    }

    #[test]
    fn test_has_directive_unroll_arguments() {
        for (factor, expected) in [
            (quote!(), "kernel `#[unroll(...)]` requires one static factor"),
            (quote!(2, 3), "kernel `#[unroll(...)]` requires one static factor"),
            (quote!(size!()), "kernel body macros are unsupported"),
            (
                quote!(
                    #[cfg(any())]
                    2
                ),
                "kernel body attributes are unsupported",
            ),
        ] {
            let function = parse_quote! {
                fn example() {
                    #[unroll(#factor)]
                    for i in 0..2 {}
                }
            };
            assert_eq!(KernelParser::validate_body(&function).unwrap_err().to_string(), expected);
        }
    }

    #[test]
    fn test_has_directive_bound_arguments() {
        let error = |function| KernelParser::validate_body(&function).unwrap_err().to_string();
        assert_eq!(
            error(parse_quote! {
                fn example() {
                    #[bound(1, 2)]
                    while false {}
                }
            }),
            "kernel `#[bound(...)]` requires one static extent",
        );
        assert_eq!(
            error(parse_quote! {
                fn example() {
                    #[bound(size!())]
                    while false {}
                }
            }),
            "kernel body macros are unsupported",
        );
        assert_eq!(
            error(parse_quote! {
                fn example() {
                    #[bound(#[cfg(any())] 3)]
                    while false {}
                }
            }),
            "kernel body attributes are unsupported",
        );
    }

    #[test]
    fn test_kernel_code_generator_generate_specialized_condition() {
        let generator = generator();
        let mut scope = scope();

        // The helper checks its result once, even if the branch returns it through a local binding.
        let statement = parse_quote! {
            #[specialize]
            let mut saved = if WIDTH == 1 {
                let result = helper(accumulator);
                result
            } else {
                accumulator
            };
        };
        let call = generator.generate_value(&parse_quote!(helper(accumulator)), &scope).unwrap();
        let result = scoped(quote!(result.clone()));
        let accumulator = scoped(quote!(accumulator.clone()));
        assert_eq!(
            generator.generate_statement(&statement, &mut scope).unwrap().to_string(),
            quote! {
                let mut saved = {
                    let __kernel_predicate = WIDTH == 1;
                    if __kernel_predicate {
                        let result = #call;
                        #result
                    } else {
                        #accumulator
                    }
                };
            }
            .to_string(),
        );
        assert!(scope.binding(&format_ident!("saved")).unwrap().mutable);
        assert_eq!(
            generator
                .generate_statement(
                    &parse_quote!(
                        #[specialize]
                        if true {
                        } else {
                            missing;
                        }
                    ),
                    &mut scope
                )
                .unwrap_err()
                .to_string(),
            "unknown kernel binding `missing`",
        );

        // The new binding is a dimension only if every branch produces one.
        let mut scope = mapped_scope();
        for (statement, kind) in [
            (parse_quote!(#[specialize] let tile = if WIDTH == 1 { i } else { i + WIDTH };), ValueKind::Dimension),
            (parse_quote!(#[specialize] let mixed = if WIDTH == 1 { i } else { offset };), ValueKind::ArrayOrDimension),
        ] {
            generator.generate_statement(&statement, &mut scope).unwrap();
            assert_eq!(scope.bindings.last().unwrap().kind, kind);
        }
    }

    #[test]
    fn test_kernel_code_generator_generate_static_output() {
        let generator = generator();
        for expression in [parse_quote!(left), parse_quote!(scratch::<f32>([])), parse_quote!(left.copy_to(output))] {
            assert_eq!(
                generator.generate_static_output(&expression, &scope()).unwrap_err().to_string(),
                "only staged arrays and dimensions can leave a specialized branch or unrolled iteration",
            );
        }

        // A dimension leaves unchanged and keeps its kind.
        let value = mapped_generator().generate_static_output(&parse_quote!(i), &mapped_scope()).unwrap();
        assert_eq!(value.kind, ValueKind::Dimension);
        assert_eq!(value.tokens.to_string(), scoped(quote!(i.clone())).to_string());

        // A join can hide a reference. Once the check succeeds, its result is safe to pass through another block.
        let mut scope = scope();
        let statement = parse_quote!(let joined = if accumulator { left } else { indices };);
        generator.generate_statement(&statement, &mut scope).unwrap();
        let value = generator.generate_static_output(&parse_quote!(joined), &scope).unwrap();
        let joined = scoped(quote!(joined.clone()));
        assert_eq!(value.kind, ValueKind::ArrayOrDimension);
        assert_eq!(
            value.tokens.to_string(),
            quote!(kernels::__private::kernel_static_output(&__kernel_context, #joined)?).to_string(),
        );
    }

    #[test]
    fn test_kernel_code_generator_generate_unrolled_loop() {
        let mut scope = scope();
        let statement = parse_quote! {
            #[unroll]
            for i in 1..1024 {
                accumulator = scalar::<i32>(i);
            }
        };
        let scalar = scoped(quote!(kernels::KernelContextExtension::scalar::<i32>(&__kernel_context, i)?));
        assert_eq!(
            generator().generate_statement(&statement, &mut scope).unwrap().to_string(),
            quote!({
                let __kernel_range: ::core::ops::Range<::core::primitive::usize> = 1..1024;
                for i in __kernel_range {
                    let _ = i;
                    kernels::__private::kernel_unroll_iteration()?;
                    accumulator = #scalar;
                }
            })
            .to_string(),
        );
        assert!(scope.binding(&format_ident!("accumulator")).unwrap().assigned);
        assert!(!scope.contains(&format_ident!("i")));
    }
}
