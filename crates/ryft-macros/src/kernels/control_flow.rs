//! Staged control flow and the bindings passed across each region boundary.

use proc_macro2::TokenStream;
use quote::quote;
use syn::spanned::Spanned;

use super::{Binding, GeneratedValue, KernelCodeGenerator, Scope, unparen};

impl KernelCodeGenerator {
    /// Validates a staged or unrolled range and generates its checked static bounds.
    pub(super) fn loop_range(
        &self,
        loop_expression: &syn::ExprForLoop,
        scope: &Scope,
    ) -> syn::Result<(syn::Ident, TokenStream, TokenStream)> {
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

        let start = self.generate_size(start, Some(scope))?;
        let end = self.generate_size(end, Some(scope))?;
        let index = scope.validate_new_name(index, "loop indices", false)?.clone();

        Ok((index, start, end))
    }

    /// Stages a bounded loop. The index and the captured bindings form the loop state. Only assignments in the body
    /// change the enclosing scope, and an empty loop forwards the initial state unchanged.
    pub(super) fn generate_loop(
        &self,
        loop_expression: &syn::ExprForLoop,
        scope: &mut Scope,
    ) -> syn::Result<TokenStream> {
        let kernels = &self.kernels;
        let (index, start, end) = self.loop_range(loop_expression, scope)?;
        let mut region = scope.region();
        region.bindings.push(Binding::local(index.clone(), false));
        let body = self.generate_statements(&loop_expression.body.stmts, &mut region)?;
        let inputs = scope.region_inputs(&region);
        let initialization = scope.generate_initialization(&inputs);
        let assigned = scope.merge_assignments(&region, None);
        let restoration = scope.generate_restoration(&inputs, &assigned);
        let names = inputs.iter().map(|&index| &scope.bindings[index].name).collect::<Vec<_>>();
        let provenance = self.generate_provenance_scope(loop_expression.span(), scope);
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

            // A loop-carried value can feed its next iteration without being read after the loop.
            #[allow(unused_assignments)]
            { #restoration }
        })
    }

    /// Traces a predicate and body over the same ordered state. The predicate can read a binding that the body never
    /// uses, so both traces share the capture set. Only the body can assign to a carried local.
    pub(super) fn generate_while_loop(
        &self,
        loop_expression: &syn::ExprWhile,
        scope: &mut Scope,
    ) -> syn::Result<TokenStream> {
        let kernels = &self.kernels;
        let Some(attribute) = loop_expression.attrs.first() else {
            return Err(syn::Error::new_spanned(
                loop_expression.while_token,
                "kernel `while` loops require `#[bound(...)]`",
            ));
        };

        if let Some(label) = &loop_expression.label {
            return Err(syn::Error::new_spanned(label, "kernel `while` loops cannot have labels"));
        }

        if let syn::Expr::Let(pattern) = unparen(&loop_expression.cond) {
            return Err(syn::Error::new_spanned(pattern, "kernel `while` loops require a Boolean predicate"));
        }

        let bound = self.generate_size(&attribute.parse_args()?, Some(scope))?;
        let mut region = scope.region();
        let predicate = self.generate_value(&loop_expression.cond, &region)?;
        let body = self.generate_statements(&loop_expression.body.stmts, &mut region)?;
        let inputs = scope.region_inputs(&region);
        let initialization = scope.generate_initialization(&inputs);
        let assigned = scope.merge_assignments(&region, None);
        let restoration = scope.generate_restoration(&inputs, &assigned);
        let names = inputs.iter().map(|&index| &scope.bindings[index].name).collect::<Vec<_>>();
        let provenance = self.generate_provenance_scope(loop_expression.while_token.span(), scope);

        // A counter used by the predicate often has no later use. Suppress warnings on generated restorations without
        // suppressing unused assignments in the body.
        Ok(quote! {
            let __kernel_carried = __kernel_context.invoke_with_provenance_scope(#provenance, || {
                #kernels::KernelContextExtension::while_loop(
                    &__kernel_context,
                    #bound,
                    ::std::vec![#(#names.clone()),*],
                    |__kernel_context, __kernel_values| {
                        #initialization
                        ::core::result::Result::Ok(#predicate)
                    },
                    |__kernel_context, __kernel_values| {
                        #initialization
                        #body
                        ::core::result::Result::Ok(::std::vec![#(#names.clone()),*])
                    },
                )
            })?;

            #[allow(unused_assignments)]
            { #restoration }
        })
    }

    /// Generates the lowering of `if predicate { ... } else { ... }`, where `predicate` is a staged boolean value,
    /// into a staged condition. Both branches take the union of their inputs and return the locals assigned in either
    /// branch, forwarding untouched values. `else if` branches are lowered as nested conditions.
    pub(super) fn generate_condition(&self, condition: &syn::ExprIf, scope: &mut Scope) -> syn::Result<TokenStream> {
        let core = &self.core;
        let predicate = self.generate_value(&condition.cond, scope)?;
        let mut then_region = scope.region();
        let mut else_region = then_region.clone();
        let then_body = self.generate_statements(&condition.then_branch.stmts, &mut then_region)?;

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

        let (inputs, initialization) = scope.condition_inputs(&then_region);
        let assigned = scope.merge_assignments(&then_region, Some(&else_region));
        let restoration = scope.generate_restoration(&assigned, &assigned);
        let results = if assigned.is_empty() {
            quote!(())
        } else {
            let names = assigned.iter().map(|&index| &scope.bindings[index].name);
            quote!(::std::vec![#(#names.clone()),*])
        };
        let provenance = self.generate_provenance_scope(condition.span(), scope);

        Ok(quote! {
            let __kernel_predicate = #predicate;
            let __kernel_carried = __kernel_context.invoke_with_provenance_scope(#provenance, || {
                #core::Condition::condition(
                    &__kernel_predicate,
                    |__kernel_values| {
                        let __kernel_context = __kernel_values[0].context().clone();
                        #initialization
                        #then_body
                        ::core::result::Result::Ok(#results)
                    },
                    |__kernel_values| {
                        let __kernel_context = __kernel_values[0].context().clone();
                        #initialization
                        #else_body
                        ::core::result::Result::Ok(#results)
                    },
                    #inputs,
                )
            })?;

            #restoration
        })
    }

    /// Generates a staged condition for an `if` expression. Each branch returns only its trailing value, so bindings
    /// from the enclosing scope are immutable in these branches. An `else if` is itself a nested condition.
    pub(super) fn generate_value_condition(
        &self,
        condition: &syn::ExprIf,
        scope: &Scope,
    ) -> syn::Result<GeneratedValue> {
        let core = &self.core;
        let Some((_, else_branch)) = &condition.else_branch else {
            return Err(syn::Error::new_spanned(condition, "kernel `if` expressions require an `else` branch"));
        };

        let predicate = self.generate_value(&condition.cond, scope)?;
        let mut branch_base = scope.region();

        for binding in &mut branch_base.bindings {
            binding.mutable = false;
        }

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

        let (inputs, initialization) = scope.condition_inputs(&branch_base);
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
                    #inputs,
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
}

impl Scope {
    /// Collects a nested region's inputs in declaration order. Using an enclosing binding in a child region also makes
    /// it an input of its parent unless it was declared there.
    fn region_inputs(&self, region: &Self) -> Vec<usize> {
        let captures = region.captures.as_ref().unwrap();
        let mut inputs = Vec::new();
        for (index, used) in captures.iter().enumerate() {
            if used.get() {
                self.capture(index);
                inputs.push(index);
            }
        }
        inputs
    }

    /// A branch with no staged dependencies can still create constants in its nested context. Passing the predicate
    /// gives both branches a tracer from which to recover that context without capturing a reference.
    fn condition_inputs(&self, branch: &Self) -> (TokenStream, TokenStream) {
        let inputs = self.region_inputs(branch);
        let initialization = branch.generate_initialization(&inputs);
        let arguments = if inputs.is_empty() {
            quote!(::std::vec![__kernel_predicate.clone()])
        } else {
            let names = inputs.iter().map(|&index| &self.bindings[index].name);
            quote!(::std::vec![#(#names.clone()),*])
        };
        (arguments, initialization)
    }

    /// Binds region inputs by compact position, retaining each declaration's original name and mutability.
    fn generate_initialization(&self, inputs: &[usize]) -> TokenStream {
        let declarations = inputs.iter().enumerate().map(|(index, &declaration)| {
            let Binding { name, mutable, .. } = &self.bindings[declaration];
            let mutability = mutable.then(|| quote!(mut));
            quote!(#[allow(unused_variables, unused_mut)] let #mutability #name = __kernel_values[#index].clone();)
        });
        quote!(#(#declarations)*)
    }

    /// Records assignments in the enclosing scope and returns the indices of the affected bindings in order.
    /// A loop joins the body with the incoming values because it may run zero times.
    pub(super) fn merge_assignments(&mut self, region: &Self, alternative: Option<&Self>) -> Vec<usize> {
        let mut assigned = Vec::new();
        for (index, binding) in self.bindings.iter_mut().enumerate() {
            let first = &region.bindings[index];
            let second = alternative.map(|scope| &scope.bindings[index]);
            if first.assigned || second.is_some_and(|other| other.assigned) {
                binding.assigned = true;
                binding.kind = first.kind.merge(second.map_or(binding.kind, |other| other.kind));
                assigned.push(index);
            }
        }
        assigned
    }

    /// A loop returns its complete state and a condition returns just its assignments. Both results are in declaration
    /// order, so each restored binding has a unique position in the compact result.
    fn generate_restoration(&self, results: &[usize], assigned: &[usize]) -> TokenStream {
        let mut assignments = TokenStream::new();
        for declaration in assigned {
            let index = results.binary_search(declaration).unwrap();
            let name = &self.bindings[*declaration].name;
            assignments.extend(quote!(#name = __kernel_carried[#index].clone();));
        }
        assignments
    }
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;
    use quote::format_ident;
    use syn::parse_quote;

    use crate::kernels::ValueKind;
    use crate::kernels::tests::{generator, mapped_generator, mapped_scope, provenance, scope, scoped};

    use super::*;

    #[test]
    fn test_kernel_code_generator_generate_loop() {
        let generator = generator();
        let blocks = generator.generate_size(&parse_quote!(left.shape()[1].div_ceil(32)), Some(&scope())).unwrap();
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
                        ::std::vec![left.clone(), accumulator.clone()],
                        |depth, __kernel_values| {
                            let __kernel_context = depth.context().clone();
                            #[allow(unused_variables, unused_mut)]
                            let left = __kernel_values[0usize].clone();
                            #[allow(unused_variables, unused_mut)]
                            let mut accumulator = __kernel_values[1usize].clone();
                            accumulator = #load;
                            ::core::result::Result::Ok(::std::vec![
                                left.clone(),
                                accumulator.clone()
                            ])
                        },
                    )
                })?;
                #[allow(unused_assignments)]
                { accumulator = __kernel_carried[1usize].clone(); }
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
    fn test_kernel_code_generator_generate_while_loop() {
        let generator = generator();
        let mut scope = scope();
        let statement = parse_quote! {
            #[bound(LIMIT)]
            while indices.load() {
                accumulator = left.load();
            }
        };
        let provenance = provenance();
        let indices = scoped(quote!(indices.clone()));
        let predicate = scoped(quote!(kernels::__private::core::ReferenceRead::read(&(#indices))?));
        let left = scoped(quote!(left.clone()));
        let load = scoped(quote!(kernels::__private::core::ReferenceRead::read(&(#left))?));
        let initialization = quote! {
            #[allow(unused_variables, unused_mut)]
            let left = __kernel_values[0usize].clone();
            #[allow(unused_variables, unused_mut)]
            let indices = __kernel_values[1usize].clone();
            #[allow(unused_variables, unused_mut)]
            let mut accumulator = __kernel_values[2usize].clone();
        };
        assert_eq!(
            generator.generate_statement(&statement, &mut scope).unwrap().to_string(),
            quote! {
                let __kernel_carried = __kernel_context.invoke_with_provenance_scope(#provenance, || {
                    kernels::KernelContextExtension::while_loop(
                        &__kernel_context,
                        LIMIT,
                        ::std::vec![left.clone(), indices.clone(), accumulator.clone()],
                        |__kernel_context, __kernel_values| {
                            #initialization
                            ::core::result::Result::Ok(#predicate)
                        },
                        |__kernel_context, __kernel_values| {
                            #initialization
                            accumulator = #load;
                            ::core::result::Result::Ok(::std::vec![left.clone(), indices.clone(), accumulator.clone()])
                        },
                    )
                })?;
                #[allow(unused_assignments)]
                { accumulator = __kernel_carried[2usize].clone(); }
            }
            .to_string(),
        );
        assert!(scope.binding(&format_ident!("accumulator")).unwrap().assigned);
        assert!(!scope.binding(&format_ident!("left")).unwrap().assigned);
        assert!(!scope.binding(&format_ident!("indices")).unwrap().assigned);
    }

    #[test]
    fn test_kernel_code_generator_generate_while_loop_validation() {
        let generator = generator();
        let error = |statement| generator.generate_statement(&statement, &mut scope()).unwrap_err().to_string();
        assert_eq!(error(parse_quote!(while true {})), "kernel `while` loops require `#[bound(...)]`");
        assert_eq!(
            error(parse_quote! {
                #[bound(accumulator)]
                while true {}
            }),
            "staged kernel binding cannot be used as static shape metadata",
        );
        assert_eq!(
            error(parse_quote! {
                #[bound(2)]
                while true {
                    break;
                }
            }),
            "kernel control flow does not support `break`, `continue`, or `return`",
        );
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
            let mut accumulator = __kernel_values[1usize].clone();
        };
        let results = quote! {
            ::core::result::Result::Ok(::std::vec![accumulator.clone()])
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
                        ::std::vec![left.clone(), accumulator.clone()],
                    )
                })?;
                accumulator = __kernel_carried[0usize].clone();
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
    fn test_scope_generate_initialization() {
        assert_eq!(
            Scope::new(vec![
                Binding::local(format_ident!("left"), false),
                Binding::local(format_ident!("accumulator"), true),
            ])
            .generate_initialization(&[0, 1])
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
    fn test_scope_merge_assignments() {
        let mut scope = scope();
        scope.bindings[3].assigned = true;
        let mut first = scope.region();
        let mut second = first.clone();
        assert!(scope.merge_assignments(&first, Some(&second)).is_empty());

        // Only the second branch assigns the local. Its nested assignments also reach the enclosing scope.
        let mut nested = second.region();
        nested.bindings[3].assigned = true;
        nested.bindings.push(Binding::local(format_ident!("inner"), false));
        let expected = vec![3];
        assert_eq!(second.merge_assignments(&nested, None), expected);
        assert_eq!(scope.merge_assignments(&first, Some(&second)), expected);
        assert!(scope.binding(&format_ident!("inner")).is_none());

        first.bindings[3].assigned = true;
        first.bindings[3].kind = ValueKind::Parameter(0);
        second.bindings[3].kind = ValueKind::Parameter(0);
        assert_eq!(scope.merge_assignments(&first, Some(&second)), expected);
        assert_eq!(scope.bindings[3].kind, ValueKind::Parameter(0));

        // A loop may execute zero times, so a different source in the body cannot replace the initial source.
        first.bindings[3].kind = ValueKind::Parameter(1);
        assert_eq!(scope.merge_assignments(&first, None), expected);
        assert_eq!(scope.bindings[3].kind, ValueKind::Other);
    }

    #[test]
    fn test_scope_generate_restoration() {
        let scope = scope();
        assert_eq!(
            scope.generate_restoration(&[2, 3], &[3]).to_string(),
            quote!(accumulator = __kernel_carried[1usize].clone();).to_string(),
        );
        assert_eq!(
            scope.generate_restoration(&[3], &[3]).to_string(),
            quote!(accumulator = __kernel_carried[0usize].clone();).to_string(),
        );
    }
}
