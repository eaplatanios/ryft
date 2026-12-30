//! Staged control flow and the bindings passed across each region boundary.

use proc_macro2::TokenStream;
use quote::quote;
use syn::spanned::Spanned;

use super::{Binding, BranchResult, GeneratedValue, KernelCodeGenerator, PipelineArguments, Scope, ValueKind, unparen};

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

    /// Dispatches static loops and tile pipelines before staging a range. An explicit unroll factor keeps the
    /// index and captures in the loop state, even for a final group with fewer iterations.
    pub(super) fn generate_loop(
        &self,
        loop_expression: &syn::ExprForLoop,
        scope: &mut Scope,
    ) -> syn::Result<TokenStream> {
        let factor = if let Some(attribute) = loop_expression.attrs.first() {
            if attribute.path().is_ident("pipeline") {
                return self.generate_tile_pipeline(loop_expression, scope);
            }
            if matches!(attribute.meta, syn::Meta::Path(_)) {
                return self.generate_unrolled_loop(loop_expression, scope);
            }

            let factor = self.generate_size(&attribute.parse_args()?, Some(scope))?;
            quote!(::core::option::Option::Some(#factor))
        } else {
            quote!(::core::option::Option::None)
        };

        let (index, start, end) = self.loop_range(loop_expression, scope)?;
        self.generate_staged_loop(loop_expression, scope, index, None, quote!(#start..#end, #factor))
    }

    /// Staged ranges and windowed pipelines use the same capture and carry rules. The context supplies the loop index
    /// and, for a pipeline, the loaded tile. Neither belongs to the enclosing region's state.
    fn generate_staged_loop(
        &self,
        loop_expression: &syn::ExprForLoop,
        scope: &mut Scope,
        index: syn::Ident,
        tiles: Option<&[&syn::PatIdent]>,
        arguments: TokenStream,
    ) -> syn::Result<TokenStream> {
        let kernels = &self.kernels;

        let mut region = scope.region();
        region.bindings.push(Binding::local(index.clone(), false));
        let (operation, parameter) = if let Some(tiles) = tiles {
            let bindings = region.bind_pipeline_tiles(tiles)?;
            let operation =
                if tiles.len() == 1 { quote!(tile_pipeline_loop) } else { quote!(tile_pipeline_group_loop) };
            (operation, quote!(#[allow(unused_variables)] #bindings,))
        } else {
            (quote!(for_loop), TokenStream::new())
        };

        let body = self.generate_statements(&loop_expression.body.stmts, &mut region)?;
        let inputs = scope.region_inputs(&region);
        let initialization = scope.generate_initialization(&inputs);
        let assigned = scope.merge_assignments(&region, None);
        let restoration = scope.generate_restoration(&inputs, &assigned);
        let names = inputs.iter().map(|&index| &scope.bindings[index].name).collect::<Vec<_>>();
        let provenance = self.generate_provenance_scope(loop_expression.span(), scope);

        Ok(quote! {
            let __kernel_carried = __kernel_context.invoke_with_provenance_scope(#provenance, || {
                #kernels::KernelContextExtension::#operation(
                    &__kernel_context,
                    #arguments,
                    ::std::vec![#(#names.clone()),*],
                    |#index, #parameter __kernel_values| {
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

    /// A window uses a staged index. Fully unrolled pipelines keep a static index usable in shape expressions.
    /// The context owns the scratch and copy tokens for the entire sequence.
    fn generate_tile_pipeline(
        &self,
        loop_expression: &syn::ExprForLoop,
        scope: &mut Scope,
    ) -> syn::Result<TokenStream> {
        if let Some(label) = &loop_expression.label {
            return Err(syn::Error::new_spanned(label, "kernel tile pipelines cannot have labels"));
        }

        let invalid_pattern = || {
            syn::Error::new_spanned(
                &loop_expression.pat,
                "kernel tile pipelines require `(index, tile)` or `(_, tile)`",
            )
        };

        let syn::Pat::Tuple(pattern) = loop_expression.pat.as_ref() else {
            return Err(invalid_pattern());
        };

        if pattern.elems.len() != 2 {
            return Err(invalid_pattern());
        }

        let index = match &pattern.elems[0] {
            syn::Pat::Ident(index) => scope.validate_new_name(index, "pipeline indices", false)?.clone(),
            syn::Pat::Wild(_) => syn::parse_quote!(__kernel_index),
            _ => return Err(invalid_pattern()),
        };

        let arguments = PipelineArguments::parse(&loop_expression.attrs[0])?;
        let bound = self.generate_size(&arguments.bound, Some(scope))?;
        let stages = arguments.stages.as_ref().map(|extent| self.generate_size(extent, Some(scope))).transpose()?;
        let kernels = &self.kernels;
        let (tiles, sources) = match (&pattern.elems[1], unparen(&loop_expression.expr)) {
            (syn::Pat::Ident(tile), expression) => (vec![tile], vec![expression]),
            (syn::Pat::Tuple(tiles), syn::Expr::Tuple(sources)) => {
                if tiles.elems.len() < 2 || sources.elems.len() != tiles.elems.len() {
                    return Err(syn::Error::new_spanned(
                        tiles,
                        "kernel pipeline groups require one binding per source and at least two sources",
                    ));
                }
                let tiles = tiles
                    .elems
                    .iter()
                    .map(|tile| match tile {
                        syn::Pat::Ident(tile) => Ok(tile),
                        _ => Err(syn::Error::new_spanned(tile, "kernel pipeline tiles require named bindings")),
                    })
                    .collect::<syn::Result<Vec<_>>>()?;
                (tiles, sources.elems.iter().map(unparen).collect())
            }
            _ => return Err(invalid_pattern()),
        };

        let mut streams = Vec::with_capacity(tiles.len());
        let mut grouped = tiles.len() > 1 || arguments.results.is_some();
        for source in sources {
            if let syn::Expr::MethodCall(call) = source
                && call.method == "chunks"
            {
                if arguments.window.is_some() {
                    return Err(syn::Error::new_spanned(
                        call,
                        "windowed kernel tile pipelines require leading tile axes",
                    ));
                }
                if call.args.len() != 2 || call.turbofish.is_some() {
                    return Err(syn::Error::new_spanned(call, "use `chunks(axis, width)` in a kernel pipeline"));
                }
                let value = self.generate_pipeline_source(&call.receiver, scope)?;
                let axis = self.generate_size(&call.args[0], Some(scope))?;
                let width = self.generate_size(&call.args[1], Some(scope))?;
                streams.push(quote!(#kernels::TileStream::chunks(&(#value), #axis, #width)));
                grouped = true;
            } else {
                let value = self.generate_pipeline_source(source, scope)?;
                streams.push(if grouped { quote!(#kernels::TileStream::rows(&(#value))) } else { quote!(&(#value)) });
            }
        }

        let source = if grouped { quote!([#(#streams),*]) } else { streams.pop().unwrap() };
        if let Some(results) = &arguments.results {
            if arguments.window.is_some() {
                return Err(syn::Error::new_spanned(
                    results,
                    "kernel pipeline result buffering requires a static loop",
                ));
            }

            let results = self.generate_size(results, Some(scope))?;
            let stages = stages.unwrap_or_else(|| quote!(2));
            let invalid = || {
                syn::Error::new_spanned(
                    &loop_expression.body,
                    "buffered kernel pipelines must start with an immutable `let` binding for the result",
                )
            };

            let [syn::Stmt::Local(local), consumer @ ..] = loop_expression.body.stmts.as_slice() else {
                return Err(invalid());
            };

            let (syn::Pat::Ident(result), Some(initializer)) = (&local.pat, &local.init) else {
                return Err(invalid());
            };

            if !local.attrs.is_empty() || initializer.diverge.is_some() {
                return Err(invalid());
            }

            // The producer can run ahead of the consumer. Its only staged inputs are immutable snapshots.
            // Conversely, the consumer receives the result after the input slots have been released.
            let mut body_scope = scope.specialized();

            body_scope.static_indices.push(index.clone());
            body_scope.bind_pipeline_tiles(&tiles)?;

            let name = body_scope.validate_new_name(result, "pipeline results", false)?.clone();

            let mut producer = Scope::new(tiles.iter().map(|tile| Binding::local(tile.ident.clone(), false)).collect());
            producer.static_indices = body_scope.static_indices.clone();
            producer.needs_context_import = scope.needs_context_import.clone();

            let value = self.generate_value(&initializer.expr, &producer)?;
            if !matches!(value.kind, ValueKind::ArrayOrDimension | ValueKind::Unknown) {
                return Err(syn::Error::new_spanned(&initializer.expr, "kernel pipeline producers must yield arrays"));
            }

            body_scope.bindings.truncate(scope.bindings.len());
            body_scope.bindings.push(Binding::local(name.clone(), false));

            let body = self.generate_statements(consumer, &mut body_scope)?;
            scope.merge_assignments(&body_scope, None);

            let provenance = self.generate_provenance_scope(loop_expression.span(), scope);

            return Ok(quote! {
                __kernel_context.invoke_with_provenance_scope(#provenance, || {
                    #kernels::KernelContextExtension::tile_pipeline_map(
                        &__kernel_context, #source, #bound, #stages, #results,
                        |#index, [#(#tiles),*]| {
                            let _ = #index;
                            #(let _ = &#tiles;)*
                            ::core::result::Result::Ok(#value)
                        },
                        |#index, #name| {
                            let _ = (#index, &#name);
                            #body
                            ::core::result::Result::Ok(())
                        },
                    )
                })?;
            });
        }

        if let Some(window) = arguments.window {
            let window = self.generate_size(&window, Some(scope))?;
            let stages = stages.unwrap_or_else(|| quote!(2));
            let arguments = quote!(#source, #bound, #window, #stages);
            return self.generate_staged_loop(loop_expression, scope, index, Some(&tiles), arguments);
        }

        let mut body_scope = scope.specialized();
        body_scope.static_indices.push(index.clone());
        let bindings = body_scope.bind_pipeline_tiles(&tiles)?;
        let bindings = if grouped && tiles.len() == 1 { quote!([#bindings]) } else { bindings };

        let body = self.generate_statements(&loop_expression.body.stmts, &mut body_scope)?;
        scope.merge_assignments(&body_scope, None);
        let provenance = self.generate_provenance_scope(loop_expression.span(), scope);

        let (operation, stages) = if grouped {
            (quote!(tile_pipeline_group), stages.unwrap_or_else(|| quote!(2)))
        } else {
            let stages = match stages {
                Some(stages) => quote!(::core::option::Option::Some(#stages)),
                None => quote!(::core::option::Option::None),
            };
            (quote!(tile_pipeline), stages)
        };

        Ok(quote! {
            __kernel_context.invoke_with_provenance_scope(#provenance, || {
                #kernels::KernelContextExtension::#operation(
                    &__kernel_context,
                    #source,
                    #bound,
                    #stages,
                    |#index, #bindings| {
                        let _ = #index;
                        #(let _ = &#tiles;)*
                        #body
                        ::core::result::Result::Ok(())
                    },
                )
            })?;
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
        let attributes = &loop_expression.attrs;
        let Some(attribute) = attributes.iter().find(|attribute| attribute.path().is_ident("bound")) else {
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
        let stages = if let Some(pipeline) = attributes.iter().find(|attr| attr.path().is_ident("pipeline")) {
            let stages = self.generate_size(&PipelineArguments::parse_stages(pipeline)?, Some(scope))?;
            quote!(::core::option::Option::Some(#stages))
        } else {
            quote!(::core::option::Option::None)
        };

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
                    #stages,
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
        result: BranchResult,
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

        let then_body = self.generate_value_block(&condition.then_branch, &branch_base, result)?;
        let else_body = match else_branch.as_ref() {
            syn::Expr::Block(block) => self.generate_value_block(&block.block, &branch_base, result)?,
            syn::Expr::If(nested) => {
                let nested = self.generate_value_condition(nested, &branch_base, result)?;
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
    fn generate_value_block(
        &self,
        block: &syn::Block,
        scope: &Scope,
        result: BranchResult,
    ) -> syn::Result<GeneratedValue> {
        let Some((syn::Stmt::Expr(tail, None), statements)) = block.stmts.split_last() else {
            return Err(syn::Error::new_spanned(block, "kernel `if` expression branches must end with a value"));
        };
        let mut branch_scope = scope.clone();
        let statements = self.generate_statements(statements, &mut branch_scope)?;
        let result = result(self, tail, &branch_scope)?;
        let tokens = quote! {
            #statements
            let __kernel_result = #result;
            ::core::result::Result::Ok(::std::vec![__kernel_result])
        };
        Ok(GeneratedValue { tokens, kind: result.kind })
    }
}

impl Scope {
    /// Add bindings in source order so a repeated name is diagnosed on the second occurrence.
    fn bind_pipeline_tiles(&mut self, tiles: &[&syn::PatIdent]) -> syn::Result<TokenStream> {
        for tile in tiles {
            let name = self.validate_new_name(tile, "pipeline tiles", false)?;
            self.bindings.push(Binding::local(name.clone(), false));
        }
        Ok(if let [tile] = tiles { quote!(#tile) } else { quote!([#(#tiles),*]) })
    }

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
                        ::core::option::Option::None,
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
        for statement in [
            parse_quote! {
                #[unroll(accumulator + 1)]
                for depth in 0..4 {}
            },
            parse_quote! {
                #[unroll(2)]
                for depth in 0..4 {
                    let vector = zeros::<f32>([depth]);
                }
            },
        ] {
            assert_eq!(error(statement), "staged kernel binding cannot be used as static shape metadata");
        }
    }

    #[test]
    fn test_kernel_code_generator_generate_tile_pipeline() {
        let generator = generator();
        let provenance = provenance();
        for (options, stages) in [
            (quote!(8), quote!(::core::option::Option::None)),
            (quote!(8, stages = N), quote!(::core::option::Option::Some(N))),
        ] {
            let statement = parse_quote! {
                #[pipeline(#options)]
                for (row, tile) in left {}
            };
            assert_eq!(
                generator.generate_statement(&statement, &mut scope()).unwrap().to_string(),
                quote! {
                    __kernel_context.invoke_with_provenance_scope(#provenance, || {
                        kernels::KernelContextExtension::tile_pipeline(
                            &__kernel_context,
                            &(left),
                            8,
                            #stages,
                            |row, tile| {
                                let _ = row;
                                let _ = &tile;
                                ::core::result::Result::Ok(())
                            },
                        )
                    })?;
                }
                .to_string(),
            );
        }
    }

    #[test]
    fn test_kernel_code_generator_generate_tile_pipeline_window() {
        let generator = generator();
        let provenance = provenance();
        let tile = scoped(quote!(tile.clone()));
        for (options, stages) in [
            (quote!(window = W), quote!(2)),
            (quote!(window = W, stages = N), quote!(N)),
            (quote!(stages = N, window = W,), quote!(N)),
        ] {
            let statement = parse_quote! {
                #[pipeline(8, #options)]
                for (row, tile) in left {
                    accumulator = tile;
                }
            };
            assert_eq!(
                generator.generate_statement(&statement, &mut scope()).unwrap().to_string(),
                quote! {
                    let __kernel_carried = __kernel_context.invoke_with_provenance_scope(#provenance, || {
                        kernels::KernelContextExtension::tile_pipeline_loop(
                            &__kernel_context,
                            &(left), 8, W, #stages,
                            ::std::vec![accumulator.clone()],
                            |row, #[allow(unused_variables)] tile, __kernel_values| {
                                let __kernel_context = row.context().clone();
                                #[allow(unused_variables, unused_mut)]
                                let mut accumulator = __kernel_values[0usize].clone();
                                accumulator = #tile;
                                ::core::result::Result::Ok(::std::vec![accumulator.clone()])
                            },
                        )
                    })?;
                    #[allow(unused_assignments)]
                    { accumulator = __kernel_carried[0usize].clone(); }
                }
                .to_string(),
            );
        }
    }

    #[test]
    fn test_kernel_code_generator_generate_tile_pipeline_validation() {
        let generator = mapped_generator();
        let error = |statement| generator.generate_statement(&statement, &mut mapped_scope()).unwrap_err().to_string();
        for pattern in [quote!(tile), quote!((_, _)), quote!((j,)), quote!((j, x, y))] {
            assert_eq!(
                error(parse_quote! {
                    #[pipeline(8)]
                    for #pattern in left {}
                }),
                "kernel tile pipelines require `(index, tile)` or `(_, tile)`",
            );
        }
        for (statement, message) in [
            (
                parse_quote!(
                    #[pipeline(8, results = 2)]
                    for (_, row) in left {}
                ),
                "buffered kernel pipelines must start with an immutable `let` binding for the result",
            ),
            (
                parse_quote!(
                    #[pipeline(8, window = 4, results = 2)]
                    for (_, row) in left {}
                ),
                "kernel pipeline result buffering requires a static loop",
            ),
            (
                parse_quote!(
                    #[pipeline(8, results = 2)]
                    for (_, row) in left {
                        let x = offset;
                    }
                ),
                "unknown kernel binding `offset`",
            ),
            (
                parse_quote!(
                    #[pipeline(8, results = 2)]
                    for (_, row) in left {
                        let x = row;
                        output.store(row);
                    }
                ),
                "unknown kernel binding `row`",
            ),
            (
                parse_quote!(
                    #[pipeline(8)]
                    for (_, (a, b)) in (left, left, left) {}
                ),
                "kernel pipeline groups require one binding per source and at least two sources",
            ),
            (
                parse_quote!(
                    #[pipeline(8)]
                    for (_, (a, _)) in (left, left) {}
                ),
                "kernel pipeline tiles require named bindings",
            ),
            (
                parse_quote!(
                    #[pipeline(8)]
                    for (_, (a, a)) in (left, left) {}
                ),
                "kernel pipeline tiles cannot shadow an existing binding",
            ),
            (
                parse_quote!(
                    #[pipeline(8)]
                    for (_, (a, b)) in (left, output) {}
                ),
                "kernel tile pipelines require a read-only input or a static view of one",
            ),
            (
                parse_quote!(
                    #[pipeline(8)]
                    for (_, (a, b)) in (left.chunks(2), left) {}
                ),
                "use `chunks(axis, width)` in a kernel pipeline",
            ),
            (
                parse_quote!(
                    #[pipeline(8, window = 4)]
                    for (_, (a, b)) in (left, left.chunks(0, 2)) {}
                ),
                "windowed kernel tile pipelines require leading tile axes",
            ),
        ] {
            assert_eq!(error(statement), message);
        }
        for source in [
            quote!(state),
            quote!(output),
            quote!(state.slice([..])),
            quote!(offset),
            quote!(left.dynamic_index(0, offset)),
        ] {
            assert_eq!(
                error(parse_quote! {
                    #[pipeline(8)]
                    for (_, tile) in #source {}
                }),
                "kernel tile pipelines require a read-only input or a static view of one",
            );
        }
        assert_eq!(
            error(parse_quote! {
                #[pipeline(8)]
                for (j, j) in left {}
            }),
            "kernel pipeline tiles cannot shadow an existing binding",
        );
        assert_eq!(
            error(parse_quote! {
                #[pipeline(8)]
                for (_, mut tile) in left {}
            }),
            "kernel pipeline tiles cannot be mutable",
        );
        for options in [quote!(offset), quote!(8, stages = offset), quote!(8, window = offset)] {
            assert_eq!(
                error(parse_quote! {
                    #[pipeline(#options)]
                    for (_, tile) in left {}
                }),
                "prefetched kernel value cannot be used as static shape metadata",
            );
        }
        assert_eq!(
            error(parse_quote! {
                #[pipeline(8, stages = 3)]
                for (row, tile) in left {
                    output.store(row);
                }
            }),
            "use `scalar::<T>(index)` to materialize an unrolled kernel index as an array",
        );
        assert_eq!(
            error(parse_quote! {
                #[pipeline(8, window = 4)]
                for (row, tile) in left {
                    output.index(0, row).store(tile);
                }
            }),
            "staged kernel binding cannot be used as static shape metadata",
        );
        assert_eq!(
            error(parse_quote! {
                #[pipeline(8, window = 4)]
                for (row, row) in left {}
            }),
            "kernel pipeline tiles cannot shadow an existing binding",
        );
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
                        ::core::option::Option::None,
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
                #[pipeline(stages = 2)]
                while true {}
            }),
            "kernel `while` loops require `#[bound(...)]`",
        );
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
                #[pipeline(stages = accumulator)]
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
        assert_eq!(scope.bindings[3].kind, ValueKind::Unknown);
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
