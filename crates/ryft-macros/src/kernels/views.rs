//! Reference views in kernel bodies. A declaration captures metadata and staged bindings. Each access reconstructs
//! the selected reference from the current region's bindings, so it sees writes made since the declaration.

use proc_macro2::TokenStream;
use quote::{format_ident, quote};
use syn::spanned::Spanned;

use super::{
    Access, Binding, GeneratedValue, KernelCodeGenerator, Scope, ShapeAnnotation, ValueKind, identifier, is_reserved,
    is_scalar_literal, unparen, unsuffixed_literal,
};

/// A view of an immutable root. Each transform takes the previous transform's output as its input.
#[derive(Clone)]
pub(super) struct View {
    /// Immutable reference binding used as the root in each region.
    source: syn::Ident,

    /// Access permissions inherited from the original reference.
    kind: ValueKind,

    /// Selections applied in source order.
    transforms: Vec<Transform>,

    /// Positions of the bindings holding the dynamic indices of this view and its parent selections.
    dynamic_indices: Vec<usize>,
}

/// Arguments are inline expressions or bindings evaluated once when the view is declared.
#[derive(Clone)]
enum Transform {
    Slice(TokenStream),
    Index { axis: TokenStream, index: TokenStream },
    DynamicIndex { axis: TokenStream, index: TokenStream },
}

/// Terminal tile selection. Reads without a padding literal must select complete tiles.
#[derive(Clone)]
pub(super) struct TileView {
    name: syn::Ident,
    target: View,
    shape: syn::Ident,
    padding: Option<syn::Ident>,
}

impl TileView {
    /// Name of the binding in the enclosing kernel scope.
    pub(super) fn name(&self) -> &syn::Ident {
        &self.name
    }

    /// Appends the same tile selection to a reference argument passed to a helper.
    pub(super) fn generate_metadata(&self) -> TokenStream {
        let shape = &self.shape;
        let padding = self.generate_padding();
        quote!(.tiles(#shape, #padding)?)
    }

    /// Generates the optional padding argument of a load. Its absence still needs a concrete fill type.
    fn generate_padding(&self) -> TokenStream {
        match &self.padding {
            Some(value) => quote!(::core::option::Option::Some(#value)),
            None => quote!(::core::option::Option::None::<::core::primitive::f32>),
        }
    }
}

impl KernelCodeGenerator {
    /// Captures a named view's root and each new transform in source order. Only the root and dynamic indices
    /// participate in region argument lists. Static bounds, axes, shapes, and padding remain ordinary Rust locals.
    pub(super) fn declare_view(
        &self,
        pattern: &syn::PatIdent,
        expression: &syn::Expr,
        scope: &mut Scope,
    ) -> syn::Result<TokenStream> {
        let mut expression = unparen(expression);
        let mut padding = None;
        if let syn::Expr::MethodCall(call) = expression
            && call.method == "pad"
        {
            if call.args.len() != 1 || call.turbofish.is_some() {
                return Err(syn::Error::new_spanned(call, "expected `reference.tiles(shape).pad(scalar)` metadata"));
            }
            padding = Some(&call.args[0]);
            expression = unparen(&call.receiver);
        }

        let shape = if let syn::Expr::MethodCall(call) = expression
            && call.method == "tiles"
        {
            if call.args.len() != 1 || call.turbofish.is_some() {
                return Err(syn::Error::new_spanned(call, "expected `reference.tiles(shape)` metadata"));
            }
            expression = &call.receiver;
            Some(&call.args[0])
        } else if padding.is_some() {
            return Err(syn::Error::new_spanned(expression, "padding requires a tile view"));
        } else {
            None
        };

        let kind = if shape.is_some() { "tile views" } else { "views" };
        let name = scope.validate_new_name(pattern, kind, false)?.clone();
        let (mut view, prefix) = self.extract_view(expression, scope)?;
        let mut declaration = TokenStream::new();

        if scope.binding(&view.source).is_some_and(|binding| binding.mutable) {
            scope.read_binding(&view.source)?;
            let source = std::mem::replace(&mut view.source, format_ident!("__kernel_{}_source", name));
            let binding = &view.source;
            declaration.extend(quote!(let #binding = #source.clone();));
            scope.bindings.push(Binding { kind: view.kind, ..Binding::local(binding.clone(), false) });
        }

        for (position, transform) in view.transforms.iter_mut().enumerate().skip(prefix) {
            match transform {
                Transform::Slice(ranges) => {
                    let binding = format_ident!("__kernel_{}_ranges_{}", name, position);
                    declaration.extend(quote! {
                        let #binding: &[::core::option::Option<::core::ops::Range<::core::primitive::usize>>] = #ranges;
                    });

                    *ranges = quote!(#binding);
                }
                Transform::Index { axis, index } | Transform::DynamicIndex { axis, index } => {
                    let axis_binding = format_ident!("__kernel_{}_axis_{}", name, position);
                    let index_binding = format_ident!("__kernel_{}_index_{}", name, position);
                    declaration.extend(quote! {
                        let #axis_binding: ::core::primitive::usize = #axis;
                        let #index_binding = #index;
                    });

                    *axis = quote!(#axis_binding);
                    *index = quote!(#index_binding);

                    if matches!(transform, Transform::DynamicIndex { .. }) {
                        view.dynamic_indices.push(scope.bindings.len());
                        scope.bindings.push(Binding::local(index_binding, false));
                    }
                }
            }
        }

        let Some(shape) = shape else {
            scope.views.push((name, view));
            return Ok(declaration);
        };

        let shape = self.generate_shape(shape, Some(scope))?;
        let shape_binding = format_ident!("__kernel_{}_shape", name);
        declaration.extend(quote!(let #shape_binding: &[::core::primitive::usize] = &(#shape)[..];));
        let padding = if let Some(value) = padding {
            if !is_scalar_literal(value) {
                return Err(syn::Error::new_spanned(value, "tile padding requires a scalar literal"));
            }

            let binding = format_ident!("__kernel_{}_padding", name);
            if let Some(parameter) = view.kind.parameter(&self.parameters) {
                let element = parameter.element_type(&self.core)?;
                let padding = if parameter.is_primitive_element() {
                    quote!(#value)
                } else {
                    self.generate_converted_scalar(&element, value)
                };
                declaration.extend(quote!(let #binding: #element = #padding;));
            } else {
                // The referent of a scratch reference is known only when tracing the access.
                let padding = self.generate_fill_literal(value);
                declaration.extend(quote!(let #binding = #padding;));
            }

            Some(binding)
        } else {
            None
        };

        scope.tiles.push(TileView { name, target: view, shape: shape_binding, padding });

        Ok(declaration)
    }

    /// Keeps unsuffixed literals exact until the referent's element type is available.
    pub(super) fn generate_fill_literal(&self, value: &syn::Expr) -> TokenStream {
        let kernels = &self.kernels;
        match unsuffixed_literal(value) {
            Some((kind, spelling)) => {
                let kind = format_ident!("{kind}");
                quote!(#kernels::__private::ScalarLiteral::#kind(#spelling))
            }
            None => quote!(#value),
        }
    }

    /// Parses an ordered path and returns the number of transforms already captured by a previous declaration.
    fn extract_view(&self, expression: &syn::Expr, scope: &Scope) -> syn::Result<(View, usize)> {
        let mut calls = Vec::new();
        let mut root = unparen(expression);
        while let syn::Expr::MethodCall(call) = root {
            calls.push(call);
            root = unparen(&call.receiver);
        }

        let invalid_root = || syn::Error::new_spanned(root, "kernel views require a named reference or view");
        let name = identifier(root).filter(|name| !is_reserved(name)).ok_or_else(invalid_root)?;
        let mut view = if let Some(view) = scope.view(&name) {
            view.clone()
        } else {
            let binding = scope.binding(&name).ok_or_else(invalid_root)?;
            View {
                source: binding.name.clone(),
                kind: binding.kind,
                transforms: Vec::new(),
                dynamic_indices: Vec::new(),
            }
        };

        let prefix = view.transforms.len();
        for call in calls.into_iter().rev() {
            if call.turbofish.is_some() {
                return Err(syn::Error::new_spanned(call, "kernel views do not accept explicit generic arguments"));
            }

            let transform = match call.method.to_string().as_str() {
                "slice" if call.args.len() == 1 => Transform::Slice(self.generate_ranges(&call.args[0], scope)?),
                "index" if call.args.len() == 2 => Transform::Index {
                    axis: self.generate_size(&call.args[0], Some(scope))?,
                    index: self.generate_size(&call.args[1], Some(scope))?,
                },
                "dynamic_index" if call.args.len() == 2 => {
                    let axis = self.generate_size(&call.args[0], Some(scope))?;
                    let value = self.generate_unscoped_value(&call.args[1], scope)?;

                    // A helper can return either a dimension or an integer array. Check the actual tracer once, before
                    // capturing a named view's index for use in a nested region.
                    let core = &self.core;
                    let index = quote!({
                        let __kernel_index = #value;
                        if ::core::matches!(
                            #core::Typed::r#type(&__kernel_index).as_ref(),
                            #core::ArrayIrType::Dimension(_)
                        ) {
                            #core::DimensionToScalar::to_scalar(&__kernel_index)?
                        } else {
                            __kernel_index
                        }
                    });

                    let index = self.generate_scoped_value(call.args[1].span(), index, scope);
                    Transform::DynamicIndex { axis, index }
                }
                _ => {
                    return Err(syn::Error::new_spanned(
                        call,
                        "expected `slice([ranges])`, `index(axis, index)`, or `dynamic_index(axis, scalar)`",
                    ));
                }
            };
            view.transforms.push(transform);
        }

        Ok((view, prefix))
    }

    /// Each axis selects a half-open range with static bounds or the entire axis.
    fn generate_ranges(&self, expression: &syn::Expr, scope: &Scope) -> syn::Result<TokenStream> {
        let syn::Expr::Array(ranges) = unparen(expression) else {
            return Err(syn::Error::new_spanned(expression, "kernel slices require an array of ranges"));
        };

        let ranges = ranges
            .elems
            .iter()
            .map(|range| match unparen(range) {
                syn::Expr::Range(syn::ExprRange {
                    start: None,
                    end: None,
                    limits: syn::RangeLimits::HalfOpen(_),
                    ..
                }) => Ok(quote!(::core::option::Option::None)),
                syn::Expr::Range(syn::ExprRange {
                    start: Some(start),
                    end: Some(end),
                    limits: syn::RangeLimits::HalfOpen(_),
                    ..
                }) => {
                    let start = self.generate_size(start, Some(scope))?;
                    let end = self.generate_size(end, Some(scope))?;
                    Ok(quote!(::core::option::Option::Some(#start..#end)))
                }
                _ => Err(syn::Error::new_spanned(range, "kernel slice ranges must be `start..end` or `..`")),
            })
            .collect::<syn::Result<Vec<_>>>()?;

        Ok(quote!(&[#(#ranges),*]))
    }

    /// Resolves a whole reference, an inline or declared view, or the reference underlying a tile selection.
    /// Retaining the root's kind keeps the original access and window policies available to consumers.
    pub(super) fn generate_reference_target(
        &self,
        expression: &syn::Expr,
        scope: &Scope,
    ) -> syn::Result<GeneratedValue> {
        if let Some(name) = identifier(expression) {
            if let Some(tiles) = scope.tile(&name) {
                return self.generate_view_target(&tiles.target, scope);
            }

            if let Some(view) = scope.view(&name) {
                return self.generate_view_target(view, scope);
            }
        }

        if is_view(expression) {
            let (view, _) = self.extract_view(expression, scope)?;
            return self.generate_view_target(&view, scope);
        }

        self.generate_value(expression, scope)
    }

    /// Validates a pipeline even in an inactive specialization. Every tile is selected from the same static
    /// read-only view. A terminal tile selection would lose its padding and block shape in a plain copy.
    pub(super) fn generate_pipeline_source(
        &self,
        expression: &syn::Expr,
        scope: &Scope,
    ) -> syn::Result<GeneratedValue> {
        let (view, _) = self.extract_view(expression, scope)?;
        if !matches!(view.kind, ValueKind::Parameter(index) if self.parameters[index].access == Access::Input)
            || view.transforms.iter().any(|transform| matches!(transform, Transform::DynamicIndex { .. }))
        {
            return Err(syn::Error::new_spanned(
                expression,
                "kernel tile pipelines require a read-only input or a static view of one",
            ));
        }
        self.generate_view_target(&view, scope)
    }

    /// Rebuilds a single reference path at the access, using the innermost region's root and dynamic indices.
    fn generate_view_target(&self, view: &View, scope: &Scope) -> syn::Result<GeneratedValue> {
        // A named view may be reconstructed several regions below its declaration.
        scope.read_binding(&view.source)?;
        for &index in &view.dynamic_indices {
            scope.capture(index);
        }

        let Self { kernels, core, .. } = self;
        let source = &view.source;
        let mut tokens = quote!(#source);
        for (position, transform) in view.transforms.iter().enumerate() {
            if position == 0 && !matches!(transform, Transform::Slice(_)) {
                tokens = quote!(#core::ReferenceView::new(#source.clone())?);
            }

            tokens = match transform {
                Transform::Slice(ranges) => quote!(#kernels::KernelReferenceTarget::slice_ranges(&#tokens, #ranges)?),
                Transform::Index { axis, index } => quote!(#core::ReferenceView::index(#tokens, #axis, #index)?),
                Transform::DynamicIndex { axis, index } => {
                    quote!(#core::ReferenceView::dynamic_index(#tokens, #axis, &(#index))?)
                }
            };
        }

        Ok(GeneratedValue { tokens, kind: view.kind })
    }

    /// Accesses a tile at one staged or static coordinate per remaining axis. The context checks the block shape and
    /// converts coordinates to element offsets. At the selected view's edges, it pads reads with a declared padding,
    /// rejects other reads and clips writes.
    pub(super) fn generate_tile_access(
        &self,
        call: &syn::ExprMethodCall,
        view: &TileView,
        scope: &Scope,
    ) -> syn::Result<GeneratedValue> {
        let kernels = &self.kernels;
        let store = match (call.method.to_string().as_str(), call.args.len(), call.turbofish.is_some()) {
            ("load", 1, false) => None,
            ("store", 2, false) => Some(quote!(tile_store)),
            ("atomic_accumulate", 2, false) => Some(quote!(tile_atomic_accumulate)),
            ("reduce_sum" | "sum", 2, false) => Some(quote!(tile_reduce_sum)),
            _ => {
                return Err(syn::Error::new_spanned(
                    call,
                    "tile views only support `load([indices])`, `store([indices], value)`, \
                     `atomic_accumulate([indices], value)`, `reduce_sum([indices], value)` and `sum([indices], value)`",
                ));
            }
        };

        let syn::Expr::Array(indices) = unparen(&call.args[0]) else {
            return Err(syn::Error::new_spanned(&call.args[0], "tile indices require an explicit array"));
        };

        if let Some(parameter) = view.target.kind.parameter(&self.parameters) {
            // An output starts uninitialized. The verifier checks that every read follows a definite write.
            if store.is_some() && matches!(parameter.access, Access::Input | Access::Prefetch) {
                return Err(syn::Error::new_spanned(&call.method, "cannot store through a read-only tile view"));
            }

            if let ShapeAnnotation::Rank(rank) = parameter.shape {
                let removed = view.target.transforms.iter().filter(|t| !matches!(t, Transform::Slice(_))).count();
                if let Some(rank) = rank.checked_sub(removed)
                    && indices.elems.len() != rank
                {
                    let unit = if rank == 1 { "index" } else { "indices" };
                    return Err(syn::Error::new_spanned(
                        indices,
                        format!("tile accesses through `{}` require `{rank}` {unit}", view.name),
                    ));
                }
            }
        }

        let indices = indices
            .elems
            .iter()
            .map(|index| self.generate_tile_index(index, scope))
            .collect::<syn::Result<Vec<_>>>()?;
        let target = self.generate_view_target(&view.target, scope)?;
        let shape = &view.shape;
        if let Some(operation) = store {
            let value = self.generate_value(&call.args[1], scope)?;
            let tokens = quote! {
                #kernels::KernelContextExtension::#operation(
                    &__kernel_context, &#target, #shape, &[#(#indices),*], &(#value)
                )?
            };
            Ok(GeneratedValue { tokens, kind: ValueKind::Unknown })
        } else {
            let padding = view.generate_padding();
            let tokens = quote! {
                #kernels::KernelContextExtension::tile_load(
                    &__kernel_context, &#target, #shape, &[#(#indices),*], #padding
                )?
            };
            Ok(GeneratedValue { tokens, kind: ValueKind::ArrayOrDimension })
        }
    }
}

/// Returns whether the expression applies a reference transform, independently of whether the receiver is valid.
pub(super) fn is_view(expression: &syn::Expr) -> bool {
    let syn::Expr::MethodCall(call) = unparen(expression) else { return false };
    call.method == "slice" || call.method == "index" || call.method == "dynamic_index"
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;
    use syn::parse_quote;

    use crate::kernels::tests::{generator, input_extent, scope, scoped, scoped_dimension};

    use super::*;

    /// Expected conversion of a dynamic index whose type is known only at tracing time.
    fn dynamic_index() -> TokenStream {
        let core = quote!(kernels::__private::core);
        scoped(quote!({
            let __kernel_index = accumulator.clone();
            if ::core::matches!(#core::Typed::r#type(&__kernel_index).as_ref(), #core::ArrayIrType::Dimension(_)) {
                #core::DimensionToScalar::to_scalar(&__kernel_index)?
            } else {
                __kernel_index
            }
        }))
    }

    #[test]
    fn test_kernel_code_generator_declare_view() {
        let generator = generator();
        let mut scope = scope();
        let declaration = generator
            .generate_statement(&parse_quote!(let tiles = left.tiles([8, left.shape()[1]]).pad(-1.0);), &mut scope)
            .unwrap();
        let columns = input_extent("__kernel_left_metadata", 1);
        assert_eq!(
            declaration.to_string(),
            quote! {
                let __kernel_tiles_shape: &[::core::primitive::usize] =
                    &([8, #columns.map_err(kernels::__private::core::ProgramError::custom)?])[..];
                let __kernel_tiles_padding: ::core::primitive::f32 = -1.0;
            }
            .to_string(),
        );
        let tiles = scope.tile(&format_ident!("tiles")).unwrap();
        assert_eq!(tiles.target.source, "left");
        assert_eq!(tiles.target.kind, ValueKind::Parameter(0));
        assert_eq!(
            tiles.generate_metadata().to_string(),
            quote!(.tiles(__kernel_tiles_shape, ::core::option::Option::Some(__kernel_tiles_padding))?).to_string(),
        );

        // The second declaration reuses the dynamic binding from the first one. Only that staged binding needs
        // to cross a region boundary. Static axis, index, range and shape bindings are captured by the closure.
        let count = scope.bindings.len();
        let index = dynamic_index();
        assert_eq!(
            generator
                .generate_statement(&parse_quote!(let row = left.dynamic_index(0, accumulator);), &mut scope,)
                .unwrap()
                .to_string(),
            quote! {
                let __kernel_row_axis_0: ::core::primitive::usize = 0;
                let __kernel_row_index_0 = #index;
            }
            .to_string(),
        );
        assert_eq!(
            generator
                .generate_statement(&parse_quote!(let dst = row.slice([..]).index(0, 1).tiles([]);), &mut scope,)
                .unwrap()
                .to_string(),
            quote! {
                let __kernel_dst_ranges_1: &[::core::option::Option<::core::ops::Range<::core::primitive::usize>>] =
                    &[::core::option::Option::None];
                let __kernel_dst_axis_2: ::core::primitive::usize = 0;
                let __kernel_dst_index_2 = 1;
                let __kernel_dst_shape: &[::core::primitive::usize] = &([])[..];
            }
            .to_string(),
        );
        assert_eq!(scope.bindings.len(), count + 1);
        let region = scope.region();
        assert_eq!(region.bindings[count].name, "__kernel_row_index_0");
        assert!(!region.bindings[count].mutable);
        let tiles = region.tile(&format_ident!("dst")).unwrap();
        assert_eq!(
            tiles.generate_metadata().to_string(),
            quote!(.tiles(__kernel_dst_shape, ::core::option::Option::None::<::core::primitive::f32>)?).to_string(),
        );

        let error = |statement| generator.generate_statement(&statement, &mut scope.clone()).unwrap_err().to_string();
        assert_eq!(error(parse_quote!(let bad = left.pad(0.0);)), "padding requires a tile view");
        assert_eq!(
            error(parse_quote!(let bad = left.tiles([8, 32]).pad(left);)),
            "tile padding requires a scalar literal",
        );
        assert_eq!(
            error(parse_quote!(let mut bad = left.tiles([8, 32]).pad(0.0);)),
            "kernel tile views cannot be mutable",
        );
        assert_eq!(
            error(parse_quote!(let bad = left.tiles([8, left.shape()[2]]).pad(0.0);)),
            "shape axis `2` is out of bounds for kernel input `left` with rank `2`",
        );
    }

    #[test]
    fn test_kernel_code_generator_extract_view() {
        let generator = generator();
        let mut scope = scope();
        scope.bindings.push(Binding::local(format_ident!("__kernel_head_source"), false));
        let (view, prefix) =
            generator.extract_view(&parse_quote!(left.slice([.., 1..left.shape()[1]])), &scope).unwrap();
        let columns = input_extent("__kernel_left_metadata", 1);
        assert_eq!(view.source, "left");
        assert_eq!(view.kind, ValueKind::Parameter(0));
        assert_eq!(prefix, 0);
        let [Transform::Slice(ranges)] = view.transforms.as_slice() else { panic!("expected one slice") };
        assert_eq!(
            ranges.to_string(),
            quote!(&[
                ::core::option::Option::None,
                ::core::option::Option::Some(1..#columns.map_err(kernels::__private::core::ProgramError::custom)?)
            ])
            .to_string(),
        );

        let error = |expression| generator.extract_view(&expression, &scope).err().unwrap().to_string();
        assert_eq!(error(parse_quote!(missing.slice([..]))), "kernel views require a named reference or view");
        assert_eq!(
            error(parse_quote!(__kernel_head_source.slice([..]))),
            "kernel views require a named reference or view"
        );
        assert_eq!(
            error(parse_quote!(left.slice([..], [..]))),
            "expected `slice([ranges])`, `index(axis, index)`, or `dynamic_index(axis, scalar)`",
        );
        assert_eq!(error(parse_quote!(left.slice(ranges))), "kernel slices require an array of ranges");
        assert_eq!(
            error(parse_quote!(left.slice([..]).slice([0..=1]))),
            "kernel slice ranges must be `start..end` or `..`"
        );
        assert_eq!(error(parse_quote!(left.slice([1..]))), "kernel slice ranges must be `start..end` or `..`");
        assert_eq!(error(parse_quote!(left.slice([0..host()]))), "unsupported shape metadata expression");
        assert_eq!(
            error(parse_quote!(left.index(0, accumulator))),
            "staged kernel binding cannot be used as static shape metadata"
        );
        assert_eq!(error(parse_quote!(left.dynamic_index(0, missing))), "unknown kernel binding `missing`");
        assert_eq!(
            error(parse_quote!(left.index::<u32>(0, 0))),
            "kernel views do not accept explicit generic arguments"
        );
    }

    #[test]
    fn test_kernel_code_generator_generate_reference_target() {
        let generator = generator();
        let mut scope = scope();
        generator.generate_statement(&parse_quote!(let row = left.index(0, 1);), &mut scope).unwrap();
        let target = generator
            .generate_reference_target(&parse_quote!(row.slice([..]).dynamic_index(0, accumulator)), &scope.region())
            .unwrap();
        assert_eq!(target.kind, ValueKind::Parameter(0));
        let index = dynamic_index();
        assert_eq!(
            target.tokens.to_string(),
            quote! {
                kernels::__private::core::ReferenceView::dynamic_index(
                    kernels::KernelReferenceTarget::slice_ranges(
                        &kernels::__private::core::ReferenceView::index(
                            kernels::__private::core::ReferenceView::new(left.clone())?,
                            __kernel_row_axis_0, __kernel_row_index_0
                        )?,
                        &[::core::option::Option::None]
                    )?,
                    0, &(#index)
                )?
            }
            .to_string(),
        );
    }

    #[test]
    fn test_kernel_code_generator_generate_tile_access() {
        let generator = generator();
        let mut scope = scope();
        generator
            .generate_statement(&parse_quote!(let tiles = left.tiles([8, 32]).pad(0.0);), &mut scope)
            .unwrap();
        generator
            .generate_statement(&parse_quote!(let dst = output.tiles([8, 32]).pad(0.0);), &mut scope)
            .unwrap();
        generator
            .generate_statement(&parse_quote!(let row = left.index(0, 0).tiles([32]);), &mut scope)
            .unwrap();
        let access = |expression| {
            generator
                .generate_unscoped_value(&expression, &scope)
                .map(|access| access.tokens.to_string())
                .map_err(|error| error.to_string())
        };
        let indices = scoped(quote!(indices.clone()));
        let one = scoped_dimension(1);
        let value = scoped(quote!(accumulator.clone()));
        assert_eq!(
            access(parse_quote!(tiles.load([indices, 1]))),
            Ok(quote! {
                kernels::KernelContextExtension::tile_load(
                    &__kernel_context, &left, __kernel_tiles_shape, &[#indices, #one],
                    ::core::option::Option::Some(__kernel_tiles_padding)
                )?
            }
            .to_string()),
        );
        assert_eq!(
            access(parse_quote!(dst.store([indices, 1], accumulator))),
            Ok(quote! {
                kernels::KernelContextExtension::tile_store(
                    &__kernel_context, &output, __kernel_dst_shape, &[#indices, #one], &(#value)
                )?
            }
            .to_string()),
        );
        assert_eq!(
            access(parse_quote!(dst.atomic_accumulate([indices, 1], accumulator))),
            Ok(quote! {
                kernels::KernelContextExtension::tile_atomic_accumulate(
                    &__kernel_context, &output, __kernel_dst_shape, &[#indices, #one], &(#value)
                )?
            }
            .to_string()),
        );
        let reduction = Ok(quote! {
            kernels::KernelContextExtension::tile_reduce_sum(
                &__kernel_context, &output, __kernel_dst_shape, &[#indices, #one], &(#value)
            )?
        }
        .to_string());
        assert_eq!(access(parse_quote!(dst.reduce_sum([indices, 1], accumulator))), reduction);
        assert_eq!(access(parse_quote!(dst.sum([indices, 1], accumulator))), reduction);
        assert_eq!(
            access(parse_quote!(dst.load([indices, 1]))),
            Ok(quote! {
                kernels::KernelContextExtension::tile_load(
                    &__kernel_context, &output, __kernel_dst_shape, &[#indices, #one],
                    ::core::option::Option::Some(__kernel_dst_padding)
                )?
            }
            .to_string()),
        );
        let row_target = quote! {
            kernels::__private::core::ReferenceView::index(
                kernels::__private::core::ReferenceView::new(left.clone())?,
                __kernel_row_axis_0, __kernel_row_index_0
            )?
        };
        assert_eq!(
            access(parse_quote!(row.load([indices]))),
            Ok(quote! {
                kernels::KernelContextExtension::tile_load(
                    &__kernel_context, &#row_target, __kernel_row_shape, &[#indices],
                    ::core::option::Option::None::<::core::primitive::f32>
                )?
            }
            .to_string()),
        );
        let error = |expression| access(expression).unwrap_err();
        assert_eq!(
            error(parse_quote!(tiles.store([0, 0]))),
            "tile views only support `load([indices])`, `store([indices], value)`, \
             `atomic_accumulate([indices], value)`, `reduce_sum([indices], value)` and `sum([indices], value)`",
        );
        assert_eq!(error(parse_quote!(tiles.load(indices))), "tile indices require an explicit array");
        assert_eq!(error(parse_quote!(tiles.load([0]))), "tile accesses through `tiles` require `2` indices");
        assert_eq!(error(parse_quote!(row.load([0, 0]))), "tile accesses through `row` require `1` index");
        assert_eq!(error(parse_quote!(row.store([0], accumulator))), "cannot store through a read-only tile view");
        assert_eq!(
            error(parse_quote!(row.atomic_accumulate([0], accumulator))),
            "cannot store through a read-only tile view",
        );
    }
}
