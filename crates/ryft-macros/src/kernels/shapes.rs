//! Checked shape metadata, block mappings, and kernel axes.

use proc_macro2::TokenStream;
use quote::{ToTokens, format_ident, quote};

use crate::helpers::idents::same_name;

use super::{
    GridExtent, KernelCodeGenerator, Peer, Scope, ShapeAnnotation, ValueKind, identifier, is_reserved, unparen,
};

/// Determines which operations and input shapes are available in a static expression.
#[derive(Copy, Clone, PartialEq, Eq)]
enum Metadata {
    /// A branch condition or launch requirement that permits comparisons and short-circuit Boolean operators.
    Predicate,

    /// An integer expression for a size, axis, index, or bound.
    Size,

    /// An integer expression for a constant dimension, whose literals can have any integer suffix.
    Dimension,

    /// The number of participating devices. This count must be known before computing the shape of a gathered input.
    PeerRanks,
}

impl KernelCodeGenerator {
    /// Generates the `MappingExpression` of one block index or element start of a parameter window, which consists of
    /// grid axis names, `prefetch` parameter names, integer literals, and shape metadata (e.g., named constants),
    /// combined with `+`, `-`, `*`, `/`, `%`, `min`, `max`, and `saturating_sub`. Integer literals and shape metadata
    /// become constants.
    pub(super) fn generate_mapping(&self, expression: &syn::Expr) -> syn::Result<TokenStream> {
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
                let binding = self.axis_binding(axis);
                match self.axes()[axis].extent {
                    GridExtent::Cyclic(_) | GridExtent::Grouped(_) => Ok(quote!(#binding.mapping())),
                    _ => Ok(quote!(#kernels::MappingExpression::GridCoordinate(#binding))),
                }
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
                let constant = self.generate_size(expression, None)?;
                Ok(quote!(#kernels::MappingExpression::Constant(#constant)))
            }
        }
    }

    /// Generates a shape list or a named shape constant. Each element must be a scalar size. Launch metadata has no
    /// body scope. Inside a trace, even a view with no corresponding Rust variable shadows a Rust constant with the
    /// same name.
    pub(super) fn generate_shape(&self, expression: &syn::Expr, scope: Option<&Scope>) -> syn::Result<TokenStream> {
        match expression {
            syn::Expr::Array(array) => {
                let elements =
                    array.elems.iter().map(|item| self.generate_size(item, scope)).collect::<syn::Result<Vec<_>>>()?;
                Ok(quote!([#(#elements),*]))
            }
            syn::Expr::Paren(syn::ExprParen { expr, .. }) | syn::Expr::Group(syn::ExprGroup { expr, .. }) => {
                let expression = self.generate_shape(expr, scope)?;
                Ok(quote!((#expression)))
            }
            _ => self.generate_size(expression, scope),
        }
    }

    /// Generates a static branch condition or a launch requirement, allowing comparisons and short-circuit logic.
    pub(super) fn generate_predicate(&self, expression: &syn::Expr, scope: Option<&Scope>) -> syn::Result<TokenStream> {
        self.generate_metadata(expression, scope, Metadata::Predicate)
    }

    /// Generates a single static size, axis, index, or bound, excluding arrays and predicates.
    pub(super) fn generate_size(&self, expression: &syn::Expr, scope: Option<&Scope>) -> syn::Result<TokenStream> {
        self.generate_metadata(expression, scope, Metadata::Size)
    }

    /// Generates the checked `usize` value of a constant dimension. [`Scope::static_dependency`] determines which
    /// expressions qualify.
    pub(super) fn generate_static_dimension(&self, expression: &syn::Expr, scope: &Scope) -> syn::Result<TokenStream> {
        self.generate_metadata(unparen(expression), Some(scope), Metadata::Dimension)
    }

    /// Generates the number of participating devices before the gathered input has a shape.
    pub(super) fn generate_peer_ranks(&self, expression: &syn::Expr) -> syn::Result<TokenStream> {
        self.generate_metadata(expression, None, Metadata::PeerRanks)
    }

    /// Generates checked arithmetic over integer literals, path constants and static argument extents. The scope
    /// determines which bindings are visible and how to propagate errors, independently of whether the surrounding
    /// expression permits predicates.
    fn generate_metadata(
        &self,
        expression: &syn::Expr,
        scope: Option<&Scope>,
        metadata: Metadata,
    ) -> syn::Result<TokenStream> {
        let Self { kernels, core, .. } = self;
        let generate = |input| self.generate_metadata(input, scope, metadata);
        match expression {
            syn::Expr::Lit(syn::ExprLit { lit: syn::Lit::Int(literal), .. }) if metadata == Metadata::Dimension => {
                let value = parse_integer(literal)?;
                Ok(quote!(#value))
            }
            syn::Expr::Lit(syn::ExprLit { lit: syn::Lit::Int(literal), .. }) => {
                validate_integer(literal)?;
                Ok(quote!(#literal))
            }
            syn::Expr::Lit(syn::ExprLit { lit: syn::Lit::Bool(literal), .. }) if metadata == Metadata::Predicate => {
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

                    if self.prefetches().any(|parameter| same_name(&parameter.name, name)) {
                        return Err(syn::Error::new_spanned(
                            name,
                            "prefetched kernel value cannot be used as static shape metadata",
                        ));
                    }

                    if self.parameters.iter().any(|parameter| same_name(&parameter.name, name))
                        || self.inline.iter().flatten().any(|input| same_name(&input.name, name))
                    {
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

                    if self.is_symbolic_extent(name) {
                        return Err(syn::Error::new_spanned(
                            name,
                            "symbolic grid extent cannot be used as static shape metadata",
                        ));
                    }

                    Self::validate_static_name(name, scope)?;
                    if self.shadows_parent_item(name, scope) {
                        return Ok(quote!(super::#path));
                    }
                }

                Ok(quote!(#path))
            }
            syn::Expr::Paren(syn::ExprParen { expr, .. }) | syn::Expr::Group(syn::ExprGroup { expr, .. }) => {
                let expression = generate(expr)?;
                Ok(quote!((#expression)))
            }
            syn::Expr::Binary(binary) => {
                let left = generate(&binary.left)?;
                let right = generate(&binary.right)?;
                let operator = &binary.op;

                // Unsigned division and remainder can only fail on a zero divisor. Select the checked operation and its
                // diagnostic here, leaving comparisons and short-circuiting Boolean operators intact.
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
                        if metadata == Metadata::Predicate =>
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

                Ok(self.generate_shape_result(result, scope.is_some()))
            }
            syn::Expr::Index(index) => self.generate_shape_extent(index, scope, metadata),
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
                Ok(self.generate_shape_result(result, scope.is_some()))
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

    /// Generates the evaluation of an argument extent written as `argument.shape()[axis]` in shape metadata. Refer to
    /// [`KernelCodeGenerator::generate_shape`] for more information.
    fn generate_shape_extent(
        &self,
        index: &syn::ExprIndex,
        scope: Option<&Scope>,
        metadata: Metadata,
    ) -> syn::Result<TokenStream> {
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

        let rank = if let Some(argument) = self.arguments().find(|parameter| same_name(&parameter.name, &name)) {
            if metadata == Metadata::PeerRanks && matches!(argument.peer, Some(Peer::GatheredInput { .. })) {
                return Err(syn::Error::new_spanned(&call.receiver, "`ranks` cannot depend on the gathered shape"));
            }
            let ShapeAnnotation::Rank(rank) = argument.shape else { unreachable!() };
            Some(rank)
        } else if self
            .inline
            .iter()
            .flatten()
            .any(|input| input.kind != ValueKind::Dimension && same_name(&input.name, &name))
        {
            None
        } else {
            return Err(syn::Error::new_spanned(&call.receiver, "unknown shape metadata input"));
        };

        // Literal axes on ranked parameters are checked during expansion. A const parameter only has a value after
        // specialization, and inline helpers only know the input rank when the caller traces the helper.
        let input = if let Some(scope) = scope {
            let Some(used) = scope.binding_index(&name).and_then(|index| scope.metadata.get(index)) else {
                return Err(syn::Error::new_spanned(&call.receiver, "unknown shape metadata input"));
            };
            used.set(true);
            format_ident!("__kernel_{}_metadata", name)
        } else {
            name.clone()
        };

        let extent = if let (Some(rank), Some(literal)) = (rank, integer_literal(&index.index)) {
            let axis = parse_integer(literal)?;
            if axis >= rank {
                return Err(syn::Error::new_spanned(
                    literal,
                    format!("shape axis `{axis}` is out of bounds for kernel input `{name}` with rank `{rank}`"),
                ));
            }
            quote!(#input.shape().dimensions()[#axis])
        } else {
            let axis =
                self.generate_axis(&index.index, "shape axis must be an integer literal or a const parameter", scope)?;
            let name = name.to_string();
            let result = quote!({
                let __kernel_axis = #axis;
                let __kernel_dimensions = #input.shape().dimensions();
                __kernel_dimensions.get(__kernel_axis).ok_or_else(|| {
                    #kernels::KernelError::Type(#core::TypeError::invalid(::std::format!(
                        "shape axis `{}` is out of bounds for kernel input `{}` with rank `{}`",
                        __kernel_axis, #name, __kernel_dimensions.len(),
                    )))
                })
            });
            self.generate_shape_result(result, scope.is_some())
        };

        // Only the selected axis needs a static extent, even when other axes are dynamic.
        let result = quote! {
            #extent.value().ok_or_else(|| {
                #kernels::KernelError::Type(#core::TypeError::invalid(
                    "kernel shape metadata requires a static axis extent",
                ))
            })
        };

        Ok(self.generate_shape_result(result, scope.is_some()))
    }

    /// Saves each input type read by the body once, before staged bindings shadow the original arguments.
    pub(super) fn generate_metadata_bindings(&self, scope: &Scope) -> TokenStream {
        let core = &self.core;
        let mut bindings = TokenStream::new();
        for (binding, used) in scope.bindings.iter().zip(scope.metadata.iter()) {
            if used.get() {
                let name = &binding.name;
                let metadata = format_ident!("__kernel_{}_metadata", name);
                bindings.extend(if self.inline.is_some() {
                    quote!(let #metadata: &#core::ArrayType = &#core::Typed::r#type(#name);)
                } else {
                    quote!(let #metadata = #name;)
                });
            }
        }
        bindings
    }

    /// Check the lexical binding even for a name declared as a const parameter. A view can hide it in a body.
    fn validate_static_name(name: &syn::Ident, scope: Option<&Scope>) -> syn::Result<()> {
        if scope.is_some_and(|scope| scope.contains_staged(name)) {
            return Err(syn::Error::new_spanned(name, "staged kernel binding cannot be used as static shape metadata"));
        }
        Ok(())
    }

    /// Returns a bare `const AXIS: usize` parameter. Arbitrary host expressions cannot select axes.
    fn const_axis(&self, expression: &syn::Expr, scope: Option<&Scope>) -> syn::Result<Option<syn::Ident>> {
        if let Some(name) = identifier(expression)
            && self.generics.const_params().any(|parameter| same_name(&parameter.ident, &name))
        {
            Self::validate_static_name(&name, scope)?;
            return Ok(Some(name));
        }
        Ok(None)
    }

    /// Emits a single unsigned axis, normalizing literal spellings to `usize`.
    fn generate_axis(&self, expression: &syn::Expr, expected: &str, scope: Option<&Scope>) -> syn::Result<TokenStream> {
        if let Some(literal) = integer_literal(expression) {
            let axis = parse_integer(literal)?;
            Ok(quote!(#axis))
        } else if let Some(axis) = self.const_axis(expression, scope)? {
            Ok(quote!(#axis))
        } else {
            Err(syn::Error::new_spanned(expression, expected))
        }
    }

    /// Lowers the explicit axes of a shape operation, preserving their order for the operation's own validation.
    pub(super) fn generate_axes(
        &self,
        expression: &syn::Expr,
        kind: &str,
        scope: &Scope,
    ) -> syn::Result<Vec<TokenStream>> {
        let syn::Expr::Array(axes) = unparen(expression) else {
            return Err(syn::Error::new_spanned(expression, format!("kernel {kind} require an array of axes")));
        };
        let expected = format!("kernel {kind} require integer literals or const parameters");
        axes.elems.iter().map(|axis| self.generate_axis(axis, &expected, Some(scope))).collect()
    }

    /// `argmax` accepts signed literals. The core `Axis` conversion widens `usize` losslessly to `i128`, so even
    /// `usize::MAX` is checked as a positive axis against the rank instead of wrapping to a negative index.
    pub(super) fn generate_argmax_axis(&self, expression: &syn::Expr, scope: &Scope) -> syn::Result<TokenStream> {
        let axis = unparen(expression);
        if let Some(parameter) = self.const_axis(axis, Some(scope))? {
            return Ok(quote!(#parameter));
        }

        let magnitude = match axis {
            syn::Expr::Unary(syn::ExprUnary { op: syn::UnOp::Neg(_), expr, .. }) => expr.as_ref(),
            _ => axis,
        };

        let Some(literal) = integer_literal(magnitude) else {
            return Err(syn::Error::new_spanned(
                axis,
                "kernel `argmax` requires an integer literal or a const parameter",
            ));
        };

        validate_integer(literal)?;

        Ok(quote!(#axis))
    }

    /// Propagates a shape metadata error as a `KernelError` in the definition or as a `ProgramError` in a traced body.
    fn generate_shape_result(&self, result: TokenStream, traced: bool) -> TokenStream {
        let core = &self.core;
        if traced { quote!(#result.map_err(#core::ProgramError::custom)?) } else { quote!(#result?) }
    }
}

/// What the value of a static expression in a kernel body depends on.
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum StaticDependency {
    /// Integer literals only. Such an expression is also valid array arithmetic.
    Literals,

    /// At least one constant, input shape or unrolled index, which array arithmetic does not accept.
    Metadata,
}

impl Scope {
    /// Returns what a static expression depends on, or [`None`] if tracing cannot evaluate `expression`. A staged
    /// binding or view hides a constant with the same name. An unknown name counts as a constant because only Rust can
    /// resolve it.
    pub(super) fn static_dependency(&self, expression: &syn::Expr) -> Option<StaticDependency> {
        match unparen(expression) {
            syn::Expr::Lit(syn::ExprLit { lit: syn::Lit::Int(_), .. }) => Some(StaticDependency::Literals),
            syn::Expr::Path(syn::ExprPath { qself: None, path, .. }) => path
                .get_ident()
                .is_none_or(|name| !self.contains_staged(name) && !is_reserved(name))
                .then_some(StaticDependency::Metadata),
            syn::Expr::Index(_) => Some(StaticDependency::Metadata),
            syn::Expr::Binary(binary)
                if matches!(
                    binary.op,
                    syn::BinOp::Add(_)
                        | syn::BinOp::Sub(_)
                        | syn::BinOp::Mul(_)
                        | syn::BinOp::Div(_)
                        | syn::BinOp::Rem(_)
                ) =>
            {
                Some(self.static_dependency(&binary.left)?.max(self.static_dependency(&binary.right)?))
            }
            syn::Expr::MethodCall(call)
                if ["div_ceil", "min", "max", "saturating_sub"].iter().any(|method| call.method == method)
                    && call.args.len() == 1
                    && call.turbofish.is_none() =>
            {
                Some(self.static_dependency(&call.receiver)?.max(self.static_dependency(&call.args[0])?))
            }
            _ => None,
        }
    }
}

/// Returns the literal inside any parentheses and forwarded groups, excluding negative and computed values.
pub(super) fn integer_literal(expression: &syn::Expr) -> Option<&syn::LitInt> {
    match unparen(expression) {
        syn::Expr::Lit(syn::ExprLit { lit: syn::Lit::Int(literal), .. }) => Some(literal),
        _ => None,
    }
}

/// `syn` permits arbitrary suffixes in macro input and `base10_parse` discards them. Validate the spelling before
/// extracting the value, preserving the original source span in diagnostics.
fn validate_integer(literal: &syn::LitInt) -> syn::Result<()> {
    match literal.suffix() {
        "" | "i8" | "i16" | "i32" | "i64" | "i128" | "isize" | "u8" | "u16" | "u32" | "u64" | "u128" | "usize" => {
            Ok(())
        }
        suffix => Err(syn::Error::new_spanned(literal, format!("invalid kernel integer suffix `{suffix}`"))),
    }
}

/// Extracts a non-negative metadata value representable as a `usize`.
pub(super) fn parse_integer(literal: &syn::LitInt) -> syn::Result<usize> {
    validate_integer(literal)?;
    literal.base10_parse()
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;
    use syn::parse_quote;

    use crate::kernels::tests::{generator, input_extent, invisible_group, mapped_generator, mapped_scope, scope};

    use super::*;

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
        let scope = scope();
        let shape = |expression, traced: bool| {
            generator
                .generate_shape(&expression, traced.then_some(&scope))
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
        let predicate = parse_quote!(left.shape()[0] == indices.shape()[0] && true);
        assert_eq!(
            generator.generate_predicate(&predicate, Some(&scope)).unwrap().to_string(),
            quote! {
                #rows.map_err(kernels::__private::core::ProgramError::custom)?
                    == #count.map_err(kernels::__private::core::ProgramError::custom)?
                    && true
            }
            .to_string(),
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
        assert_eq!(
            error(parse_quote!(left.shape()[axis])),
            "shape axis must be an integer literal or a const parameter"
        );
        assert_eq!(error(parse_quote!(left.shape()[0typo])), "invalid kernel integer suffix `typo`");
        assert_eq!(error(parse_quote!(left.shape()[-1])), "shape axis must be an integer literal or a const parameter");
        assert_eq!(error(parse_quote!([left.shape()[0] + 1typo])), "invalid kernel integer suffix `typo`");
        assert_eq!(
            error(parse_quote!(indices.shape()[1])),
            "shape axis `1` is out of bounds for kernel input `indices` with rank `1`",
        );
        assert_eq!(
            mapped_generator().generate_size(&parse_quote!(k), None).unwrap_err().to_string(),
            "kernel grid coordinate cannot be used as static shape metadata",
        );
        assert_eq!(
            mapped_generator().generate_size(&parse_quote!(offset), Some(&scope)).unwrap_err().to_string(),
            "prefetched kernel value cannot be used as static shape metadata",
        );
    }

    #[test]
    fn test_kernel_code_generator_generate_shape_name_resolution() {
        let mut generator = generator();
        let mut scope = scope();
        let shape = parse_quote!([r#prepare, definition]);
        let generate = |generator: &KernelCodeGenerator, scope: Option<&Scope>| {
            generator.generate_shape(&shape, scope).unwrap().to_string()
        };
        assert_eq!(generate(&generator, None), quote!([super::r#prepare, super::definition]).to_string());

        // No preparation function is generated for an extension. Inline helpers introduce neither function.
        generator.extension = Some(parse_quote!(Extension));
        assert_eq!(generate(&generator, None), quote!([r#prepare, super::definition]).to_string());
        generator.extension = None;
        generator.inline = Some(vec![]);
        assert_eq!(generate(&generator, Some(&scope)), quote!([r#prepare, definition]).to_string());

        // In a portable kernel, a const parameter and an unrolled index take precedence over the functions.
        generator.inline = None;
        generator.generics = parse_quote!(<const prepare: usize>);
        scope.static_indices.push(parse_quote!(definition));
        assert_eq!(generate(&generator, Some(&scope)), quote!([r#prepare, definition]).to_string());

        // Only a kernel with a schedule function generates `scheduled`.
        let shape = parse_quote!([scheduled]);
        assert_eq!(generator.generate_shape(&shape, None).unwrap().to_string(), quote!([scheduled]).to_string());
        generator.schedule = Some(parse_quote!(build -> Result<S, E>));
        assert_eq!(generator.generate_shape(&shape, None).unwrap().to_string(), quote!([super::scheduled]).to_string());
    }

    #[test]
    fn test_kernel_code_generator_generate_metadata_bindings() {
        let generator = generator();
        let scope = scope();
        let shape = parse_quote!([left.shape()[0], r#left.shape()[1]]);
        generator.generate_shape(&shape, None).unwrap();
        assert!(generator.generate_metadata_bindings(&scope).is_empty());

        // Both reads in the nested region share one saved type and leave the other inputs untouched.
        generator.generate_shape(&shape, Some(&scope.region())).unwrap();
        assert_eq!(
            generator.generate_metadata_bindings(&scope).to_string(),
            quote!(let __kernel_left_metadata = left;).to_string(),
        );
    }

    #[test]
    fn test_kernel_code_generator_scoped_metadata() {
        let mut generator = generator();
        generator.generics = parse_quote!(<const WIDTH: usize>);
        let mut scope = scope();
        generator.generate_statement(&parse_quote!(let WIDTH = left.slice([.., ..]);), &mut scope).unwrap();
        generator
            .generate_statement(&parse_quote!(let tiles = left.tiles([1, 1]).pad(0);), &mut scope)
            .unwrap();
        generator.generate_statement(&parse_quote!(let buffer = scratch::<f32>([1]);), &mut scope).unwrap();
        generator.generate_statement(&parse_quote!(let token = left.copy_to(output);), &mut scope).unwrap();

        // Views do not create a Rust binding with the source name. A visible constant must never take its place.
        for expression in [
            parse_quote!(zeros::<f32>([WIDTH])),
            parse_quote!(ones::<f32>([(1 + r#WIDTH).min(3)])),
            parse_quote!(full::<f32>([tiles], 1.0)),
            parse_quote!(scratch::<f32>([accumulator])),
            parse_quote!(scratch_aligned::<f32>([1], buffer)),
            parse_quote!(iota::<i32>(WIDTH)),
            parse_quote!(iota_nd::<i32>([token, 1], 0)),
            parse_quote!(iota_nd::<i32>([1], WIDTH)),
            parse_quote!(concatenate([accumulator], WIDTH)),
            parse_quote!(accumulator.reshape([WIDTH])),
            parse_quote!(accumulator.broadcast([1, WIDTH], [0])),
            parse_quote!(accumulator.broadcast([1], [WIDTH])),
            parse_quote!(accumulator.transpose([WIDTH])),
            parse_quote!(accumulator.reverse([WIDTH])),
            parse_quote!(accumulator.sum([WIDTH])),
            parse_quote!(accumulator.argmax(WIDTH)),
            parse_quote!(accumulator.dot(accumulator, contracting = ([0], [WIDTH]))),
            parse_quote!(scalar::<i32>(left.shape()[WIDTH])),
            parse_quote!(left.slice([0..WIDTH, ..]).load()),
            parse_quote!(left.index(WIDTH, 0).load()),
            parse_quote!(left.dynamic_index(WIDTH, accumulator).load()),
        ] {
            let error = generator.generate_unscoped_value(&expression, &scope).unwrap_err();
            assert_eq!(error.to_string(), "staged kernel binding cannot be used as static shape metadata");
        }

        for statement in [
            parse_quote!(let blocks = left.tiles([1, WIDTH]).pad(0);),
            parse_quote!(for step in 0..WIDTH {}),
            parse_quote!(
                #[specialize]
                if WIDTH == 1 {}
            ),
        ] {
            let error = generator.generate_statement(&statement, &mut scope).unwrap_err();
            assert_eq!(error.to_string(), "staged kernel binding cannot be used as static shape metadata");
        }
    }

    #[test]
    fn test_kernel_code_generator_generate_predicate() {
        let mut scope = scope();
        scope.static_indices.push(format_ident!("iteration"));
        let generator = generator();
        let predicate = generator.generate_predicate(&parse_quote!(iteration < WIDTH && true), Some(&scope)).unwrap();
        assert_eq!(predicate.to_string(), quote!(iteration < WIDTH && true).to_string());
        let error = generator.generate_predicate(&parse_quote!(1 + accumulator == 2), Some(&scope)).unwrap_err();
        assert_eq!(error.to_string(), "staged kernel binding cannot be used as static shape metadata");
    }

    #[test]
    fn test_kernel_code_generator_generate_size() {
        let generator = generator();
        let scope = scope();
        let expression = |value| generator.generate_size(&value, Some(&scope));
        assert_eq!(expression(parse_quote!(WIDTH)).unwrap().to_string(), "WIDTH");
        assert_eq!(
            expression(parse_quote!(WIDTH == 1)).unwrap_err().to_string(),
            "unsupported shape metadata operator"
        );
        assert_eq!(expression(parse_quote!([1, 2])).unwrap_err().to_string(), "unsupported shape metadata expression");
    }

    #[test]
    fn test_kernel_code_generator_generate_static_dimension() {
        let generator = generator();
        let generate =
            |expression| generator.generate_static_dimension(&expression, &scope()).map(|value| value.to_string());
        assert_eq!(generate(parse_quote!((0x1_0u8))).unwrap(), quote!(16usize).to_string());
        assert_eq!(generate(parse_quote!(WIDTH)).unwrap(), quote!(WIDTH).to_string());
        assert_eq!(
            generate(parse_quote!(WIDTH - 2i32)).unwrap(),
            generator.generate_size(&parse_quote!(WIDTH - 2usize), Some(&scope())).unwrap().to_string(),
        );
        assert_eq!(generate(parse_quote!(1typo)).unwrap_err().to_string(), "invalid kernel integer suffix `typo`");
    }

    #[test]
    fn test_kernel_code_generator_metadata_grammar() {
        let generator = generator();
        let scope = scope();
        for scope in [None, Some(&scope)] {
            let shape = parse_quote!([1, WIDTH]);
            let predicate = parse_quote!(WIDTH > 0 && true);
            assert!(generator.generate_shape(&shape, scope).is_ok());
            assert!(generator.generate_size(&shape, scope).is_err());
            assert!(generator.generate_predicate(&shape, scope).is_err());
            assert!(generator.generate_predicate(&predicate, scope).is_ok());
            assert!(generator.generate_size(&predicate, scope).is_err());
            assert!(generator.generate_shape(&parse_quote!([WIDTH > 0]), scope).is_err());
            assert!(generator.generate_shape(&parse_quote!([[WIDTH]]), scope).is_err());
        }
    }

    #[test]
    fn test_kernel_code_generator_generate_axes() {
        let mut generator = generator();
        generator.generics = parse_quote!(<T: ArrayElement, const FIRST: usize, const LAST: usize>);
        let axes = |expression| {
            generator
                .generate_axes(&expression, "transpose axes", &scope())
                .map(|axes| quote!([#(#axes),*]).to_string())
                .map_err(|error| error.to_string())
        };
        assert_eq!(
            axes(invisible_group(quote!([(LAST), 0b0_1u8, FIRST]))),
            Ok(quote!([LAST, 1usize, FIRST]).to_string()),
        );
        assert_eq!(axes(parse_quote!([])), Ok(quote!([]).to_string()));
        assert_eq!(axes(parse_quote!([0invalid])).unwrap_err(), "invalid kernel integer suffix `invalid`");
        for expression in [
            parse_quote!([T]),
            parse_quote!([-1]),
            parse_quote!([self::FIRST]),
            parse_quote!([FIRST + 1]),
            parse_quote!([left.shape()[0]]),
        ] {
            assert_eq!(
                axes(expression).unwrap_err(),
                "kernel transpose axes require integer literals or const parameters"
            );
        }
    }

    #[test]
    fn test_kernel_code_generator_generate_argmax_axis() {
        let mut generator = generator();
        generator.generics = parse_quote!(<const LAST: usize>);
        let axis = |expression| {
            generator
                .generate_argmax_axis(&expression, &scope())
                .map(|axis| axis.to_string())
                .map_err(|error| error.to_string())
        };
        assert_eq!(axis(invisible_group(quote!(LAST))), Ok("LAST".to_owned()));
        assert_eq!(axis(invisible_group(quote!(-0x01i16))), Ok(quote!(-0x01i16).to_string()));
        assert_eq!(axis(parse_quote!(-1typo)).unwrap_err(), "invalid kernel integer suffix `typo`");
        assert_eq!(
            axis(parse_quote!(-LAST)).unwrap_err(),
            "kernel `argmax` requires an integer literal or a const parameter"
        );
    }

    #[test]
    fn test_scope_static_dependency() {
        let mut scope = mapped_scope();
        scope.static_indices.push(format_ident!("window"));

        for expression in [parse_quote!(3), parse_quote!((0u32)), parse_quote!(1 + 2u8 * 3), parse_quote!(5.min(2))] {
            assert_eq!(scope.static_dependency(&expression), Some(StaticDependency::Literals));
        }

        for expression in [
            parse_quote!(N),
            parse_quote!(self::N),
            parse_quote!(window),
            parse_quote!(window * 4 + 1),
            parse_quote!(left.shape()[0].div_ceil(8) / N % 2 - 1),
            parse_quote!(8.saturating_sub(N.max(window))),
        ] {
            assert_eq!(scope.static_dependency(&expression), Some(StaticDependency::Metadata));
        }

        for expression in [
            parse_quote!(i),
            parse_quote!(offset),
            parse_quote!(N + i),
            parse_quote!(-1),
            parse_quote!(1.5),
            parse_quote!(N as i32),
            parse_quote!(N == 1),
            parse_quote!(N.pow(2)),
            parse_quote!(helper(N)),
            parse_quote!(__kernel_context),
        ] {
            assert_eq!(scope.static_dependency(&expression), None);
        }

        // The view hides the unqualified constant even in a larger expression.
        mapped_generator()
            .generate_statement(&parse_quote!(let N = left.tiles([1, 1]);), &mut scope)
            .unwrap();
        assert_eq!(scope.static_dependency(&parse_quote!(N + 1)), None);
        assert_eq!(scope.static_dependency(&parse_quote!(self::N + 1)), Some(StaticDependency::Metadata));
    }

    #[test]
    fn test_integer_literal() {
        let expression = invisible_group(quote!((0x1_0u8)));
        assert_eq!(integer_literal(&expression), Some(&parse_quote!(0x1_0u8)));
        assert_eq!(integer_literal(&parse_quote!(-1)), None);
        assert_eq!(integer_literal(&parse_quote!(0.0)), None);
    }

    #[test]
    fn test_parse_integer() {
        for literal in [
            parse_quote!(0b1_010),
            parse_quote!(0o12i8),
            parse_quote!(0xa_i16),
            parse_quote!(1_0i32),
            parse_quote!(10i64),
            parse_quote!(10i128),
            parse_quote!(10isize),
            parse_quote!(10u8),
            parse_quote!(10u16),
            parse_quote!(10u32),
            parse_quote!(10u64),
            parse_quote!(10u128),
            parse_quote!(10usize),
        ] {
            assert_eq!(parse_integer(&literal).unwrap(), 10);
        }
        assert_eq!(
            parse_integer(&parse_quote!(10typo)).unwrap_err().to_string(),
            "invalid kernel integer suffix `typo`"
        );
        let overflow = parse_integer(&parse_quote!(18_446_744_073_709_551_616u128)).unwrap_err();
        assert_eq!(overflow.to_string(), "number too large to fit in target type");
    }
}
