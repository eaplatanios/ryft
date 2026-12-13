//! Checked shape metadata, block mappings, and kernel axes.

use proc_macro2::TokenStream;
use quote::{ToTokens, format_ident, quote};

use crate::helpers::idents::same_name;

use super::{KernelCodeGenerator, Scope, ShapeAnnotation, identifier, is_reserved, unparen};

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
                Ok(quote!(#kernels::MappingExpression::GridCoordinate(#axis)))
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
                let constant = self.generate_shape(expression, false)?;
                Ok(quote!(#kernels::MappingExpression::Constant(#constant)))
            }
        }
    }

    /// Generates the evaluation of a shape metadata expression, which consists of integer literals, path constants,
    /// arrays, argument extents written as `argument.shape()[axis]`, integer arithmetic (`+`, `-`, `*`, `/`, `%`,
    /// `div_ceil`, `min`, `max`, and `saturating_sub`), comparisons, and logical conjunctions and disjunctions.
    /// Argument extents are read from argument types, with literal or const parameter axes checked against the
    /// input rank before indexing. Arithmetic that overflows or divides by zero returns an error.
    ///
    /// # Parameters
    ///
    ///   - `expression`: Shape metadata expression to evaluate.
    ///   - `traced`: Indicates whether the expression is evaluated inside the traced kernel body, where the argument
    ///     types are bound to `__kernel_<argument>_metadata` because the argument names are bound to references, and
    ///     where errors are converted into `ProgramError`s. Otherwise, the expression is evaluated in the `definition`
    ///     function.
    pub(super) fn generate_shape(&self, expression: &syn::Expr, traced: bool) -> syn::Result<TokenStream> {
        self.generate_shape_expression(expression, traced, None)
    }

    /// Generates a static branch condition with the same checked arithmetic and predicates as `requires`.
    pub(super) fn generate_static_condition(&self, expression: &syn::Expr, scope: &Scope) -> syn::Result<TokenStream> {
        self.generate_metadata(expression, true, Some(scope), true)
    }

    /// A scoped scalar or view index must compute a static `usize`, excluding comparisons and logical operators.
    pub(super) fn generate_shape_expression(
        &self,
        expression: &syn::Expr,
        traced: bool,
        scope: Option<&Scope>,
    ) -> syn::Result<TokenStream> {
        self.generate_metadata(expression, traced, scope, scope.is_none())
    }

    /// Check staged bindings at each node so diagnostics point at the offending name in nested expressions.
    fn generate_metadata(
        &self,
        expression: &syn::Expr,
        traced: bool,
        scope: Option<&Scope>,
        predicates: bool,
    ) -> syn::Result<TokenStream> {
        let Self { kernels, core, .. } = self;
        let generate = |input| self.generate_metadata(input, traced, scope, predicates);
        match expression {
            syn::Expr::Lit(syn::ExprLit { lit: syn::Lit::Int(literal), .. }) => {
                validate_integer(literal)?;
                Ok(quote!(#literal))
            }
            syn::Expr::Lit(syn::ExprLit { lit: syn::Lit::Bool(literal), .. }) if predicates => Ok(quote!(#literal)),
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
                        || self.inline.iter().flatten().any(|input| same_name(input, name))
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

                    if let Some(scope) = scope
                        && scope.contains_staged(name)
                    {
                        return Err(syn::Error::new_spanned(
                            name,
                            "staged kernel binding cannot be used as static shape metadata",
                        ));
                    }
                }

                Ok(quote!(#path))
            }
            syn::Expr::Array(array) if scope.is_none() => {
                let elements = array.elems.iter().map(generate).collect::<syn::Result<Vec<_>>>()?;
                Ok(quote!([#(#elements),*]))
            }
            syn::Expr::Paren(syn::ExprParen { expr, .. }) | syn::Expr::Group(syn::ExprGroup { expr, .. }) => {
                let expression = generate(expr)?;
                Ok(quote!((#expression)))
            }
            syn::Expr::Binary(binary) => {
                let left = generate(&binary.left)?;
                let right = generate(&binary.right)?;
                let operator = &binary.op;

                // Unsigned division and remainder can only fail on a zero divisor. Select the checked operation and
                // its diagnostic here, leaving comparisons and short-circuiting Boolean operators intact.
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
                        if predicates =>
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

                Ok(self.generate_shape_result(result, traced))
            }
            syn::Expr::Index(index) => self.generate_shape_extent(index, traced),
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
                Ok(self.generate_shape_result(result, traced))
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

    /// Generates the evaluation of an argument extent written as `argument.shape()[axis]` in shape metadata.
    /// Refer to [`KernelCodeGenerator::generate_shape`] for more information.
    fn generate_shape_extent(&self, index: &syn::ExprIndex, traced: bool) -> syn::Result<TokenStream> {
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
            let ShapeAnnotation::Rank(rank) = argument.shape else { unreachable!() };
            Some(rank)
        } else if self.inline.iter().flatten().any(|input| same_name(input, &name)) {
            None
        } else {
            return Err(syn::Error::new_spanned(&call.receiver, "unknown shape metadata input"));
        };

        // Literal axes on ranked parameters are checked during expansion. A const parameter only has a value
        // after specialization, and inline helpers only know the input rank when the caller traces the helper.
        let input = if traced { format_ident!("__kernel_{}_metadata", name) } else { name.clone() };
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
                self.generate_axis(&index.index, "shape axis must be an integer literal or a const parameter")?;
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
            self.generate_shape_result(result, traced)
        };

        // Only the selected axis needs a static extent, even when other axes are dynamic.
        let result = quote! {
            #extent.value().ok_or_else(|| {
                #kernels::KernelError::Type(#core::TypeError::invalid(
                    "kernel shape metadata requires a static axis extent",
                ))
            })
        };

        Ok(self.generate_shape_result(result, traced))
    }

    /// Returns a bare `const AXIS: usize` parameter. Staged names and arbitrary host expressions cannot select axes.
    fn const_axis(&self, expression: &syn::Expr) -> Option<syn::Ident> {
        let name = identifier(expression)?;
        self.generics.const_params().any(|parameter| same_name(&parameter.ident, &name)).then_some(name)
    }

    /// Emits a single unsigned axis, normalizing literal spellings to `usize`.
    fn generate_axis(&self, expression: &syn::Expr, expected: &str) -> syn::Result<TokenStream> {
        if let Some(literal) = integer_literal(expression) {
            let axis = parse_integer(literal)?;
            Ok(quote!(#axis))
        } else if let Some(axis) = self.const_axis(expression) {
            Ok(quote!(#axis))
        } else {
            Err(syn::Error::new_spanned(expression, expected))
        }
    }

    /// Lowers the explicit axes of a shape operation, preserving their order for the operation's own validation.
    pub(super) fn generate_axes(&self, expression: &syn::Expr, kind: &str) -> syn::Result<Vec<TokenStream>> {
        let syn::Expr::Array(axes) = unparen(expression) else {
            return Err(syn::Error::new_spanned(expression, format!("kernel {kind} require an array of axes")));
        };
        let expected = format!("kernel {kind} require integer literals or const parameters");
        axes.elems.iter().map(|axis| self.generate_axis(axis, &expected)).collect()
    }

    /// `argmax` accepts signed literals. The core `Axis` conversion widens `usize` losslessly to `i128`, so even
    /// `usize::MAX` is checked as a positive axis against the rank instead of wrapping to a negative index.
    pub(super) fn generate_argmax_axis(&self, expression: &syn::Expr) -> syn::Result<TokenStream> {
        let axis = unparen(expression);
        if let Some(parameter) = self.const_axis(axis) {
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

/// Returns the literal inside any parentheses and forwarded groups, excluding negative and computed values.
pub(super) fn integer_literal(expression: &syn::Expr) -> Option<&syn::LitInt> {
    match unparen(expression) {
        syn::Expr::Lit(syn::ExprLit { lit: syn::Lit::Int(literal), .. }) => Some(literal),
        _ => None,
    }
}

/// `syn` permits arbitrary suffixes in macro input and `base10_parse` discards them. Validate the spelling
/// before extracting the value, preserving the original source span in diagnostics.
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

    use crate::kernels::tests::{generator, input_extent, invisible_group, mapped_generator, scope};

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
        let shape = |expression, traced| {
            generator
                .generate_shape(&expression, traced)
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
        assert_eq!(
            shape(parse_quote!(left.shape()[0] == indices.shape()[0] && true), true),
            Ok(quote! {
                #rows.map_err(kernels::__private::core::ProgramError::custom)?
                    == #count.map_err(kernels::__private::core::ProgramError::custom)?
                    && true
            }
            .to_string()),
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
            mapped_generator().generate_shape(&parse_quote!(k), false).unwrap_err().to_string(),
            "kernel grid coordinate cannot be used as static shape metadata",
        );
        assert_eq!(
            mapped_generator().generate_shape(&parse_quote!(offset), true).unwrap_err().to_string(),
            "prefetched kernel value cannot be used as static shape metadata",
        );
    }

    #[test]
    fn test_kernel_code_generator_generate_static_condition() {
        let mut scope = scope();
        scope.static_indices.push(format_ident!("iteration"));
        let generator = generator();
        let predicate = generator.generate_static_condition(&parse_quote!(iteration < WIDTH && true), &scope).unwrap();
        assert_eq!(predicate.to_string(), quote!(iteration < WIDTH && true).to_string());
        let error = generator.generate_static_condition(&parse_quote!(1 + accumulator == 2), &scope).unwrap_err();
        assert_eq!(error.to_string(), "staged kernel binding cannot be used as static shape metadata");
    }

    #[test]
    fn test_kernel_code_generator_generate_shape_expression() {
        let generator = generator();
        let scope = scope();
        let expression = |value| generator.generate_shape_expression(&value, true, Some(&scope));
        assert_eq!(expression(parse_quote!(WIDTH)).unwrap().to_string(), "WIDTH");
        assert_eq!(
            expression(parse_quote!(WIDTH == 1)).unwrap_err().to_string(),
            "unsupported shape metadata operator"
        );
        assert_eq!(expression(parse_quote!([1, 2])).unwrap_err().to_string(), "unsupported shape metadata expression");
    }

    #[test]
    fn test_kernel_code_generator_generate_axes() {
        let mut generator = generator();
        generator.generics = parse_quote!(<T: ArrayElement, const FIRST: usize, const LAST: usize>);
        let axes = |expression| {
            generator
                .generate_axes(&expression, "transpose axes")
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
                .generate_argmax_axis(&expression)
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
