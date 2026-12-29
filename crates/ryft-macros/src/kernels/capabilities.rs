//! Dispatch of kernel methods to staged reference accesses and array capabilities.

use proc_macro2::TokenStream;
use quote::{format_ident, quote};

use crate::kernels::views::is_view;

use super::{
    BinaryFunction, Boundary, GeneratedValue, KernelCodeGenerator, Parameter, Scope, VIEW_ACCESSES_ERROR, ValueKind,
    identifier, is_reserved, is_scalar_literal, unparen, unparen_type,
};

/// Unary capability functions of kernel body values (e.g., `value.exp()`), each paired with the corresponding value
/// capability in `ryft-core`.
const UNARY_FUNCTIONS: [(&str, &str); 20] = [
    ("abs", "Abs"),
    ("ceil", "Ceil"),
    ("conjugate", "Conjugate"),
    ("cos", "Cos"),
    ("count_leading_zeros", "CountLeadingZeros"),
    ("erf", "Erf"),
    ("exp", "Exp"),
    ("exp_m1", "ExpM1"),
    ("floor", "Floor"),
    ("ln_1p", "Ln1p"),
    ("log", "Log"),
    ("logistic", "Logistic"),
    ("round", "Round"),
    ("rsqrt", "Rsqrt"),
    ("sign", "Sign"),
    ("sin", "Sin"),
    ("sqrt", "Sqrt"),
    ("stop_gradient", "StopGradient"),
    ("tan", "Tan"),
    ("tanh", "Tanh"),
];

/// Binary capability functions on kernel body values (e.g., `left.maximum(right)`) and the input kinds they accept.
const BINARY_FUNCTIONS: [(&str, BinaryFunction); 11] = [
    ("atan2", BinaryFunction::Array("Atan2")),
    ("complex", BinaryFunction::Array("Complex")),
    ("log_add_exp", BinaryFunction::Array("LogAddExp")),
    ("maximum", BinaryFunction::ArrayOrDimension("Maximum")),
    ("minimum", BinaryFunction::ArrayOrDimension("Minimum")),
    ("pow", BinaryFunction::Pow),
    ("saturating_sub", BinaryFunction::ArrayOrDimension("SaturatingSub")),
    ("shift_left", BinaryFunction::Array("Shift")),
    ("shift_right", BinaryFunction::Array("Shift")),
    ("shift_right_arithmetic", BinaryFunction::Array("Shift")),
    ("shift_right_logical", BinaryFunction::Array("Shift")),
];

/// Reduction capability functions of kernel body values (e.g., `value.max([0])`), each paired with the
/// `ReductionKind` variant that they stage.
const REDUCTION_FUNCTIONS: [(&str, &str); 8] = [
    ("sum", "Sum"),
    ("product", "Product"),
    ("mean", "Mean"),
    ("log_sum_exp", "LogSumExp"),
    ("max", "Max"),
    ("min", "Min"),
    ("any", "Any"),
    ("all", "All"),
];

impl KernelCodeGenerator {
    /// Validates a method and its argument count. An access through a [`TileView`](crate::kernels::views::TileView)
    /// or [`View`](crate::kernels::views::View) generates the selected reference directly. Binary math functions
    /// share the dimension and scalar literal rules of arithmetic operators.
    pub(super) fn generate_method_call(
        &self,
        call: &syn::ExprMethodCall,
        scope: &Scope,
        dimension: bool,
    ) -> syn::Result<GeneratedValue> {
        let name = call.method.to_string();
        if let Some(view) = identifier(&call.receiver).and_then(|name| scope.tile(&name)) {
            return self.generate_tile_access(call, view, scope);
        }

        let Some((method, arity)) = KernelMethod::parse(&name) else {
            return Err(syn::Error::new_spanned(call, "unsupported kernel capability call"));
        };

        let is_dot = matches!(method, KernelMethod::Capability(Capability::Dot { .. }));
        if let Some(arguments) = &call.turbofish
            && !is_dot
        {
            return Err(syn::Error::new_spanned(
                arguments,
                format!("kernel capability `{name}` does not accept explicit generic arguments"),
            ));
        }

        // Dot products accept named options after their positional arguments.
        if call.args.len() < arity || (!is_dot && call.args.len() > arity) {
            let unit = if arity == 1 { "argument" } else { "arguments" };
            return Err(syn::Error::new_spanned(
                call,
                format!("kernel capability `{name}` takes {arity} {unit} but received {}", call.args.len()),
            ));
        }

        let view =
            is_view(&call.receiver) || identifier(&call.receiver).is_some_and(|name| scope.view(&name).is_some());
        let (tokens, kind) = match (method, view) {
            (KernelMethod::Reference(access), _) => {
                let receiver = self.generate_reference_target(&call.receiver, scope)?;
                let tokens = self.generate_reference_access(call, access, receiver, scope)?;
                let kind = match access {
                    ReferenceAccess::Load
                    | ReferenceAccess::LoadOr
                    | ReferenceAccess::LoadWhere
                    | ReferenceAccess::Swap
                    | ReferenceAccess::SwapWhere
                    | ReferenceAccess::WindowMask => ValueKind::ArrayOrDimension,
                    ReferenceAccess::Store
                    | ReferenceAccess::StoreWhere
                    | ReferenceAccess::Accumulate
                    | ReferenceAccess::AtomicAccumulate
                    | ReferenceAccess::AtomicAccumulateWhere => ValueKind::Unknown,
                    ReferenceAccess::CopyTo => ValueKind::Token,
                };
                (tokens, kind)
            }
            (KernelMethod::View, _) | (_, true) => return Err(syn::Error::new_spanned(call, VIEW_ACCESSES_ERROR)),
            (KernelMethod::Binary(function), false) => {
                return self.generate_binary((&name, function), &call.receiver, &call.args[0], scope, dimension);
            }
            (KernelMethod::Capability(capability), false) => {
                let receiver = self.generate_value(&call.receiver, scope)?;
                let tokens = self.generate_capability(call, capability, receiver, scope)?;
                let kind =
                    if capability == Capability::Wait { ValueKind::Unknown } else { ValueKind::ArrayOrDimension };
                (tokens, kind)
            }
        };

        Ok(GeneratedValue { tokens, kind })
    }

    /// Lowers an access to a whole reference or a view. The functions of `KernelContextExtension` use
    /// `KernelReferenceTarget` for both, so they handle placement, masks, and view transforms in the same way.
    /// In particular, the increment must finish evaluating before the accumulation reads the previous value.
    fn generate_reference_access(
        &self,
        call: &syn::ExprMethodCall,
        access: ReferenceAccess,
        receiver: GeneratedValue,
        scope: &Scope,
    ) -> syn::Result<TokenStream> {
        let Self { kernels, core, .. } = self;
        let parameter = receiver.kind.parameter(&self.parameters);
        if let Some(parameter) = parameter
            && !parameter.is_result()
            && matches!(
                access,
                ReferenceAccess::Store
                    | ReferenceAccess::StoreWhere
                    | ReferenceAccess::Swap
                    | ReferenceAccess::SwapWhere
                    | ReferenceAccess::Accumulate
                    | ReferenceAccess::AtomicAccumulate
                    | ReferenceAccess::AtomicAccumulateWhere
            )
        {
            return Err(syn::Error::new_spanned(
                &call.method,
                format!("cannot write to read-only kernel input `{}`, use an `inout` parameter", parameter.name),
            ));
        }

        if receiver.kind == ValueKind::Token {
            return Err(syn::Error::new_spanned(
                &call.method,
                "a copy token only supports completion with `token.wait()`",
            ));
        }

        if access == ReferenceAccess::Load
            && let Some(parameter) = parameter
            && parameter.boundary() == Boundary::Masked
        {
            return Err(syn::Error::new_spanned(
                &call.method,
                format!(
                    "`load` cannot read the padding of the masked window of `{}`, so use `load_or(fill)` instead",
                    parameter.name,
                ),
            ));
        }

        let value = |index: usize| self.generate_value(&call.args[index], scope);

        // The access converts its fill to the referent's element type. Preserve the spelling of an unsuffixed literal
        // until that type is known, including for scratch references and slices.
        let masked = |function: &str, arguments: &[GeneratedValue], fill: &syn::Expr| -> syn::Result<TokenStream> {
            if !is_scalar_literal(fill) {
                return Err(syn::Error::new_spanned(fill, "kernel fill values require a scalar literal"));
            }

            let function = format_ident!("{function}");

            if let Some(parameter) = parameter {
                // Reports a parameter whose data type has no scalar elements where the fill is written.
                parameter.element_type(core)?;
            }

            let fill = self.generate_fill_literal(fill);

            Ok(quote! {
                #kernels::KernelContextExtension::#function(
                    &__kernel_context, &(#receiver), #(&(#arguments),)* #fill
                )?
            })
        };

        match access {
            ReferenceAccess::Load => Ok(quote!(#core::ReferenceRead::read(&(#receiver))?)),
            ReferenceAccess::LoadOr => masked("masked_load_or", &[], &call.args[0]),
            ReferenceAccess::LoadWhere => masked("masked_load", &[value(0)?], &call.args[1]),
            ReferenceAccess::Store => {
                let value = value(0)?;
                Ok(quote!(#core::ReferenceWrite::write(&(#receiver), &(#value))?))
            }
            ReferenceAccess::StoreWhere => {
                let (value, mask) = (value(0)?, value(1)?);
                Ok(quote! {
                    #kernels::KernelContextExtension::masked_store(
                        &__kernel_context, &(#receiver), &(#value), &(#mask)
                    )?
                })
            }
            ReferenceAccess::Swap => {
                let value = value(0)?;
                Ok(quote!(#core::ReferenceSwap::swap(&(#receiver), &(#value))?))
            }
            ReferenceAccess::SwapWhere => masked("masked_swap", &[value(0)?, value(1)?], &call.args[2]),
            ReferenceAccess::Accumulate => {
                let value = value(0)?;
                let boundary = parameter.map_or(Boundary::InBounds, Parameter::boundary).generate(kernels);
                Ok(quote! {
                    #kernels::KernelContextExtension::accumulate(
                        &__kernel_context, &(#receiver), &(#value), #boundary
                    )?
                })
            }
            ReferenceAccess::AtomicAccumulate => {
                let value = value(0)?;
                Ok(quote!(#core::ReferenceAtomicAddUpdate::atomic_add_update(&(#receiver), &(#value))?))
            }
            ReferenceAccess::AtomicAccumulateWhere => {
                let (value, mask) = (value(0)?, value(1)?);
                Ok(quote! {
                    #kernels::KernelContextExtension::masked_atomic_accumulate(
                        &__kernel_context, &(#receiver), &(#value), &(#mask)
                    )?
                })
            }
            ReferenceAccess::WindowMask => {
                Ok(quote!(#kernels::KernelContextExtension::window_mask(&__kernel_context, &(#receiver))?))
            }
            ReferenceAccess::CopyTo => {
                let destination = &call.args[0];
                // A helper receives the tile metadata alongside the underlying reference. An asynchronous copy
                // has no tile coordinates, so extracting the underlying reference would copy a different selection.
                if identifier(destination).is_some_and(|name| scope.tile(&name).is_some()) {
                    return Err(syn::Error::new_spanned(
                        destination,
                        "a tile view cannot be a kernel copy destination",
                    ));
                }
                let target = self.generate_reference_target(destination, scope)?;
                if let Some(parameter) = target.kind.parameter(&self.parameters)
                    && !parameter.is_result()
                {
                    return Err(syn::Error::new_spanned(
                        destination,
                        format!("kernel copy destination `{}` is read-only", parameter.name),
                    ));
                }

                // Rust evaluates the two selections once in argument order, including their staged index values.
                Ok(quote!(#kernels::KernelContextExtension::async_copy(&__kernel_context, &(#receiver), &(#target))?))
            }
        }
    }

    /// Generates a capability call on a staged value after checking its arity and lowering its receiver once.
    /// Only the reference accesses handled by [`Self::generate_reference_access`] also accept a view.
    fn generate_capability(
        &self,
        call: &syn::ExprMethodCall,
        capability: Capability,
        receiver: GeneratedValue,
        scope: &Scope,
    ) -> syn::Result<TokenStream> {
        let Self { kernels, core, .. } = self;
        match capability {
            Capability::Wait => {
                if !matches!(receiver.kind, ValueKind::Token | ValueKind::Unknown) {
                    return Err(syn::Error::new_spanned(&call.method, "`wait` requires a copy token"));
                }
                Ok(quote!(#kernels::KernelContextExtension::wait(&__kernel_context, &(#receiver))?))
            }
            Capability::Dot { scaled } => self.generate_dot(call, receiver, scaled, scope),
            Capability::ArgMax => {
                let axis = self.generate_argmax_axis(&call.args[0], scope)?;
                Ok(quote!(#core::ArgMax::argmax(&(#receiver), #axis)?))
            }
            Capability::Reshape | Capability::Broadcast => {
                // Stage explicit shape operations even when the requested transformation is an identity. The
                // corresponding value capabilities can elide these instructions from the kernel body.
                let shape = self.generate_shape(&call.args[0], Some(scope))?;
                let (message, operation) = if capability == Capability::Reshape {
                    let operation = quote! {
                        #core::ArrayOperation::Reshape(#core::ReshapeOperation::new(
                            __kernel_array_type.shape().clone(),
                            __kernel_shape,
                        ))
                    };
                    ("kernel `reshape` requires an array input", operation)
                } else {
                    let axes = self.generate_axes(&call.args[1], "broadcast axes", scope)?;
                    let operation = quote! {
                        #core::ArrayOperation::Broadcast(#core::BroadcastOperation::new(
                            #core::ArrayType::new_static(__kernel_array_type.data_type(), __kernel_shape)
                                .with_memory(__kernel_array_type.memory()),
                            ::std::vec![#(#axes),*],
                        ))
                    };
                    ("kernel `broadcast` requires an array input", operation)
                };
                Ok(quote!({
                    let __kernel_value = #receiver;
                    let __kernel_value_type = #core::Typed::r#type(&__kernel_value);
                    let #core::ArrayIrType::Array(__kernel_array_type) = __kernel_value_type.as_ref() else {
                        return ::core::result::Result::Err(#core::TypeError::invalid(#message).into());
                    };
                    let __kernel_shape: &[::core::primitive::usize] = &#shape;
                    __kernel_context.bind(#operation, ::std::vec![], &[__kernel_value])?.remove(0)
                }))
            }
            Capability::Transpose | Capability::Reverse => {
                let (name, operation) = if capability == Capability::Transpose {
                    let operation = quote! {
                        #core::ArrayOperation::Transpose(#core::TransposeOperation::new(__kernel_axes))
                    };
                    ("transpose axes", operation)
                } else {
                    let operation = quote! {
                        #core::ArrayOperation::Reverse(#core::ReverseOperation::new(__kernel_axes))
                    };
                    ("reverse axes", operation)
                };
                let axes = self.generate_axes(&call.args[0], name, scope)?;
                Ok(quote!({
                    let __kernel_axes: &[::core::primitive::usize] = &[#(#axes),*];
                    __kernel_context.bind(#operation, ::std::vec![], &[#receiver])?.remove(0)
                }))
            }
            Capability::Clamp => {
                let minimum = self.generate_value(&call.args[0], scope)?;
                let maximum = self.generate_value(&call.args[1], scope)?;
                // Evaluate the receiver first. The capability orders the operation inputs as lower, value, upper.
                Ok(self.generate_inputs(
                    [(&call.receiver, receiver), (&call.args[0], minimum), (&call.args[1], maximum)],
                    scope,
                    |[value, minimum, maximum]| {
                        quote!(<_ as #core::Clamp>::clamp(&(#value), &(#minimum), &(#maximum))?)
                    },
                ))
            }
            Capability::RoundWithMethod => {
                let argument = unparen(&call.args[0]);
                let syn::Expr::Path(path @ syn::ExprPath { qself: None, .. }) = argument else {
                    return Err(syn::Error::new_spanned(
                        argument,
                        "kernel rounding methods require a path to a `RoundingMethod` value",
                    ));
                };
                let path = self.generate_option_path(path, scope)?;
                Ok(quote!(<_ as #core::Round>::round_with_method(&(#receiver), #path)?))
            }
            Capability::Unary(capability) => {
                let capability = format_ident!("{capability}");
                let method = &call.method;
                Ok(quote!(<_ as #core::#capability>::#method(&(#receiver))?))
            }
            Capability::Reduction { kind, keep_dimensions } => {
                self.generate_reduction(receiver, kind, &call.args[0], keep_dimensions, scope)
            }
        }
    }

    /// Compile-time options are Rust paths. A bare name must not resolve past a kernel view just because its generated
    /// code uses different names for the captured metadata.
    pub(super) fn generate_option_path(&self, path: &syn::ExprPath, scope: &Scope) -> syn::Result<TokenStream> {
        if let Some(segment) = path.path.segments.iter().find(|segment| is_reserved(&segment.ident)) {
            return Err(syn::Error::new_spanned(&segment.ident, "kernel bodies cannot use reserved `__kernel_` names"));
        }

        if path.qself.is_none()
            && let Some(name) = path.path.get_ident()
        {
            if scope.contains_staged(name) {
                return Err(syn::Error::new_spanned(
                    name,
                    "staged kernel binding cannot be used as an operation option",
                ));
            }

            if self.shadows_parent_item(name, Some(scope)) {
                return Ok(quote!(super::#path));
            }
        }

        Ok(quote!(#path))
    }

    /// Lowers `dot` and `scaled_dot`. Both accept an optional accumulation type and paired axes. Only `dot`
    /// accepts an explicit precision or cotangent type. Core validates the configuration against the traced inputs.
    fn generate_dot(
        &self,
        call: &syn::ExprMethodCall,
        left: GeneratedValue,
        scaled: bool,
        scope: &Scope,
    ) -> syn::Result<TokenStream> {
        // Preserve the pairing order of the two axis lists for each dimension option.
        let axes = |expression: &syn::Expr, kind: &str| match unparen(expression) {
            syn::Expr::Tuple(pair) if pair.elems.len() == 2 => {
                Ok((self.generate_axes(&pair.elems[0], kind, scope)?, self.generate_axes(&pair.elems[1], kind, scope)?))
            }
            _ => Err(syn::Error::new_spanned(expression, format!("kernel {kind} require a pair of axis arrays"))),
        };

        let core = &self.core;
        let method = &call.method;
        let mut arguments = call.args.iter();
        let mut input = |required: &str| {
            // The method's arity check guarantees that all positional arguments are present.
            let argument = arguments.next().unwrap();
            if matches!(unparen(argument), syn::Expr::Assign(_)) {
                return Err(syn::Error::new_spanned(
                    argument,
                    format!("kernel `{method}` requires {required} before options"),
                ));
            }
            self.generate_value(argument, scope)
        };

        let right = input("a right-hand side")?;
        let scales = if scaled { Some((input("both scales")?, input("both scales")?)) } else { None };

        let accumulation_type = match &call.turbofish {
            None => None,
            Some(arguments)
                if arguments.args.len() == 1
                    && let Some(syn::GenericArgument::Type(element)) = arguments.args.first()
                    && !matches!(unparen_type(element), syn::Type::Infer(_)) =>
            {
                let element = unparen_type(element);
                Some(quote!(<#element as #core::ArrayElement>::data_type()))
            }
            Some(arguments) => {
                return Err(syn::Error::new_spanned(
                    arguments,
                    format!(
                        "kernel `{method}` accepts a single explicit accumulation element type, as in `{method}::<f32>`"
                    ),
                ));
            }
        };

        if call.args.len() == 1 {
            return Ok(match accumulation_type {
                None => quote!(#core::Dot::dot(&(#left), &(#right), &#core::DotDimensionNumbers::matmul())?),
                Some(element) => quote! {
                    #core::Dot::dot_with_accumulation_type(
                        &(#left),
                        &(#right),
                        &#core::DotDimensionNumbers::matmul(),
                        #element,
                    )?
                },
            });
        }

        let mut contracting = None;
        let mut batch = None;
        let mut precision = None;
        let mut cotangent = None;
        for option in arguments {
            let syn::Expr::Assign(option) = unparen(option) else {
                return Err(syn::Error::new_spanned(
                    option,
                    format!("kernel `{method}` options require `name = value`"),
                ));
            };

            let Some(name) = identifier(&option.left) else {
                return Err(syn::Error::new_spanned(&option.left, format!("expected a kernel `{method}` option name")));
            };

            let target = match name.to_string().as_str() {
                "contracting" => &mut contracting,
                "batch" => &mut batch,
                "precision" if !scaled => &mut precision,
                "cotangent" if !scaled => &mut cotangent,
                _ => return Err(syn::Error::new_spanned(&name, format!("unknown kernel `{method}` option `{name}`"))),
            };

            if target.replace(unparen(&option.right)).is_some() {
                return Err(syn::Error::new_spanned(&name, format!("duplicate kernel `{method}` option `{name}`")));
            }
        }

        let dimensions = if contracting.is_none() && batch.is_none() {
            None
        } else {
            let (left_contracting, right_contracting) = match contracting {
                Some(value) => axes(value, &format!("`{method}` contracting axes"))?,
                None => (vec![quote!(1usize)], vec![quote!(0usize)]),
            };

            let (left_batch, right_batch) = match batch {
                Some(value) => axes(value, &format!("`{method}` batch axes"))?,
                None => (vec![], vec![]),
            };

            Some(quote! {
                #core::DotDimensionNumbers::new(
                    ::std::vec![#(#left_contracting),*],
                    ::std::vec![#(#right_contracting),*],
                    ::std::vec![#(#left_batch),*],
                    ::std::vec![#(#right_batch),*],
                )
            })
        };

        let accumulation_type = match accumulation_type {
            None => quote!(::core::option::Option::None),
            Some(element) => quote!(::core::option::Option::Some(#element)),
        };
        if let Some((left_scales, right_scales)) = scales {
            let dimensions = match dimensions {
                None => quote!(::core::option::Option::None),
                Some(dimensions) => quote!(::core::option::Option::Some(&#dimensions)),
            };

            // Evaluate both element tiles before either scale tile, then pair each tile with its own scales.
            return Ok(quote!({
                let (__kernel_left, __kernel_right) = (#left, #right);
                #core::ScaledDot::scaled_dot(
                    &#core::BlockQuantizedValue::new(__kernel_left, #left_scales),
                    &#core::BlockQuantizedValue::new(__kernel_right, #right_scales),
                    #dimensions,
                    #accumulation_type,
                )?
            }));
        }

        let dimensions = dimensions.unwrap_or_else(|| quote!(#core::DotDimensionNumbers::matmul()));
        let precision = match precision {
            None => quote!(#core::DotPrecision::default()),
            Some(syn::Expr::Path(path)) => {
                let path = self.generate_option_path(path, scope)?;
                quote!(::core::convert::Into::<#core::DotPrecision>::into(#path))
            }
            Some(value) => return Err(syn::Error::new_spanned(value, "kernel `dot` precision requires a path")),
        };

        let cotangent_type = match cotangent {
            None => quote!(::core::option::Option::None),
            Some(syn::Expr::Path(path)) => {
                let element = self.generate_option_path(path, scope)?;
                let element =
                    if path.qself.is_none() && path.path.is_ident("bf16") { quote!(#core::bf16) } else { element };
                quote!(::core::option::Option::Some(<#element as #core::ArrayElement>::data_type()))
            }
            Some(value) => {
                return Err(syn::Error::new_spanned(value, "kernel `dot` cotangent requires an element type path"));
            }
        };

        Ok(quote! {
            #core::Dot::dot_with_configuration(
                &(#left),
                &(#right),
                &#dimensions,
                #precision,
                #accumulation_type,
                #cotangent_type,
                ::core::option::Option::None,
            )?
        })
    }

    /// Reduces `receiver` over the static `axes`. A reduction with the `_keep_dims` suffix restores each reduced
    /// dimension at extent 1 so the result broadcasts against the original input.
    fn generate_reduction(
        &self,
        receiver: GeneratedValue,
        kind: &str,
        axes: &syn::Expr,
        keep_dimensions: bool,
        scope: &Scope,
    ) -> syn::Result<TokenStream> {
        let core = &self.core;
        let axes = self.generate_axes(axes, "reduction axes", scope)?;
        let kind = format_ident!("{kind}");
        let input = if keep_dimensions { quote!(__kernel_value) } else { receiver.tokens.clone() };

        // An empty reduction still stages the requested operation and, for `_keep_dims`, its identity reshape.
        // The value capabilities can elide both when their input and output types agree.
        let reduction = if axes.is_empty() {
            quote! {
                __kernel_context.bind(
                    #core::ArrayOperation::Reduce(#core::ReduceOperation::new(
                        ::std::vec![],
                        #core::ReductionKind::#kind,
                    )),
                    ::std::vec![],
                    ::core::slice::from_ref(&(#input)),
                )?.remove(0)
            }
        } else if keep_dimensions {
            quote!(<_ as #core::Reduce>::reduce(&(#input), &__kernel_axes, #core::ReductionKind::#kind)?)
        } else {
            quote!(<_ as #core::Reduce>::reduce(&(#input), &[#(#axes),*], #core::ReductionKind::#kind)?)
        };

        if !keep_dimensions {
            return Ok(reduction);
        }

        // A successful reduction has checked each axis against the input rank. Restore those dimensions at extent one
        // and preserve the remaining dimensions, including any symbolic extents.
        let bind_axes = (!axes.is_empty()).then(|| quote!(let __kernel_axes = [#(#axes),*];));
        let reshape = if axes.is_empty() {
            quote! {
                __kernel_context.bind(
                    #core::ArrayOperation::Reshape(#core::ReshapeOperation::new(
                        __kernel_input_type.shape().clone(),
                        __kernel_input_type.shape().clone(),
                    )),
                    ::std::vec![],
                    &[__kernel_reduced],
                )?.remove(0)
            }
        } else {
            quote! {
                let mut __kernel_dimensions = __kernel_input_type.shape().dimensions().to_vec();
                for __kernel_axis in __kernel_axes {
                    __kernel_dimensions[__kernel_axis] = #core::Dimension::Static(1);
                }
                <_ as #core::Reshape>::reshape(&__kernel_reduced, #core::Shape::new(__kernel_dimensions))?
            }
        };

        Ok(quote!({
            let __kernel_value = #receiver;
            let __kernel_value_type = #core::Typed::r#type(&__kernel_value);
            let #core::ArrayIrType::Array(__kernel_input_type) = __kernel_value_type.as_ref() else {
                return ::core::result::Result::Err(#core::TypeError::invalid(
                    "kernel reduction requires an array input",
                ).into());
            };
            #bind_axes
            let __kernel_reduced = #reduction;
            #reshape
        }))
    }
}

/// Classification of a kernel method by the receiver and argument handling its lowering requires.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum KernelMethod {
    Reference(ReferenceAccess),
    View,
    Binary(BinaryFunction),
    Capability(Capability),
}

impl KernelMethod {
    /// Returns the lowering and argument count for a supported method. A tile view has its own `load([indices])`
    /// syntax, which is checked separately because its argument count differs from a reference load.
    fn parse(name: &str) -> Option<(Self, usize)> {
        Some(match name {
            "load" => (Self::Reference(ReferenceAccess::Load), 0),
            "load_or" => (Self::Reference(ReferenceAccess::LoadOr), 1),
            "load_where" => (Self::Reference(ReferenceAccess::LoadWhere), 2),
            "store" => (Self::Reference(ReferenceAccess::Store), 1),
            "store_where" => (Self::Reference(ReferenceAccess::StoreWhere), 2),
            "swap" => (Self::Reference(ReferenceAccess::Swap), 1),
            "swap_where" => (Self::Reference(ReferenceAccess::SwapWhere), 3),
            "accumulate" => (Self::Reference(ReferenceAccess::Accumulate), 1),
            "atomic_accumulate" => (Self::Reference(ReferenceAccess::AtomicAccumulate), 1),
            "atomic_accumulate_where" => (Self::Reference(ReferenceAccess::AtomicAccumulateWhere), 2),
            "window_mask" => (Self::Reference(ReferenceAccess::WindowMask), 0),
            "copy_to" => (Self::Reference(ReferenceAccess::CopyTo), 1),
            "slice" => (Self::View, 1),
            "index" | "dynamic_index" => (Self::View, 2),
            _ if let Some(&(_, function)) = BINARY_FUNCTIONS.iter().find(|(method, _)| *method == name) => {
                (Self::Binary(function), 1)
            }
            "wait" => (Self::Capability(Capability::Wait), 0),
            "dot" => (Self::Capability(Capability::Dot { scaled: false }), 1),
            "scaled_dot" => (Self::Capability(Capability::Dot { scaled: true }), 3),
            "argmax" => (Self::Capability(Capability::ArgMax), 1),
            "reshape" => (Self::Capability(Capability::Reshape), 1),
            "transpose" => (Self::Capability(Capability::Transpose), 1),
            "broadcast" => (Self::Capability(Capability::Broadcast), 2),
            "reverse" => (Self::Capability(Capability::Reverse), 1),
            "clamp" => (Self::Capability(Capability::Clamp), 2),
            "round_with_method" => (Self::Capability(Capability::RoundWithMethod), 1),
            _ if let Some((_, capability)) = UNARY_FUNCTIONS.iter().find(|(function, _)| *function == name) => {
                (Self::Capability(Capability::Unary(capability)), 0)
            }
            _ => {
                let name = name.strip_prefix("reduce_").unwrap_or(name);
                let reduction = name.strip_suffix("_keep_dims");
                let function = reduction.unwrap_or(name);
                let (_, kind) = REDUCTION_FUNCTIONS.iter().find(|(name, _)| *name == function)?;
                (Self::Capability(Capability::Reduction { kind, keep_dimensions: reduction.is_some() }), 1)
            }
        })
    }
}

/// Methods that apply to both whole references and composed views.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum ReferenceAccess {
    Load,
    LoadOr,
    LoadWhere,
    Store,
    StoreWhere,
    Swap,
    SwapWhere,
    Accumulate,
    AtomicAccumulate,
    AtomicAccumulateWhere,
    WindowMask,
    CopyTo,
}

/// Methods on staged values whose receivers are evaluated before their arguments.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum Capability {
    Wait,
    Dot { scaled: bool },
    ArgMax,
    Reshape,
    Transpose,
    Broadcast,
    Reverse,
    Clamp,
    RoundWithMethod,
    Unary(&'static str),
    Reduction { kind: &'static str, keep_dimensions: bool },
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;
    use syn::parse_quote;

    use crate::kernels::Access;
    use crate::kernels::tests::{
        generator, mapped_generator, mapped_scope, scope, scoped, scoped_input_literal, with_input,
    };

    use super::*;

    /// Lowers a capability call in the scope of the mapped kernel, preserving the complete expansion or diagnostic.
    fn mapped_call(expression: syn::Expr) -> Result<String, String> {
        mapped_generator()
            .generate_unscoped_value(&expression, &mapped_scope())
            .map(|value| value.tokens.to_string())
            .map_err(|error| error.to_string())
    }

    #[test]
    fn test_kernel_code_generator_generate_method_call() {
        // Calls on slices are slice accesses.
        assert_eq!(
            mapped_call(parse_quote!(state.slice([0..4]).load())),
            Ok(quote! {
                kernels::__private::core::ReferenceRead::read(
                    &(kernels::KernelReferenceTarget::slice_ranges(&state, &[::core::option::Option::Some(0..4)])?)
                )?
            }
            .to_string()),
        );
        assert_eq!(
            mapped_call(parse_quote!(left.slice([.., 0..8]).load())),
            Err("`load` cannot read the padding of the masked window of `left`, so use `load_or(fill)` instead"
                .to_string()),
        );

        // Parenthesized receivers and local parameter aliases preserve parameter provenance.
        assert_eq!(mapped_call(parse_quote!((left).load_or(-1.0))), mapped_call(parse_quote!(left.load_or(-1.0))));
        let mut generator = mapped_generator();
        generator.parameters[0].access = Access::Inout;
        let mut aliased = mapped_scope();
        let alias = scoped(quote!(alias.clone()));
        let state = scoped(quote!(state.clone()));
        generator.generate_statement(&parse_quote!(let alias = left;), &mut aliased).unwrap();
        assert_eq!(
            generator
                .generate_unscoped_value(&parse_quote!(alias.accumulate(state)), &aliased)
                .unwrap()
                .tokens
                .to_string(),
            quote! {
                kernels::KernelContextExtension::accumulate(
                    &__kernel_context, &(#alias), &(#state), kernels::BoundaryPolicy::Masked
                )?
            }
            .to_string(),
        );
        assert_eq!(
            generator.generate_unscoped_value(&parse_quote!(alias.load()), &aliased).unwrap_err().to_string(),
            "`load` cannot read the padding of the masked window of `left`, so use `load_or(fill)` instead",
        );

        let error = |expression| mapped_call(expression).unwrap_err();
        assert_eq!(
            error(parse_quote!(left.load::<f32>())),
            "kernel capability `load` does not accept explicit generic arguments",
        );
        for expression in [
            // Rustfmt removes an empty generic argument list inside `parse_quote!`.
            syn::parse_str("left.dot::<>(state)").unwrap(),
            parse_quote!(left.dot::<f32, f64>(state)),
            parse_quote!(left.dot::<4>(state)),
            parse_quote!(left.dot::<_>(state)),
        ] {
            assert_eq!(
                error(expression),
                "kernel `dot` accepts a single explicit accumulation element type, as in `dot::<f32>`",
            );
        }
        assert_eq!(error(parse_quote!(left.softplus())), "unsupported kernel capability call");
        for expression in [
            parse_quote!(left.argmax(state)),
            parse_quote!(left.argmax(-state)),
            parse_quote!(left.argmax([0])),
            parse_quote!(left.argmax(1.0)),
        ] {
            assert_eq!(error(expression), "kernel `argmax` requires an integer literal or a const parameter");
        }
        assert_eq!(
            error(parse_quote!(left.round_with_method(choose_method()))),
            "kernel rounding methods require a path to a `RoundingMethod` value",
        );
        assert_eq!(error(parse_quote!(left.load(0))), "kernel capability `load` takes 0 arguments but received 1");
        assert_eq!(error(parse_quote!(left.maximum())), "kernel capability `maximum` takes 1 argument but received 0");
        assert_eq!(
            error(parse_quote!(left.load())),
            "`load` cannot read the padding of the masked window of `left`, so use `load_or(fill)` instead",
        );
        assert_eq!(error(parse_quote!(left.load_or(state))), "kernel fill values require a scalar literal");
        assert_eq!(error(parse_quote!(left.slice([.., 0..8]))), VIEW_ACCESSES_ERROR);
        assert_eq!(error(parse_quote!(left.sum(axes))), "kernel reduction axes require an array of axes");
        assert_eq!(
            error(parse_quote!(left.reduce_max([axis]))),
            "kernel reduction axes require integer literals or const parameters"
        );
    }

    #[test]
    fn test_kernel_code_generator_generate_reference_access() {
        let left = scoped(quote!(left.clone()));
        let state = scoped(quote!(state.clone()));
        let output = scoped(quote!(output.clone()));
        let offset = scoped(quote!(offset.clone()));

        // Reference accesses, where accumulation takes the boundary policy of its window. The fill of a masked access
        // is generated alike for a parameter (i.e., `left`) and for every other receiver (i.e., `offset`). An
        // unsuffixed fill is passed by its spelling, and every other fill has its own type.
        assert_eq!(
            mapped_call(parse_quote!(state.load())),
            Ok(quote!(kernels::__private::core::ReferenceRead::read(&(#state))?).to_string()),
        );
        let literal = |kind: &str, spelling: &str| {
            let kind = format_ident!("{kind}");
            quote!(kernels::__private::ScalarLiteral::#kind(#spelling))
        };
        let fill = literal("FloatingPoint", "-1.0");
        assert_eq!(
            mapped_call(parse_quote!(left.load_or(-1.0))),
            Ok(quote!(kernels::KernelContextExtension::masked_load_or(&__kernel_context, &(#left), #fill)?)
                .to_string()),
        );
        let fill = literal("Integer", "0");
        assert_eq!(
            mapped_call(parse_quote!(left.load_where(offset, 0))),
            Ok(quote!(kernels::KernelContextExtension::masked_load(&__kernel_context, &(#left), &(#offset), #fill)?)
                .to_string()),
        );
        let fill = literal("FloatingPoint", "-0.5");
        assert_eq!(
            mapped_call(parse_quote!(offset.load_where(state, -0.5))),
            Ok(quote!(kernels::KernelContextExtension::masked_load(&__kernel_context, &(#offset), &(#state), #fill)?)
                .to_string()),
        );
        assert_eq!(
            mapped_call(parse_quote!(left.load_or(0i32))),
            Ok(quote!(kernels::KernelContextExtension::masked_load_or(&__kernel_context, &(#left), 0i32)?).to_string()),
        );
        assert_eq!(
            mapped_call(parse_quote!(offset.load_or(0i32))),
            Ok(quote!(kernels::KernelContextExtension::masked_load_or(&__kernel_context, &(#offset), 0i32)?)
                .to_string()),
        );
        assert_eq!(
            mapped_call(parse_quote!(output.store(state))),
            Ok(quote!(kernels::__private::core::ReferenceWrite::write(&(#output), &(#state))?).to_string()),
        );
        assert_eq!(
            mapped_call(parse_quote!(output.store_where(state, offset))),
            Ok(quote! {
                kernels::KernelContextExtension::masked_store(
                    &__kernel_context, &(#output), &(#state), &(#offset)
                )?
            }
            .to_string()),
        );
        let fill = literal("FloatingPoint", "1.5");
        assert_eq!(
            mapped_call(parse_quote!(state.swap_where(output, offset, 1.5))),
            Ok(quote! {
                kernels::KernelContextExtension::masked_swap(
                    &__kernel_context, &(#state), &(#output), &(#offset), #fill
                )?
            }
            .to_string()),
        );
        assert_eq!(
            mapped_call(parse_quote!(left.window_mask())),
            Ok(quote!(kernels::KernelContextExtension::window_mask(&__kernel_context, &(#left))?).to_string()),
        );
        assert_eq!(
            mapped_call(parse_quote!(left.copy_to(state))),
            Ok(quote!(kernels::KernelContextExtension::async_copy(&__kernel_context, &(#left), &(#state))?)
                .to_string()),
        );
        assert_eq!(
            mapped_call(parse_quote!(left.accumulate(state))),
            Err("cannot write to read-only kernel input `left`, use an `inout` parameter".to_string()),
        );
        assert_eq!(
            mapped_call(parse_quote!(offset.accumulate(state))),
            Ok(quote! {
                kernels::KernelContextExtension::accumulate(
                    &__kernel_context, &(#offset), &(#state), kernels::BoundaryPolicy::InBounds
                )?
            }
            .to_string()),
        );
        assert_eq!(
            mapped_call(parse_quote!(state.atomic_accumulate(output))),
            Ok(quote! {
                kernels::__private::core::ReferenceAtomicAddUpdate::atomic_add_update(
                    &(#state),
                    &(#output)
                )?
            }
            .to_string()),
        );

        assert_eq!(
            mapped_call(parse_quote!(state.swap(output))),
            Ok(quote!(kernels::__private::core::ReferenceSwap::swap(&(#state), &(#output))?).to_string()),
        );
        assert_eq!(
            mapped_call(parse_quote!(state.atomic_accumulate_where(output, offset))),
            Ok(quote! {
                kernels::KernelContextExtension::masked_atomic_accumulate(
                    &__kernel_context, &(#state), &(#output), &(#offset)
                )?
            }
            .to_string()),
        );

        // Extended scalar types support the same fills as primitive types, but tokens cannot be filled.
        let scope = mapped_scope();
        let mut half = mapped_generator();
        half.parameters[2].data_type = format_ident!("BF16");
        for expression in [parse_quote!(state.load()), parse_quote!(state.load_or(0.0))] {
            let actual = half.generate_unscoped_value(&expression, &scope).unwrap();
            assert_eq!(actual.tokens.to_string(), mapped_call(expression).unwrap());
        }
        half.parameters[2].data_type = format_ident!("Token");
        assert_eq!(
            half.generate_unscoped_value(&parse_quote!(state.load_or(0.0)), &scope).unwrap_err().to_string(),
            "kernel fill literals require a data type with a Rust scalar element type",
        );
    }

    #[test]
    fn test_kernel_code_generator_read_only_accesses() {
        let generator = mapped_generator();
        let mut scope = mapped_scope();
        generator.generate_statement(&parse_quote!(let alias = left;), &mut scope).unwrap();
        generator.generate_statement(&parse_quote!(let row = alias.index(0, 0);), &mut scope).unwrap();
        for expression in [
            parse_quote!(left.store(state)),
            parse_quote!(alias.store_where(state, offset)),
            parse_quote!(row.swap(state)),
            parse_quote!(row.slice([..]).swap_where(state, offset, 0)),
            parse_quote!(left.accumulate(state)),
            parse_quote!(left.dynamic_index(0, offset).atomic_accumulate(state)),
            parse_quote!(alias.index(0, 0).atomic_accumulate_where(state, offset)),
        ] {
            let error = generator.generate_unscoped_value(&expression, &scope).unwrap_err();
            assert_eq!(error.to_string(), "cannot write to read-only kernel input `left`, use an `inout` parameter");
        }
    }

    #[test]
    fn test_kernel_code_generator_generate_reference_access_tiled_store() {
        // Stores into a tiled output write the complete window of the current program through the same reference
        // write as stores elsewhere.
        let generator = generator();
        let scope = scope();
        let output = scoped(quote!(output.clone()));
        let accumulator = scoped(quote!(accumulator.clone()));
        assert_eq!(
            generator
                .generate_unscoped_value(&parse_quote!(output.store(accumulator)), &scope)
                .unwrap()
                .tokens
                .to_string(),
            quote!(kernels::__private::core::ReferenceWrite::write(&(#output), &(#accumulator))?).to_string(),
        );
        assert_eq!(
            generator
                .generate_unscoped_value(&parse_quote!(left.store(accumulator)), &scope)
                .unwrap_err()
                .to_string(),
            "cannot write to read-only kernel input `left`, use an `inout` parameter",
        );
    }

    #[test]
    fn test_kernel_code_generator_generate_reference_access_slice() {
        let mut generator = generator();
        generator.parameters[0].access = Access::Inout;
        let mut scope = scope();
        generator.generate_statement(&parse_quote!(let head = left.slice([..]);), &mut scope).unwrap();
        generator.generate_statement(&parse_quote!(let index = indices.slice([..]);), &mut scope).unwrap();
        generator.generate_statement(&parse_quote!(let tiles = output.tiles([8, 32]);), &mut scope).unwrap();
        let access = |expression| {
            generator
                .generate_unscoped_value(&expression, &scope)
                .map(|access| access.tokens.to_string())
                .map_err(|error| error.to_string())
        };
        let reference = quote!(kernels::KernelReferenceTarget::slice_ranges(&left, __kernel_head_ranges_0)?);
        let accumulator = scoped(quote!(accumulator.clone()));
        assert_eq!(
            access(parse_quote!(head.load())),
            Ok(quote!(kernels::__private::core::ReferenceRead::read(&(#reference))?).to_string()),
        );
        assert_eq!(
            access(parse_quote!(head.store(accumulator))),
            Ok(quote! {
                kernels::__private::core::ReferenceWrite::write(&(#reference), &(#accumulator))?
            }
            .to_string()),
        );
        assert_eq!(
            access(parse_quote!(head.accumulate(accumulator))),
            Ok(quote! {
                kernels::KernelContextExtension::accumulate(
                    &__kernel_context, &(#reference), &(#accumulator), kernels::BoundaryPolicy::InBounds
                )?
            }
            .to_string()),
        );
        assert_eq!(
            access(parse_quote!(head.atomic_accumulate(accumulator))),
            Ok(quote! {
                kernels::__private::core::ReferenceAtomicAddUpdate::atomic_add_update(
                    &(#reference),
                    &(#accumulator)
                )?
            }
            .to_string()),
        );
        let fill = quote!(kernels::__private::ScalarLiteral::Integer("-1"));
        assert_eq!(
            access(parse_quote!(head.load_or(-1))),
            Ok(quote!(kernels::KernelContextExtension::masked_load_or(&__kernel_context, &(#reference), #fill)?)
                .to_string()),
        );
        let mask = scoped(quote!(indices.clone()));
        assert_eq!(
            access(parse_quote!(head.store_where(accumulator, indices))),
            Ok(quote! {
                kernels::KernelContextExtension::masked_store(
                    &__kernel_context, &(#reference), &(#accumulator), &(#mask)
                )?
            }
            .to_string()),
        );
        assert_eq!(
            access(parse_quote!(head.atomic_accumulate_where(accumulator, indices))),
            Ok(quote! {
                kernels::KernelContextExtension::masked_atomic_accumulate(
                    &__kernel_context, &(#reference), &(#accumulator), &(#mask)
                )?
            }
            .to_string()),
        );
        assert_eq!(
            access(parse_quote!(head.window_mask())),
            Ok(quote!(kernels::KernelContextExtension::window_mask(&__kernel_context, &(#reference))?).to_string()),
        );
        let destination =
            quote!(kernels::KernelReferenceTarget::slice_ranges(&output, &[::core::option::Option::Some(0..1)])?);
        assert_eq!(
            access(parse_quote!(head.copy_to(output.slice([0..1])))),
            Ok(quote!(kernels::KernelContextExtension::async_copy(
                &__kernel_context, &(#reference), &(#destination)
            )?)
            .to_string()),
        );
        assert_eq!(
            access(parse_quote!(head.copy_to(indices))).unwrap_err(),
            "kernel copy destination `indices` is read-only",
        );
        assert_eq!(
            access(parse_quote!(output.copy_to(index))).unwrap_err(),
            "kernel copy destination `indices` is read-only",
        );
        assert_eq!(
            access(parse_quote!(head.copy_to((tiles)))).unwrap_err(),
            "a tile view cannot be a kernel copy destination",
        );
        assert_eq!(access(parse_quote!(head.wait())).unwrap_err(), VIEW_ACCESSES_ERROR);
        assert_eq!(
            generator.generate_unscoped_value(&parse_quote!(head.copy_to(output)), &scope).unwrap().kind,
            ValueKind::Token,
        );
    }

    #[test]
    fn test_kernel_code_generator_generate_capability() {
        let left = scoped(quote!(left.clone()));
        let state = scoped(quote!(state.clone()));
        let output = scoped(quote!(output.clone()));

        let copy =
            scoped(quote!(kernels::KernelContextExtension::async_copy(&__kernel_context, &(#left), &(#output))?));
        assert_eq!(
            mapped_call(parse_quote!(left.copy_to(output).wait())),
            Ok(quote!(kernels::KernelContextExtension::wait(&__kernel_context, &(#copy))?).to_string()),
        );
        assert_eq!(mapped_call(parse_quote!(offset.wait())).unwrap_err(), "`wait` requires a copy token");

        assert_eq!(
            mapped_call(parse_quote!(left.dot(state))),
            Ok(quote! {
                kernels::__private::core::Dot::dot(
                    &(#left), &(#state), &kernels::__private::core::DotDimensionNumbers::matmul()
                )?
            }
            .to_string()),
        );

        // Resolve the accumulation type in the kernel's module so that type aliases also work.
        assert_eq!(
            mapped_call(parse_quote!(left.dot::<Element>(state))),
            Ok(quote! {
                kernels::__private::core::Dot::dot_with_accumulation_type(
                    &(#left),
                    &(#state),
                    &kernels::__private::core::DotDimensionNumbers::matmul(),
                    <Element as kernels::__private::core::ArrayElement>::data_type(),
                )?
            }
            .to_string()),
        );

        assert_eq!(
            mapped_call(parse_quote!(left.exp_m1())),
            Ok(quote!(<_ as kernels::__private::core::ExpM1>::exp_m1(&(#left))?).to_string()),
        );
        assert_eq!(
            mapped_call(parse_quote!(left.conjugate())),
            Ok(quote!(<_ as kernels::__private::core::Conjugate>::conjugate(&(#left))?).to_string()),
        );
        assert_eq!(
            mapped_call(parse_quote!(left.complex(state))),
            Ok(quote!(<_ as kernels::__private::core::operations::Complex>::complex(&(#left), &(#state))?).to_string()),
        );
        assert_eq!(
            mapped_call(parse_quote!(left.argmax(-1))),
            Ok(quote!(kernels::__private::core::ArgMax::argmax(&(#left), -1)?).to_string()),
        );
        assert_eq!(
            mapped_call(parse_quote!(left.log_add_exp(state))),
            Ok(quote!(<_ as kernels::__private::core::LogAddExp>::log_add_exp(&(#left), &(#state))?).to_string()),
        );

        assert_eq!(
            mapped_call(parse_quote!(left.clamp(state, output))),
            Ok(quote!(<_ as kernels::__private::core::Clamp>::clamp(&(#left), &(#state), &(#output))?).to_string()),
        );
        assert_eq!(
            mapped_call(parse_quote!(left.saturating_sub(state))),
            Ok(quote!(<_ as kernels::__private::core::SaturatingSub>::saturating_sub(&(#left), &(#state))?)
                .to_string()),
        );
        assert_eq!(
            mapped_call(parse_quote!(left.shift_right_logical(state))),
            Ok(quote!(<_ as kernels::__private::core::Shift>::shift_right_logical(&(#left), &(#state))?).to_string()),
        );
        assert_eq!(
            mapped_call(parse_quote!(left.count_leading_zeros())),
            Ok(quote!(<_ as kernels::__private::core::CountLeadingZeros>::count_leading_zeros(&(#left))?).to_string()),
        );

        // Unsuffixed literal arguments of elementwise capabilities take the type of the receiver.
        let zero = scoped_input_literal("FloatingPoint", quote!("0.0"));
        let maximum = quote!(<_ as kernels::__private::core::Maximum>::maximum(&(__kernel_input), &(#zero))?);
        assert_eq!(mapped_call(parse_quote!(state.maximum(0.0))), Ok(with_input(state, maximum).to_string()));

        // Reshape and broadcast shapes are metadata. Axis lists must be literal even for static metadata.
        assert_eq!(
            mapped_call(parse_quote!(left.reshape(shape()))).unwrap_err(),
            "unsupported shape metadata expression"
        );
        assert_eq!(
            mapped_call(parse_quote!(left.transpose([0, axis]))).unwrap_err(),
            "kernel transpose axes require integer literals or const parameters"
        );
        assert_eq!(
            mapped_call(parse_quote!(left.reverse([axis]))).unwrap_err(),
            "kernel reverse axes require integer literals or const parameters"
        );
        assert_eq!(
            mapped_call(parse_quote!(state.broadcast([8, 4], [axis]))).unwrap_err(),
            "kernel broadcast axes require integer literals or const parameters"
        );
    }

    #[test]
    fn test_kernel_code_generator_generate_option_path() {
        let generator = generator();
        let mut scope = scope();
        generator.generate_statement(&parse_quote!(let MODE = left.slice([.., ..]);), &mut scope).unwrap();
        for expression in [
            parse_quote!(accumulator.round_with_method(MODE)),
            parse_quote!(accumulator.dot(accumulator, precision = MODE)),
        ] {
            let error = generator.generate_unscoped_value(&expression, &scope).unwrap_err();
            assert_eq!(error.to_string(), "staged kernel binding cannot be used as an operation option");
        }
        let option = |path| generator.generate_option_path(&path, &scope).unwrap().to_string();
        assert_eq!(option(parse_quote!(self::MODE)), quote!(self::MODE).to_string());
        assert_eq!(option(parse_quote!(prepare)), quote!(super::prepare).to_string());
        assert_eq!(option(parse_quote!(definition)), quote!(super::definition).to_string());
        assert_eq!(option(parse_quote!(<T>::definition)), quote!(<T>::definition).to_string());
    }

    #[test]
    fn test_kernel_code_generator_generate_dot() {
        let left = scoped(quote!(left.clone()));
        let state = scoped(quote!(state.clone()));
        let core = quote!(kernels::__private::core);

        // The named options can occur in any order. Axis lists preserve pair order and remain host metadata.
        assert_eq!(
            mapped_call(parse_quote!(left.dot::<Element>(
                state,
                precision = policy::HIGH,
                batch = ([0], [1]),
                contracting = ([2, 1], [0, 3]),
            ))),
            Ok(quote! {
                #core::Dot::dot_with_configuration(
                    &(#left),
                    &(#state),
                    &#core::DotDimensionNumbers::new(
                        ::std::vec![2usize, 1usize],
                        ::std::vec![0usize, 3usize],
                        ::std::vec![0usize],
                        ::std::vec![1usize],
                    ),
                    ::core::convert::Into::<#core::DotPrecision>::into(policy::HIGH),
                    ::core::option::Option::Some(<Element as #core::ArrayElement>::data_type()),
                    ::core::option::Option::None,
                    ::core::option::Option::None,
                )?
            }
            .to_string()),
        );
        assert_eq!(
            mapped_call(parse_quote!(left.dot(state, batch = ([2], [2])))),
            mapped_call(parse_quote!(left.dot(state, contracting = ([1], [0]), batch = ([2], [2])))),
        );
        assert_eq!(
            mapped_call(parse_quote!(left.dot(state, contracting = ([], [])))),
            Ok(quote! {
                #core::Dot::dot_with_configuration(
                    &(#left),
                    &(#state),
                    &#core::DotDimensionNumbers::new(::std::vec![], ::std::vec![], ::std::vec![], ::std::vec![],),
                    #core::DotPrecision::default(),
                    ::core::option::Option::None,
                    ::core::option::Option::None,
                    ::core::option::Option::None,
                )?
            }
            .to_string()),
        );
    }

    #[test]
    fn test_kernel_code_generator_generate_dot_invalid_options() {
        let error = |expression| mapped_call(expression).unwrap_err();
        assert_eq!(error(parse_quote!(left.dot())), "kernel capability `dot` takes 1 argument but received 0",);
        assert_eq!(
            error(parse_quote!(left.dot(precision = HIGH))),
            "kernel `dot` requires a right-hand side before options",
        );
        assert_eq!(
            error(parse_quote!(left.scaled_dot(state, left))),
            "kernel capability `scaled_dot` takes 3 arguments but received 2",
        );
        assert_eq!(
            error(parse_quote!(left.scaled_dot(state, left, batch = ([0], [0])))),
            "kernel `scaled_dot` requires both scales before options",
        );
        assert_eq!(
            error(parse_quote!(left.scaled_dot(state, left, state, precision = HIGH))),
            "unknown kernel `scaled_dot` option `precision`",
        );
        assert_eq!(
            error(parse_quote!(left.scaled_dot(state, left, state, cotangent = bf16))),
            "unknown kernel `scaled_dot` option `cotangent`",
        );
        assert_eq!(error(parse_quote!(left.dot(state, HIGH))), "kernel `dot` options require `name = value`");
        assert_eq!(
            error(parse_quote!(left.dot(state, config.precision = HIGH))),
            "expected a kernel `dot` option name",
        );
        assert_eq!(
            error(parse_quote!(left.dot(state, precision = choose()))),
            "kernel `dot` precision requires a path",
        );
        assert_eq!(
            error(parse_quote!(left.dot(state, cotangent = choose()))),
            "kernel `dot` cotangent requires an element type path",
        );
        assert_eq!(
            error(parse_quote!(left.dot(state, precision = __kernel_context))),
            "kernel bodies cannot use reserved `__kernel_` names",
        );
        assert_eq!(
            error(parse_quote!(left.dot(state, contracting = [0, 0]))),
            "kernel `dot` contracting axes require a pair of axis arrays",
        );
        assert_eq!(
            error(parse_quote!(left.dot(state, batch = (0, [0])))),
            "kernel `dot` batch axes require an array of axes",
        );
        assert_eq!(
            error(parse_quote!(left.dot(state, contracting = ([1oops], [0])))),
            "invalid kernel integer suffix `oops`",
        );
        assert_eq!(
            error(parse_quote!(left.dot(state, contracting = ([axis], [0])))),
            "kernel `dot` contracting axes require integer literals or const parameters",
        );
        assert_eq!(
            error(parse_quote!(left.dot(state, batch = ([0], [-1])))),
            "kernel `dot` batch axes require integer literals or const parameters",
        );
        assert_eq!(
            error(parse_quote!(left.dot(state, batching = ([0], [0])))),
            "unknown kernel `dot` option `batching`",
        );
        assert_eq!(
            error(parse_quote!(left.dot(state, precision = HIGH, precision = LOW))),
            "duplicate kernel `dot` option `precision`",
        );
    }

    #[test]
    fn test_kernel_code_generator_generate_reduction() {
        let left = scoped(quote!(left.clone()));
        let reduction = |kind: TokenStream| {
            quote! {
                <_ as kernels::__private::core::Reduce>::reduce(
                    &(#left), &[0usize, 1usize], kernels::__private::core::ReductionKind::#kind
                )?
            }
            .to_string()
        };
        assert_eq!(mapped_call(parse_quote!(left.sum([0, 1]))), Ok(reduction(quote!(Sum))));
        assert_eq!(mapped_call(parse_quote!(left.reduce_sum([0, 1]))), Ok(reduction(quote!(Sum))));
        assert_eq!(mapped_call(parse_quote!(left.reduce_log_sum_exp([0, 1]))), Ok(reduction(quote!(LogSumExp))));
        assert_eq!(mapped_call(parse_quote!(left.reduce_all([0, 1]))), Ok(reduction(quote!(All))));
        assert_eq!(
            mapped_call(parse_quote!(left.sum_keep_dims([1]))).unwrap(),
            mapped_call(parse_quote!(left.reduce_sum_keep_dims([1]))).unwrap(),
        );
        assert_ne!(
            mapped_call(parse_quote!(left.reduce_max_keep_dims([1]))).unwrap(),
            mapped_call(parse_quote!(left.reduce_max([1]))).unwrap(),
        );

        // The reduction validates the ordered axes before the reshape reads them a second time.
        let mut generator = mapped_generator();
        generator.generics = parse_quote!(<const AXIS: usize>);
        let reduction = generator
            .generate_unscoped_value(&parse_quote!(left.sum_keep_dims([AXIS, 0])), &mapped_scope())
            .unwrap();
        let core = quote!(kernels::__private::core);
        assert_eq!(
            reduction.tokens.to_string(),
            quote!({
                let __kernel_value = #left;
                let __kernel_value_type = #core::Typed::r#type(&__kernel_value);
                let #core::ArrayIrType::Array(__kernel_input_type) = __kernel_value_type.as_ref() else {
                    return ::core::result::Result::Err(#core::TypeError::invalid(
                        "kernel reduction requires an array input",
                    ).into());
                };
                let __kernel_axes = [AXIS, 0usize];
                let __kernel_reduced = <_ as #core::Reduce>::reduce(
                    &(__kernel_value), &__kernel_axes, #core::ReductionKind::Sum
                )?;
                let mut __kernel_dimensions = __kernel_input_type.shape().dimensions().to_vec();
                for __kernel_axis in __kernel_axes {
                    __kernel_dimensions[__kernel_axis] = #core::Dimension::Static(1);
                }
                <_ as #core::Reshape>::reshape(&__kernel_reduced, #core::Shape::new(__kernel_dimensions))?
            })
            .to_string(),
        );
    }

    #[test]
    fn test_kernel_method_parse() {
        assert_eq!(KernelMethod::parse("load"), Some((KernelMethod::Reference(ReferenceAccess::Load), 0)));
        assert_eq!(KernelMethod::parse("store_where"), Some((KernelMethod::Reference(ReferenceAccess::StoreWhere), 2)));
        assert_eq!(KernelMethod::parse("swap_where"), Some((KernelMethod::Reference(ReferenceAccess::SwapWhere), 3)));
        assert_eq!(KernelMethod::parse("slice"), Some((KernelMethod::View, 1)));
        assert_eq!(KernelMethod::parse("index"), Some((KernelMethod::View, 2)));
        assert_eq!(KernelMethod::parse("dynamic_index"), Some((KernelMethod::View, 2)));
        assert_eq!(KernelMethod::parse("window_mask"), Some((KernelMethod::Reference(ReferenceAccess::WindowMask), 0)));
        assert_eq!(KernelMethod::parse("copy_to"), Some((KernelMethod::Reference(ReferenceAccess::CopyTo), 1)));
        for (name, function) in BINARY_FUNCTIONS {
            assert_eq!(KernelMethod::parse(name), Some((KernelMethod::Binary(function), 1)));
        }
        for (name, capability) in UNARY_FUNCTIONS {
            assert_eq!(KernelMethod::parse(name), Some((KernelMethod::Capability(Capability::Unary(capability)), 0)));
        }
        for (name, kind) in REDUCTION_FUNCTIONS {
            for (suffix, keep_dimensions) in [("", false), ("_keep_dims", true)] {
                let expected = Some((KernelMethod::Capability(Capability::Reduction { kind, keep_dimensions }), 1));
                assert_eq!(KernelMethod::parse(&format!("{name}{suffix}")), expected);
                assert_eq!(KernelMethod::parse(&format!("reduce_{name}{suffix}")), expected);
            }
        }
        for unsupported in ["tile_index", "neg", "sum_keep_dims_keep_dims", "maximum_keep_dims"] {
            assert_eq!(KernelMethod::parse(unsupported), None);
        }
    }
}
