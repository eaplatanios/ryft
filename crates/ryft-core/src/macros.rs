/// Checks that `values` contains exactly `expected` entries and, if not, returns an error of the specified type
/// converted into the enclosing function's error type.
#[macro_export]
macro_rules! check_count {
    // This branch reports a program input-count mismatch with the dedicated input error variant.
    ("input", $values:expr, $expected:expr, ProgramError $(,)?) => {{
        let values = &$values;
        let expected = $expected;
        if values.len() != expected {
            return Err($crate::ProgramError::InvalidInputCount { expected, actual: values.len() }.into());
        }
    }};

    // This branch reports a program output-count mismatch with the dedicated output error variant.
    ("output", $values:expr, $expected:expr, ProgramError $(,)?) => {{
        let values = &$values;
        let expected = $expected;
        if values.len() != expected {
            return Err($crate::ProgramError::InvalidOutputCount { expected, actual: values.len() }.into());
        }
    }};

    // This branch reports a cotangent accumulator-count mismatch with the dedicated differentiation error variant.
    ("accumulator", $values:expr, $expected:expr, DifferentiationError $(,)?) => {{
        let values = &$values;
        let expected = $expected;
        if values.len() != expected {
            return Err($crate::DifferentiationError::InvalidAccumulatorCount { expected, actual: values.len() }.into());
        }
    }};

    // This branch reports a type-level count mismatch using the caller's singular descriptor.
    ($descriptor:expr, $values:expr, $expected:expr, TypeError $(,)?) => {{
        let values = &$values;
        let expected = $expected;
        if values.len() != expected {
            let count = values.len();
            let descriptor = $descriptor;
            let noun = if expected == 1 { descriptor.to_string() } else { format!("{descriptor}s") };
            return Err($crate::TypeError::invalid(format!("expected {expected} {noun} but got {count}")).into());
        }
    }};
}

/// Checks types against a structural or semantic type contract. All forms use an `@` selector and return
/// [`TypeError`](crate::TypeError)s as appropriate, converted into the enclosing function's error type, when the
/// selected contract is not satisfied. Data type selectors compose by intersection when written next to one another.
/// For example, `@numeric @real` accepts real numeric types, while `@float @real` accepts real floating-point types.
/// The available selectors are:
///
///   - `@same`: Requires the provided expected and actual flat type signatures to be identical.
///   - `@numeric`: Accepts integer, floating-point, and complex [`DataType`](crate::DataType)s.
///   - `@boolean_or_numeric`: Accepts [`DataType::Boolean`](crate::DataType::Boolean) together with every type that
///     `@numeric` accepts.
///   - `@integer`: Accepts signed and unsigned sub-byte and primitive integer [`DataType`](crate::DataType)s.
///   - `@boolean_or_integer`: Accepts [`DataType::Boolean`](crate::DataType::Boolean) together with every type that
///     `@integer` accepts.
///   - `@float`: Accepts floating-point and complex [`DataType`](crate::DataType)s.
///   - `@real`: Excludes complex [`DataType`](crate::DataType)s and is intended to refine `@numeric` or `@float`.
///   - `@no_unreduced`: Rejects [`ArrayType`](crate::ArrayType)s carrying any unreduced mesh axes.
///   - `@same_unreduced_axes`: Requires exactly two [`ArrayType`](crate::ArrayType)s with matching unreduced-axis sets
///     and matching [`UnreducedKind`](crate::UnreducedKind)s.
///   - `@sum_unreduced`, `@max_unreduced`, and `@min_unreduced`: Reject [`ArrayType`](crate::ArrayType)s carrying
///     unreduced mesh axes of any [`UnreducedKind`](crate::UnreducedKind) other than the named one (e.g., the inputs
///     of an operation that is linear only in sums, or that commutes only with maxima).
///   - `@same_reduced_axes`: Requires exactly two [`ArrayType`](crate::ArrayType)s with matching reduced-axis sets.
///
/// # Examples
///
/// Compose selectors to express the intersection of their contracts. Selector order does not affect the accepted types,
/// so both invocations below accept real numeric data types and reject Boolean, token, zero-space, and complex types:
///
/// ```rust,ignore
/// check_types!(@numeric @real, "max", input_types);
/// check_types!(@real @numeric, "max", input_types);
/// ```
///
/// # Parameters
///
///   - `$selectors`: One structural selector, or one or more composable [`DataType`](crate::DataType) selectors
///     identifying the contract to validate.
///   - `$descriptor`: Expression evaluating to a string that identifies the checked operation or signature in errors.
///   - `$types`: Expression evaluating to the data or array types checked by `$selector`.
///   - `$signatures`: Bracketed pair containing the expected and actual flat type signatures checked by `@same`.
#[macro_export]
macro_rules! check_types {
    // This branch checks exact equality between two complete flat type signatures.
    (@same, $descriptor:expr, [$expected:expr, $actual:expr $(,)?] $(,)?) => {{
        let expected = &$expected[..];
        let actual = &$actual[..];
        if expected != actual {
            return Err(
                $crate::TypeError::invalid(format!(
                    "{} type signature mismatch: expected [{}] but got [{}]",
                    $descriptor,
                    expected.iter().map(ToString::to_string).collect::<Vec<_>>().join(", "),
                    actual.iter().map(ToString::to_string).collect::<Vec<_>>().join(", "),
                ))
                .into(),
            );
        }
    }};

    // This branch rejects array types that still carry unreduced mesh axes.
    (@no_unreduced, $descriptor:expr, $types:expr $(,)?) => {{
        let descriptor = $descriptor;
        let types = &$types[..];
        if types.iter().any(|r#type| !r#type.unreduced_axes().is_empty()) {
            return Err(
                $crate::TypeError::invalid(format!("`{descriptor}` does not support unreduced inputs")).into()
            );
        }
    }};

    // This branch requires a binary operation's inputs to carry identical unreduced-axis sets.
    (@same_unreduced_axes, $descriptor:expr, $types:expr $(,)?) => {{
        let descriptor = $descriptor;
        let types = &$types[..];
        if types.len() != 2 {
            return Err($crate::TypeError::invalid(format!("expected 2 inputs but got {}", types.len())).into());
        }
        if types[0].unreduced_axes() != types[1].unreduced_axes() {
            return Err($crate::TypeError::invalid(format!("`{descriptor}` inputs must be unreduced over the same axes"))
            .into());
        }
        if types[0].unreduced_kind() != types[1].unreduced_kind() {
            return Err($crate::TypeError::invalid(format!(
                "`{}` inputs must be unreduced with the same kind but got `{}` and `{}`",
                descriptor,
                types[0].unreduced_kind(),
                types[1].unreduced_kind(),
            ))
            .into());
        }
    }};

    // The following branches reject array types whose unreduced mesh axes carry a kind other than the named one.
    (@sum_unreduced, $descriptor:expr, $types:expr $(,)?) => {{
        $crate::check_types!(@unreduced_kind Sum, $descriptor, $types);
    }};

    (@max_unreduced, $descriptor:expr, $types:expr $(,)?) => {{
        $crate::check_types!(@unreduced_kind Max, $descriptor, $types);
    }};

    (@min_unreduced, $descriptor:expr, $types:expr $(,)?) => {{
        $crate::check_types!(@unreduced_kind Min, $descriptor, $types);
    }};

    (@unreduced_kind $kind:ident, $descriptor:expr, $types:expr $(,)?) => {{
        let descriptor = $descriptor;
        let types = &$types[..];
        let expected = $crate::UnreducedKind::$kind;
        if let Some(r#type) = types
            .iter()
            .find(|r#type| !r#type.unreduced_axes().is_empty() && r#type.unreduced_kind() != expected)
        {
            return Err($crate::TypeError::invalid(format!(
                "`{}` supports only unreduced inputs of kind `{}` but got kind `{}`",
                descriptor,
                expected,
                r#type.unreduced_kind(),
            ))
            .into());
        }
    }};

    // This branch requires a binary operation's inputs to carry identical reduced-axis sets.
    (@same_reduced_axes, $descriptor:expr, $types:expr $(,)?) => {{
        let descriptor = $descriptor;
        let types = &$types[..];
        if types.len() != 2 {
            return Err($crate::TypeError::invalid(format!("expected 2 inputs but got {}", types.len())).into());
        }
        if types[0].reduced_axes() != types[1].reduced_axes() {
            return Err($crate::TypeError::invalid(format!("`{descriptor}` inputs must be reduced over the same axes"))
            .into());
        }
    }};

    // This branch applies one or more composable data type predicates to every input type.
    ($(@$selector:ident)+, $descriptor:expr, $types:expr $(,)?) => {{
        let descriptor = $descriptor;
        let types = &$types[..];
        if let Some(input_type) = types.iter().find(|input_type| {
            !$crate::check_types!(@matches_data_type input_type; $(@$selector)+)
        }) {
            return Err($crate::TypeError::invalid(format!("`{descriptor}` does not support input data type `{input_type}`"))
            .into());
        }
    }};

    // This internal helper terminates a composed data type contract after every predicate has accepted the candidate.
    // It supplies the `true` identity needed to combine an arbitrary number of selectors with logical conjunction.
    (@matches_data_type $input_type:ident;) => {
        true
    };

    // This internal helper accepts the numeric universe: signed and unsigned integers, real floating-point values,
    // and complex values. It recurses so later selectors can refine that universe without duplicating its variant list.
    (@matches_data_type $input_type:ident; @numeric $($selectors:tt)*) => {
        $input_type.is_numeric() && $crate::check_types!(@matches_data_type $input_type; $($selectors)*)
    };

    // This internal helper accepts the numeric universe extended with Booleans, which is the element domain of
    // operations such as the extrema that order Booleans as `false < true`. It recurses so that later selectors
    // can refine that universe.
    (@matches_data_type $input_type:ident; @boolean_or_numeric $($selectors:tt)*) => {
        ($input_type.is_boolean() || $input_type.is_numeric())
            && $crate::check_types!(@matches_data_type $input_type; $($selectors)*)
    };

    // This internal helper selects the integer subset independently, so it composes with every other predicate.
    (@matches_data_type $input_type:ident; @integer $($selectors:tt)*) => {
        $input_type.is_integer() && $crate::check_types!(@matches_data_type $input_type; $($selectors)*)
    };

    // This internal helper accepts Booleans together with the integer subset, which is the element domain of the
    // operations that are logical on Booleans and bitwise on integers. It recurses so that later selectors can
    // refine that universe.
    (@matches_data_type $input_type:ident; @boolean_or_integer $($selectors:tt)*) => {
        ($input_type.is_boolean() || $input_type.is_integer())
            && $crate::check_types!(@matches_data_type $input_type; $($selectors)*)
    };

    // This internal helper accepts real floating-point and complex types as one float-capable universe. Keeping this
    // predicate independent from `@real` lets callers retain complex values with `@float` or exclude them by composing
    // `@float @real`.
    (@matches_data_type $input_type:ident; @float $($selectors:tt)*) => {
        ($input_type.is_floating_point() || $input_type.is_complex())
            && $crate::check_types!(@matches_data_type $input_type; $($selectors)*)
    };

    // This internal helper excludes complex types from the universe established by preceding or following selectors.
    // Its independent predicate makes selector order irrelevant and supports both `@numeric @real` and `@float @real`
    // without compound selector names.
    (@matches_data_type $input_type:ident; @real $($selectors:tt)*) => {
        !$input_type.is_complex()
            && $crate::check_types!(@matches_data_type $input_type; $($selectors)*)
    };
}

/// Checks that a concrete [`DeviceMesh`](crate::DeviceMesh) and a [`Sharding`](crate::Sharding) refer to the same mesh
/// topology (i.e., computed via [`LogicalMesh::has_same_topology`](crate::LogicalMesh::has_same_topology)), so axis
/// types may differ. If the topologies differ, the macro returns a
/// [`ShardingError::MeshMismatch`](crate::ShardingError::MeshMismatch) converted into the enclosing function's error
/// type using [`Into::into`]. Use this macro in functions that return a [`Result`] whose error type can be constructed
/// from [`ShardingError`](crate::ShardingError).
///
/// # Parameters
///
///   - `$mesh`: Expression evaluating to a [`DeviceMesh`](crate::DeviceMesh) or a reference to one.
///   - `$sharding`: Expression evaluating to a [`Sharding`](crate::Sharding) or a reference to one.
#[macro_export]
macro_rules! check_sharding {
    // This branch compares the runtime mesh with the sharding's logical mesh and returns the canonical mismatch error.
    ($mesh:expr, $sharding:expr $(,)?) => {{
        let mesh = &$mesh;
        let sharding = &$sharding;
        if !mesh.logical_mesh().has_same_topology(sharding.mesh()) {
            return Err($crate::arrays::ShardingError::MeshMismatch {
                expected: mesh.logical_mesh().clone(),
                actual: sharding.mesh().clone(),
            }
            .into());
        }
    }};
}

/// Checks that [`ProgramBuilder`](crate::ProgramBuilder) handles refer to the same builder and returns a
/// [`ProgramError::MismatchedProgramBuilders`](crate::ProgramError::MismatchedProgramBuilders) if they do not.
///
/// # Parameters
///
///   - `$reference`: Expression evaluating to the reference [`ProgramBuilder`](crate::ProgramBuilder) handle.
///   - `$other`: Expression evaluating to a single [`ProgramBuilder`](crate::ProgramBuilder) handle, or bracketed
///     syntax `[$others]` where `$others` evaluates to an iterable of [`ProgramBuilder`](crate::ProgramBuilder)
///     handles.
#[macro_export]
macro_rules! check_builders {
    // This branch checks every builder handle yielded by a caller-provided collection.
    ($reference:expr, [$others:expr] $(,)?) => {{
        let reference = $reference;
        let mut result = ::std::result::Result::Ok(());
        for other in $others {
            if !::std::rc::Rc::ptr_eq(reference, other) {
                result = ::std::result::Result::Err($crate::ProgramError::MismatchedProgramBuilders);
                break;
            }
        }
        result
    }};

    // This branch checks one builder handle directly against the reference handle.
    ($reference:expr, $other:expr $(,)?) => {{
        let reference = $reference;
        let other = $other;
        if ::std::rc::Rc::ptr_eq(reference, other) {
            ::std::result::Result::Ok(())
        } else {
            ::std::result::Result::Err($crate::ProgramError::MismatchedProgramBuilders)
        }
    }};
}

/// Defines a nominal binary dimension arithmetic operation.
///
/// The generated operation stores the two declared input types and the name and bounds needed to infer one fresh
/// output identity. The resulting program atom owns that inferred identity; the operation does not duplicate it. The
/// generated type implements [`Operation`](crate::Operation),
/// [`ArithmeticDimensionOperation`](crate::ArithmeticDimensionOperation), [`Display`](std::fmt::Display),
/// identity renaming, capability-based interpretation, and partial evaluation.
///
/// The caller supplies the operation's public documentation and name, its value-level capability and semantic method,
/// a diagnostic output-name expression, and a bounds-transfer expression. This keeps operation structure and
/// interpretation centralized while leaving concrete value semantics in backend capability implementations.
/// Exactly one dispatch form is required: `provider = Type` implements [`OperationProvider`](crate::OperationProvider)
/// for an existing capability's marker, while `capability = { ... }` defines a dimension-specific capability through
/// [`define_arithmetic_dimension_capability!`]. Both forms use the supplied capability and function identifiers.
///
/// # Examples
///
/// ```rust,ignore
/// define_dimension_arithmetic_operation!(
///     /// Checked dimension-addition operation used by [`Add`].
///     DimensionAddOperation,
///     DIMENSION_ADD_OPERATION_NAME,
///     Add,
///     add,
///     output_name = |left: &DimensionType, right: &DimensionType| {
///         format!("{} + {}", left.variable(), right.variable())
///     },
///     infer_bounds = infer_add_bounds,
///     provider = AddOperation<DimensionType>,
/// );
/// ```
///
/// A dimension-specific capability supplies its trait and function documentation inline:
///
/// ```rust,ignore
/// define_dimension_arithmetic_operation!(
///     /// Dimension-minimum operation.
///     DimensionMinOperation,
///     DIMENSION_MIN_OPERATION_NAME,
///     DimensionMinimum,
///     dimension_minimum,
///     output_name = |left: &DimensionType, right: &DimensionType| {
///         format!("min({}, {})", left.variable(), right.variable())
///     },
///     infer_bounds = infer_min_bounds,
///     capability = {
///         /// Returns the smaller of two runtime dimensions.
///         trait;
///         /// Returns `min(self, right)`.
///         fn(right);
///     },
/// );
/// ```
///
/// # Parameters
///
///   - `$(#[$documentation])*`: Documentation attributes attached to the generated operation type.
///   - `$operation`: Identifier of the generated nominal operation type (e.g., `DimensionAddOperation`).
///   - `$name`: Identifier of an existing operation-name constant (e.g., `DIMENSION_ADD_OPERATION_NAME`).
///   - `$capability`: Value-level capability required by the generated
///     [`InterpretableOperation`](crate::InterpretableOperation) implementation (e.g., `Add`).
///   - `$method`: Semantic capability method used for interpretation (e.g., `add`).
///   - `$output_name`: Expression evaluating to a function or closure that accepts references to the left and right
///     [`DimensionType`](crate::DimensionType)s and returns the fresh result identity's diagnostic name.
///   - `$infer_bounds`: Expression evaluating to a function or closure that accepts references to the left and right
///     [`DimensionType`](crate::DimensionType)s and returns a `Result<(DimensionBounds, bool), DimensionError>`.
///     The Boolean reports whether their bounds leave a checked runtime failure possible.
///   - `$fold`: Optional expression accepting the actual left and right types and returning the single output's
///     [`OperationFoldOutput`](crate::OperationFoldOutput) replacement according to
///     [`Operation::fold`](crate::Operation::fold), or `None`. Omission disables local folding.
///   - `$provider`: Explicit marker type whose provider validates two inputs and constructs the generated operation.
///     This argument is mutually exclusive with `capability`.
///   - `capability`: Documentation attributes before `trait;` document the generated capability trait. Attributes
///     before `fn($argument);` document its binary function. `$argument` names the non-receiver input. This argument is
///     mutually exclusive with `provider`.
#[macro_export]
macro_rules! define_dimension_arithmetic_operation {
    // Defines an operation selected through an existing capability's explicit provider marker.
    (
        $(#[$documentation:meta])*
        $operation:ident, $name:ident,
        $capability:ident, $method:ident,
        output_name = $output_name:expr,
        infer_bounds = $infer_bounds:expr,
        $(fold = $fold:expr,)?
        provider = $provider:ty $(,)?
    ) => {
        $crate::define_dimension_arithmetic_operation!(
            @operation
            $(#[$documentation])*
            $operation, $name, $capability, $method,
            output_name = $output_name,
            infer_bounds = $infer_bounds,
            $(fold = $fold,)?
        );

        impl $crate::programs::OperationProvider<$crate::arrays::DimensionType> for $provider {
            type Operation = $operation;

            #[inline]
            fn provide(
                _request: (),
                input_types: &[&$crate::arrays::DimensionType],
            ) -> Result<Self::Operation, $crate::programs::ProgramError> {
                $crate::check_count!("input", input_types, 2, ProgramError);
                Ok($operation::new(input_types[0], input_types[1])?)
            }
        }
    };

    // Defines an operation together with a dimension-specific capability and its documented binary function.
    (
        $(#[$documentation:meta])*
        $operation:ident, $name:ident,
        $capability:ident, $method:ident,
        output_name = $output_name:expr,
        infer_bounds = $infer_bounds:expr,
        $(fold = $fold:expr,)?
        capability = {
            $(#[$capability_documentation:meta])+
            trait;
            $(#[$method_documentation:meta])+
            fn($argument:ident);
        } $(,)?
    ) => {
        $crate::define_dimension_arithmetic_operation!(
            @operation
            $(#[$documentation])*
            $operation, $name, $capability, $method,
            output_name = $output_name,
            infer_bounds = $infer_bounds,
            $(fold = $fold,)?
        );

        $crate::define_arithmetic_dimension_capability!(
            $(#[$capability_documentation])*
            $capability,
            $(#[$method_documentation])*
            $method($argument),
            $operation,
        );
    };

    // Generates the operation payload and shared implementations for both public dispatch forms.
    (
        @operation
        $(#[$documentation:meta])*
        $operation:ident, $name:ident,
        $capability:ident, $method:ident,
        output_name = $output_name:expr,
        infer_bounds = $infer_bounds:expr
        $(, fold = $fold:expr)? $(,)?
    ) => {
        $(#[$documentation])*
        #[derive(Clone, Debug, PartialEq, Eq, Hash, ryft_macros::Parameter)]
        pub struct $operation {
            /// Shared input contract and output inference metadata for this arithmetic dimension operation.
            metadata: $crate::operations::dimensions::ArithmeticDimensionOperationMetadata,
        }

        impl $operation {
            #[doc = ::std::concat!("Creates a new [`", ::std::stringify!($operation), "`].")]
            pub fn new(
                left: &$crate::arrays::DimensionType,
                right: &$crate::arrays::DimensionType,
            ) -> Result<Self, $crate::arrays::DimensionError> {
                let output_name = ($output_name)(left, right);
                let (output_bounds, requires_runtime_assertion) = ($infer_bounds)(left, right)?;
                Ok(Self {
                    metadata: $crate::operations::dimensions::ArithmeticDimensionOperationMetadata::new(
                        left,
                        right,
                        output_name,
                        output_bounds,
                        requires_runtime_assertion,
                    ),
                })
            }

            /// Returns the expected left input [`DimensionType`](crate::DimensionType).
            #[inline]
            pub fn left_type(&self) -> &$crate::arrays::DimensionType {
                self.metadata.left_type()
            }

            /// Returns the expected right input [`DimensionType`](crate::DimensionType).
            #[inline]
            pub fn right_type(&self) -> &$crate::arrays::DimensionType {
                self.metadata.right_type()
            }

            /// Returns the diagnostic name used for a freshly inferred output variable.
            #[inline]
            pub fn output_name(&self) -> &str {
                self.metadata.output_name()
            }

            /// Returns the output bounds computed from the declared input types at construction.
            /// Output inference recomputes these bounds when the actual inputs have narrower bounds.
            #[inline]
            pub fn output_bounds(&self) -> $crate::arrays::DimensionBounds {
                self.metadata.output_bounds()
            }
        }

        impl ::std::fmt::Display for $operation {
            #[inline]
            fn fmt(&self, formatter: &mut ::std::fmt::Formatter<'_>) -> ::std::fmt::Result {
                <$operation as $crate::programs::operations::Operation>::render(
                    self,
                    formatter,
                    0,
                )
            }
        }

        impl $crate::programs::operations::Operation for $operation {
            type Type = $crate::arrays::DimensionType;

            #[inline]
            fn name(&self) -> &'static str {
                $name
            }

            #[inline]
            fn infer_output_types(
                &self,
                input_types: &[$crate::arrays::DimensionType],
                region_interfaces: &[$crate::programs::regions::RegionInterface<$crate::arrays::DimensionType>],
            ) -> Result<Vec<$crate::arrays::DimensionType>, $crate::programs::types::TypeError> {
                $crate::check_count!("region", region_interfaces, 0, TypeError);
                $crate::operations::dimensions::ArithmeticDimensionOperation::infer_output_types(self, input_types)
            }

            #[inline]
            fn fold(
                &self,
                input_types: &[$crate::arrays::DimensionType],
                region_interfaces: &[$crate::programs::regions::RegionInterface<$crate::arrays::DimensionType>],
            ) -> Result<Option<Vec<$crate::programs::operations::OperationFoldOutput>>, $crate::programs::types::TypeError>
            {
                $crate::check_count!("input", input_types, 2, TypeError);
                $crate::check_count!("region", region_interfaces, 0, TypeError);

                // Arithmetic dimension operations have one output, so a rule selects one replacement.
                Ok(None$(.or_else(|| ($fold)(&input_types[0], &input_types[1]).map(|output| vec![output])))?)
            }

            #[inline]
            fn effects(&self) -> ::std::borrow::Cow<'_, $crate::programs::effects::Effects> {
                if self.metadata.requires_runtime_assertion() {
                    ::std::borrow::Cow::Owned($crate::programs::effects::Effects::explicit(
                        $crate::programs::effects::EffectClasses::single(
                            $crate::programs::effects::EffectClass::OrderedAssertion,
                        ),
                    ))
                } else {
                    ::std::borrow::Cow::Borrowed($crate::programs::effects::Effects::empty())
                }
            }

            #[inline]
            fn rename_type_identities(
                &self,
                renaming: &$crate::programs::identities::TypeIdentityRenaming<$crate::arrays::DimensionVariable>,
            ) -> Result<Self, $crate::programs::types::TypeError> {
                Ok(Self { metadata: self.metadata.rename_type_identities(renaming)? })
            }

            #[inline]
            fn render(
                &self,
                formatter: &mut ::std::fmt::Formatter<'_>,
                indentation: usize,
            ) -> ::std::fmt::Result {
                // The output name and bounds are recoverable from the instruction's rendered output atom type, and each
                // declared input type is pinned by the input atom type that must refine it, so the only payload field
                // this rendering must carry is the runtime assertion classification, which is invisible to the types
                // and decides this operation's effects. It is elided when it is `false`.
                let operation =
                    $crate::programs::operations::OperationFormatter::new(formatter, indentation, $name)?;
                if !self.metadata.requires_runtime_assertion() {
                    return Ok(());
                }
                operation.bracketed(|operation| operation.field("requires_runtime_assertion", true))
            }
        }

        impl $crate::operations::dimensions::ArithmeticDimensionOperation for $operation {
            #[inline]
            fn left_type(&self) -> &$crate::arrays::DimensionType {
                $operation::left_type(self)
            }

            #[inline]
            fn right_type(&self) -> &$crate::arrays::DimensionType {
                $operation::right_type(self)
            }

            #[inline]
            fn output_name(&self) -> &str {
                $operation::output_name(self)
            }

            #[inline]
            fn output_bounds(&self) -> $crate::arrays::DimensionBounds {
                $operation::output_bounds(self)
            }

            #[inline]
            fn infer_output_bounds(
                &self,
                left: &$crate::arrays::DimensionType,
                right: &$crate::arrays::DimensionType,
            ) -> Result<$crate::arrays::DimensionBounds, $crate::arrays::DimensionError> {
                let bounds: Result<_, $crate::arrays::DimensionError> = ($infer_bounds)(left, right);
                Ok(bounds?.0)
            }
        }

        impl<__C: $crate::contexts::Domain<Type = $crate::arrays::DimensionType>>
            $crate::interpretation::InterpretableOperation<__C> for $operation
        where
            __C::Value: $capability,
        {
            #[inline]
            fn interpret<__D: $crate::interpretation::InterpretationDriver<__C>>(
                &self,
                _context: &__C,
                _driver: &__D,
                inputs: &[__C::Value],
            ) -> Result<Vec<__C::Value>, $crate::programs::ProgramError> {
                $crate::check_count!("input", inputs, 2, ProgramError);

                // The value-level capability validates the observed extents first, so that eager diagnostics report
                // them rather than a proof from the inputs' exact bounds.
                let output = inputs[0].$method(&inputs[1])?;

                $crate::programs::operations::Operation::infer_output_types(
                    self,
                    &[
                        $crate::programs::types::Typed::r#type(&inputs[0]).into_owned(),
                        $crate::programs::types::Typed::r#type(&inputs[1]).into_owned(),
                    ],
                    &[],
                )?;

                Ok(vec![output])
            }
        }

        impl<
            __C: $crate::contexts::Context<
                Type = $crate::arrays::DimensionType,
                Operation: ::std::convert::From<Self>,
            >,
        > $crate::partial::PartiallyEvaluatableOperation<__C> for $operation
        {
        }
    };
}

/// Defines a value-level capability for a binary dimension arithmetic operation.
///
/// The generated trait is a universe-parameterized [`Capability`](crate::Capability) that exposes one semantic binary
/// method. Its blanket implementation for values of the [`DimensionType`](crate::DimensionType) universe constructs and
/// binds the corresponding operation through the value's domain. Concrete eager values provide backend-owned
/// implementations.
///
/// # Examples
///
/// ```rust,ignore
/// define_arithmetic_dimension_capability!(
///     /// Returns the maximum of two first-class runtime dimensions.
///     DimensionMaximum,
///     /// Returns the maximum of `self` and `other`.
///     dimension_maximum(other),
///     DimensionMaxOperation,
/// );
/// ```
///
/// # Parameters
///
///   - `$(#[$capability_documentation])*`: Documentation attributes attached to the generated capability trait.
///   - `$capability`: Identifier of the generated value-level capability trait (e.g., `DimensionMaximum`).
///   - `$(#[$method_documentation])*`: Documentation attributes attached to the generated capability method.
///   - `$method`: Identifier of the generated binary capability method (e.g., `dimension_maximum`).
///   - `$argument`: Name of the capability method's non-receiver argument (e.g., `other`).
///   - `$operation`: Dimension-arithmetic operation constructed and bound by the generated implementation (e.g.,
///     `DimensionMaxOperation`).
#[macro_export]
macro_rules! define_arithmetic_dimension_capability {
    // Defines a binary capability that binds its validated operation through the value's domain.
    (
        $(#[$capability_documentation:meta])*
        $capability:ident,
        $(#[$method_documentation:meta])+
        $method:ident($argument:ident),
        $operation:ident $(,)?
    ) => {
        $(#[$capability_documentation])*
        #[doc = ""]
        #[doc = "The universe parameter `T` defaults to the [`Capability`](crate::Capability) universe"]
        #[doc = "of the implementor, so that first-class dimension values implement this capability for"]
        #[doc = "[`DimensionType`](crate::DimensionType)."]
        #[::ryft_macros::capability]
        pub trait $capability<T = <Self as $crate::operations::Capability>::Universe>:
            $crate::operations::Capability + Sized
        {
            $(#[$method_documentation])*
            fn $method(&self, $argument: &Self) -> Result<Self, $crate::programs::ProgramError>;
        }

        impl<__V: $crate::programs::values::Value<Type = $crate::arrays::DimensionType>>
            $capability<$crate::arrays::DimensionType> for __V
        where
            __V: $crate::programs::values::Value<Dispatch = $crate::programs::values::ValueDomainDispatch>,
            __V::Domain: $crate::contexts::Context<Type = $crate::arrays::DimensionType>,
            <__V::Domain as $crate::contexts::Domain>::Operation: ::std::convert::From<$operation>,
        {
            #[inline]
            fn $method(&self, $argument: &Self) -> Result<Self, $crate::programs::ProgramError> {
                let left_type = $crate::programs::types::Typed::r#type(self);
                let right_type = $crate::programs::types::Typed::r#type($argument);
                let operation = $operation::new(left_type.as_ref(), right_type.as_ref())?;
                Ok($crate::contexts::Context::bind(
                    &$crate::programs::values::Value::domain(self),
                    operation,
                    Vec::new(),
                    &[self.clone(), $argument.clone()],
                )?
                .remove(0))
            }
        }
    };
}

/// Defines the structural implementations shared by elementwise operations. The generated base includes a zero-sized
/// operation marker parameterized by its [`Type`](crate::Type) universe, its [`Display`](std::fmt::Display),
/// [`Operation`](crate::Operation), [`ElementwiseOperation`](crate::ElementwiseOperation),
/// [`InterpretableOperation`](crate::InterpretableOperation), and
/// [`PartiallyEvaluatableOperation`](crate::PartiallyEvaluatableOperation) implementations.
///
/// # Examples
///
/// An ordinary unary operation declares its type constraints and uses the default type-preserving inference:
///
/// ```rust,ignore
/// define_elementwise_operation!(
///     @unary
///     /// Elementwise sine operation.
///     SinOperation, SIN_OPERATION_NAME,
///     Sin, sin,
///     check_data_types = [@float],
///     check_array_types = [@no_unreduced],
/// );
/// ```
///
/// An operation whose result element type differs from its input can provide a data type inference closure. The
/// generated array inference broadcasts the array structure and applies that same closure to its element data types.
/// Named functions remain supported because function paths are expressions. Operations with genuinely custom array
/// metadata semantics can additionally provide `infer_array_types`:
///
/// ```rust,ignore
/// define_elementwise_operation!(
///     @unary
///     /// Elementwise absolute-value operation.
///     AbsOperation, ABS_OPERATION_NAME,
///     Abs, abs,
///     infer_data_types = |input_types: &[DataType]| {
///         Ok(vec![match input_types[0] {
///             DataType::C64 => DataType::F32,
///             DataType::C128 => DataType::F64,
///             input_type => input_type,
///         }])
///     },
///     check_array_types = [@no_unreduced],
/// );
/// ```
///
/// # Parameters
///
///   - `@unary` / `@binary`: Selects the operation arity.
///   - `@accuracy`: Optional flag after `@unary` that gives the operation a result [`Accuracy`](crate::Accuracy) field,
///     with `new` (default accuracy), `with_accuracy`, and `accuracy` functions. The default accuracy renders as the
///     bare operation name, while every other accuracy renders as a bracketed `accuracy` field
///     (e.g., `sin [accuracy=highest]`).
///   - `@rounding_method`: Optional flag after `@unary` that gives the operation a
///     [`RoundingMethod`](crate::RoundingMethod) field, with `with_rounding_method` and `rounding_method` functions.
///     Only non-default methods render a field.
///   - `$(#[$documentation])*`: Documentation attributes attached to the generated operation struct.
///   - `$operation`: Identifier of the generated type-parameterized operation marker (e.g., `SinOperation`).
///   - `$name`: Identifier of an existing operation-name constant (e.g., `SIN_OPERATION_NAME`).
///   - `$capability`: Identifier of the value-level capability trait bound by the generated
///     [`InterpretableOperation`](crate::InterpretableOperation) implementation (e.g., `Sin`).
///   - `$method`: Identifier of the capability trait method used for interpretation (e.g., `sin`). With
///     `@accuracy` or `@rounding_method`, it names the function that receives the attribute (e.g., `sin_with_accuracy`).
///   - `infer_data_types`: Optional callable expression with signature `Fn(&[DataType]) -> Result<Vec<DataType>,
///     TypeError>`. It receives the operation's validated input data types and returns its single output data type.
///     Both closures and function paths are accepted. When omitted, unary operations preserve their input data type
///     and binary operations use ordinary data type broadcasting.
///   - `infer_array_types`: Optional callable expression with signature `Fn(&[ArrayType]) -> Result<Vec<ArrayType>,
///     TypeError>`. It receives the validated input array types and returns the single output array type. Both closures
///     and function paths are accepted. When omitted, the macro broadcasts the input array structure and applies
///     `infer_data_types` to the input element data types.
///   - `check_data_types = [@selector ..., ...]`: Optional ordered list of [`check_types!`] data type contracts applied
///     to scalar input types and array element types before type inference. Space-separated selectors compose one
///     contract, while commas separate independently checked contracts.
///   - `check_array_types = [@selector, ...]`: Optional ordered list of [`check_types!`] selectors applied to array
///     input types before array broadcasting.
#[macro_export]
macro_rules! define_elementwise_operation {
    // This public branch defines a unary elementwise operation and its shared interpretation and inference machinery.
    // With an attribute, `$method` names the capability function that receives it.
    (
        @unary $(@$flag:ident)?
        $(#[$documentation:meta])*
        $operation:ident, $name:ident,
        $capability:ident, $method:ident
        $(, infer_data_types = $infer_data_types:expr)?
        $(, infer_array_types = $infer_array_types:expr)?
        $(, check_data_types = [$($(@$data_type_check:ident)+),* $(,)?])?
        $(, check_array_types = [$(@$array_type_check:ident),* $(,)?])? $(,)?
    ) => {
        $crate::define_elementwise_operation!(@unary_marker [$($flag)?] [$(#[$documentation])*] $operation, $name);

        impl $crate::Operation for $operation<$crate::arrays::DataType> {
            type Type = $crate::arrays::DataType;

            #[inline]
            fn name(&self) -> &'static str {
                $name
            }

            #[inline]
            fn infer_output_types(
                &self,
                input_types: &[$crate::arrays::DataType],
                _region_interfaces: &[$crate::RegionInterface<$crate::arrays::DataType>],
            ) -> Result<Vec<$crate::arrays::DataType>, $crate::TypeError> {
                $crate::check_count!("input", input_types, 1, TypeError);
                $($($crate::check_types!($(@$data_type_check)+, $name, input_types);)*)?
                let output_types: Result<Vec<$crate::arrays::DataType>, $crate::TypeError> =
                    $crate::define_elementwise_operation!(@infer_data_types [$($infer_data_types)?] @unary input_types);
                let output_types = output_types?;
                $crate::check_count!("output", output_types, 1, TypeError);
                Ok(output_types)
            }

            $crate::define_elementwise_operation!(@unary_render [$($flag)?] $name);
        }

        impl $crate::Operation for $operation<$crate::arrays::ArrayType> {
            type Type = $crate::arrays::ArrayType;

            #[inline]
            fn name(&self) -> &'static str {
                $name
            }

            #[inline]
            fn infer_output_types(
                &self,
                input_types: &[$crate::arrays::ArrayType],
                _region_interfaces: &[$crate::RegionInterface<$crate::arrays::ArrayType>],
            ) -> Result<Vec<$crate::arrays::ArrayType>, $crate::TypeError> {
                $crate::ElementwiseOperation::infer_output_types(self, input_types)
            }

            $crate::define_elementwise_operation!(@unary_render [$($flag)?] $name);
        }

        impl $crate::ElementwiseOperation for $operation<$crate::arrays::ArrayType> {
            #[inline]
            fn input_count(&self) -> usize {
                1
            }

            #[inline]
            fn infer_output_types(
                &self,
                input_types: &[$crate::arrays::ArrayType],
            ) -> Result<Vec<$crate::arrays::ArrayType>, $crate::TypeError> {
                $crate::check_count!("input", input_types, 1, TypeError);
                $($($crate::check_types!($(@$data_type_check)+, $name, &[input_types[0].data_type()]);)*)?
                $($($crate::check_types!(@$array_type_check, $name, input_types);)*)?
                let output_types: Result<Vec<$crate::arrays::ArrayType>, $crate::TypeError> =
                    $crate::define_elementwise_operation!(
                        @infer_array_types [$($infer_array_types)?] [$($infer_data_types)?] @unary self,
                        input_types,
                    );
                let output_types = output_types?;
                $crate::check_count!("output", output_types, 1, TypeError);
                Ok(output_types)
            }
        }

        impl<__C: $crate::Domain> $crate::InterpretableOperation<__C>
            for $operation<__C::Type>
        where
            __C::Value: $capability,
            $operation<__C::Type>: $crate::Operation<Type = __C::Type>,
        {
            #[inline]
            fn interpret<__D: $crate::InterpretationDriver<__C>>(
                &self,
                _context: &__C,
                _driver: &__D,
                inputs: &[__C::Value],
            ) -> Result<Vec<__C::Value>, $crate::ProgramError> {
                $crate::check_count!("input", inputs, 1, ProgramError);
                Ok(vec![$crate::define_elementwise_operation!(@unary_interpret [$($flag)?] self, inputs[0], $method)?])
            }
        }

        impl<__C: $crate::Context> $crate::PartiallyEvaluatableOperation<__C> for $operation<__C::Type>
        where
            $operation<__C::Type>: $crate::Operation<Type = __C::Type>,
            __C::Operation: ::std::convert::From<$operation<__C::Type>>,
        {
        }
    };

    // This public branch defines the corresponding binary elementwise operation machinery.
    (
        @binary
        $(#[$documentation:meta])*
        $operation:ident, $name:ident,
        $capability:ident, $method:ident
        $(, infer_data_types = $infer_data_types:expr)?
        $(, infer_array_types = $infer_array_types:expr)?
        $(, check_data_types = [$($(@$data_type_selector:ident)+),* $(,)?])?
        $(, check_array_types = [$(@$array_type_check:ident),* $(,)?])? $(,)?
    ) => {
        $crate::define_elementwise_operation!(@marker [$(#[$documentation])*] $operation, $name);

        impl $crate::Operation for $operation<$crate::arrays::DataType> {
            type Type = $crate::arrays::DataType;

            #[inline]
            fn name(&self) -> &'static str {
                $name
            }

            #[inline]
            fn infer_output_types(
                &self,
                input_types: &[$crate::arrays::DataType],
                _region_interfaces: &[$crate::RegionInterface<$crate::arrays::DataType>],
            ) -> Result<Vec<$crate::arrays::DataType>, $crate::TypeError> {
                $crate::check_count!("input", input_types, 2, TypeError);
                $($($crate::check_types!($(@$data_type_selector)+, $name, input_types);)*)?
                let output_types: Result<Vec<$crate::arrays::DataType>, $crate::TypeError> =
                    $crate::define_elementwise_operation!(
                        @infer_data_types [$($infer_data_types)?] @binary input_types,
                        $name,
                    );
                let output_types = output_types?;
                $crate::check_count!("output", output_types, 1, TypeError);
                Ok(output_types)
            }
        }

        impl $crate::Operation for $operation<$crate::arrays::ArrayType> {
            type Type = $crate::arrays::ArrayType;

            #[inline]
            fn name(&self) -> &'static str {
                $name
            }

            #[inline]
            fn infer_output_types(
                &self,
                input_types: &[$crate::arrays::ArrayType],
                _region_interfaces: &[$crate::RegionInterface<$crate::arrays::ArrayType>],
            ) -> Result<Vec<$crate::arrays::ArrayType>, $crate::TypeError> {
                $crate::ElementwiseOperation::infer_output_types(self, input_types)
            }
        }

        impl $crate::ElementwiseOperation for $operation<$crate::arrays::ArrayType> {
            #[inline]
            fn input_count(&self) -> usize {
                2
            }

            #[inline]
            fn infer_output_types(
                &self,
                input_types: &[$crate::arrays::ArrayType],
            ) -> Result<Vec<$crate::arrays::ArrayType>, $crate::TypeError> {
                $crate::check_count!("input", input_types, 2, TypeError);
                $($($crate::check_types!(
                    $(@$data_type_selector)+,
                    $name,
                    &[input_types[0].data_type(), input_types[1].data_type()],
                );)*)?
                $($($crate::check_types!(@$array_type_check, $name, input_types);)*)?
                let output_types: Result<Vec<$crate::arrays::ArrayType>, $crate::TypeError> =
                    $crate::define_elementwise_operation!(
                        @infer_array_types [$($infer_array_types)?] [$($infer_data_types)?] @binary self,
                        input_types,
                        $name,
                    );
                let output_types = output_types?;
                $crate::check_count!("output", output_types, 1, TypeError);
                Ok(output_types)
            }
        }

        impl<__C: $crate::Domain> $crate::InterpretableOperation<__C>
            for $operation<__C::Type>
        where
            __C::Value: $capability,
            $operation<__C::Type>: $crate::Operation<Type = __C::Type>,
        {
            #[inline]
            fn interpret<__D: $crate::InterpretationDriver<__C>>(
                &self,
                _context: &__C,
                _driver: &__D,
                inputs: &[__C::Value],
            ) -> Result<Vec<__C::Value>, $crate::ProgramError> {
                $crate::check_count!("input", inputs, 2, ProgramError);
                Ok(vec![inputs[0].$method(&inputs[1])?])
            }
        }

        impl<__C: $crate::Context> $crate::PartiallyEvaluatableOperation<__C> for $operation<__C::Type>
        where
            $operation<__C::Type>: $crate::Operation<Type = __C::Type>,
            __C::Operation: ::std::convert::From<$operation<__C::Type>>,
        {
        }
    };

    // This internal branch selects the zero-sized marker for a unary operation without an accuracy attribute.
    (@unary_marker [] [$($documentation:tt)*] $operation:ident, $name:ident) => {
        $crate::define_elementwise_operation!(@marker [$($documentation)*] $operation, $name);
    };

    // Select the type, default variant, and builder for each unary attribute.
    (@unary_marker [accuracy] [$($documentation:tt)*] $operation:ident, $name:ident) => {
        $crate::define_elementwise_operation!(@attribute_marker [$($documentation)*] $operation, $name,
            accuracy: Accuracy::Default, with_accuracy);
    };

    (@unary_marker [rounding_method] [$($documentation:tt)*] $operation:ident, $name:ident) => {
        $crate::define_elementwise_operation!(@attribute_marker [$($documentation)*] $operation, $name,
            rounding_method: RoundingMethod::ToNearestEven, with_rounding_method);
    };

    // The default attribute keeps its bare rendering. A non-default attribute must appear in the program text
    // because program renderings also key compilation caches.
    (@attribute_marker [$($documentation:tt)*] $operation:ident, $name:ident,
        $attribute:ident: $attribute_type:ident::$default:ident, $with_attribute:ident) => {
        $($documentation)*
        #[derive(Clone, PartialEq, Eq, Hash, ::serde::Serialize, ::serde::Deserialize)]
        #[serde(transparent, bound = "")]
        pub struct $operation<__T: $crate::Type> {
            #[doc = ::std::concat!("The [`", ::std::stringify!($attribute_type), "`] selected for this operation.")]
            $attribute: $crate::operations::$attribute_type,

            /// [`PhantomData`](::std::marker::PhantomData) marker tying this operation to its type universe.
            #[serde(skip)]
            marker: ::std::marker::PhantomData<fn() -> __T>,
        }

        impl<__T: $crate::Type> $operation<__T> {
            #[doc = ::std::concat!("Creates a new [`", ::std::stringify!($operation), "`] with the default [`",
                ::std::stringify!($attribute_type), "`].")]
            pub const fn new() -> Self {
                Self { $attribute: $crate::operations::$attribute_type::$default, marker: ::std::marker::PhantomData }
            }

            #[doc = ::std::concat!("Returns this [`", ::std::stringify!($operation), "`] with the provided [`",
                ::std::stringify!($attribute_type), "`].")]
            pub const fn $with_attribute(self, $attribute: $crate::operations::$attribute_type) -> Self {
                Self { $attribute, marker: ::std::marker::PhantomData }
            }

            #[doc = ::std::concat!("Returns the [`", ::std::stringify!($attribute_type), "`] of this [`",
                ::std::stringify!($operation), "`].")]
            #[inline]
            pub fn $attribute(&self) -> $crate::operations::$attribute_type {
                self.$attribute
            }
        }

        impl<__T: $crate::Type> ::std::default::Default for $operation<__T> {
            #[inline]
            fn default() -> Self {
                Self::new()
            }
        }

        impl<__T: $crate::Type> ::std::fmt::Debug for $operation<__T> {
            fn fmt(&self, formatter: &mut ::std::fmt::Formatter<'_>) -> ::std::fmt::Result {
                if self.$attribute == $crate::operations::$attribute_type::$default {
                    formatter.write_str(::std::stringify!($operation))
                } else {
                    formatter.debug_struct(::std::stringify!($operation))
                        .field(::std::stringify!($attribute), &self.$attribute).finish()
                }
            }
        }

        impl<__T: $crate::Type> ::std::fmt::Display for $operation<__T> {
            fn fmt(&self, formatter: &mut ::std::fmt::Formatter<'_>) -> ::std::fmt::Result {
                formatter.write_str($name)?;
                if self.$attribute != $crate::operations::$attribute_type::$default {
                    ::std::write!(formatter, " [{}={}]", ::std::stringify!($attribute), self.$attribute)?;
                }
                Ok(())
            }
        }
    };

    // A stateless unary operation uses the default rendering and a receiver-only capability.
    (@unary_render [] $name:ident) => {};

    (@unary_interpret [] $operation:ident, $input:expr, $method:ident) => {
        $input.$method()
    };

    // Forward the attribute to the capability and render its non-default value as a bracketed field.
    (@unary_render [$attribute:ident] $name:ident) => {
        fn render(&self, formatter: &mut ::std::fmt::Formatter<'_>, indentation: usize) -> ::std::fmt::Result {
            let operation = $crate::programs::operations::OperationFormatter::new(formatter, indentation, $name)?;
            if self.$attribute == ::std::default::Default::default() {
                return Ok(());
            }
            operation.bracketed(|operation| operation.field(::std::stringify!($attribute), self.$attribute))
        }
    };

    (@unary_interpret [$attribute:ident] $operation:ident, $input:expr, $method:ident) => {
        $input.$method($operation.$attribute())
    };

    // This internal branch defines the zero-sized, type-indexed marker shared by both public operation arities.
    (@marker [$($documentation:tt)*] $operation:ident, $name:ident) => {
        $($documentation)*
        #[derive(Clone, PartialEq, Eq, Hash)]
        pub struct $operation<__T: $crate::Type>(::std::marker::PhantomData<fn() -> __T>);

        impl<__T: $crate::Type> $operation<__T> {
            #[doc = ::std::concat!("Creates a new [`", ::std::stringify!($operation), "`].")]
            pub const fn new() -> Self {
                Self(::std::marker::PhantomData)
            }
        }

        impl<__T: $crate::Type> ::std::default::Default for $operation<__T> {
            #[inline]
            fn default() -> Self {
                Self::new()
            }
        }

        impl<__T: $crate::Type> ::std::fmt::Debug for $operation<__T> {
            #[inline]
            fn fmt(&self, formatter: &mut ::std::fmt::Formatter<'_>) -> ::std::fmt::Result {
                formatter.write_str(::std::stringify!($operation))
            }
        }

        impl<__T: $crate::Type> ::std::fmt::Display for $operation<__T> {
            #[inline]
            fn fmt(&self, formatter: &mut ::std::fmt::Formatter<'_>) -> ::std::fmt::Result {
                formatter.write_str($name)
            }
        }
    };

    // This internal branch invokes caller-provided data type inference for either operation arity.
    (@infer_data_types [$infer_data_types:expr] @$arity:ident $input_types:expr $(, $name:ident)? $(,)?) => {
        ($infer_data_types)($input_types)
    };

    // This internal branch supplies the default type-preserving inference for unary operations.
    (@infer_data_types [] @unary $input_types:expr $(,)?) => {
        Ok::<Vec<$crate::arrays::DataType>, $crate::TypeError>(vec![$input_types[0]])
    };

    // This internal branch supplies the default broadcasting inference for binary data types.
    (@infer_data_types [] @binary $input_types:expr, $name:ident $(,)?) => {
        $crate::arrays::Broadcastable::broadcast(&$input_types[0], &$input_types[1])
            .map(|output| vec![output])
            .map_err(|error| {
                $crate::TypeError::invalid(format!("`{}` input types are not broadcast-compatible; {}", $name, error))
            })
    };

    // This internal branch invokes caller-provided array type inference instead of structural lifting.
    (
        @infer_array_types [$infer_array_types:expr] [$($infer_data_types:expr)?] @$arity:ident
        $operation:expr, $input_types:expr $(, $name:ident)? $(,)?
    ) => {
        ($infer_array_types)($input_types)
    };

    // This internal branch prepares unary element data types for the default array-structure lifting path.
    (
        @infer_array_types [] [$($infer_data_types:expr)?] @unary
        $operation:expr, $input_types:expr $(,)?
    ) => {{
        let input_data_types = [$input_types[0].data_type()];
        $crate::define_elementwise_operation!(
            @infer_default_array_types [$($infer_data_types)?] @unary
            $operation, $input_types, input_data_types.as_slice()
        )
    }};

    // This internal branch prepares both binary element data types for the default array-structure lifting path.
    (
        @infer_array_types [] [$($infer_data_types:expr)?] @binary
        $operation:expr, $input_types:expr, $name:ident $(,)?
    ) => {{
        let input_data_types = [$input_types[0].data_type(), $input_types[1].data_type()];
        $crate::define_elementwise_operation!(
            @infer_default_array_types [$($infer_data_types)?] @binary
            $operation, $input_types, input_data_types.as_slice(), $name
        )
    }};

    // This internal branch combines inferred element types with the operation's broadcast output structure.
    (
        @infer_default_array_types [$($infer_data_types:expr)?] @$arity:ident
        $operation:expr, $input_types:expr, $input_data_types:expr $(, $name:ident)?
    ) => {{
        let output_data_types: Result<Vec<$crate::arrays::DataType>, $crate::TypeError> =
            $crate::define_elementwise_operation!(
            @infer_data_types [$($infer_data_types)?] @$arity $input_data_types $(, $name)?
        );
        let output_data_types = output_data_types?;
        $crate::check_count!("output", output_data_types, 1, TypeError);
        let output_type = $crate::ElementwiseOperation::infer_elementwise_broadcast_type($operation, $input_types)?
            .with_data_type(output_data_types[0]);
        Ok::<Vec<$crate::arrays::ArrayType>, $crate::TypeError>(vec![output_type])
    }};
}

/// Defines a value-level capability trait paired with an elementwise operation and its domain-binding implementation.
/// The generated trait is parameterized by its universe (i.e., `$capability<T = <Self as Capability>::Universe>`; refer
/// to the documentation of [`Capability`](crate::Capability) for more information on that), its generic implementation
/// covers every [`ValueDomainDispatch`](crate::ValueDomainDispatch) value whose domain can bind the operation for that
/// value's own universe, and array IR values implement it through their array members (refer to the `#[capability]`
/// attribute documented on [`Capability`](crate::Capability)), or by member kind for binary capabilities that name a
/// dimension capability function (refer to the `dimension` parameter below). [`Parameterwise`](crate::Parameterwise)
/// structures implement it parameter-by-parameter (i.e., by zipping the parameters of both inputs for binary
/// capabilities).
///
/// # Examples
///
/// Unary capabilities document their receiver-only method directly:
///
/// ```rust,ignore
/// define_elementwise_capability!(
///     @unary
///     /// Value-level sine capability.
///     Sin,
///     /// Computes the elementwise sine of this value.
///     sin,
///     SinOperation,
/// );
/// ```
///
/// Binary capabilities must name their non-receiver argument. That name is used in both the generated trait method and
/// its blanket implementation, allowing operation-specific terminology such as the `x` coordinate of `atan2(y, x)`:
///
/// ```rust,ignore
/// define_elementwise_capability!(
///     @binary
///     /// Value-level two-argument arc-tangent capability.
///     Atan2,
///     /// Computes `atan2(self, x)`, with `self` representing the `y` coordinate.
///     atan2(x),
///     Atan2Operation,
/// );
/// ```
///
/// # Parameters
///
///   - `@unary` / `@binary`: Selects whether the capability consumes only `self` or also one named argument.
///   - `@accuracy`: Optional flag after `@unary` for operations defined with the matching `@accuracy` flag of
///     [`define_elementwise_operation!`]. The capability then declares a required function that receives a result
///     [`Accuracy`](crate::Accuracy), and `$method` becomes a provided function that requests the default accuracy.
///     Context-carrying values bind the operation with the requested accuracy directly rather than through an
///     [`OperationProvider`](crate::OperationProvider).
///   - `$(#[$capability_documentation])*`: Documentation attributes attached to the generated capability trait.
///   - `$capability`: Identifier of the generated value-level capability trait (e.g., `Sin`).
///   - `$(#[$method_documentation])*`: Documentation attributes attached to the generated capability method.
///   - `$method`: Identifier of the generated capability method (e.g., `sin`).
///   - `$(#[$accuracy_method_documentation])*` and `$accuracy_method`: With `@accuracy`, the documentation and name
///     of the capability function that receives the result accuracy (e.g., `sin_with_accuracy`).
///   - `$argument`: Required name for the binary capability's non-receiver argument (e.g., `x` in `atan2(x)`).
///   - `$operation`: Stateless operation marker (e.g., `SinOperation`) whose
///     [`OperationProvider`](crate::OperationProvider) implementation selects and constructs the concrete operation
///     staged for each value type family. The provider receives `()` because this capability has no operation-specific
///     configuration. Stateless operations provide themselves through the blanket implementation, while type families
///     whose operations carry type-derived metadata (e.g., checked dimension arithmetic) override the provider for the
///     marker.
///   - `dimension = $dimension_capability::$dimension_method`: Optional dimension capability function
///     of a `@binary` capability that also has a first-class dimension operation (e.g., `dimension = Mul::mul`
///     or `dimension = DimensionMinimum::dimension_minimum`). Array IR values implement the capability by member kind
///     instead of through their array members alone. Two first-class dimensions use this function of their dimension
///     members, and every other pair of inputs uses the capability of its array members. An array IR value therefore
///     implements the capability only when it projects onto both [`ArrayType`](crate::ArrayType) and
///     [`DimensionType`](crate::DimensionType) (refer to [`ValueProjection`](crate::ValueProjection)), its
///     array member implements the capability, and its dimension member implements `$dimension_capability`.
#[macro_export]
macro_rules! define_elementwise_capability {
    // This branch defines a unary capability whose operation carries a result accuracy. The accuracy-free function
    // requests the default accuracy, and context-carrying values bind the operation with the requested accuracy.
    (
        @unary @accuracy
        $(#[$capability_documentation:meta])*
        $capability:ident,
        $(#[$method_documentation:meta])+
        $method:ident,
        $(#[$accuracy_method_documentation:meta])+
        $accuracy_method:ident,
        $operation:ident $(,)?
    ) => {
        $(#[$capability_documentation])*
        #[doc = ""]
        #[doc = "The universe parameter `T` defaults to the [`Capability`](crate::Capability) universe"]
        #[doc = "of the implementor, so that homogeneous array values implement this capability for"]
        #[doc = "[`ArrayType`](crate::ArrayType) and array IR values implement it for"]
        #[doc = "[`ArrayIrType`](crate::ArrayIrType) through their array members."]
        #[::ryft_macros::capability(projection($crate::arrays::ArrayIrType => $crate::arrays::ArrayType))]
        pub trait $capability<T = <Self as $crate::operations::Capability>::Universe>:
            $crate::operations::Capability + Sized
        {
            $(#[$method_documentation])+
            #[inline]
            fn $method(&self) -> Result<Self, $crate::ProgramError> {
                self.$accuracy_method($crate::operations::Accuracy::Default)
            }

            $(#[$accuracy_method_documentation])+
            fn $accuracy_method(&self, accuracy: $crate::operations::Accuracy) -> Result<Self, $crate::ProgramError>;
        }

        impl<__T: $crate::Type, __V: $crate::Value<Type = __T, Dispatch = $crate::ValueDomainDispatch>>
            $capability<__T> for __V
        where
            $operation<__T>: $crate::Operation<Type = __T>,
            __V::Domain: $crate::Context<
                    Type = __T,
                    Value = __V,
                    Operation: ::std::convert::From<$operation<__T>>,
                >,
        {
            #[inline]
            fn $accuracy_method(&self, accuracy: $crate::operations::Accuracy) -> Result<Self, $crate::ProgramError> {
                Ok($crate::Context::bind(
                    &$crate::Value::domain(self),
                    $operation::<__T>::new().with_accuracy(accuracy),
                    Vec::new(),
                    ::std::slice::from_ref(self),
                )?
                .remove(0))
            }
        }

        impl<
            __T,
            __P: $crate::Parameter + $capability<__T>,
            __S: $crate::Parameterized<__P>,
        > $capability<__T> for $crate::Parameterwise<__P, __S>
        {
            #[inline]
            fn $accuracy_method(&self, accuracy: $crate::operations::Accuracy) -> Result<Self, $crate::ProgramError> {
                self.map(|parameter| <__P as $capability<__T>>::$accuracy_method(parameter, accuracy))
            }
        }
    };

    // This branch defines a receiver capability whose unary operation is provided by the value type family.
    (
        @unary
        $(#[$capability_documentation:meta])*
        $capability:ident,
        $(#[$method_documentation:meta])+
        $method:ident,
        $operation:ident $(,)?
    ) => {
        $(#[$capability_documentation])*
        #[doc = ""]
        #[doc = "The universe parameter `T` defaults to the [`Capability`](crate::Capability) universe"]
        #[doc = "of the implementor, so that homogeneous array values implement this capability for"]
        #[doc = "[`ArrayType`](crate::ArrayType) and array IR values implement it for"]
        #[doc = "[`ArrayIrType`](crate::ArrayIrType) through their array members."]
        #[::ryft_macros::capability(projection($crate::arrays::ArrayIrType => $crate::arrays::ArrayType))]
        pub trait $capability<T = <Self as $crate::operations::Capability>::Universe>:
            $crate::operations::Capability + Sized
        {
            $(#[$method_documentation])+
            fn $method(&self) -> Result<Self, $crate::ProgramError>;
        }

        impl<
            __T: $crate::Type,
            __V: $crate::Value<
                Type = __T,
                Dispatch = $crate::ValueDomainDispatch,
                Domain: $crate::Context<
                    Type = __T,
                    Value = __V,
                    Operation: ::std::convert::From<
                        <$operation<__T> as $crate::OperationProvider<__T>>::Operation,
                    >,
                >,
            >,
        > $capability<__T> for __V
        where
            $operation<__T>: $crate::OperationProvider<__T>,
        {
            #[inline]
            fn $method(&self) -> Result<Self, $crate::ProgramError> {
                let input_type = $crate::Typed::r#type(self);
                let operation = <$operation<__T> as $crate::OperationProvider<__T>>::provide(
                    (),
                    &[input_type.as_ref()],
                )?;
                Ok($crate::Context::bind(
                    &$crate::Value::domain(self),
                    operation,
                    Vec::new(),
                    ::std::slice::from_ref(self),
                )?
                .remove(0))
            }
        }

        impl<
            __T,
            __P: $crate::Parameter + $capability<__T>,
            __S: $crate::Parameterized<__P>,
        > $capability<__T> for $crate::Parameterwise<__P, __S>
        {
            #[inline]
            fn $method(&self) -> Result<Self, $crate::ProgramError> {
                self.map(|parameter| <__P as $capability<__T>>::$method(parameter))
            }
        }
    };

    // This branch defines a two-input capability whose binary operation is provided by the value type family,
    // using the caller-provided name for the right input. Array IR values implement it through their array members.
    (
        @binary
        $(#[$capability_documentation:meta])*
        $capability:ident,
        $(#[$method_documentation:meta])+
        $method:ident($argument:ident),
        $operation:ident $(,)?
    ) => {
        $(#[$capability_documentation])*
        #[doc = ""]
        #[doc = "The universe parameter `T` defaults to the [`Capability`](crate::Capability) universe"]
        #[doc = "of the implementor, so that homogeneous array values implement this capability for"]
        #[doc = "[`ArrayType`](crate::ArrayType) and array IR values implement it for"]
        #[doc = "[`ArrayIrType`](crate::ArrayIrType) through their array members."]
        #[::ryft_macros::capability(projection($crate::arrays::ArrayIrType => $crate::arrays::ArrayType))]
        pub trait $capability<T = <Self as $crate::operations::Capability>::Universe>:
            $crate::operations::Capability + Sized
        {
            $(#[$method_documentation])+
            fn $method(&self, $argument: &Self) -> Result<Self, $crate::ProgramError>;
        }

        $crate::define_elementwise_capability!(@binary_implementations $capability, $method($argument), $operation);
    };

    // This branch defines a two-input capability that array IR values implement by member kind. Two first-class
    // dimensions use the provided dimension capability function of their dimension members, and every other pair
    // of inputs uses this capability on their array members, which rejects inputs that are not arrays. The trait
    // is declared here rather than in a shared branch, because the `#[capability]` attribute must be applied in
    // the same macro expansion as the trait that it annotates.
    (
        @binary
        $(#[$capability_documentation:meta])*
        $capability:ident,
        $(#[$method_documentation:meta])+
        $method:ident($argument:ident),
        $operation:ident,
        dimension = $dimension_capability:ident :: $dimension_method:ident $(,)?
    ) => {
        $(#[$capability_documentation])*
        #[doc = ""]
        #[doc = "The universe parameter `T` defaults to the [`Capability`](crate::Capability) universe"]
        #[doc = "of the implementor, so that homogeneous array values implement this capability for"]
        #[doc = "[`ArrayType`](crate::ArrayType) and array IR values implement it for"]
        #[doc = "[`ArrayIrType`](crate::ArrayIrType) by member kind. Two first-class dimensions use the"]
        #[doc = "corresponding dimension capability of their dimension members, in the"]
        #[doc = "[`DimensionType`](crate::DimensionType) universe, and every other pair of inputs uses"]
        #[doc = "this capability of its array members."]
        #[::ryft_macros::capability]
        pub trait $capability<T = <Self as $crate::operations::Capability>::Universe>:
            $crate::operations::Capability + Sized
        {
            $(#[$method_documentation])+
            fn $method(&self, $argument: &Self) -> Result<Self, $crate::ProgramError>;
        }

        $crate::define_elementwise_capability!(@binary_implementations $capability, $method($argument), $operation);

        impl<
            __V: $crate::Value<Type = $crate::arrays::ArrayIrType>
                + $crate::ValueProjection<$crate::arrays::ArrayType>
                + $crate::ValueProjection<$crate::arrays::DimensionType>,
        > $capability<$crate::arrays::ArrayIrType> for __V
        where
            <__V as $crate::ValueProjection<$crate::arrays::ArrayType>>::Projected:
                $capability<$crate::arrays::ArrayType>,
            <__V as $crate::ValueProjection<$crate::arrays::DimensionType>>::Projected:
                $dimension_capability<$crate::arrays::DimensionType>,
        {
            fn $method(&self, $argument: &Self) -> Result<Self, $crate::ProgramError> {
                // Only a pair of dimensions selects the dimension members. Every other pair is projected onto its
                // array members, so that an input of another kind reports the error of that projection.
                if let ($crate::arrays::ArrayIrType::Dimension(_), $crate::arrays::ArrayIrType::Dimension(_)) =
                    ($crate::Typed::r#type(self).as_ref(), $crate::Typed::r#type($argument).as_ref())
                {
                    let left = <__V as $crate::ValueProjection<$crate::arrays::DimensionType>>::into_projected(
                        ::core::clone::Clone::clone(self),
                    )?;
                    let right = <__V as $crate::ValueProjection<$crate::arrays::DimensionType>>::into_projected(
                        ::core::clone::Clone::clone($argument),
                    )?;
                    return Ok(<__V as $crate::ValueProjection<$crate::arrays::DimensionType>>::from_projected(
                        $dimension_capability::<$crate::arrays::DimensionType>::$dimension_method(&left, &right)?,
                    ));
                }
                let left = <__V as $crate::ValueProjection<$crate::arrays::ArrayType>>::into_projected(
                    ::core::clone::Clone::clone(self),
                )?;
                let right = <__V as $crate::ValueProjection<$crate::arrays::ArrayType>>::into_projected(
                    ::core::clone::Clone::clone($argument),
                )?;
                Ok(<__V as $crate::ValueProjection<$crate::arrays::ArrayType>>::from_projected(
                    $capability::<$crate::arrays::ArrayType>::$method(&left, &right)?,
                ))
            }
        }
    };

    // This internal branch generates the implementations that both public binary forms share.
    (@binary_implementations $capability:ident, $method:ident($argument:ident), $operation:ident $(,)?) => {
        impl<
            __T: $crate::Type,
            __V: $crate::Value<
                Type = __T,
                Dispatch = $crate::ValueDomainDispatch,
                Domain: $crate::Context<
                    Type = __T,
                    Value = __V,
                    Operation: ::std::convert::From<
                        <$operation<__T> as $crate::OperationProvider<__T>>::Operation,
                    >,
                >,
            > + $crate::ManualVariationAlignment<__T>,
        > $capability<__T> for __V
        where
            $operation<__T>: $crate::OperationProvider<__T>,
        {
            #[inline]
            fn $method(&self, $argument: &Self) -> Result<Self, $crate::ProgramError> {
                let inputs = [self.clone(), $argument.clone()];
                let inputs = <__V as $crate::ManualVariationAlignment<__T>>::align_manual_variation(&inputs)?;
                let left_type = $crate::Typed::r#type(&inputs[0]);
                let right_type = $crate::Typed::r#type(&inputs[1]);
                let operation = <$operation<__T> as $crate::OperationProvider<__T>>::provide(
                    (),
                    &[left_type.as_ref(), right_type.as_ref()],
                )?;
                Ok($crate::Context::bind(
                    &$crate::Value::domain(self),
                    operation,
                    Vec::new(),
                    &inputs,
                )?
                .remove(0))
            }
        }

        impl<
            __T,
            __P: $crate::Parameter + $capability<__T>,
            __S: $crate::Parameterized<__P>,
        > $capability<__T> for $crate::Parameterwise<__P, __S>
        {
            #[inline]
            fn $method(&self, $argument: &Self) -> Result<Self, $crate::ProgramError> {
                self.zip_map($argument, |left, right| <__P as $capability<__T>>::$method(left, right))
            }
        }
    };
}

/// Implements the [`OperationProvider`](crate::OperationProvider) trait for [`GuardOperation`](crate::GuardOperation)
/// requests of a handwritten operation family that stores no guard. Every [`Context`](crate::Context) requires its
/// operation family to provide guard requests, and the generated provider rejects each one with
/// [`GuardOperation::unsupported_error`](crate::GuardOperation::unsupported_error), so that the family can be used as
/// a context's family while replays that need a runtime input check fail with an explicit error instead of dropping the
/// check. `#[derive(Operation)]` generates the same provider for a derived family without a native guard variant, so
/// derived families never use this macro. The provider is coherent with the blanket provider for families with a
/// `From<GuardOperation<T>>` conversion only while the family has no such conversion. The optional leading generic list
/// declares operation-specific type or `const` parameters, and an optional `where` clause can provide any bounds needed
/// to make the operation type well-formed.
///
/// # Examples
///
/// A handwritten payload that serves as a whole family (e.g., the default constant-only family of an eager context)
/// provides the rejecting guard provider in one line, with the same optional generic list and `where` clause as
/// the other `impl_*_operation!` macros:
///
/// ```rust,ignore
/// impl_guardless_operation!(<V> ConstantOperation<V> where V: Value);
/// impl_guardless_operation!(<const MEMBER: u8> ProjectedMemberOperation<MEMBER>);
/// impl_guardless_operation!(TestRegionOperation);
/// ```
///
/// Replaying a program whose boundary needs a runtime check then fails explicitly rather than skipping the check:
///
/// ```rust,ignore
/// let error = program.interpret_in_context(&tracing_context, &[symbolic_input]).unwrap_err();
/// assert!(error.to_string().contains("the operation family cannot represent the guard"));
/// ```
///
/// # Parameters
///
///   - `$generic`: Optional operation-specific type or `const` parameters used by `$operation`.
///   - `$operation`: The operation family type for which the implementation is generated.
///   - `$bounds`: Optional bounds required to make `$operation` well-formed.
#[macro_export]
macro_rules! impl_guardless_operation {
    // This branch accepts an operation with `const` parameters and optional well-formedness bounds.
    (<$(const $generic:ident: $generic_type:ty),+> $operation:ty $(where $($bounds:tt)+)?) => {
        $crate::impl_guardless_operation!(
            @impl [$(const $generic: $generic_type),+] ($operation) { $($($bounds)+)? }
        );
    };

    // This branch accepts a generic operation with additional well-formedness bounds.
    (<$($generic:ident),+> $operation:ty where $($bounds:tt)+) => {
        $crate::impl_guardless_operation!(@impl [$($generic),+] ($operation) { $($bounds)+ });
    };

    // This branch accepts a generic operation whose `Operation` implementation supplies all required bounds.
    (<$($generic:ident),+> $operation:ty $(,)?) => {
        $crate::impl_guardless_operation!(@impl [$($generic),+] ($operation) {});
    };

    // This branch accepts the common non-generic operation form.
    ($operation:ty $(,)?) => {
        $crate::impl_guardless_operation!(@impl [] ($operation) {});
    };

    // This internal helper emits the rejecting provider shared by every public invocation form.
    (@impl [$($generic:tt)*] ($operation:ty) { $($bounds:tt)* }) => {
        impl<__T: $crate::Type, $($generic)*> $crate::OperationProvider<__T, $crate::GuardOperation<__T>> for $operation
        where
            // Stated before the caller's bounds, which need not end with a comma.
            $operation: $crate::Operation<Type = __T>,
            $($bounds)*
        {
            type Operation = Self;

            #[inline]
            fn provide(
                request: $crate::GuardOperation<__T>,
                _input_types: &[&__T],
            ) -> ::std::result::Result<Self, $crate::ProgramError> {
                ::std::result::Result::Err(request.unsupported_error())
            }
        }
    };
}

/// Implements [`ReferenceDischargeableOperation`](crate::ReferenceDischargeableOperation) by delegating to one of
/// two shared rules, selected explicitly at the call site:
///
///   - `@reference_free` delegates to
///     [`discharge_reference_free_operation`](crate::ReferenceDischargeContext::discharge_reference_free_operation).
///     The operation is replayed verbatim, executing eagerly or staging according to the parent context. Attached
///     regions are copied unchanged, and reference instruction inputs or references anywhere in their closures are
///     rejected.
///   - `@local_reference` delegates to
///     [`discharge_local_reference_operation`](crate::ReferenceDischargeContext::discharge_local_reference_operation).
///     Every attached region is rebuilt to discharge local reference state, including dormant derivative regions.
///     Reference instruction inputs, reference region inputs, and captures reaching caller allocations are rejected.
///     This rule does not widen interfaces to thread external state. Each region is rewritten independently, so their
///     signatures need not match. The operation is rebound with those regions and validates their rebuilt interfaces.
///
/// The `@reference_free` precondition is _reference freedom_, not effect purity. An operation with ordered
/// or other effects replays here perfectly well, because replaying it reproduces those effects in the destination
/// exactly as the source performed them. Only a reference makes the rewrite the operation's own business.
///
/// With `@reference_free`, an application carrying regions replays verbatim when their closures are reference-free
/// (i.e., the regions are copied into the destination as they stand). The generated implementation is a rejection
/// rather than a rewrite in the two cases it cannot serve: (i) a region closure that does reach a reference, because
/// how a reference boundary widens is knowledge that belongs to the operation, and (ii) an instruction input that is a
/// live reference handle, because a reference-touching operation owns its own rewrite. Both diagnostics name the
/// operation.
///
/// The optional leading generic list declares operation-specific type parameters, and an optional `where` clause can
/// provide any bounds needed to make the operation type well-formed.
///
/// # Parameters
///
///   - `$generic`: Optional operation-specific type parameters used by `$operation`.
///   - `$operation`: The operation type for which the implementation is generated.
///   - `$bounds`: Optional bounds required to make `$operation` well-formed.
#[macro_export]
macro_rules! impl_reference_dischargeable_operation {
    // Selects verbatim replay, rejecting references in instruction inputs or attached region closures.
    (@reference_free $($arguments:tt)+) => {
        $crate::impl_reference_dischargeable_operation!(@parse discharge_reference_free_operation; $($arguments)+);
    };

    // Selects independent discharge of region-local state, including dormant derivative regions.
    (@local_reference $($arguments:tt)+) => {
        $crate::impl_reference_dischargeable_operation!(@parse discharge_local_reference_operation; $($arguments)+);
    };

    // Normalizes a generic operation with additional well-formedness bounds.
    (@parse $function:ident; <$($generic:ident),+> $operation:ty where $($bounds:tt)+) => {
        $crate::impl_reference_dischargeable_operation!(@impl $function [$($generic),+] ($operation) { $($bounds)+ });
    };

    // Normalizes a generic operation whose `Operation` implementation supplies all required bounds.
    (@parse $function:ident; <$($generic:ident),+> $operation:ty $(,)?) => {
        $crate::impl_reference_dischargeable_operation!(@impl $function [$($generic),+] ($operation) {});
    };

    // Normalizes a non-generic operation.
    (@parse $function:ident; $operation:ty $(,)?) => {
        $crate::impl_reference_dischargeable_operation!(@impl $function [] ($operation) {});
    };

    // Emits the common implementation, delegating to the selected rule. Rebinding requires a `Context`.
    (@impl $function:ident [$($generic:ident),*] ($operation:ty) { $($bounds:tt)* }) => {
        impl<
            __C: $crate::Context,
            __P: $crate::ReferenceDischargePolicy<__C>
            $(, $generic)*
        >
            $crate::ReferenceDischargeableOperation<__C, __P> for $operation
        where
            __C::Operation: ::std::convert::From<$operation>,
            $operation: $crate::Operation<Type = __C::Type>,
            $($bounds)*
        {
            #[inline]
            fn discharge_references<__D: $crate::ReferenceDischargeDriver<__C, __P>>(
                &self,
                context: &$crate::ReferenceDischargeContext<__C, __P>,
                driver: &__D,
                inputs: &[$crate::ReferenceDischargeValue<__C, __P>],
            ) -> Result<Vec<$crate::ReferenceDischargeValue<__C, __P>>, $crate::ProgramError> {
                context.$function(self, driver, inputs)
            }
        }
    };
}

/// Implements complete forward mode differentiation (i.e., the Jacobian-Vector Product, or JVP, tranform) and primitive
/// transposition rules for an [`Operation`](crate::Operation). The caller supplies the operation-specific algorithms
/// while this macro generates the common [`DifferentiableOperation`](crate::DifferentiableOperation) and
/// [`TransposableOperation`](crate::TransposableOperation) implementation shells. Reverse mode differentiation needs no
/// separate rule because it is derived by linearizing and then transposing the staged tangent program.
///
/// Use this macro when a rule needs direct access to the complete input list, an operation's structural metadata, or a
/// transformation driver. Elementwise operations should generally use [`impl_differentiable_elementwise_operation!`]
/// instead because it provides lazy tangent contributions, primal alignment, and structured transposition cases. The
/// closure-like syntax only names the generated method arguments; it does not allocate or dynamically dispatch a
/// runtime closure. The transposition body receives the full [`TranspositionContext`](crate::TranspositionContext) and
/// one [`CotangentAccumulator`](crate::CotangentAccumulator) per instruction input. It submits contributions through
/// these handles and returns `Result<(), DifferentiationError>`; omitted contributions remain structural zeros.
///
/// An optional leading generic list declares type parameters owned by the operation payload. Those parameters are
/// available to both generated implementations, so each rule can tie the payload's type universe to the abstraction
/// that owns it.
///
/// # Examples
///
/// A structural linear operation can provide both algorithms directly. The JVP body receives differentiation duals,
/// while the transposition body receives partial primal inputs, output cotangents, and input accumulators:
///
/// ```rust,ignore
/// impl_differentiable_operation! {
///     BroadcastOperation,
///     jvp<C> where C: Context<Type = ArrayType, Value: Broadcast> {
///         |operation, _context, _driver, inputs| {
///             broadcast_jvp(operation, inputs)
///         }
///     },
///     transpose<V, O>
///     where
///         V: Value<Type = ArrayType>,
///         O: Operation<Type = ArrayType> + From<BroadcastOperation>,
///     {
///         |operation, context, driver, inputs, outputs, accumulators| {
///             broadcast_transpose(operation, context, driver, inputs, outputs, accumulators)
///         }
///     },
/// }
/// ```
///
/// A non-linear primitive can provide its JVP and request the standard rejecting primitive-transposition rule.
/// Reverse mode differentiation remains available when the JVP stages transposable linear primitives:
///
/// ```rust,ignore
/// impl_differentiable_operation! {
///     Atan2Operation,
///     jvp<C> where C::Value: Atan2 {
///         |operation, context, driver, inputs| {
///             atan2_jvp(operation, context, driver, inputs)
///         }
///     },
///     transpose = @non_linear,
/// }
/// ```
///
/// # Parameters
///
///   - `@non_linear`: Selects the standard unsupported primitive transposition rule.
///   - `$generic`: Optional operation-specific type parameters used by `$operation` and shared by the generated
///     Jacobian-Vector Product (JVP) and transposition implementations.
///   - `$operation`: Operation type for which the rules are generated.
///   - `$context`: Context parameter declared by `jvp<$context>` and used by the generated differentiation
///     implementation and its bounds.
///   - `$value`: Value parameter declared by `transpose<$value, $operations>` and used by the generated transposition
///     implementation and its bounds.
///   - `$operations`: Operation-family parameter declared by `transpose<$value, $operations>`.
///   - `$bounds`: Additional predicates required by a rule, written directly after its `where` using ordinary Rust
///     `where`-predicate syntax without an additional delimiter.
///   - `$operation_binding`: Name bound to `self` inside a rule body.
///   - `$context_binding`: Name bound to the active context inside a rule body.
///   - `$driver_binding`: Name bound to the instruction-scoped region driver inside a rule body.
///   - `$inputs`: Name bound to the complete input slice inside a rule body.
///   - `$outputs`: Name bound to the complete output-cotangent slice inside a transposition body.
///   - `$accumulators`: Name bound to the input-aligned cotangent accumulator slice inside a transposition body.
#[macro_export]
macro_rules! impl_differentiable_operation {
    // This branch normalizes an operation-generic invocation before parsing its JVP and transposition rules.
    (
        <$($generic:ident),+> $operation:ty,
        $($rules:tt)*
    ) => {
        $crate::impl_differentiable_operation! {
            @start [$($generic),+] [$operation] $($rules)*
        }
    };

    // This branch normalizes the common non-generic invocation into the same parser state.
    (
        $operation:ty,
        $($rules:tt)*
    ) => {
        $crate::impl_differentiable_operation! {
            @start [] [$operation] $($rules)*
        }
    };

    // This internal branch starts parsing a JVP with an unbraced `where` clause. Token-tree collection (four token
    // trees per recursion, see the collector arms below) is necessary because `macro_rules!` cannot otherwise
    // distinguish the final predicate from the rule body.
    (
        @start [$($generic:ident),*] [$operation:ty]
        jvp<$context:ident>
        where
        $($tail:tt)*
    ) => {
        $crate::impl_differentiable_operation! {
            @collect_jvp_where [$($generic),*] [$context] [$operation] [] $($tail)*
        }
    };

    // This internal branch accepts a boundless JVP form and forwards it directly to normalized rule parsing.
    (
        @start [$($generic:ident),*] [$operation:ty]
        jvp<$context:ident> { $($jvp:tt)* },
        $($tail:tt)*
    ) => {
        $crate::impl_differentiable_operation! {
            @jvp_ready [$($generic),*] [$context] [$operation] [] { $($jvp)* } $($tail)*
        }
    };

    // This internal helper ends JVP bound collection when it reaches the rule body and forwards the normalized rule.
    (
        @collect_jvp_where
        [$($generic:ident),*] [$context:ident] [$operation:ty] [$($bounds:tt)*]
        { $($jvp:tt)* },
        $($tail:tt)*
    ) => {
        $crate::impl_differentiable_operation! {
            @jvp_ready [$($generic),*] [$context] [$operation] [$($bounds)*] { $($jvp)* } $($tail)*
        }
    };

    // This internal helper ends JVP bound collection when the rule body follows within one token tree. It appends that
    // token to the accumulator and recurses so that the terminal arm above forwards the rule, which lets the four-token
    // arm below advance without ever consuming the body as a predicate token.
    (
        @collect_jvp_where
        [$($generic:ident),*] [$context:ident] [$operation:ty] [$($bounds:tt)*]
        $first:tt { $($body:tt)* } $($tail:tt)*
    ) => {
        $crate::impl_differentiable_operation! {
            @collect_jvp_where
            [$($generic),*] [$context] [$operation] [$($bounds)* $first] { $($body)* } $($tail)*
        }
    };

    // This internal helper ends JVP bound collection when the rule body follows within two token trees. It appends
    // those tokens to the accumulator and recurses so that the terminal arm above forwards the rule, which lets the
    // four-token arm below advance without ever consuming the body as a predicate token.
    (
        @collect_jvp_where
        [$($generic:ident),*] [$context:ident] [$operation:ty] [$($bounds:tt)*]
        $first:tt $second:tt { $($body:tt)* } $($tail:tt)*
    ) => {
        $crate::impl_differentiable_operation! {
            @collect_jvp_where
            [$($generic),*] [$context] [$operation] [$($bounds)* $first $second] { $($body)* } $($tail)*
        }
    };

    // This internal helper ends JVP bound collection when the rule body follows within three token trees. It appends
    // those tokens to the accumulator and recurses so that the terminal arm above forwards the rule, which lets the
    // four-token arm below advance without ever consuming the body as a predicate token.
    (
        @collect_jvp_where
        [$($generic:ident),*] [$context:ident] [$operation:ty] [$($bounds:tt)*]
        $first:tt $second:tt $third:tt { $($body:tt)* } $($tail:tt)*
    ) => {
        $crate::impl_differentiable_operation! {
            @collect_jvp_where
            [$($generic),*] [$context] [$operation] [$($bounds)* $first $second $third] { $($body)* } $($tail)*
        }
    };

    // This internal helper consumes four token trees from a JVP `where` clause per recursion. Consuming several tokens
    // per step keeps the macro recursion depth well below the default limit for long predicate lists, and the
    // look-ahead arms above guarantee that the rule body is never consumed as a predicate token.
    (
        @collect_jvp_where
        [$($generic:ident),*] [$context:ident] [$operation:ty] [$($bounds:tt)*]
        $first:tt $second:tt $third:tt $fourth:tt $($rest:tt)+
    ) => {
        $crate::impl_differentiable_operation! {
            @collect_jvp_where
            [$($generic),*] [$context] [$operation] [$($bounds)* $first $second $third $fourth] $($rest)*
        }
    };

    // This internal helper emits a generic operation's complete JVP followed by its rejecting transposition rule.
    (
        @jvp_ready [$generic:ident $(, $remaining_generic:ident)*]
        [$context:ident] [$operation:ty] [$($bounds:tt)*]
        { |$self:ident, $jvp_context:ident, $jvp_driver:ident, $inputs:ident| $jvp_body:block }
        transpose = @non_linear $(,)?
    ) => {
        $crate::impl_differentiable_operation! {
            @impl_jvp
            impl<$context, $generic $(, $remaining_generic)*> $operation
            where { $($bounds)* }
            |$self, $jvp_context, $jvp_driver, $inputs| {
                $jvp_body
            }
        }

        $crate::impl_non_transposable_operation!(
            <$generic $(, $remaining_generic)*> $operation
            where $generic: $crate::Type $(, $remaining_generic: $crate::Type)*
        );
    };

    // This internal helper emits a non-generic operation's complete JVP followed by the standard rejecting
    // primitive-transposition rule.
    (
        @jvp_ready [] [$context:ident] [$operation:ty] [$($bounds:tt)*]
        { |$self:ident, $jvp_context:ident, $jvp_driver:ident, $inputs:ident| $jvp_body:block }
        transpose = @non_linear $(,)?
    ) => {
        $crate::impl_differentiable_operation! {
            @impl_jvp
            impl<$context> $operation
            where { $($bounds)* }
            |$self, $jvp_context, $jvp_driver, $inputs| {
                $jvp_body
            }
        }

        $crate::impl_non_transposable_operation!($operation);
    };

    // This internal helper emits the complete JVP before collecting the transposition predicates.
    // The transposition body supplies the unambiguous end marker for its predicates.
    (
        @jvp_ready [$($generic:ident),*] [$context:ident] [$operation:ty] [$($jvp_bounds:tt)*]
        { |$self:ident, $jvp_context:ident, $jvp_driver:ident, $inputs:ident| $jvp_body:block }
        transpose<$value:ident, $operations:ident>
        where
        $($tail:tt)*
    ) => {
        $crate::impl_differentiable_operation! {
            @impl_jvp
            impl<$context $(, $generic)*> $operation
            where { $($jvp_bounds)* }
            |$self, $jvp_context, $jvp_driver, $inputs| {
                $jvp_body
            }
        }

        $crate::impl_differentiable_operation! {
            @collect_transpose_where
            [$($generic),*] [$operation] [$value] [$operations] [] $($tail)*
        }
    };

    // This internal helper accepts a boundless transposition rule and emits both normalized implementations directly.
    (
        @jvp_ready [$($generic:ident),*] [$context:ident] [$operation:ty] [$($jvp_bounds:tt)*]
        { |$self:ident, $jvp_context:ident, $jvp_driver:ident, $inputs:ident| $jvp_body:block }
        transpose<$value:ident, $operations:ident>
        {
            |
                $transpose_self:ident,
                $transpose_context:ident,
                $transpose_driver:ident,
                $transpose_inputs:ident,
                $outputs:ident,
                $accumulators:ident
            | $transpose_body:block } $(,)?
    ) => {
        $crate::impl_differentiable_operation! {
            @impl_jvp
            impl<$context $(, $generic)*> $operation
            where { $($jvp_bounds)* }
            |$self, $jvp_context, $jvp_driver, $inputs| {
                $jvp_body
            }
        }

        $crate::impl_differentiable_operation! {
            @impl_transpose
            impl<$value, $operations $(, $generic)*> $operation
            where {}
            |
                $transpose_self,
                $transpose_context,
                $transpose_driver,
                $transpose_inputs,
                $outputs,
                $accumulators
            | $transpose_body
        }
    };

    // This internal helper ends transposition bound collection and emits the transposition rule.
    (
        @collect_transpose_where
        [$($generic:ident),*] [$operation:ty] [$value:ident] [$operations:ident] [$($transpose_bounds:tt)*]
        {
            |
                $transpose_self:ident,
                $transpose_context:ident,
                $transpose_driver:ident,
                $transpose_inputs:ident,
                $outputs:ident,
                $accumulators:ident
            | $transpose_body:block } $(,)?
    ) => {
        $crate::impl_differentiable_operation! {
            @impl_transpose
            impl<$value, $operations $(, $generic)*> $operation
            where { $($transpose_bounds)* }
            |
                $transpose_self,
                $transpose_context,
                $transpose_driver,
                $transpose_inputs,
                $outputs,
                $accumulators
            | $transpose_body
        }
    };

    // This internal helper ends transposition bound collection when the rule body follows within one token tree. It
    // appends that token to the accumulator and recurses so that the terminal arm above forwards the rule, which lets
    // the four-token arm below advance without ever consuming the body as a predicate token.
    (
        @collect_transpose_where
        [$($generic:ident),*] [$operation:ty] [$value:ident] [$operations:ident] [$($transpose_bounds:tt)*]
        $first:tt { $($body:tt)* } $($tail:tt)*
    ) => {
        $crate::impl_differentiable_operation! {
            @collect_transpose_where
            [$($generic),*] [$operation] [$value] [$operations] [$($transpose_bounds)* $first] { $($body)* } $($tail)*
        }
    };

    // This internal helper ends transposition bound collection when the rule body follows within two token trees. It
    // appends those tokens to the accumulator and recurses so that the terminal arm above forwards the rule, which lets
    // the four-token arm below advance without ever consuming the body as a predicate token.
    (
        @collect_transpose_where
        [$($generic:ident),*] [$operation:ty] [$value:ident] [$operations:ident] [$($transpose_bounds:tt)*]
        $first:tt $second:tt { $($body:tt)* } $($tail:tt)*
    ) => {
        $crate::impl_differentiable_operation! {
            @collect_transpose_where
            [$($generic),*] [$operation] [$value] [$operations] [$($transpose_bounds)* $first $second] { $($body)* } $($tail)*
        }
    };

    // This internal helper ends transposition bound collection when the rule body follows within three token trees. It
    // appends those tokens to the accumulator and recurses so that the terminal arm above forwards the rule, which lets
    // the four-token arm below advance without ever consuming the body as a predicate token.
    (
        @collect_transpose_where
        [$($generic:ident),*] [$operation:ty] [$value:ident] [$operations:ident] [$($transpose_bounds:tt)*]
        $first:tt $second:tt $third:tt { $($body:tt)* } $($tail:tt)*
    ) => {
        $crate::impl_differentiable_operation! {
            @collect_transpose_where
            [$($generic),*] [$operation] [$value] [$operations] [$($transpose_bounds)* $first $second $third] { $($body)* } $($tail)*
        }
    };

    // This internal helper consumes four token trees from a transposition `where` clause per recursion. Consuming
    // several tokens per step keeps the macro recursion depth well below the default limit for long predicate lists,
    // and the look-ahead arms above guarantee that the rule body is never consumed as a predicate token.
    (
        @collect_transpose_where
        [$($generic:ident),*] [$operation:ty] [$value:ident] [$operations:ident] [$($transpose_bounds:tt)*]
        $first:tt $second:tt $third:tt $fourth:tt $($rest:tt)+
    ) => {
        $crate::impl_differentiable_operation! {
            @collect_transpose_where
            [$($generic),*] [$operation] [$value] [$operations] [$($transpose_bounds)* $first $second $third $fourth] $($rest)*
        }
    };

    // This internal helper emits the shared `DifferentiableOperation` shell around a complete caller-provided JVP.
    (
        @impl_jvp
        impl<$context:ident $(, $generic:ident)*> $operation:ty
        where { $($bounds:tt)* }
        |$self:ident, $jvp_context:ident, $jvp_driver:ident, $inputs:ident| $body:block
    ) => {
        impl<$context: $crate::Context $(, $generic)*> $crate::DifferentiableOperation<$context> for $operation
        where
            $operation: $crate::Operation<Type = <$context as $crate::Domain>::Type>,
            $($bounds)*
        {
            fn jvp<__D: $crate::DifferentiationDriver<$context>, __P: $crate::DifferentiationPolicy<$context>>(
                &self,
                $jvp_context: &$crate::DifferentiationContext<$context, __P>,
                $jvp_driver: &__D,
                $inputs: &[$crate::DifferentiationDual<<$context as $crate::Domain>::Value>],
            ) -> Result<
                Vec<$crate::DifferentiationDual<<$context as $crate::Domain>::Value>>,
                $crate::DifferentiationError,
            > {
                let $self = self;
                $body
            }
        }
    };

    // This internal helper emits the shared `TransposableOperation` shell around a complete caller-provided pullback.
    (
        @impl_transpose
        impl<$value:ident, $operations:ident $(, $generic:ident)*> $operation:ty
        where { $($bounds:tt)* }
        |$self:ident, $context:ident, $driver:ident, $inputs:ident, $outputs:ident, $accumulators:ident| $body:block
    ) => {
        impl<
            $value: $crate::Value,
            $operations: $crate::Operation<Type = <$value as $crate::Typed>::Type>
                + $crate::OperationProvider<
                    <$value as $crate::Typed>::Type,
                    $crate::AddOperation<<$value as $crate::Typed>::Type>,
                    Operation = $operations,
                >,
            $($generic,)*
        > $crate::TransposableOperation<$value, $operations> for $operation
        where
            $operation: $crate::Operation<Type = <$value as $crate::Typed>::Type>,
            $($bounds)*
            $crate::TracingContext<$value, $operations>: $crate::StagingContext<
                Type = <$value as $crate::Typed>::Type,
                Constant = $value,
                Operation = $operations,
            >,
        {
            fn transpose<__D: $crate::TranspositionDriver<$value, $operations>>(
                &self,
                $context: &mut $crate::TranspositionContext<$value, $operations>,
                $driver: &__D,
                $inputs: &[$crate::PartialValue<$crate::Tracer<$crate::TracingContext<$value, $operations>>>],
                $outputs: &[$crate::MaybeZero<$crate::Tracer<$crate::TracingContext<$value, $operations>>>],
                $accumulators: &[$crate::CotangentAccumulator],
            ) -> Result<(), $crate::DifferentiationError> {
                let $self = self;
                $body
            }
        }
    };
}

/// Implements the forward mode differentiation (Jacobian-Vector Product; JVP) and primitive transposition rules for
/// an elementwise [`Operation`](crate::Operation). The macro keeps the operation-specific mathematical rule at the
/// invocation site while generating the common [`DifferentiableOperation`](crate::DifferentiableOperation) and
/// [`TransposableOperation`](crate::TransposableOperation) implementation shells. Reverse mode differentiation
/// needs no separate rule because it is derived by linearizing and then transposing the staged tangent program.
///
/// Unary and binary JVP forms replay the primal operation through the active [`Context`](crate::Context), preserve
/// structural-zero tangents, and delegate type promotion, broadcasting, and sharding alignment to the shared
/// elementwise differentiation helpers. Each JVP contribution is written as a closure over `(primal, tangent)` pairs.
/// An `_` pattern declares that a contribution does not consume that value, so the macro does not evaluate or align it.
/// Contributions are invoked independently and lazily: a structural-zero tangent neither evaluates its contribution nor
/// stages conversions for the primals that contribution would consume. Each JVP rule declares the context parameter and
/// its operation-specific bounds in a `jvp<C> where ... { ... }` block. Unary rules contain one contribution and may
/// additionally bind the primal output after `->`. That value is evaluated at the output tangent type only when the
/// contribution is live. Binary rules list the left-tangent contribution first and the right-tangent contribution
/// second. The tangent slot for the other input is `_` in each contribution, making the contribution's dependency
/// explicit at the call site.
///
/// `@linear` implements both JVP and transposition from signed coefficients: unary rules take one `@positive` or
/// `@negative` coefficient, binary rules take two, and every sign combination is supported. Binary rules combine live
/// tangents with the operation's natural signed combination (e.g., a single staged `sub` for a `[@positive, @negative]`
/// rule) so that the staged tangent program mirrors the primal operation. `@non_differentiable` replays the primal and
/// assigns structural-zero output tangents, while rejecting primitive transposition. `@constant` represents a
/// unary, single-output operation whose result is constant with respect to its exemplar input. Its transpose therefore
/// returns a structural-zero exemplar cotangent.
///
/// Binary rules may describe transposition as knownness cases. Each supported case marks one input `@linear` and the
/// other `@known`, then gives the contribution to the linear input as an ordinary Rust expression. The macro aligns the
/// known value to the live output cotangent, unaligns the contribution to the linear input's cotangent type, and
/// returns structural zeros for known inputs. Symmetric bilinear rules provide both input orderings. One-sided linear
/// rules provide only the supported ordering. Unsupported patterns and missing cotangent spaces receive diagnostics
/// derived from the operation and input names.
///
/// `@non_linear` implements the standard erroring primitive transpose rule. Reverse mode differentiation remains
/// available by transposing the linear operations produced by the JVP. Operations whose rules cannot be expressed as
/// elementwise tangent contributions should use [`impl_differentiable_operation!`] instead.
///
/// # Examples
///
/// Linear operations need only declare the sign with which each input contributes.
/// The macro generates both the JVP and the transposition rules:
///
/// ```rust,ignore
/// impl_differentiable_elementwise_operation! {
///     @linear
///     AddOperation,
///     rule = [@positive, @positive]
/// }
/// ```
///
/// A non-linear unary rule expresses its one tangent contribution directly. This example uses `-> output` to bind
/// the primal output at the tangent type, reusing the original output when its type already matches and otherwise
/// re-evaluating it only when the input tangent is live:
///
/// ```rust,ignore
/// impl_differentiable_elementwise_operation! {
///     @unary
///     ExpOperation,
///     jvp<C> where C::Value: Mul {
///         |(_, input_tangent) -> output| output.mul(&input_tangent)?
///     },
///     transpose = @non_linear,
/// }
/// ```
///
/// A binary rule provides one independently lazy contribution per input tangent. It can additionally describe the
/// supported primitive-transposition knownness cases. The macro derives diagnostics for omitted knownness patterns and
/// linear inputs without cotangent spaces from the operation and input names:
///
/// ```rust,ignore
/// impl_differentiable_elementwise_operation! {
///     @binary
///     MulOperation,
///     jvp<C> where C::Value: Mul {
///         |(_, left_tangent), (right, _)| right.mul(&left_tangent)?;
///         |(left, _), (_, right_tangent)| left.mul(&right_tangent)?;
///     },
///     transpose<V, O>
///     where
///         V::Type: DifferentiableType,
///         O: From<MulOperation>,
///         Tracer<TracingContext<V, O>>: ElementwiseDerivativeAlignment<V::Type>,
///     {
///         [left = @linear, right = @known] =>
///             |output_cotangent| right.binary(output_cotangent, MulOperation::new());
///         [left = @known, right = @linear] =>
///             |output_cotangent| left.binary(output_cotangent, MulOperation::new());
///     },
/// }
/// ```
///
/// Finally, operations with no differential dependence use the compact selectors. `@non_differentiable` gives every
/// output a structural-zero tangent, while `@constant` also gives its exemplar input a structural-zero cotangent:
///
/// ```rust,ignore
/// impl_differentiable_elementwise_operation!(@non_differentiable CompareOperation);
/// impl_differentiable_elementwise_operation!(@non_differentiable FloorOperation);
/// impl_differentiable_elementwise_operation!(@constant <T> ZeroLikeOperation<T>);
/// impl_differentiable_elementwise_operation! {
///     @linear<T>
///     TagOperation<T>,
///     rule = [@positive]
/// }
/// ```
///
/// # Parameters
///
///   - `@non_differentiable`: Selects a structural-zero JVP and unsupported primitive transposition rule.
///   - `@constant`: Selects a unary constant-in-its-input JVP and structural-zero transposition rule.
///   - `@linear`: Selects a fully linear unary or binary rule with the provided signed coefficients.
///   - `@unary`: Selects a unary JVP with one lazily evaluated tangent term.
///   - `@binary`: Selects a binary JVP with one lazily evaluated term per input tangent.
///   - `@non_linear`: Selects the standard unsupported primitive transposition rule.
///   - `$context`: Context parameter declared by `jvp<$context>` and used by the generated differentiation
///     implementation and its bounds.
///   - `$operation`: Elementwise operation type for which the rules are generated.
///   - `$type`: Optional payload type parameter for `@constant <T>` and positive unary `@linear <T>` rules.
///     The generated implementations tie it to the active context's type universe.
///   - `$bounds`: Additional bounds required by a JVP or transposition formula, written directly after that rule's
///     `where` using ordinary Rust `where`-predicate syntax without an additional delimiter.
///   - `$input_primal`: Name bound to an aligned input primal. `_` omits that value without evaluating it.
///   - `$input_tangent`: Name bound to the live, aligned tangent whose contribution is being evaluated.
///   - `$operation_binding`: Optional name, written before a unary rule's input pattern (e.g.,
///     `|operation, (input, input_tangent)| ...`), bound to the operation whose JVP is being evaluated, so that
///     the rule can read its configuration (e.g., the result accuracy that a JVP forwards to its coefficient).
///   - `$inputs_binding`: Name used by the alternative unary form `|operation, inputs| ...`, bound to the lazy
///     [`UnaryElementwiseJvpInputs`](crate::UnaryElementwiseJvpInputs) accessor whose `input_primal`, `input_tangent`,
///     and `output_primal_at_tangent_type` functions align only the values that the chosen formula reads.
///   - `$output_primal`: Optional name following `->`, bound to the primal output evaluated at its tangent type.
///   - `$left_primal`, `$right_primal`: Names bound to aligned binary input primals. `_` omits a primal without
///     evaluating it.
///   - `$left_tangent`, `$right_tangent`: Names bound to the live, aligned tangent for the corresponding binary
///     contribution. The other contribution's tangent slot must be `_`.
///   - `$term`: Ordinary Rust expression computing one tangent contribution.
///   - `@linear`: Marks an input that is unknown because it belongs to the linear program being transposed.
///   - `@known`: Marks an input that is available as a known primal value during transposition.
///   - `$output_cotangent`: Name bound to the live output cotangent in a transposition case.
#[macro_export]
macro_rules! impl_differentiable_elementwise_operation {
    // This branch implements a type-parameterized unary result that is constant with respect to its exemplar input.
    // The payload's type parameter is the same type universe used by the differentiation and transposition contexts.
    (@constant <$type:ident> $operation:ty $(,)?) => {
        $crate::impl_non_differentiable_operation!(<$type> $operation where $type: $crate::Type);

        impl<
            $type: $crate::DifferentiableType,
            __V: $crate::Value<Type = $type>,
            __O: $crate::Operation<Type = $type>,
        > $crate::TransposableOperation<__V, __O> for $operation
        where
            $operation: $crate::Operation<Type = $type>,
            $crate::TracingContext<__V, __O>: $crate::StagingContext<
                Type = <__V as $crate::Typed>::Type,
                Constant = __V,
                Operation = __O,
            >,
        {
            fn transpose<__D: $crate::TranspositionDriver<__V, __O>>(
                &self,
                _context: &mut $crate::TranspositionContext<__V, __O>,
                _driver: &__D,
                inputs: &[$crate::PartialValue<$crate::Tracer<$crate::TracingContext<__V, __O>>>],
                outputs: &[$crate::MaybeZero<$crate::Tracer<$crate::TracingContext<__V, __O>>>],
                accumulators: &[$crate::CotangentAccumulator],
            ) -> Result<(), $crate::DifferentiationError> {
                $crate::check_count!("input", inputs, 1, ProgramError);
                $crate::check_count!("output", outputs, 1, ProgramError);
                $crate::check_count!("accumulator", accumulators, 1, DifferentiationError);
                Ok(())
            }
        }
    };

    // This branch implements a type-parameterized positive unary linear operation. Its payload type parameter is tied
    // to the active context's type universe, while both its tangent and cotangent pass through unchanged.
    (
        @linear <$type:ident>
        $operation:ty,
        rule = [@positive $(,)?] $(,)?
    ) => {
        impl<__C: $crate::Context<Type = $type>, $type: $crate::DifferentiableType>
            $crate::DifferentiableOperation<__C> for $operation
        where
            __C::Operation: ::std::convert::From<$operation>,
        {
            fn jvp<__D: $crate::DifferentiationDriver<__C>, __P: $crate::DifferentiationPolicy<__C>>(
                &self,
                context: &$crate::DifferentiationContext<__C, __P>,
                _driver: &__D,
                inputs: &[$crate::DifferentiationDual<__C::Value>],
            ) -> Result<Vec<$crate::DifferentiationDual<__C::Value>>, $crate::DifferentiationError> {
                $crate::check_count!("input", inputs, 1, ProgramError);
                let mut primals = $crate::Context::bind(
                    context.primal(),
                    self.clone(),
                    Vec::new(),
                    ::std::slice::from_ref(inputs[0].primal()),
                )?;
                $crate::check_count!("output", primals, 1, ProgramError);
                Ok(vec![$crate::DifferentiationDual::new(primals.remove(0), inputs[0].tangent().clone())?])
            }
        }

        impl<
            $type: $crate::Type,
            __V: $crate::Value<Type = $type>,
            __O: $crate::Operation<Type = $type> + $crate::OperationProvider<
                $type,
                $crate::AddOperation<$type>,
                Operation = __O,
            >,
        > $crate::TransposableOperation<__V, __O> for $operation
        where
            $operation: $crate::Operation<Type = $type>,
            $crate::TracingContext<__V, __O>: $crate::StagingContext<
                Type = <__V as $crate::Typed>::Type,
                Constant = __V,
                Operation = __O,
            >,
        {
            fn transpose<__D: $crate::TranspositionDriver<__V, __O>>(
                &self,
                context: &mut $crate::TranspositionContext<__V, __O>,
                _driver: &__D,
                inputs: &[$crate::PartialValue<$crate::Tracer<$crate::TracingContext<__V, __O>>>],
                outputs: &[$crate::MaybeZero<$crate::Tracer<$crate::TracingContext<__V, __O>>>],
                accumulators: &[$crate::CotangentAccumulator],
            ) -> Result<(), $crate::DifferentiationError> {
                $crate::check_count!("input", inputs, 1, ProgramError);
                $crate::check_count!("output", outputs, 1, ProgramError);
                $crate::check_count!("accumulator", accumulators, 1, DifferentiationError);
                accumulators[0].accumulate(context, outputs[0].clone())
            }
        }
    };

    // This branch implements an operation with no differential dependence by replaying its primal outputs with
    // structural-zero tangents and generating the standard rejecting primitive-transposition rule.
    (@non_differentiable $operation:ident $(,)?) => {
        $crate::impl_non_differentiable_operation!(
            <__R> $operation<__R> where __R: $crate::Type
        );
        $crate::impl_non_transposable_operation!(
            <__R> $operation<__R> where __R: $crate::Type
        );
    };

    // This branch implements a unary result that is constant with respect to its exemplar input. Its JVP has a
    // structural-zero tangent, while transposition returns a structural-zero cotangent shaped by that input.
    (@constant $operation:ident $(,)?) => {
        $crate::impl_non_differentiable_operation!(<__R> $operation<__R>
            where __R: $crate::Type);

        impl<
            __T: $crate::DifferentiableType,
            __R: $crate::Type,
            __V: $crate::Value<Type = __T>,
            __O: $crate::Operation<Type = __T>,
        > $crate::TransposableOperation<__V, __O> for $operation<__R>
        where
            $operation<__R>: $crate::Operation<Type = __T>,
            $crate::TracingContext<__V, __O>: $crate::StagingContext<
                Type = <__V as $crate::Typed>::Type,
                Constant = __V,
                Operation = __O,
            >,
        {
            fn transpose<__D: $crate::TranspositionDriver<__V, __O>>(
                &self,
                _context: &mut $crate::TranspositionContext<__V, __O>,
                _driver: &__D,
                inputs: &[$crate::PartialValue<$crate::Tracer<$crate::TracingContext<__V, __O>>>],
                outputs: &[$crate::MaybeZero<$crate::Tracer<$crate::TracingContext<__V, __O>>>],
                accumulators: &[$crate::CotangentAccumulator],
            ) -> Result<(), $crate::DifferentiationError> {
                $crate::check_count!("input", inputs, 1, ProgramError);
                $crate::check_count!("output", outputs, 1, ProgramError);
                $crate::check_count!("accumulator", accumulators, 1, DifferentiationError);
                Ok(())
            }
        }
    };

    // This branch starts parsing a unary rule, whose single independently lazy tangent contribution may bind
    // its input primal and output primal. The shared parser handles its optional unbraced JVP bounds.
    (@unary $operation:ident, $($tail:tt)*) => {
        $crate::impl_differentiable_elementwise_operation!(
            @public_jvp [unary] [__R] $operation<__R>, $($tail)*
        );
    };

    // This branch starts parsing a binary rule with one independently lazy contribution per input tangent
    // and either a structured or custom primitive-transposition rule.
    (@binary $operation:ident, $($tail:tt)*) => {
        $crate::impl_differentiable_elementwise_operation!(
            @public_jvp [binary] [__R] $operation<__R>, $($tail)*
        );
    };

    // This branch implements a positive unary linear rule. Both its tangent and cotangent pass through unchanged,
    // so the generated implementations need no arithmetic capabilities beyond the operation itself.
    (
        @linear
        $operation:ident,
        rule = [@positive $(,)?] $(,)?
    ) => {
        $crate::impl_differentiable_elementwise_operation! {
            @linear_unary [positive]
            impl<__C, __R> $operation<__R>
            where {}
            transpose_type_bound { $crate::Type }
            transpose_operation_bounds {}
        }
    };

    // This branch implements a negative unary linear rule. Both its tangent and cotangent are negated, so it supplies
    // the shared generator with the `Neg` value capability and `NegOperation` operation-family conversion.
    (
        @linear
        $operation:ident,
        rule = [@negative $(,)?] $(,)?
    ) => {
        $crate::impl_differentiable_elementwise_operation! {
            @linear_unary [negative]
            impl<__C, __R> $operation<__R>
            where {
                <__C as $crate::Domain>::Value: $crate::Neg,
            }
            transpose_type_bound { $crate::DifferentiableType }
            transpose_operation_bounds { + ::std::convert::From<$crate::NegOperation<__T>> }
        }
    };

    // This branch implements a binary linear rule with two positive coefficients. It combines live tangents
    // with addition and forwards the output cotangent positively to each linear input.
    (
        @linear
        $operation:ident,
        rule = [@positive, @positive $(,)?] $(,)?
    ) => {
        $crate::impl_differentiable_elementwise_operation! {
            @linear_binary [positive, positive]
            impl<__C, __R> $operation<__R>
            where { $crate::Add }
            transpose_operation_bounds {}
        }
    };

    // This branch implements a binary linear rule with a positive left coefficient and negative right coefficient.
    // It stages subtraction for the tangent and negates only the right cotangent contribution.
    (
        @linear
        $operation:ident,
        rule = [@positive, @negative $(,)?] $(,)?
    ) => {
        $crate::impl_differentiable_elementwise_operation! {
            @linear_binary [positive, negative]
            impl<__C, __R> $operation<__R>
            where {
                $crate::Neg + $crate::Sub
            }
            transpose_operation_bounds { + ::std::convert::From<$crate::NegOperation<__T>> }
        }
    };

    // This branch implements a binary linear rule with a negative left coefficient and positive right coefficient.
    // It stages the reversed subtraction needed for the tangent and negates only the left cotangent.
    (
        @linear
        $operation:ident,
        rule = [@negative, @positive $(,)?] $(,)?
    ) => {
        $crate::impl_differentiable_elementwise_operation! {
            @linear_binary [negative, positive]
            impl<__C, __R> $operation<__R>
            where {
                $crate::Neg + $crate::Sub
            }
            transpose_operation_bounds { + ::std::convert::From<$crate::NegOperation<__T>> }
        }
    };

    // This branch implements a binary linear rule with two negative coefficients. It negates the sum of live
    // tangents and negates both input cotangent contributions.
    (
        @linear
        $operation:ident,
        rule = [@negative, @negative $(,)?] $(,)?
    ) => {
        $crate::impl_differentiable_elementwise_operation! {
            @linear_binary [negative, negative]
            impl<__C, __R> $operation<__R>
            where {
                $crate::Neg + $crate::Add
            }
            transpose_operation_bounds { + ::std::convert::From<$crate::NegOperation<__T>> }
        }
    };

    // This internal helper branch recognizes a public JVP with an unbraced `where` clause and initializes token-tree
    // bound collection (four token trees per recursion, see the collector arms below). Collection is necessary because
    // `macro_rules!` has no fragment that matches a complete Rust `where` clause while also identifying where the
    // following JVP body begins.
    (
        @public_jvp [$kind:ident] [$($generic:ident),*]
        $operation:ty,
        jvp<$context:ident>
        where
        $($tail:tt)*
    ) => {
        $crate::impl_differentiable_elementwise_operation! {
            @collect_jvp_where [$kind] [$($generic),*] [$context] [$operation] [] $($tail)*
        }
    };

    // This internal helper branch recognizes a public JVP without additional bounds and forwards it directly to
    // normalized rule dispatch. It bypasses the collector so the common boundless form does not take an unnecessary
    // recursive parsing path.
    (
        @public_jvp [$kind:ident] [$($generic:ident),*]
        $operation:ty,
        jvp<$context:ident> { $($jvp:tt)* },
        $($tail:tt)*
    ) => {
        $crate::impl_differentiable_elementwise_operation! {
            @jvp_ready [$kind] [$($generic),*] [$context] [$operation] []
            { $($jvp)* }
            $($tail)*
        }
    };

    // This internal helper branch terminates JVP bound collection when it reaches the brace-delimited JVP expression
    // and forwards the accumulated predicates to normalized rule dispatch. A terminal arm is required to distinguish
    // the body delimiter from ordinary token trees inside the preceding `where` clause.
    (
        @collect_jvp_where
        [$kind:ident] [$($generic:ident),*] [$context:ident] [$operation:ty] [$($bounds:tt)*]
        { $($jvp:tt)* },
        $($tail:tt)*
    ) => {
        $crate::impl_differentiable_elementwise_operation! {
            @jvp_ready [$kind] [$($generic),*] [$context] [$operation] [$($bounds)*]
            { $($jvp)* }
            $($tail)*
        }
    };

    // This internal helper ends JVP bound collection when the rule body follows within one token tree. It appends that
    // token to the accumulator and recurses so that the terminal arm above forwards the rule, which lets the four-token
    // arm below advance without ever consuming the body as a predicate token.
    (
        @collect_jvp_where
        [$kind:ident] [$($generic:ident),*] [$context:ident] [$operation:ty] [$($bounds:tt)*]
        $first:tt { $($body:tt)* } $($tail:tt)*
    ) => {
        $crate::impl_differentiable_elementwise_operation! {
            @collect_jvp_where
            [$kind] [$($generic),*] [$context] [$operation] [$($bounds)* $first] { $($body)* } $($tail)*
        }
    };

    // This internal helper ends JVP bound collection when the rule body follows within two token trees. It appends
    // those tokens to the accumulator and recurses so that the terminal arm above forwards the rule, which lets the
    // four-token arm below advance without ever consuming the body as a predicate token.
    (
        @collect_jvp_where
        [$kind:ident] [$($generic:ident),*] [$context:ident] [$operation:ty] [$($bounds:tt)*]
        $first:tt $second:tt { $($body:tt)* } $($tail:tt)*
    ) => {
        $crate::impl_differentiable_elementwise_operation! {
            @collect_jvp_where
            [$kind] [$($generic),*] [$context] [$operation] [$($bounds)* $first $second] { $($body)* } $($tail)*
        }
    };

    // This internal helper ends JVP bound collection when the rule body follows within three token trees. It appends
    // those tokens to the accumulator and recurses so that the terminal arm above forwards the rule, which lets the
    // four-token arm below advance without ever consuming the body as a predicate token.
    (
        @collect_jvp_where
        [$kind:ident] [$($generic:ident),*] [$context:ident] [$operation:ty] [$($bounds:tt)*]
        $first:tt $second:tt $third:tt { $($body:tt)* } $($tail:tt)*
    ) => {
        $crate::impl_differentiable_elementwise_operation! {
            @collect_jvp_where
            [$kind] [$($generic),*] [$context] [$operation] [$($bounds)* $first $second $third] { $($body)* } $($tail)*
        }
    };

    // This internal helper consumes four token trees from a JVP `where` clause per recursion. Consuming several tokens
    // per step keeps the macro recursion depth well below the default limit for long predicate lists, and the
    // look-ahead arms above guarantee that the rule body is never consumed as a predicate token.
    (
        @collect_jvp_where
        [$kind:ident] [$($generic:ident),*] [$context:ident] [$operation:ty] [$($bounds:tt)*]
        $first:tt $second:tt $third:tt $fourth:tt $($rest:tt)+
    ) => {
        $crate::impl_differentiable_elementwise_operation! {
            @collect_jvp_where
            [$kind] [$($generic),*] [$context] [$operation] [$($bounds)* $first $second $third $fourth] $($rest)*
        }
    };

    // This internal helper branch emits a unary elementwise JVP after the public parser has normalized its optional
    // bounds. It remains a dedicated branch because unary rules have one tangent contribution and always reject
    // transposition, unlike binary rules with structured knownness cases.
    (
        @jvp_ready [unary] [$($generic:ident),*] [$context:ident] [$operation:ty] [$($bounds:tt)*]
        { $($rule:tt)* }
        transpose = @non_linear $(,)?
    ) => {
        $crate::impl_differentiable_operation! {
            @impl_jvp
            impl<$context $(, $generic)*> $operation
            where {
                $($generic: $crate::Type,)*
                <$context as $crate::Domain>::Type: $crate::DifferentiableType,
                <$context as $crate::Domain>::Operation: ::std::convert::From<$operation>,
                <$context as $crate::Domain>::Value:
                    $crate::ElementwiseDerivativeAlignment<<$context as $crate::Domain>::Type>,
                $($bounds)*
            }
            |operation, context, _driver, inputs| {
                $crate::unary_elementwise_jvp(
                    context,
                    operation,
                    inputs,
                    |context, input| {
                        let mut outputs = $crate::Context::bind(
                            context,
                            operation.clone(),
                            Vec::new(),
                            ::std::slice::from_ref(input),
                        )?;
                        $crate::check_count!("output", outputs, 1, ProgramError);
                        Ok(outputs.remove(0))
                    },
                    |jvp_inputs| {
                        $crate::impl_differentiable_elementwise_operation! {
                            @unary_rule operation, jvp_inputs, $($rule)*
                        }
                    },
                )
            }
        }

        $crate::impl_non_transposable_operation!(<$($generic),*> $operation where $($generic: $crate::Type),*);
    };

    // This internal helper branch emits a binary JVP whose operation is explicitly non-linear under transposition, then
    // adds the standard rejecting transposition implementation. Separating this terminal form avoids forcing non-linear
    // operations through the transposition-bound parser.
    (
        @jvp_ready [binary] [$($generic:ident),*] [$context:ident] [$operation:ty] [$($bounds:tt)*]
        { $($jvp:tt)* }
        transpose = @non_linear $(,)?
    ) => {
        $crate::impl_differentiable_elementwise_operation! {
            @binary_jvp
            impl<$context $(, $generic)*> $operation
            where { $($bounds)* }
            jvp { $($jvp)* }
        }

        $crate::impl_non_transposable_operation!(<$($generic),*> $operation where $($generic: $crate::Type),*);
    };

    // This internal helper branch recognizes a binary rule with a transposition implementation and starts collecting
    // its unbraced transposition bounds. The JVP is carried along unchanged so both implementations can be emitted
    // once the transposition body supplies an unambiguous end marker.
    (
        @jvp_ready [binary] [$($generic:ident),*] [$context:ident] [$operation:ty] [$($jvp_bounds:tt)*]
        { $($jvp:tt)* }
        transpose<$value:ident, $operations:ident>
        where
        $($tail:tt)*
    ) => {
        $crate::impl_differentiable_elementwise_operation! {
            @collect_public_transpose_where
            [$($generic),*] [$context] [$operation] [$($jvp_bounds)*] [$($jvp)*]
            [$value] [$operations] [] $($tail)*
        }
    };

    // This internal helper branch ends binary transposition bound collection at the brace-delimited rule body and
    // forwards a normalized representation to code generation. One terminal arm handles both structured cases and
    // the custom closure escape hatch because the braces already provide an unambiguous boundary after an arbitrary
    // `where`.
    (
        @collect_public_transpose_where
        [$($generic:ident),*] [$context:ident] [$operation:ty] [$($jvp_bounds:tt)*] [$($jvp:tt)*]
        [$value:ident] [$operations:ident] [$($transpose_bounds:tt)*]
        { $($transpose_body:tt)* } $(,)?
    ) => {
        $crate::impl_differentiable_elementwise_operation! {
            @binary_ready
            impl<$context $(, $generic)*> $operation
            where { $($jvp_bounds)* }
            {
                jvp { $($jvp)* }
                transpose<$value, $operations>
                where { $($transpose_bounds)* }
                { $($transpose_body)* }
            }
        }
    };

    // This internal helper ends transposition bound collection when the rule body follows within one token tree. It
    // appends that token to the accumulator and recurses so that the terminal arm above forwards the rule, which lets
    // the four-token arm below advance without ever consuming the body as a predicate token.
    (
        @collect_public_transpose_where
        [$($generic:ident),*] [$context:ident] [$operation:ty] [$($jvp_bounds:tt)*] [$($jvp:tt)*]
        [$value:ident] [$operations:ident] [$($transpose_bounds:tt)*]
        $first:tt { $($body:tt)* } $($tail:tt)*
    ) => {
        $crate::impl_differentiable_elementwise_operation! {
            @collect_public_transpose_where
            [$($generic),*] [$context] [$operation] [$($jvp_bounds)*] [$($jvp)*]
            [$value] [$operations] [$($transpose_bounds)* $first] { $($body)* } $($tail)*
        }
    };

    // This internal helper ends transposition bound collection when the rule body follows within two token trees. It
    // appends those tokens to the accumulator and recurses so that the terminal arm above forwards the rule, which lets
    // the four-token arm below advance without ever consuming the body as a predicate token.
    (
        @collect_public_transpose_where
        [$($generic:ident),*] [$context:ident] [$operation:ty] [$($jvp_bounds:tt)*] [$($jvp:tt)*]
        [$value:ident] [$operations:ident] [$($transpose_bounds:tt)*]
        $first:tt $second:tt { $($body:tt)* } $($tail:tt)*
    ) => {
        $crate::impl_differentiable_elementwise_operation! {
            @collect_public_transpose_where
            [$($generic),*] [$context] [$operation] [$($jvp_bounds)*] [$($jvp)*]
            [$value] [$operations] [$($transpose_bounds)* $first $second] { $($body)* } $($tail)*
        }
    };

    // This internal helper ends transposition bound collection when the rule body follows within three token trees. It
    // appends those tokens to the accumulator and recurses so that the terminal arm above forwards the rule, which lets
    // the four-token arm below advance without ever consuming the body as a predicate token.
    (
        @collect_public_transpose_where
        [$($generic:ident),*] [$context:ident] [$operation:ty] [$($jvp_bounds:tt)*] [$($jvp:tt)*]
        [$value:ident] [$operations:ident] [$($transpose_bounds:tt)*]
        $first:tt $second:tt $third:tt { $($body:tt)* } $($tail:tt)*
    ) => {
        $crate::impl_differentiable_elementwise_operation! {
            @collect_public_transpose_where
            [$($generic),*] [$context] [$operation] [$($jvp_bounds)*] [$($jvp)*]
            [$value] [$operations] [$($transpose_bounds)* $first $second $third] { $($body)* } $($tail)*
        }
    };

    // This internal helper consumes four token trees from a transposition `where` clause per recursion. Consuming
    // several tokens per step keeps the macro recursion depth well below the default limit for long predicate lists,
    // and the look-ahead arms above guarantee that the rule body is never consumed as a predicate token.
    (
        @collect_public_transpose_where
        [$($generic:ident),*] [$context:ident] [$operation:ty] [$($jvp_bounds:tt)*] [$($jvp:tt)*]
        [$value:ident] [$operations:ident] [$($transpose_bounds:tt)*]
        $first:tt $second:tt $third:tt $fourth:tt $($rest:tt)+
    ) => {
        $crate::impl_differentiable_elementwise_operation! {
            @collect_public_transpose_where
            [$($generic),*] [$context] [$operation] [$($jvp_bounds)*] [$($jvp)*]
            [$value] [$operations] [$($transpose_bounds)* $first $second $third $fourth] $($rest)*
        }
    };

    // This internal helper branch emits the shared unary linear JVP and transposition algorithms after the public
    // sign-specific arms have supplied their minimal bounds. Keeping the sign as a token lets one shell preserve
    // positive tangents and cotangents or negate negative ones without duplicating both trait implementations.
    (
        @linear_unary [$sign:ident]
        impl<$context:ident $(, $generic:ident)*> $operation:ty
        where { $($jvp_bounds:tt)* }
        transpose_type_bound { $($transpose_type_bound:tt)+ }
        transpose_operation_bounds { $($transpose_operation_bounds:tt)* }
    ) => {
        $crate::impl_differentiable_operation! {
            @impl_jvp
            impl<$context $(, $generic)*> $operation
            where {
                $($generic: $crate::Type,)*
                <$context as $crate::Domain>::Type: $crate::DifferentiableType,
                <$context as $crate::Domain>::Operation: ::std::convert::From<$operation>,
                $($jvp_bounds)*
            }
            |operation, context, _driver, inputs| {
                $crate::check_count!("input", inputs, 1, ProgramError);
                let mut primals = $crate::Context::bind(
                    context.primal(),
                    operation.clone(),
                    Vec::new(),
                    ::std::slice::from_ref(inputs[0].primal()),
                )?;
                $crate::check_count!("output", primals, 1, ProgramError);
                let tangent = match inputs[0].tangent() {
                    $crate::MaybeZero::Zero(target) => $crate::MaybeZero::Zero(target.clone()),
                    $crate::MaybeZero::Value(tangent) => $crate::MaybeZero::Value(
                        $crate::impl_differentiable_elementwise_operation!(@apply_tangent_sign $sign, tangent.clone()),
                    ),
                };
                Ok(vec![$crate::DifferentiationDual::new(primals.remove(0), tangent)?])
            }
        }

        impl<
            __T: $($transpose_type_bound)+,
            $($generic: $crate::Type,)*
            __V: $crate::Value<Type = __T>,
            __O: $crate::Operation<Type = __T> + $crate::OperationProvider<
                __T,
                $crate::AddOperation<__T>,
                Operation = __O,
            > $($transpose_operation_bounds)*,
        > $crate::TransposableOperation<__V, __O> for $operation
        where
            $operation: $crate::Operation<Type = __T>,
            $crate::TracingContext<__V, __O>: $crate::StagingContext<
                Type = <__V as $crate::Typed>::Type,
                Constant = __V,
                Operation = __O,
            >,
        {
            fn transpose<__D: $crate::TranspositionDriver<__V, __O>>(
                &self,
                context: &mut $crate::TranspositionContext<__V, __O>,
                _driver: &__D,
                inputs: &[$crate::PartialValue<$crate::Tracer<$crate::TracingContext<__V, __O>>>],
                outputs: &[$crate::MaybeZero<$crate::Tracer<$crate::TracingContext<__V, __O>>>],
                accumulators: &[$crate::CotangentAccumulator],
            ) -> Result<(), $crate::DifferentiationError> {
                $crate::check_count!("input", inputs, 1, ProgramError);
                $crate::check_count!("output", outputs, 1, ProgramError);
                $crate::check_count!("accumulator", accumulators, 1, DifferentiationError);
                if accumulators[0].is_needed() {
                    // Unary linear operations preserve the cotangent type; only their declared sign changes it.
                    let contribution = outputs[0].clone().map(|cotangent| {
                        $crate::impl_differentiable_elementwise_operation!(
                            @apply_staged_cotangent_sign
                            $sign,
                            cotangent,
                        )
                    });
                    accumulators[0].accumulate(context, contribution)?;
                }
                Ok(())
            }
        }
    };

    // This internal helper branch emits the shared binary linear JVP and transposition algorithms after a public sign
    // rule has selected the minimal arithmetic bounds. The two signs remain explicit because they determine both the
    // natural staged tangent expression and each input's cotangent contribution.
    (
        @linear_binary [$left_sign:ident, $right_sign:ident]
        impl<$context:ident $(, $generic:ident)*> $operation:ty
        where { $($value_bounds:tt)* }
        transpose_operation_bounds { $($transpose_operation_bounds:tt)* }
    ) => {
        $crate::impl_differentiable_operation! {
            @impl_jvp
            impl<$context $(, $generic)*> $operation
            where {
                $($generic: $crate::Type,)*
                <$context as $crate::Domain>::Type: $crate::DifferentiableType,
                <$context as $crate::Domain>::Operation: ::std::convert::From<$operation>,
                <$context as $crate::Domain>::Value: $($value_bounds)*
                    + $crate::ElementwiseDerivativeAlignment<<$context as $crate::Domain>::Type>,
            }
            |operation, context, _driver, inputs| {
                $crate::check_count!("input", inputs, 2, ProgramError);
                let mut primals = $crate::Context::bind(
                    context.primal(),
                    operation.clone(),
                    Vec::new(),
                    &[inputs[0].primal().clone(), inputs[1].primal().clone()],
                )?;
                $crate::check_count!("output", primals, 1, ProgramError);
                let primal = primals.remove(0);
                let target = $crate::DifferentiableType::tangent($crate::Typed::r#type(&primal).as_ref())?;
                let left = inputs[0].tangent().as_value();
                let right = inputs[1].tangent().as_value();
                if $crate::DifferentiableType::is_zero_space(&target) && (left.is_some() || right.is_some()) {
                    return Err($crate::ProgramError::UnsupportedOperation {
                        message: format!(
                            "`{}` output type {} has no tangent space",
                            $crate::Operation::name(operation),
                            $crate::Typed::r#type(&primal),
                        ),
                    }
                    .into());
                }

                // This rule combines live tangents with the operation's natural signed combination (e.g., a single
                // staged `sub` for a `[@positive, @negative]` rule) instead of delegating to `binary_elementwise_jvp`,
                // which always sums its per-side contributions and would therefore stage `add(left, neg(right))` here.
                // Staged tangent program shapes are part of an operation's differentiation contract, so this difference
                // is load-bearing and not a consolidation candidate.
                if left.is_none() && right.is_none() {
                    return Ok(vec![$crate::DifferentiationDual::new(primal, $crate::MaybeZero::Zero(target))?]);
                }
                let tangent_primal = context.primal_to_tangent(primal.clone())?;
                let tangent = match (left, right) {
                    (Some(left), Some(right)) => {
                        let left =
                            $crate::ElementwiseDerivativeAlignment::align_tangent(left, &target, &tangent_primal)?;
                        let right =
                            $crate::ElementwiseDerivativeAlignment::align_tangent(right, &target, &tangent_primal)?;
                        $crate::MaybeZero::Value($crate::impl_differentiable_elementwise_operation!(
                                    @combine_linear_tangents [$left_sign, $right_sign], left, right
                        ))
                    }
                    (Some(tangent), None) => {
                        let tangent =
                            $crate::ElementwiseDerivativeAlignment::align_tangent(tangent, &target, &tangent_primal)?;
                        $crate::MaybeZero::Value($crate::impl_differentiable_elementwise_operation!(
                            @apply_tangent_sign $left_sign, tangent
                        ))
                    }
                    (None, Some(tangent)) => {
                        let tangent =
                            $crate::ElementwiseDerivativeAlignment::align_tangent(tangent, &target, &tangent_primal)?;
                        $crate::MaybeZero::Value($crate::impl_differentiable_elementwise_operation!(
                            @apply_tangent_sign $right_sign, tangent
                        ))
                    }
                    (None, None) => $crate::MaybeZero::Zero(target),
                };
                Ok(vec![$crate::DifferentiationDual::new(primal, tangent)?])
            }
        }

        impl<
            __T: $crate::DifferentiableType,
            $($generic: $crate::Type,)*
            __V: $crate::Value<Type = __T>,
            __O: $crate::Operation<Type = __T> + $crate::OperationProvider<
                __T,
                $crate::AddOperation<__T>,
                Operation = __O,
            > $($transpose_operation_bounds)*,
        > $crate::TransposableOperation<__V, __O> for $operation
        where
            $operation: $crate::Operation<Type = __T>,
            $crate::Tracer<$crate::TracingContext<__V, __O>>: $crate::ElementwiseDerivativeAlignment<__T>,
            $crate::TracingContext<__V, __O>: $crate::StagingContext<
                Type = <__V as $crate::Typed>::Type,
                Constant = __V,
                Operation = __O,
            >,
        {
            fn transpose<__D: $crate::TranspositionDriver<__V, __O>>(
                &self,
                context: &mut $crate::TranspositionContext<__V, __O>,
                _driver: &__D,
                inputs: &[$crate::PartialValue<$crate::Tracer<$crate::TracingContext<__V, __O>>>],
                outputs: &[$crate::MaybeZero<$crate::Tracer<$crate::TracingContext<__V, __O>>>],
                accumulators: &[$crate::CotangentAccumulator],
            ) -> Result<(), $crate::DifferentiationError> {
                $crate::check_count!("input", inputs, 2, ProgramError);
                $crate::check_count!("output", outputs, 1, ProgramError);
                $crate::check_count!("accumulator", accumulators, 2, DifferentiationError);
                if let $crate::MaybeZero::Value(cotangent) = &outputs[0] {
                    // Demand is separate from primal knownness: avoid unalignment and negation for unused inputs.
                    let operation_name = $crate::Operation::name(self);
                    if accumulators[0].is_needed() {
                        let contribution = $crate::impl_differentiable_elementwise_operation!(
                            @linear_transpose_contribution $left_sign, operation_name, &inputs[0], cotangent,
                        );
                        accumulators[0].accumulate(context, contribution)?;
                    }
                    if accumulators[1].is_needed() {
                        let contribution = $crate::impl_differentiable_elementwise_operation!(
                            @linear_transpose_contribution $right_sign, operation_name, &inputs[1], cotangent,
                        );
                        accumulators[1].accumulate(context, contribution)?;
                    }
                }
                Ok(())
            }
        }
    };

    // This internal helper branch combines two positive tangent contributions with addition. A sign-specific expansion
    // keeps the generated program in the operation's natural linear form and requires only `Add` from the value type.
    (@combine_linear_tangents [positive, positive], $left:expr, $right:expr) => { $crate::Add::add(&$left, &$right)? };

    // This internal helper branch subtracts a negative right contribution from a positive left contribution. Emitting
    // `Sub` directly preserves the expected staged program instead of rewriting the rule as addition plus negation.
    (@combine_linear_tangents [positive, negative], $left:expr, $right:expr) => { $crate::Sub::sub(&$left, &$right)? };

    // This internal helper branch subtracts a negative left contribution from a positive right contribution. The
    // reversed input order implements `-left + right` directly while retaining the minimal `Sub` requirement.
    (@combine_linear_tangents [negative, positive], $left:expr, $right:expr) => { $crate::Sub::sub(&$right, &$left)? };

    // This internal helper branch adds two magnitudes and negates the result when both tangent contributions are
    // negative. Keeping this case explicit avoids imposing subtraction bounds that its formula does not use.
    (@combine_linear_tangents [negative, negative], $left:expr, $right:expr) => {
        $crate::Neg::neg(&$crate::Add::add(&$left, &$right)?)?
    };

    // This internal helper branch applies a positive derivative sign as the identity. It pairs with the negative arm so
    // the shared unary and binary generators can select sign behavior without duplicating their surrounding algorithms.
    (@apply_tangent_sign positive, $tangent:expr) => { $tangent };

    // This internal helper branch applies a negative derivative sign with one negation. It is isolated from the
    // positive arm so positive linear rules do not acquire an unnecessary `Neg` bound or staged negation operation.
    (@apply_tangent_sign negative, $tangent:expr) => { $crate::Neg::neg(&$tangent)? };

    // This internal helper branch forwards a positive staged cotangent without requiring a negation operation.
    (@apply_staged_cotangent_sign positive, $cotangent:expr $(,)?) => { $cotangent };

    // This internal helper branch negates a staged cotangent through its tracing context. Tracer unary binding
    // records any error in the builder instead of panicking, and needs no domain-specific capability provider.
    (@apply_staged_cotangent_sign negative, $cotangent:expr $(,)?) => {
        $cotangent.unary($crate::NegOperation::new())
    };

    // This internal helper branch converts one live output cotangent into a signed input contribution for a binary
    // linear rule. It centralizes zero-space validation and broadcast unalignment because both inputs require exactly
    // that boundary handling even though their signs can differ.
    (@linear_transpose_contribution $sign:ident, $operation_name:ident, $input:expr, $cotangent:ident $(,)?) => {{
        let target = $crate::DifferentiableType::cotangent($crate::Typed::r#type($input).as_ref())?;
        if $crate::DifferentiableType::is_zero_space(&target) {
            return Err($crate::ProgramError::UnsupportedOperation {
                message: format!("`{}` input has no cotangent space", $operation_name),
            }
            .into());
        }
        let contribution = $crate::impl_differentiable_elementwise_operation!(
            @apply_staged_cotangent_sign
            $sign,
            $cotangent.clone(),
        );
        $crate::MaybeZero::Value($crate::ElementwiseDerivativeAlignment::unalign_cotangent(&contribution, &target)?)
    }};

    // This internal helper branch generates a binary rule whose transposition supports either input being linear while
    // the other is known. It must remain distinct from one-sided rules because it selects between two user-provided
    // cotangent formulas at runtime and reports the actual unsupported knownness pattern.
    (
        @binary_ready
        impl<$context:ident $(, $generic:ident)*> $operation:ty
        where { $($jvp_bounds:tt)* }
        {
            jvp { $($jvp:tt)* }

            transpose<$value:ident, $operations:ident>
            where { $($transpose_bounds:tt)* }
            {
                [$transpose_left:ident = @linear, $transpose_right:ident = @known] =>
                    |$left_output_cotangent:ident| $left_contribution:expr;
                [$transpose_left_again:ident = @known, $transpose_right_again:ident = @linear] =>
                    |$right_output_cotangent:ident| $right_contribution:expr;
            }
        }
    ) => {
        $crate::impl_differentiable_elementwise_operation! {
            @binary_jvp
            impl<$context $(, $generic)*> $operation
            where { $($jvp_bounds)* }
            jvp { $($jvp)* }
        }

        $crate::impl_differentiable_operation! {
            @impl_transpose
            impl<$value, $operations $(, $generic)*> $operation
            where {
                $($generic: $crate::Type,)*
                $($transpose_bounds)*
            }
            |operation, context, _driver, inputs, outputs, accumulators| {
                $crate::check_count!("input", inputs, 2, ProgramError);
                $crate::check_count!("output", outputs, 1, ProgramError);
                $crate::check_count!("accumulator", accumulators, 2, DifferentiationError);
                let (linear_index, contribution) = match (inputs[0].is_unknown(), inputs[1].is_unknown()) {
                    (true, false) => {
                        let target = $crate::DifferentiableType::cotangent(
                            $crate::Typed::r#type(&inputs[0]).as_ref(),
                        )?;
                        let contribution = match &outputs[0] {
                            $crate::MaybeZero::Zero(_) => $crate::MaybeZero::Zero(target),
                            $crate::MaybeZero::Value($left_output_cotangent) => {
                                if $crate::DifferentiableType::is_zero_space(&target) {
                                    return Err($crate::ProgramError::UnsupportedOperation {
                                        message: format!(
                                            "linear input `{}` of operation `{}` has no cotangent space",
                                            stringify!($transpose_left),
                                            $crate::Operation::name(operation),
                                        ),
                                    }
                                    .into());
                                }
                                // The surrounding knownness match guarantees that this input is known.
                                let $transpose_right = $crate::ElementwiseDerivativeAlignment::align_tangent(
                                    inputs[1].as_known().unwrap(),
                                    $crate::Typed::r#type($left_output_cotangent).as_ref(),
                                    $left_output_cotangent,
                                )?;
                                let contribution = $left_contribution;
                                $crate::MaybeZero::Value(
                                    $crate::ElementwiseDerivativeAlignment::unalign_cotangent(
                                        &contribution,
                                        &target,
                                    )?,
                                )
                            }
                        };
                        (0, contribution)
                    }
                    (false, true) => {
                        let target = $crate::DifferentiableType::cotangent(
                            $crate::Typed::r#type(&inputs[1]).as_ref(),
                        )?;
                        let contribution = match &outputs[0] {
                            $crate::MaybeZero::Zero(_) => $crate::MaybeZero::Zero(target),
                            $crate::MaybeZero::Value($right_output_cotangent) => {
                                if $crate::DifferentiableType::is_zero_space(&target) {
                                    return Err($crate::ProgramError::UnsupportedOperation {
                                        message: format!(
                                            "linear input `{}` of operation `{}` has no cotangent space",
                                            stringify!($transpose_right_again),
                                            $crate::Operation::name(operation),
                                        ),
                                    }
                                    .into());
                                }
                                // The surrounding knownness match guarantees that this input is known.
                                let $transpose_left_again = $crate::ElementwiseDerivativeAlignment::align_tangent(
                                    inputs[0].as_known().unwrap(),
                                    $crate::Typed::r#type($right_output_cotangent).as_ref(),
                                    $right_output_cotangent,
                                )?;
                                let contribution = $right_contribution;
                                $crate::MaybeZero::Value(
                                    $crate::ElementwiseDerivativeAlignment::unalign_cotangent(
                                        &contribution,
                                        &target,
                                    )?,
                                )
                            }
                        };
                        (1, contribution)
                    }
                    (left_is_linear, right_is_linear) => {
                        return Err($crate::ProgramError::UnsupportedOperation {
                            message: format!(
                                "operation `{}` does not support transposition for input pattern [{} = {}, {} = {}]",
                                $crate::Operation::name(operation),
                                stringify!($transpose_left),
                                if left_is_linear { "linear" } else { "known" },
                                stringify!($transpose_right),
                                if right_is_linear { "linear" } else { "known" },
                            ),
                        }
                        .into());
                    }
                };
                accumulators[linear_index].accumulate(context, contribution)
            }
        }
    };

    // This internal helper branch generates a binary rule that can transpose only a linear left input with a known
    // right input. A dedicated branch keeps one-sided operations from pretending to support the mirrored case and
    // avoids requiring a second formula that is mathematically invalid or unavailable.
    (
        @binary_ready
        impl<$context:ident $(, $generic:ident)*> $operation:ty
        where { $($jvp_bounds:tt)* }
        {
            jvp { $($jvp:tt)* }

            transpose<$value:ident, $operations:ident>
            where { $($transpose_bounds:tt)* }
            {
                [$transpose_left:ident = @linear, $transpose_right:ident = @known] =>
                    |$output_cotangent:ident| $contribution:expr;
            }
        }
    ) => {
        $crate::impl_differentiable_elementwise_operation! {
            @binary_jvp
            impl<$context $(, $generic)*> $operation
            where { $($jvp_bounds)* }
            jvp { $($jvp)* }
        }

        $crate::impl_differentiable_operation! {
            @impl_transpose
            impl<$value, $operations $(, $generic)*> $operation
            where {
                $($generic: $crate::Type,)*
                $($transpose_bounds)*
            }
            |operation, context, _driver, inputs, outputs, accumulators| {
                $crate::check_count!("input", inputs, 2, ProgramError);
                $crate::check_count!("output", outputs, 1, ProgramError);
                $crate::check_count!("accumulator", accumulators, 2, DifferentiationError);
                let left_is_linear = inputs[0].is_unknown();
                let right_is_linear = inputs[1].is_unknown();
                if !left_is_linear || right_is_linear {
                    return Err($crate::ProgramError::UnsupportedOperation {
                        message: format!(
                            "operation `{}` does not support transposition for input pattern [{} = {}, {} = {}]",
                            $crate::Operation::name(operation),
                            stringify!($transpose_left),
                            if left_is_linear { "linear" } else { "known" },
                            stringify!($transpose_right),
                            if right_is_linear { "linear" } else { "known" },
                        ),
                    }
                    .into());
                }
                let target = $crate::DifferentiableType::cotangent(
                    $crate::Typed::r#type(&inputs[0]).as_ref(),
                )?;
                let contribution = match &outputs[0] {
                    $crate::MaybeZero::Zero(_) => $crate::MaybeZero::Zero(target),
                    $crate::MaybeZero::Value($output_cotangent) => {
                        if $crate::DifferentiableType::is_zero_space(&target) {
                            return Err($crate::ProgramError::UnsupportedOperation {
                                message: format!(
                                    "linear input `{}` of operation `{}` has no cotangent space",
                                    stringify!($transpose_left),
                                    $crate::Operation::name(operation),
                                ),
                            }
                            .into());
                        }

                        // The known coefficient is a primal value: its reduction state need not match the dual
                        // cotangent's. Let the contribution operation broadcast and promote it without replacing
                        // that state (e.g., division needs a reduced denominator and an unreduced numerator).
                        let coefficient = inputs[1].as_known().unwrap();
                        let coefficient_type = $crate::DifferentiableType::tangent(
                            $crate::Typed::r#type(coefficient).as_ref(),
                        )?;
                        let $transpose_right = if $crate::DifferentiableType::is_zero_space(&coefficient_type) {
                            coefficient.clone()
                        } else {
                            // Widen low-precision coefficients in their own shape and reduction state.
                            $crate::ElementwiseDerivativeAlignment::align_tangent(
                                coefficient,
                                &coefficient_type,
                                coefficient,
                            )?
                        };
                        let contribution = $contribution;
                        $crate::MaybeZero::Value(
                            $crate::ElementwiseDerivativeAlignment::unalign_cotangent(&contribution, &target)?,
                        )
                    }
                };
                accumulators[0].accumulate(context, contribution)
            }
        }
    };

    // This internal helper branch pairs the shared binary JVP generator with a caller-supplied transposition closure.
    // It is the low-level escape hatch for rules whose knownness handling cannot be described by the structured
    // symmetric or one-sided forms above.
    (
        @binary_ready
        impl<$context:ident $(, $generic:ident)*> $operation:ty
        where { $($jvp_bounds:tt)* }
        {
            jvp { $($jvp:tt)* }

            transpose<$value:ident, $operations:ident>
            where { $($transpose_bounds:tt)* }
            {
                |
                    $transpose_self:ident,
                    $transpose_context:ident,
                    $transpose_driver:ident,
                    $transpose_inputs:ident,
                    $outputs:ident,
                    $accumulators:ident
                | $transpose_body:block
            }
        }
    ) => {
        $crate::impl_differentiable_elementwise_operation! {
            @binary_jvp
            impl<$context $(, $generic)*> $operation
            where { $($jvp_bounds)* }
            jvp { $($jvp)* }
        }

        $crate::impl_differentiable_operation! {
            @impl_transpose
            impl<$value, $operations $(, $generic)*> $operation
            where {
                $($generic: $crate::Type,)*
                $($transpose_bounds)*
            }
            |
                $transpose_self,
                $transpose_context,
                $transpose_driver,
                $transpose_inputs,
                $outputs,
                $accumulators
            | $transpose_body
        }
    };

    // This internal helper branch emits the common binary JVP implementation from two per-input tangent formulas. It
    // owns primal replay, derivative alignment, structural-zero handling, and contribution summation so operation rules
    // only state the mathematics unique to each input.
    (
        @binary_jvp
        impl<$context:ident $(, $generic:ident)*> $operation:ty
        where { $($bounds:tt)* }
        jvp {
            |($left_primal_for_left:tt, $left_tangent:ident), ($right_primal_for_left:tt, _)|
                $left_term:expr;
            |($left_primal_for_right:tt, _), ($right_primal_for_right:tt, $right_tangent:ident)|
                $right_term:expr;
        }
    ) => {
        $crate::impl_differentiable_operation! {
            @impl_jvp
            impl<$context $(, $generic)*> $operation
            where {
                $($generic: $crate::Type,)*
                <$context as $crate::Domain>::Type: $crate::DifferentiableType,
                <$context as $crate::Domain>::Operation: ::std::convert::From<$operation>,
                <$context as $crate::Domain>::Value: $crate::Add
                    + $crate::ElementwiseDerivativeAlignment<<$context as $crate::Domain>::Type>,
                $($bounds)*
            }
            |operation, context, _driver, inputs| {
                $crate::binary_elementwise_jvp(
                    context,
                    operation,
                    inputs,
                    |context, left, right| {
                        let mut outputs = $crate::Context::bind(
                            context,
                            operation.clone(),
                            Vec::new(),
                            &[left.clone(), right.clone()],
                        )?;
                        $crate::check_count!("output", outputs, 1, ProgramError);
                        Ok(outputs.remove(0))
                    },
                    |_jvp_inputs, $left_tangent| {
                        $crate::impl_differentiable_elementwise_operation! {
                            @bind_binary_left_primal _jvp_inputs, $left_primal_for_left
                        }
                        $crate::impl_differentiable_elementwise_operation! {
                            @bind_binary_right_primal _jvp_inputs, $right_primal_for_left
                        }
                        Ok($left_term)
                    },
                    |_jvp_inputs, $right_tangent| {
                        $crate::impl_differentiable_elementwise_operation! {
                            @bind_binary_left_primal _jvp_inputs, $left_primal_for_right
                        }
                        $crate::impl_differentiable_elementwise_operation! {
                            @bind_binary_right_primal _jvp_inputs, $right_primal_for_right
                        }
                        Ok($right_term)
                    },
                )
            }
        }
    };

    // This internal helper branch evaluates the ordinary unary rule form, which names the input primal, the live input
    // tangent, and optionally the operation and the output primal. Named primals are bound eagerly when the rule runs.
    (
        @unary_rule $operation:ident, $jvp_inputs:ident,
        |$($operation_binding:ident,)? ($input_primal:tt, $input_tangent:ident) $(-> $output_primal:ident)?|
        $term:expr
    ) => {{
        $(let $operation_binding = $operation;)?
        $crate::impl_differentiable_elementwise_operation! {
            @bind_unary_input_primal $jvp_inputs, $input_primal
        }
        $($crate::impl_differentiable_elementwise_operation! {
            @bind_unary_output_primal $jvp_inputs, $output_primal
        })?
        let $input_tangent = $jvp_inputs.input_tangent()?;
        Ok($term)
    }};

    // This internal helper branch evaluates the unary rule form that receives the operation and the lazy input
    // accessor, so that rules whose formula depends on the operation's configuration only align the primals they use.
    (
        @unary_rule $operation:ident, $jvp_inputs:ident,
        |$operation_binding:ident, $inputs_binding:ident|
        $term:expr
    ) => {{
        let $operation_binding = $operation;
        let $inputs_binding = $jvp_inputs;
        Ok($term)
    }};

    // This internal helper branch handles `_` for a unary input primal by emitting no binding and, importantly,
    // no accessor call. Avoiding the call preserves the DSL's promise that omitted primals are not evaluated
    // unnecessarily.
    (@bind_unary_input_primal $jvp_inputs:ident, _) => {};

    // This internal helper branch binds a named unary input primal through the lazy input accessor. It is separate from
    // the `_` arm so only formulas that reference the primal pay for alignment and possible replay.
    (@bind_unary_input_primal $jvp_inputs:ident, $input_primal:ident) => {
        let $input_primal = $jvp_inputs.input_primal()?;
    };

    // This internal helper branch binds the optional unary output primal at the tangent target type. The whole
    // invocation is conditionally expanded by the caller, so rules without an `-> output` binding never recompute
    // that value.
    (@bind_unary_output_primal $jvp_inputs:ident, $output_primal:ident) => {
        let $output_primal = $jvp_inputs.output_primal_at_tangent_type()?;
    };

    // This internal helper branch handles `_` for a binary left primal by emitting neither a binding nor an accessor
    // call. The explicit arm preserves lazy primal evaluation for tangent formulas that depend only on the right input.
    (@bind_binary_left_primal $jvp_inputs:ident, _) => {};

    // This internal helper branch binds a named binary left primal through the lazy input accessor. It complements the
    // `_` arm so the generated rule evaluates and aligns the left primal only when its formula references it.
    (@bind_binary_left_primal $jvp_inputs:ident, $left_primal:ident) => {
        let $left_primal = $jvp_inputs.left_primal()?;
    };

    // This internal helper branch handles `_` for a binary right primal by emitting neither a binding nor an accessor
    // call. The explicit arm preserves lazy primal evaluation for tangent formulas that depend only on the left input.
    (@bind_binary_right_primal $jvp_inputs:ident, _) => {};

    // This internal helper branch binds a named binary right primal through the lazy input accessor. It complements the
    // `_` arm so the generated rule evaluates and aligns the right primal only when its formula references it.
    (@bind_binary_right_primal $jvp_inputs:ident, $right_primal:ident) => {
        let $right_primal = $jvp_inputs.right_primal()?;
    };

}

/// Implements the [`DifferentiableOperation`](crate::DifferentiableOperation) rule for an operation whose outputs carry
/// no tangent, such as a Boolean-codomain predicate or an explicit gradient barrier. The primal operation is replayed
/// on the input primals, and each output is paired with a structural zero tangent, which stays symbolic and stages
/// nothing. Because such a rule stages no live tangent, an input-bearing operation can never appear on a linear input
/// in a valid tangent program and is typically paired with [`impl_non_transposable_operation!`]. A regionless nullary
/// operation should instead use [`impl_nullary_transposable_operation!`] so that transposition accepts its outputs and
/// returns its empty input-cotangent list. The optional leading generic list declares operation-specific type
/// parameters, and an optional `where` clause can provide any bounds needed to make the operation type well-formed.
///
/// # Parameters
///
///   - `$generic`: Optional operation-specific type parameters used by `$operation`.
///   - `$operation`: The operation type for which the implementation is generated.
///   - `$bounds`: Optional bounds required to make `$operation` well-formed.
#[macro_export]
macro_rules! impl_non_differentiable_operation {
    // This branch accepts a generic operation with additional well-formedness bounds.
    (<$($generic:ident),+> $operation:ty where $($bounds:tt)+) => {
        $crate::impl_non_differentiable_operation!(@impl [$($generic),+] ($operation) { $($bounds)+ });
    };

    // This branch accepts a generic operation whose `Operation` implementation supplies all required bounds.
    (<$($generic:ident),+> $operation:ty $(,)?) => {
        $crate::impl_non_differentiable_operation!(@impl [$($generic),+] ($operation) {});
    };

    // This branch accepts the common non-generic operation form.
    ($operation:ty $(,)?) => {
        $crate::impl_non_differentiable_operation!(@impl [] ($operation) {});
    };

    // This internal helper emits the implementation shared by every public invocation form.
    (@impl [$($generic:ident),*] ($operation:ty) { $($bounds:tt)* }) => {
        impl<__C: $crate::Context $(, $generic)*> $crate::DifferentiableOperation<__C> for $operation
        where
            __C::Type: $crate::DifferentiableType,
            __C::Operation: ::std::convert::From<$operation>,
            $operation: $crate::Operation<Type = __C::Type>,
            $($bounds)*
        {
            #[inline]
            fn jvp<__D: $crate::DifferentiationDriver<__C>, __P: $crate::DifferentiationPolicy<__C>>(
                &self,
                context: &$crate::DifferentiationContext<__C, __P>,
                _driver: &__D,
                inputs: &[$crate::DifferentiationDual<__C::Value>],
            ) -> Result<Vec<$crate::DifferentiationDual<__C::Value>>, $crate::DifferentiationError> {
                let context = context.primal();
                // The outputs carry no tangent. We replay the primal operation on the input primals and pair each
                // output with a structural zero tangent, which stays symbolic and stages nothing.
                $crate::Context::bind(
                    context,
                    self.clone(),
                    ::std::vec::Vec::new(),
                    &inputs.iter().map(|dual| dual.primal().clone()).collect::<Vec<_>>(),
                )?
                .into_iter()
                .map($crate::DifferentiationDual::new_with_zero_tangent)
                .collect()
            }
        }
    };
}

/// Implements the erroring [`TransposableOperation`](crate::TransposableOperation) rule for an operation that is not a
/// linear map on any input. A valid tangent program never contains such an operation on a linear input (its
/// forward mode rule pairs replayed primals with tangents computed by other operations), so the generated rule reports
/// an [`UnsupportedOperation`](crate::ProgramError::UnsupportedOperation) error. The reason non-transposable operations
/// still implement [`TransposableOperation`](crate::TransposableOperation) at all is that transposition is driven
/// through whole operation families. Ryft used to have a separate linear operation family type, but that resulted in
/// overly complicated backend and operation implementations for very little benefit in practice, and so the two
/// families were unified. The optional leading generic list declares operation-specific type parameters, and an
/// optional `where` clause can provide bounds needed to make the operation type well-formed.
///
/// # Parameters
///
///   - `$generic`: Optional operation-specific type parameters used by `$operation`.
///   - `$operation`: The operation type for which the implementation is generated.
///   - `$bounds`: Optional bounds required to make `$operation` well-formed.
#[macro_export]
macro_rules! impl_non_transposable_operation {
    // This branch accepts a generic operation with additional well-formedness bounds.
    (<$($generic:ident),+> $operation:ty where $($bounds:tt)+) => {
        $crate::impl_non_transposable_operation!(@impl [$($generic),+] ($operation) { $($bounds)+ });
    };

    // This branch accepts a generic operation whose `Operation` implementation supplies all required bounds.
    (<$($generic:ident),+> $operation:ty $(,)?) => {
        $crate::impl_non_transposable_operation!(@impl [$($generic),+] ($operation) {});
    };

    // This branch accepts the common non-generic operation form.
    ($operation:ty $(,)?) => {
        $crate::impl_non_transposable_operation!(@impl [] ($operation) {});
    };

    // This internal helper generates the standard unsupported-transposition diagnostic.
    (@impl [$($generic:ident),*] ($operation:ty) { $($bounds:tt)* }) => {
        impl<
            __T: $crate::Type,
            __V: $crate::Value<Type = __T>,
            __O: $crate::Operation<Type = __T>
            $(, $generic)*
        >
            $crate::TransposableOperation<__V, __O> for $operation
        where
            $operation: $crate::Operation<Type = __T>,
            // Stated before the caller's bounds, which need not end with a comma.
            $crate::TracingContext<__V, __O>: $crate::StagingContext<
                Type = <__V as $crate::Typed>::Type,
                Constant = __V,
                Operation = __O,
            >,
            $($bounds)*
        {
            #[inline]
            fn transpose<__D: $crate::TranspositionDriver<__V, __O>>(
                &self,
                _context: &mut $crate::TranspositionContext<__V, __O>,
                _driver: &__D,
                _inputs: &[$crate::PartialValue<$crate::Tracer<$crate::TracingContext<__V, __O>>>],
                _outputs: &[$crate::MaybeZero<$crate::Tracer<$crate::TracingContext<__V, __O>>>],
                _accumulators: &[$crate::CotangentAccumulator],
            ) -> Result<(), $crate::DifferentiationError> {
                Err($crate::ProgramError::UnsupportedOperation {
                    message: format!("operation `{}` is not transposable", $crate::Operation::name(self)),
                }
                .into())
            }
        }
    };
}

/// Implements the [`TransposableOperation`](crate::TransposableOperation) trait for a [`Region`](crate::Region)-less
/// nullary [`Operation`](crate::Operation). The generated implementation validates that the operation application has
/// no inputs, infers and validates its output count, and returns no input cotangents. The optional leading generic list
/// declares operation-specific type parameters; the macro supplies its internal transposition type, value,
/// operation-family, and driver parameters and derives behavioral bounds from [`Operation`](crate::Operation). An
/// optional `where` clause can provide bounds required to make the operation type itself well-formed.
///
/// # Parameters
///
///   - `$generic`: Optional operation-specific type parameters used by `$operation`.
///   - `$operation`: Regionless nullary operation type for which the implementation is generated.
///   - `$bounds`: Optional bounds required to make `$operation` well-formed.
#[macro_export]
macro_rules! impl_nullary_transposable_operation {
    // This branch accepts a generic nullary operation with additional well-formedness bounds.
    (<$($generic:ident),+> $operation:ty where $($bounds:tt)+) => {
        $crate::impl_nullary_transposable_operation!(@impl [$($generic),+] ($operation) { $($bounds)+ });
    };

    // This branch accepts a generic nullary operation whose `Operation` implementation supplies all required bounds.
    (<$($generic:ident),+> $operation:ty $(,)?) => {
        $crate::impl_nullary_transposable_operation!(@impl [$($generic),+] ($operation) {});
    };

    // This branch accepts the common non-generic nullary operation form.
    ($operation:ty $(,)?) => {
        $crate::impl_nullary_transposable_operation!(@impl [] ($operation) {});
    };

    // This internal helper emits the transposition implementation shared by every public invocation form.
    (@impl [$($generic:ident),*] ($operation:ty) { $($bounds:tt)* }) => {
        impl<__T: $crate::Type, __V: $crate::Value<Type = __T>, __O: $crate::Operation<Type = __T> $(, $generic)*>
            $crate::TransposableOperation<__V, __O> for $operation
        where
            $operation: $crate::Operation<Type = __T>,
            // Stated before the caller's bounds, which need not end with a comma.
            $crate::TracingContext<__V, __O>: $crate::StagingContext<
                Type = <__V as $crate::Typed>::Type,
                Constant = __V,
                Operation = __O,
            >,
            $($bounds)*
        {
            #[inline]
            fn transpose<__D: $crate::TranspositionDriver<__V, __O>>(
                &self,
                _context: &mut $crate::TranspositionContext<__V, __O>,
                _driver: &__D,
                inputs: &[$crate::PartialValue<$crate::Tracer<$crate::TracingContext<__V, __O>>>],
                outputs: &[$crate::MaybeZero<$crate::Tracer<$crate::TracingContext<__V, __O>>>],
                accumulators: &[$crate::CotangentAccumulator],
            ) -> Result<(), $crate::DifferentiationError> {
                $crate::check_count!("input", inputs, 0, ProgramError);
                let output_count = $crate::Operation::infer_output_types(self, &[], &[])?.len();
                $crate::check_count!("output", outputs, output_count, ProgramError);
                $crate::check_count!("accumulator", accumulators, 0, DifferentiationError);
                Ok(())
            }
        }
    };
}

/// Implements the [`BatchableOperation`](crate::BatchableOperation) trait for a [`Region`](crate::Region)-less
/// nullary [`Operation`](crate::Operation) according to the selected batching policy.
///
/// The `@replicated` policy interprets the operation once through the parent [`Context`](crate::Context) and marks
/// every output as replicated because the operation is invariant across the mapped axis. It is generic over every
/// [`Context`](crate::Context) whose type matches the operation's native [`Operation::Type`](crate::Operation::Type)
/// and every [`BatchingPolicy`](crate::BatchingPolicy) for that context.
///
/// The `@member<U, P>` policy supports a nullary operation embedded as a member of a parent type universe `U` under
/// batching policy `P`. Although the member operation is nullary in its native type universe, its parent instruction
/// may consume representation inputs. The generated rule requires every such input to be replicated, binds the member
/// operation once in the parent context, and marks every output as replicated. Neither policy assumes a concrete type,
/// value, batch carrier, or batching implementation. Nullary operations whose result depends on the mapped axis, such
/// as [`AxisIndexOperation`](crate::AxisIndexOperation), require a custom batching rule instead.
///
/// The optional leading generic list declares operation-specific type parameters. Behavioral bounds for `@replicated`
/// are derived from [`InterpretableOperation<C>`](crate::InterpretableOperation). An optional `where` clause can
/// provide bounds required to make the operation type itself well-formed.
///
/// # Parameters
///
///   - `@replicated`: Selects batching that evaluates the operation once and marks every output as replicated.
///   - `@member<U, P>`: Selects parent-universe member batching under batching policy `P`, requiring all representation
///     inputs to be replicated.
///   - `$generic`: Optional operation-specific type parameters used by `$operation`.
///   - `$operation`: Regionless nullary operation type for which the implementation is generated.
///   - `$bounds`: Optional bounds required to make `$operation` well-formed.
#[macro_export]
macro_rules! impl_nullary_batchable_operation {
    // This branch accepts a generic member operation with additional well-formedness bounds.
    (@member<$parent:ty, $policy:ty> <$($generic:ident),+> $operation:ty where $($bounds:tt)+) => {
        $crate::impl_nullary_batchable_operation!(
            @impl_member [$($generic),+] ($parent) ($policy) ($operation) { $($bounds)+ }
        );
    };

    // This branch accepts a generic member operation whose type supplies all required bounds.
    (@member<$parent:ty, $policy:ty> <$($generic:ident),+> $operation:ty $(,)?) => {
        $crate::impl_nullary_batchable_operation!(
            @impl_member [$($generic),+] ($parent) ($policy) ($operation) {}
        );
    };

    // This branch accepts the common non-generic member operation form.
    (@member<$parent:ty, $policy:ty> $operation:ty $(,)?) => {
        $crate::impl_nullary_batchable_operation!(@impl_member [] ($parent) ($policy) ($operation) {});
    };

    // This internal helper emits the parent-universe member implementation shared by every public invocation form.
    (@impl_member [$($generic:ident),*] ($parent:ty) ($policy:ty) ($operation:ty) { $($bounds:tt)* }) => {
        impl<__C: $crate::Context<Type = $parent> $(, $generic)*>
            $crate::MemberBatchableOperation<__C, $policy>
            for $operation
        where
            $policy: $crate::BatchingPolicy<__C>,
            __C::Operation: From<$operation>,
            $($bounds)*
        {
            #[inline]
            fn batch_in_parent<__D: $crate::BatchingDriver<__C, $policy>>(
                &self,
                context: &$crate::BatchingContext<__C, $policy>,
                _driver: &__D,
                inputs: &[<$policy as $crate::BatchingPolicy<__C>>::Batch],
            ) -> Result<Option<Vec<<$policy as $crate::BatchingPolicy<__C>>::Batch>>, $crate::BatchingError> {
                for (index, input) in inputs.iter().enumerate() {
                    let axis = <$policy as $crate::BatchingPolicy<__C>>::batch_axis(input);
                    if !axis.is_replicated() {
                        return Err($crate::BatchingError::UnsupportedOperation {
                            message: format!(
                                "member input {} of type {} must be replicated but is mapped at {}",
                                index,
                                <$policy as $crate::BatchingPolicy<__C>>::unbatched_type(input),
                                axis,
                            ),
                        });
                    }
                }
                let inputs = inputs
                    .iter()
                    .map(|input| <$policy as $crate::BatchingPolicy<__C>>::value(input).clone())
                    .collect::<Vec<_>>();
                let outputs = context
                    .parent()
                    .bind(self.clone(), Vec::new(), inputs.as_slice())?
                    .into_iter()
                    .map(<$policy as $crate::BatchingPolicy<__C>>::replicated)
                    .collect::<Vec<_>>();
                Ok(Some(outputs))
            }
        }
    };

    // This branch accepts a generic replicated operation with additional well-formedness bounds.
    (@replicated <$($generic:ident),+> $operation:ty where $($bounds:tt)+) => {
        $crate::impl_nullary_batchable_operation!(@impl_replicated [$($generic),+] ($operation) { $($bounds)+ });
    };

    // This branch accepts a generic replicated operation whose interpretation supplies all required bounds.
    (@replicated <$($generic:ident),+> $operation:ty $(,)?) => {
        $crate::impl_nullary_batchable_operation!(@impl_replicated [$($generic),+] ($operation) {});
    };

    // This branch accepts the common non-generic replicated operation form.
    (@replicated $operation:ty $(,)?) => {
        $crate::impl_nullary_batchable_operation!(@impl_replicated [] ($operation) {});
    };

    // This internal helper emits the replicated batching implementation shared by every public invocation form.
    (@impl_replicated [$($generic:ident),*] ($operation:ty) { $($bounds:tt)* }) => {
        impl<__C: $crate::Context, __P: $crate::BatchingPolicy<__C> $(, $generic)*>
            $crate::BatchableOperation<__C, __P>
            for $operation
        where
            $operation: $crate::Operation<Type = __C::Type> + $crate::InterpretableOperation<__C>,
            $($bounds)*
        {
            #[inline]
            fn batch<__D: $crate::BatchingDriver<__C, __P>>(
                &self,
                context: &$crate::BatchingContext<__C, __P>,
                _driver: &__D,
                inputs: &[__P::Batch],
            ) -> Result<Vec<__P::Batch>, $crate::BatchingError> {
                $crate::check_count!("input", inputs, 0, ProgramError);
                Ok($crate::InterpretableOperation::interpret(
                    self,
                    context.parent(),
                    &$crate::EmptyRegionDriver,
                    &[],
                )?
                .into_iter()
                .map(__P::replicated)
                .collect::<Vec<_>>())
            }
        }
    };
}

/// Implements a foreign `std::ops` operator trait as panicking sugar for the four core transform tracer types (i.e.,
/// [`Tracer`](crate::Tracer), [`PartialTracer`](crate::PartialTracer), [`BatchingTracer`](crate::BatchingTracer), and
/// [`DifferentiationTracer`](crate::DifferentiationTracer)) and for [`ProjectedValue`](crate::ProjectedValue) member
/// views by binding the operation through each value's own context.
///
/// The operator traits (i.e., `std::ops::Add`, `std::ops::Neg`, `std::ops::BitAnd`, etc.) are foreign and so a single
/// `impl<V: Value>` blanket implementation (i.e., the shape used for the fallible in-crate capability traits) is not
/// allowed due to the orphan rule. This macro stamps out the implementations that a blanket would otherwise cover,
/// each delegating to one fallible capability whose provider selects the operation for the value's
/// [`Type`](crate::Type) family, so that operation selection and error behavior are defined in one place.
/// Note also that because an operator must return `Self`, the two error modes differ by value family and cannot be
/// collapsed: a staged [`Tracer`](crate::Tracer) _poisons_ itself on a failed capability, so that the error surfaces
/// later at tracing boundaries, whereas [`BatchingTracer`](crate::BatchingTracer),
/// [`DifferentiationTracer`](crate::DifferentiationTracer), [`PartialTracer`](crate::PartialTracer) (for which a
/// mixed known/unknown bind residualizes rather than fails, so a failure is a genuine type error), projected member
/// views, and concrete [`ArrayIrValue`](crate::ArrayIrValue)s (which also get the operators here) have no deferral
/// point and panic with the capability's error immediately. Every operator applies for whichever universe the
/// capability covers, so tracers over array IR contexts and over any [`BatchingPolicy`](crate::BatchingPolicy) gain the
/// operator together with the capability.
///
/// # Parameters
///
///   - `@unary` / `@binary`: Selects the operator shape to stamp out.
///     `@unary` produces `fn(self) -> Self` operators and `@binary` produces `fn(self, Self) -> Self` operators.
///   - `$trait`: Path to the foreign `std::ops` operator trait to implement (e.g., `std::ops::Add`).
///   - `$method`: Identifier of the operator trait method to define (e.g., `add`).
///   - `$capability`: Path to the fallible value capability that implements the operator (e.g., `Add`).
///   - `$capability_method`: Identifier of the capability function that implements the operator (e.g., `add`). It
///     differs from `$method` for operators such as `std::ops::BitAnd`, whose `bitand` is implemented by `And::and`.
#[macro_export]
macro_rules! impl_tracer_operator {
    // This branch layers panicking unary operator sugar over one fallible value capability for every tracer family.
    (@unary $trait:path, $method:ident, $capability:path, $capability_method:ident $(,)?) => {
        impl<__T: $crate::Type, __V> $trait for $crate::ProjectedValue<__T, __V>
        where
            $crate::ProjectedValue<__T, __V>: $crate::Value<Type = __T> + $capability,
        {
            type Output = Self;

            #[inline]
            #[track_caller]
            fn $method(self) -> Self {
                match <Self as $capability>::$capability_method(&self) {
                    Ok(output) => output,
                    Err(error) => panic!("{error}"),
                }
            }
        }

        impl<__C: $crate::StagingContext> $trait for $crate::Tracer<__C>
        where
            Self: $capability,
        {
            type Output = Self;

            #[inline]
            #[track_caller]
            fn $method(self) -> Self {
                let input_type = $crate::Typed::r#type(&self);
                match <Self as $capability>::$capability_method(&self) {
                    Ok(output) => output,
                    Err(error) => {
                        $crate::StagingContext::error(self.context(), error);
                        $crate::Tracer::new(
                            self.context().clone(),
                            $crate::TracerState::Poison,
                            input_type.into_owned(),
                        )
                    }
                }
            }
        }

        impl<__C: $crate::Context> $trait for $crate::PartialTracer<__C>
        where
            Self: $capability,
        {
            type Output = Self;

            #[inline]
            #[track_caller]
            fn $method(self) -> Self {
                match <Self as $capability>::$capability_method(&self) {
                    Ok(output) => output,
                    Err(error) => panic!("{error}"),
                }
            }
        }

        impl<__C: $crate::Context, __P: $crate::BatchingPolicy<__C>> $trait for $crate::BatchingTracer<__C, __P>
        where
            Self: $capability,
        {
            type Output = Self;

            #[inline]
            #[track_caller]
            fn $method(self) -> Self {
                match <Self as $capability>::$capability_method(&self) {
                    Ok(output) => output,
                    Err(error) => panic!("{error}"),
                }
            }
        }

        impl<__C: $crate::Context, __P: $crate::DifferentiationPolicy<__C>> $trait
            for $crate::DifferentiationTracer<__C, __P>
        where
            Self: $capability,
        {
            type Output = Self;

            #[inline]
            #[track_caller]
            fn $method(self) -> Self {
                match <Self as $capability>::$capability_method(&self) {
                    Ok(output) => output,
                    Err(error) => panic!("{error}"),
                }
            }
        }

        impl<__A: $crate::Value<Type = $crate::arrays::ArrayType>> $trait for $crate::arrays::ArrayIrValue<__A>
        where
            Self: $capability,
        {
            type Output = Self;

            #[inline]
            #[track_caller]
            fn $method(self) -> Self {
                match <Self as $capability>::$capability_method(&self) {
                    Ok(output) => output,
                    Err(error) => panic!("{error}"),
                }
            }
        }
    };

    // Arithmetic also supplies borrowed and scalar operands, using the same families and error handling.
    (@binary $trait:path, $method:ident, $capability:path, $capability_method:ident $(,)?) => {
        $crate::impl_tracer_operator!(@families [$trait, $method, $capability, $capability_method]);
    };

    (@families $args:tt) => {
        $crate::impl_tracer_operator!(@impl $args panic [__T: $crate::Type, __V] $crate::ProjectedValue<__T, __V>);
        $crate::impl_tracer_operator!(@impl $args stage [__C: $crate::StagingContext] $crate::Tracer<__C>);
        $crate::impl_tracer_operator!(@impl $args panic [__C: $crate::Context] $crate::PartialTracer<__C>);
        $crate::impl_tracer_operator!(@impl $args panic
            [__C: $crate::Context, __P: $crate::BatchingPolicy<__C>] $crate::BatchingTracer<__C, __P>);
        $crate::impl_tracer_operator!(@impl $args panic
            [__C: $crate::Context, __P: $crate::DifferentiationPolicy<__C>] $crate::DifferentiationTracer<__C, __P>);
        $crate::impl_tracer_operator!(@impl $args panic
            [__A: $crate::Value<Type = $crate::ArrayType>] $crate::ArrayIrValue<__A>);
    };

    // Owned and borrowed inputs pass through unchanged. Scalar operands are prepared by the receiver.
    (@arithmetic $mode:ident [$($generics:tt)*] $value:ty) => {
        impl<$($generics)*> $crate::ArithmeticOperand<Self> for $value {
            type Operand = Self;

            #[inline]
            fn operand(&self, other: Self) -> Result<Self, $crate::ProgramError> {
                Ok(other)
            }
        }

        impl<'a, $($generics)*> $crate::ArithmeticOperand<&'a Self> for $value {
            type Operand = &'a Self;

            #[inline]
            fn operand(&self, other: &'a Self) -> Result<&'a Self, $crate::ProgramError> {
                Ok(other)
            }
        }

        $crate::impl_tracer_operator!(@arithmetic_binary Add, add, $mode [$($generics)*] $value);
        $crate::impl_tracer_operator!(@arithmetic_binary Sub, sub, $mode [$($generics)*] $value);
        $crate::impl_tracer_operator!(@arithmetic_binary Mul, mul, $mode [$($generics)*] $value);
        $crate::impl_tracer_operator!(@arithmetic_binary Div, div, $mode [$($generics)*] $value);
        $crate::impl_tracer_operator!(@arithmetic_binary Rem, rem, $mode [$($generics)*] $value);
    };

    (@arithmetic_binary $op:ident, $method:ident, $mode:ident [$($generics:tt)*] $value:ty) => {
        impl<R, $($generics)*> std::ops::$op<R> for &$value
        where
            $value: $crate::$op + $crate::ArithmeticOperand<R>,
        {
            type Output = $value;

            #[inline]
            #[track_caller]
            fn $method(self, right: R) -> Self::Output {
                let result = $crate::ArithmeticOperand::operand(self, right)
                    .and_then(|right| $crate::$op::$method(self, std::borrow::Borrow::borrow(&right)));
                $crate::impl_tracer_operator!(@result $mode self, result)
            }
        }

        impl<R, $($generics)*> std::ops::$op<R> for $value
        where
            Self: $crate::$op + $crate::ArithmeticOperand<R>,
        {
            type Output = Self;

            #[inline]
            #[track_caller]
            fn $method(self, right: R) -> Self {
                std::ops::$op::$method(&self, right)
            }
        }

        $crate::dispatch_on_array_element_type!(@numeric @each impl_tracer_operator!(
            @scalar [$op, $method, $mode [$($generics)*] $value]
        ));
    };

    // Rust's orphan rules require a concrete scalar type before the first local type in an operator implementation.
    (@scalar [$op:ident, $method:ident, $mode:ident [$($generics:tt)*] $value:ty], $scalar:ty) => {
        impl<$($generics)*> std::ops::$op<&$value> for $scalar
        where
            $value: $crate::$op + $crate::ArithmeticOperand<$scalar>,
        {
            type Output = $value;

            #[inline]
            #[track_caller]
            fn $method(self, right: &$value) -> Self::Output {
                let result = $crate::ArithmeticOperand::operand(right, self)
                    .and_then(|left| $crate::$op::$method(std::borrow::Borrow::borrow(&left), right));
                $crate::impl_tracer_operator!(@result $mode right, result)
            }
        }

        impl<$($generics)*> std::ops::$op<$value> for $scalar
        where
            $value: $crate::$op + $crate::ArithmeticOperand<$scalar>,
        {
            type Output = $value;

            #[inline]
            #[track_caller]
            fn $method(self, right: $value) -> Self::Output {
                <Self as std::ops::$op<&$value>>::$method(self, &right)
            }
        }
    };

    (@impl [arithmetic] $mode:ident [$($generics:tt)*] $value:ty) => {
        impl<$($generics)*> $crate::ScalarOperand for $value {}

        $crate::impl_tracer_operator!(@arithmetic $mode [$($generics)*] $value);
    };

    (@impl [$trait:path, $method:ident, $capability:path, $capability_method:ident]
        $mode:ident [$($generics:tt)*] $value:ty
    ) => {
        impl<$($generics)*> $trait for $value
        where
            Self: $capability,
        {
            type Output = Self;

            #[inline]
            #[track_caller]
            fn $method(self, right: Self) -> Self {
                let result = <Self as $capability>::$capability_method(&self, &right);
                $crate::impl_tracer_operator!(@result $mode &self, result)
            }
        }
    };

    (@result panic $left:expr, $result:expr) => {
        match $result {
            Ok(output) => output,
            Err(error) => panic!("{error}"),
        }
    };

    (@result stage $left:expr, $result:expr) => {
        match $result {
            Ok(output) => output,
            Err(error) => {
                $crate::StagingContext::error($left.context(), error);
                $crate::Tracer::new(
                    $left.context().clone(),
                    $crate::TracerState::Poison,
                    $crate::Typed::r#type($left).into_owned(),
                )
            }
        }
    };
}

/// Implements a foreign `std::ops` operator trait as panicking sugar for [`Parameterwise`](crate::Parameterwise)
/// structures by applying the operator of their parameter type to every parameter. Binary operators are implemented
/// both between two structures, whose parameter paths must match, and between a structure and a single parameter on
/// the right, which is broadcast to every parameter of the structure. The operators panic on structure mismatches,
/// while failures of the parameter operators follow the error modes of the parameter type (e.g., staged
/// [`Tracer`](crate::Tracer)s poison themselves instead of panicking). The operators consume their structures and
/// move each parameter into the by-value operator of `P`, so that unary and structure-to-structure operators neither
/// clone parameters nor require `P: Clone`. Only the broadcast operators clone their right parameter, once per
/// parameter of the structure.
///
/// # Parameters
///
///   - `@unary` / `@binary`: Selects the operator shape to stamp out.
///   - `$trait`: Name of the foreign `std::ops` operator trait to implement (e.g., `Add`).
///   - `$method`: Identifier of the operator trait method to define (e.g., `add`).
#[macro_export]
macro_rules! impl_parameterwise_operator {
    // This branch applies a unary operator to every parameter of a structure.
    (@unary $trait:ident, $method:ident $(,)?) => {
        impl<__P: $crate::Parameter + std::ops::$trait<Output = __P>, __S: $crate::Parameterized<__P>> std::ops::$trait
            for $crate::Parameterwise<__P, __S>
        {
            type Output = Self;

            #[inline]
            fn $method(self) -> Self {
                let value = self.into_inner();
                let structure = value.parameter_structure();
                let parameters = value.into_parameters().map(<__P as std::ops::$trait>::$method);
                Self::new(__S::from_parameters(structure, parameters).unwrap())
            }
        }
    };

    // This branch applies a binary operator to corresponding parameters, or to every parameter and a broadcast one.
    (@binary $trait:ident, $method:ident $(,)?) => {
        impl<__P: $crate::Parameter + std::ops::$trait<Output = __P>, __S: $crate::Parameterized<__P>> std::ops::$trait
            for $crate::Parameterwise<__P, __S>
        {
            type Output = Self;

            #[inline]
            fn $method(self, right: Self) -> Self {
                let (left, right) = (self.into_inner(), right.into_inner());
                if !left.parameter_paths().eq(right.parameter_paths()) {
                    panic!("binary parameterwise operation inputs must have the same parameter structure");
                }
                let structure = left.parameter_structure();
                let parameters = left
                    .into_parameters()
                    .zip(right.into_parameters())
                    .map(|(left, right)| <__P as std::ops::$trait>::$method(left, right));
                Self::new(__S::from_parameters(structure, parameters).unwrap())
            }
        }

        impl<__P: Clone + $crate::Parameter + std::ops::$trait<Output = __P>, __S: $crate::Parameterized<__P>>
            std::ops::$trait<__P> for $crate::Parameterwise<__P, __S>
        {
            type Output = Self;

            #[inline]
            fn $method(self, right: __P) -> Self {
                let left = self.into_inner();
                let structure = left.parameter_structure();
                let parameters =
                    left.into_parameters().map(|left| <__P as std::ops::$trait>::$method(left, right.clone()));
                Self::new(__S::from_parameters(structure, parameters).unwrap())
            }
        }
    };
}

/// Checks exact type inference behavior for a concrete, regionless [`Operation`](crate::Operation). Each ordinary case
/// declares `input_types` and either the expected `output_types` or exact [`TypeError`](crate::TypeError) message.
/// Cases are expanded independently, so one invocation may cover different [`Type`](crate::Type) families such as
/// [`DataType`](crate::DataType) and [`ArrayType`](crate::ArrayType). A case whose input and output types do not
/// identify the family, most commonly an empty-input error case, may declare it explicitly with `type = ...`. The
/// `@elementwise @unary` and `@elementwise @binary` selectors check an elementwise operation's data type inference
/// together with its lifting to representative, metadata-bearing [`ArrayType`](crate::ArrayType)s. Their successful
/// cases declare input element data types and the expected output element data type; rejected cases declare the exact
/// data type inference diagnostic. The macro also provides selectors for shared sharding rejection contracts whose
/// generated mesh fixtures would otherwise obscure the behavior under test:
///
///   - `@elementwise @unary`: Checks unary element type inference and successful array type lifting.
///   - `@elementwise @binary`: Checks binary element type inference and successful array type lifting.
///   - `@reject @unreduced`: Checks that array inputs carrying an unreduced mesh axis are rejected.
///   - `@reject @mismatched_reduced`: Checks both input orders for a binary operation whose inputs must carry the same
///     reduced-axis markers.
///
/// # Examples
///
/// This example checks both successful and rejected type inference for the elementwise
/// [`AddOperation`](crate::AddOperation):
///
/// ```rust
/// # use ryft_core::arrays::DataType;
/// # use ryft_core::{AddOperation, check_operation_type_inference};
///
/// check_operation_type_inference!(
///     @elementwise @binary,
///     operation = AddOperation,
///     cases = [
///         {
///             input_data_types = [DataType::F32, DataType::F64],
///             output_data_types = [DataType::F64],
///         },
///         {
///             input_data_types = [DataType::Boolean, DataType::Boolean],
///             error = "`add` does not support input data type `bool`",
///         },
///     ],
/// );
/// ```
///
/// This example uses a generated sharding fixture to check the unreduced-input rejection contract
/// of [`SinOperation`](crate::SinOperation):
///
/// ```rust
/// # use ryft_core::arrays::{ArrayType, DataType};
/// # use ryft_core::{SinOperation, check_operation_type_inference};
///
/// check_operation_type_inference!(
///     @reject @unreduced,
///     operation = SinOperation::<ArrayType>::new(),
///     input_types = [ArrayType::scalar(DataType::F64)],
/// );
/// ```
///
/// # Parameters
///
///   - `$selector`: Optional generated type inference contract: `@elementwise @unary`, `@elementwise @binary`,
///     `@reject @unreduced`, or `@reject @mismatched_reduced`.
///   - `operation = $operation`: [`Operation`](crate::Operation) expression evaluated once per macro invocation.
///   - `cases = $cases`: Type inference test cases. Ordinary cases use `input_types` and either `output_types` or
///     `error`; elementwise cases use the corresponding element data type fields documented below.
///   - `type = $type`: Optional explicit [`Type`](crate::Type) family for a case whose other expressions cannot
///     determine the operation implementation.
///   - `input_types = $input_types`: Input types used by one ordinary case or by the selected generated rejection
///     check, in operation input order.
///   - `output_types = $output_types`: Expected output types for one successful ordinary case, in result order.
///   - `error = $error`: Exact [`TypeError`](crate::TypeError) message expected from one rejected ordinary case.
///   - `input_data_types = $input_data_types`: Input element data types used by an elementwise case. Unary cases
///     contain one data type, while binary cases contain two.
///   - `output_data_types = $output_data_types`: Expected output element data types for a successful elementwise
///     case, in result order.
#[macro_export]
macro_rules! check_operation_type_inference {
    // This branch checks unary element type cases and lifts every successful case through a representative array type.
    // It leaves rejected cases in the data type universe because custom array inference may own a more specific error.
    (
        @elementwise @unary,
        operation = $operation:ident,
        cases = [$( { $($case:tt)* } ),+ $(,)?] $(,)?
    ) => {{
        let data_operation = $operation::<$crate::arrays::DataType>::new();
        $($crate::check_operation_type_inference!(
            @elementwise_unary_case data_operation, $operation, { $($case)* }
        );)+
    }};

    // This branch checks binary element type cases and lifts every successful case through matching representative
    // array structures. Using matching structures keeps the contract valid for elementwise operations that deliberately
    // impose stricter array relationships than ordinary broadcasting.
    (
        @elementwise @binary,
        operation = $operation:ident,
        cases = [$( { $($case:tt)* } ),+ $(,)?] $(,)?
    ) => {{
        let data_operation = $operation::<$crate::arrays::DataType>::new();
        $($crate::check_operation_type_inference!(
            @elementwise_binary_case data_operation, $operation, { $($case)* }
        );)+
    }};

    // This branch checks one or more exact regionless type inference cases. It evaluates the operation once and
    // delegates each heterogeneous success or error case to an internal assertion branch.
    (
        operation = $operation:expr,
        cases = [$( { $($case:tt)* } ),+ $(,)?] $(,)?
    ) => {{
        let operation = $operation;
        $($crate::check_operation_type_inference!(@case operation, { $($case)* });)+
    }};

    // This branch generates an unreduced sharding fixture for every declared input and checks the standard
    // rejection used by operations that cannot consume partial sums.
    (
        @reject @unreduced,
        operation = $operation:expr,
        input_types = [$($input_type:expr),+ $(,)?] $(,)?
    ) => {
        $crate::macros::checks::check_unreduced_input_rejection(&$operation, vec![$($input_type),+])
    };

    // This branch generates both input orderings with mismatched reduced-axis markers and checks that a binary
    // operation rejects each ordering with the same diagnostic.
    (
        @reject @mismatched_reduced,
        operation = $operation:expr,
        input_types = [$left_type:expr, $right_type:expr $(,)?] $(,)?
    ) => {
        $crate::macros::checks::check_mismatched_reduced_input_rejection(&$operation, $left_type, $right_type)
    };

    // This internal branch checks a successful explicitly typed case. The type annotation disambiguates applications
    // with no input or output expressions from which Rust could infer the operation's `Type` family.
    (
        @case $operation:ident,
        {
            type = $type:ty,
            input_types = [$($input_type:expr),* $(,)?],
            output_types = [$($output_type:expr),* $(,)?] $(,)?
        }
    ) => {
        {
            // Binding the input types keeps a single cloned input type from reading as a needlessly cloned slice.
            let input_types = [$($input_type),*];
            $crate::macros::checks::check_type_inference(&$operation, &input_types, Ok(vec![$($output_type),*]))
        }
    };

    // This internal branch checks a successful unary element type case in both the data type and array type universes.
    // The array fixture carries shape, layout, and memory metadata so the assertion also verifies structural lifting.
    (
        @elementwise_unary_case $data_operation:ident, $operation:ident,
        {
            input_data_types = [$input_data_type:expr $(,)?],
            output_data_types = [$($output_data_type:expr),* $(,)?] $(,)?
        }
    ) => {
        $crate::macros::checks::check_elementwise_unary_type_inference(
            &$data_operation,
            &$operation::<$crate::arrays::ArrayType>::new(),
            $input_data_type,
            ::std::vec![$($output_data_type),*],
        )
    };

    // This internal branch checks a rejected unary element type case and compares the exact operation-owned diagnostic.
    (
        @elementwise_unary_case $data_operation:ident, $operation:ident,
        {
            input_data_types = [$input_data_type:expr $(,)?],
            error = $message:expr $(,)?
        }
    ) => {
        $crate::check_operation_type_inference!(@case $data_operation, {
            input_types = [$input_data_type],
            error = $message,
        });
    };

    // This internal branch checks a successful binary element type case in both universes. Matching array structures
    // isolate element type lifting from the separately tested shared broadcasting contract.
    (
        @elementwise_binary_case $data_operation:ident, $operation:ident,
        {
            input_data_types = [$left_data_type:expr, $right_data_type:expr $(,)?],
            output_data_types = [$($output_data_type:expr),* $(,)?] $(,)?
        }
    ) => {
        $crate::macros::checks::check_elementwise_binary_type_inference(
            &$data_operation,
            &$operation::<$crate::arrays::ArrayType>::new(),
            [$left_data_type, $right_data_type],
            ::std::vec![$($output_data_type),*],
        )
    };

    // This internal branch checks a rejected binary element type case and compares the exact operation-owned diagnostic.
    (
        @elementwise_binary_case $data_operation:ident, $operation:ident,
        {
            input_data_types = [$left_data_type:expr, $right_data_type:expr $(,)?],
            error = $message:expr $(,)?
        }
    ) => {
        $crate::check_operation_type_inference!(@case $data_operation, {
            input_types = [$left_data_type, $right_data_type],
            error = $message,
        });
    };

    // This internal branch checks a rejected explicitly typed case. It provides the same disambiguation as the typed
    // success branch while retaining exact comparison of the operation-owned diagnostic.
    (
        @case $operation:ident,
        {
            type = $type:ty,
            input_types = [$($input_type:expr),* $(,)?],
            error = $message:expr $(,)?
        }
    ) => {
        {
            // Binding the input types keeps a single cloned input type from reading as a needlessly cloned slice.
            let input_types = [$($input_type),*];
            $crate::macros::checks::check_type_inference(
                &$operation,
                &input_types,
                Err($crate::programs::types::TypeError::invalid(
                    ::core::convert::Into::<::std::string::String>::into($message),
                )),
            )
        }
    };

    // This internal branch checks a successful ordinary case by inferring with no attached regions and comparing the
    // complete ordered output-type vector. Keeping success separate lets callers use natural `output_types` syntax.
    (
        @case $operation:ident,
        {
            input_types = [$($input_type:expr),* $(,)?],
            output_types = [$($output_type:expr),* $(,)?] $(,)?
        }
    ) => {
        {
            // Binding the input types keeps a single cloned input type from reading as a needlessly cloned slice.
            let input_types = [$($input_type),*];
            $crate::macros::checks::check_type_inference(&$operation, &input_types, Ok(vec![$($output_type),*]))
        }
    };

    // This internal branch checks a rejected ordinary case against its complete `TypeError` message. It is distinct
    // from the success branch so diagnostics remain exact without making callers construct the error wrapper.
    (
        @case $operation:ident,
        {
            input_types = [$($input_type:expr),* $(,)?],
            error = $message:expr $(,)?
        }
    ) => {
        {
            // Binding the input types keeps a single cloned input type from reading as a needlessly cloned slice.
            let input_types = [$($input_type),*];
            $crate::macros::checks::check_type_inference(
                &$operation,
                &input_types,
                Err($crate::programs::types::TypeError::invalid(
                    ::core::convert::Into::<::std::string::String>::into($message),
                )),
            )
        }
    };
}

/// Checks how a concrete [`Operation`](crate::Operation) behaves under partial evaluation. The concise `inputs`
/// and `expected` form checks the default rule for a single-output operation under which all-known inputs fold the
/// operation, every individual unknown-input position residualizes it, and an all-unknown input set does the same.
/// The explicit form builds a one-instruction program for each case and checks its output classification, residual
/// instruction count, and replayed values. Inputs use `(@known, value)` or `(@unknown(type = ..., replay = ...))`.
/// Outputs use `(@known, value)` or `(@residual, value)`. The default form uses the eager [`Array`](crate::Array)
/// reference backend, while `backend = (Value, Operation)` supports other value and operation families.
///
/// # Examples
///
/// This is an example of how to use this macro to check the elementwise [`NegOperation`](crate::NegOperation):
///
/// ```rust
/// # use ryft_core::{Array, NegOperation, check_operation_partial_evaluation};
/// check_operation_partial_evaluation!(
///     operation = NegOperation::new(),
///     inputs = [Array::scalar(2.0).unwrap()],
///     expected = Array::scalar(-2.0).unwrap(),
/// );
/// ```
///
/// For more control, explicit cases specify the partial-evaluation state of every input and expected output. In the
/// following example, the left input is known while the right input is unknown. Partial evaluation must therefore leave
/// one residual instruction and classify its output as residual. The `replay` value is then supplied for the unknown
/// input when interpreting that residual program, and the resulting output is compared with the declared value:
///
/// ```rust
/// # use ryft_core::arrays::{ArrayType, DataType};
/// # use ryft_core::{AddOperation, Array, check_operation_partial_evaluation};
///
/// check_operation_partial_evaluation!(
///     operation = AddOperation::new(),
///     cases = [{
///         inputs = [
///             (@known, Array::scalar(2.0).unwrap()),
///             (@unknown(type = ArrayType::scalar(DataType::F64), replay = Array::scalar(3.0).unwrap())),
///         ],
///         outputs = [(@residual, Array::scalar(5.0).unwrap())],
///         residual_instructions = 1,
///     }],
/// );
/// ```
///
/// # Parameters
///
///   - `operation = $operation`: [`Operation`](crate::Operation) expression evaluated once per macro invocation.
///   - `inputs = $inputs`: Concrete inputs checked by the concise default-rule form.
///   - `expected = $expected`: Expected concrete output of the concise default-rule form.
///   - `cases = $cases`: Explicit partial-evaluation cases, including expected output classifications and residual
///     instruction counts.
///   - `backend = ($value, $operation_family)`: Optional value and operation-family types used to construct programs
///     for downstream operation families.
#[macro_export]
macro_rules! check_operation_partial_evaluation {
    // This branch checks the standard fold-or-residualize contract using the array reference backend.
    (
        operation = $operation:expr,
        inputs = [$($input:expr),+ $(,)?],
        expected = $expected:expr $(,)?
    ) => {
        $crate::macros::checks::check_default_partial_evaluation(
            ::core::convert::Into::into($operation),
            vec![$($input),+],
            $expected,
        )
    };

    // This branch forwards explicit cases to the array reference backend form.
    (
        operation = $operation:expr,
        cases = $cases:tt $(,)?
    ) => {
        $crate::check_operation_partial_evaluation!(
            backend = (
                $crate::Array,
                $crate::ArrayOperation<$crate::Array>
            ),
            operation = $operation,
            cases = $cases,
        )
    };

    // This branch executes explicit known/residual cases against a caller-selected backend family.
    (
        backend = ($value:ty, $operation_family:ty),
        operation = $operation:expr,
        cases = [
            $(
                {
                    inputs = [$($input:tt),* $(,)?],
                    outputs = [$($output:tt),* $(,)?],
                    residual_instructions = $instruction_count:expr $(,)?
                }
            ),* $(,)?
        ] $(,)?
    ) => {{
        let operation: $operation_family = ::core::convert::Into::into($operation);
        $(
            $crate::macros::checks::check_partial_evaluation::<_, $value, $operation_family>(
                &operation,
                vec![$($crate::check_operation_partial_evaluation!(@partial_input $value, $input)),*],
                vec![$($crate::check_operation_partial_evaluation!(@partial_output $output)),*],
                $instruction_count,
            );
        )*
    }};

    // This internal branch converts one known input declaration into its partial value and no replay input.
    (@partial_input $value:ty, (@known, $input:expr)) => {{
        let input: $value = ::core::convert::Into::into($input);
        ($crate::partial::PartialValue::Known(input), Option::<$value>::None)
    }};

    // This internal branch converts one unknown input declaration and retains its concrete replay value.
    (@partial_input $value:ty, (@unknown(type = $r#type:expr, replay = $input:expr $(,)?))) => {{
        let input: $value = ::core::convert::Into::into($input);
        ($crate::partial::PartialValue::Unknown($r#type), Some(input))
    }};

    // This internal branch records that an expected output should fold to a known value.
    (@partial_output (@known, $output:expr)) => {
        (true, ::core::convert::Into::into($output))
    };

    // This internal branch records that an expected output should remain in the residual program.
    (@partial_output (@residual, $output:expr)) => {
        (false, ::core::convert::Into::into($output))
    };
}

/// Checks how a concrete [`Operation`](crate::Operation) behaves under batching. Each input and expected output
/// is written as `(@mapped(axis = ...), value)` or `(@replicated, value)`, so the lists encode operation arity
/// and batch placement directly. Use `@exact` to compare complete [`ArrayBatch`](crate::ArrayBatch) values or
/// `@approx(epsilon = ...)` to compare `f64` payloads approximately while still checking output types
/// and batch axes exactly. The default form uses the eager [`Array`](crate::Array) reference context, an
/// [`EmptyRegionDriver`](crate::EmptyRegionDriver), and replicated mapped-axis sharding. The extended form accepts a
/// custom `context`, `driver`, and `axis_sharding`. [`Region`](crate::Region)-ful operations may use that form with
/// their [`Instruction`](crate::Instruction)-scoped driver, but tests whose main subject is nested-region
/// transformation should generally keep that setup explicit.
///
/// # Example
///
/// This is an example of how to use this macro to check the elementwise [`AddOperation`](crate::AddOperation):
///
/// ```rust
/// # use ryft_core::{Array, AddOperation, check_operation_batching};
/// check_operation_batching!(
///     @exact,
///     operation = AddOperation::new(),
///     axis_size = 2,
///     cases = [
///         {
///             inputs = [
///                 (@mapped(axis = 0), Array::vector(vec![1.0, 2.0]).unwrap()),
///                 (@replicated, Array::scalar(3.0).unwrap()),
///             ],
///             outputs = [
///                 (@mapped(axis = 0), Array::vector(vec![4.0, 5.0]).unwrap()),
///             ],
///         },
///     ],
/// );
/// ```
///
/// # Parameters
///
///   - `$selector`: Output comparison to perform: `@exact` or `@approx(epsilon = ...)`.
///   - `context = $context`: Optional parent [`Context`](crate::Context) for the extended batching form.
///   - `driver = $driver`: Optional [`BatchingDriver`](crate::BatchingDriver) for the extended batching form.
///   - `operation = $operation`: [`Operation`](crate::Operation) expression evaluated once per macro invocation.
///   - `axis_size = $axis_size`: Dimension of the mapped batching axis. It remains explicit because no mapped input exists
///     from which to infer it in an all-replicated case.
///   - `axis_sharding = $axis_sharding`: Optional [`ShardingDimension`](crate::ShardingDimension) assigned to the
///     mapped axis by the extended form. It appears immediately after `axis_size` because both arguments describe the
///     transform-owned mapped axis.
///   - `cases = $cases`: Batching cases declaring their inputs and expected outputs.
#[macro_export]
macro_rules! check_operation_batching {
    // This branch runs exact comparisons with the default eager array context and replicated axis sharding.
    (
        @exact,
        operation = $operation:expr,
        axis_size = $axis_size:expr,
        cases = $cases:tt $(,)?
    ) => {
        $crate::check_operation_batching!(
            @run (@exact),
            context = $crate::contexts::EagerContext::<
                $crate::Array,
                $crate::ArrayOperation<$crate::Array>,
            >::new(),
            driver = &$crate::programs::regions::EmptyRegionDriver,
            operation = $operation,
            axis_size = $axis_size,
            axis_sharding = $crate::arrays::sharding::ShardingDimension::Replicated,
            cases = $cases,
        )
    };

    // This branch runs approximate comparisons with the default eager array context and replicated axis sharding.
    (
        @approx(epsilon = $epsilon:expr),
        operation = $operation:expr,
        axis_size = $axis_size:expr,
        cases = $cases:tt $(,)?
    ) => {
        $crate::check_operation_batching!(
            @run (@approx($epsilon)),
            context = $crate::contexts::EagerContext::<
                $crate::Array,
                $crate::ArrayOperation<$crate::Array>,
            >::new(),
            driver = &$crate::programs::regions::EmptyRegionDriver,
            operation = $operation,
            axis_size = $axis_size,
            axis_sharding = $crate::arrays::sharding::ShardingDimension::Replicated,
            cases = $cases,
        )
    };

    // This branch accepts an explicit context, driver, and axis sharding for exact comparisons.
    (
        @exact,
        context = $context:expr,
        driver = $driver:expr,
        operation = $operation:expr,
        axis_size = $axis_size:expr,
        axis_sharding = $axis_sharding:expr,
        cases = $cases:tt $(,)?
    ) => {
        $crate::check_operation_batching!(
            @run (@exact),
            context = $context,
            driver = $driver,
            operation = $operation,
            axis_size = $axis_size,
            axis_sharding = $axis_sharding,
            cases = $cases,
        )
    };

    // This branch accepts an explicit context, driver, and axis sharding for approximate comparisons.
    (
        @approx(epsilon = $epsilon:expr),
        context = $context:expr,
        driver = $driver:expr,
        operation = $operation:expr,
        axis_size = $axis_size:expr,
        axis_sharding = $axis_sharding:expr,
        cases = $cases:tt $(,)?
    ) => {
        $crate::check_operation_batching!(
            @run (@approx($epsilon)),
            context = $context,
            driver = $driver,
            operation = $operation,
            axis_size = $axis_size,
            axis_sharding = $axis_sharding,
            cases = $cases,
        )
    };

    // This internal branch constructs the batching context, executes every case, and dispatches output comparison.
    (
        @run $comparison:tt,
        context = $context:expr,
        driver = $driver:expr,
        operation = $operation:expr,
        axis_size = $axis_size:expr,
        axis_sharding = $axis_sharding:expr,
        cases = [
            $(
                {
                    inputs = [$($input:tt),* $(,)?],
                    outputs = [$($output:tt),* $(,)?] $(,)?
                }
            ),* $(,)?
        ] $(,)?
    ) => {{
        let operation = $operation;
        let driver = $driver;
        let axis_size = $axis_size;
        let axis_sharding = $axis_sharding;
        let context =
            $crate::batching::BatchingContext::<_, $crate::ArrayBatchingPolicy>::new($context, axis_size)
            .with_axis_sharding(axis_sharding);
        $(
            $crate::macros::checks::check_batching(
                &operation,
                &context,
                driver,
                vec![$($crate::check_operation_batching!(@batch_value $input)),*],
                vec![$($crate::check_operation_batching!(@batch_value $output)),*],
                &$crate::check_operation_batching!(@comparison $comparison),
            );
        )*
    }};

    // This internal branch converts a mapped value declaration into an `ArrayBatch` at the requested physical axis.
    (@batch_value (@mapped(axis = $axis:expr), $value:expr $(,)?)) => {{
        let value = $value;
        $crate::ArrayBatch::new(value, $crate::batching::BatchAxis::new($axis)).unwrap()
    }};

    // This internal branch converts a replicated value declaration into a replicated `ArrayBatch`.
    (@batch_value (@replicated, $value:expr $(,)?)) => {
        $crate::ArrayBatch::replicated($value)
    };

    // This internal branch selects exact comparison of complete batched values.
    (@comparison (@exact)) => {
        $crate::macros::checks::Exact
    };

    // This internal branch selects exact comparison of batch metadata and approximate comparison of numerical payloads.
    (@comparison (@approx($epsilon:expr))) => {
        $crate::macros::checks::Approximate { epsilon: $epsilon }
    };
}

/// Checks how a concrete [`Operation`](crate::Operation) behaves under forward mode differentiation. Each
/// case builds a single [`Instruction`](crate::Instruction) [`Program`](crate::Program), transforms it with
/// [`Program::jvp`](crate::Program::jvp) and [`Program::linearize`](crate::Program::linearize), and checks the declared
/// primal and tangent outputs under both fused and separate execution. The macro independently checks the tangent
/// outputs against the central directional finite difference `(f(x + h·ẋ) - f(x - h·ẋ)) / (2h)`, so the numerical
/// oracle never uses the differentiation rule being tested. An optional `jvp` string checks the transformed program's
/// symbolic form. The default form uses the eager [`Array`](crate::Array) reference backend, while `backend = (Value,
/// Operation)` supports downstream value and operation families whose values implement the arithmetic and
/// approximate-equality operations used by the check.
///
/// # Example
///
/// This is an example of how to use this macro to check the elementwise [`MulOperation`](crate::MulOperation):
///
/// ```rust
/// # use indoc::indoc;
/// # use ryft_core::{Array, MulOperation, check_operation_differentiation};
/// check_operation_differentiation!(
///     @approx(step = 1e-6, epsilon = 1e-6),
///     operation = MulOperation::new(),
///     cases = [{
///         primals = [Array::scalar(2.0).unwrap(), Array::scalar(5.0).unwrap()],
///         tangents = [Array::scalar(3.0).unwrap(), Array::scalar(-1.0).unwrap()],
///         primal_outputs = [Array::scalar(10.0).unwrap()],
///         tangent_outputs = [Array::scalar(13.0).unwrap()],
///         jvp = indoc! {"
///             lambda %0:f64[], %1:f64[], %2:f64[], %3:f64[] .
///             let %4:f64[] = mul %0 %1
///                 %5:f64[] = mul %1 %2
///                 %6:f64[] = mul %0 %3
///                 %7:f64[] = add %5 %6
///             in (%4, %7)
///         "},
///     }],
/// );
/// ```
///
/// # Parameters
///
///   - `$selector`: Numerical check configuration, written as `@approx(step = ..., epsilon = ...)`, where `step` is
///     the central finite-difference spacing and `epsilon` is the absolute comparison tolerance.
///   - `operation = $operation`: [`Operation`](crate::Operation) expression evaluated once per macro invocation.
///   - `cases = $cases`: Differentiation cases declaring primal inputs, input tangents, primal outputs, tangent outputs,
///     and an optional `jvp` rendering.
///   - `backend = ($value, $operation_family)`: Optional value and operation-family types used to construct programs
///     for a downstream operation family.
#[macro_export]
macro_rules! check_operation_differentiation {
    // This branch selects the eager array reference backend for a finite-difference differentiation check.
    (
        @approx(step = $step:expr, epsilon = $epsilon:expr),
        operation = $operation:expr,
        cases = $cases:tt $(,)?
    ) => {
        $crate::check_operation_differentiation!(
            @approx(step = $step, epsilon = $epsilon),
            backend = ($crate::Array, $crate::ArrayOperation<$crate::Array>),
            operation = $operation,
            cases = $cases,
        )
    };

    // This branch builds, differentiates, interprets, and numerically checks every case for the selected backend.
    (
        @approx(step = $step:expr, epsilon = $epsilon:expr),
        backend = ($value:ty, $operation_family:ty),
        operation = $operation:expr,
        cases = [
            $(
                {
                    primals = [$($primal:expr),+ $(,)?],
                    tangents = [$($tangent:expr),+ $(,)?],
                    primal_outputs = [$($primal_output:expr),+ $(,)?],
                    tangent_outputs = [$($tangent_output:expr),+ $(,)?]
                    $(, jvp = $jvp:expr)? $(,)?
                }
            ),+ $(,)?
        ] $(,)?) => {{
        let operation: $operation_family = ::core::convert::Into::into($operation);
        let step: f64 = $step;
        let epsilon: f64 = $epsilon;
        $crate::macros::checks::check_finite_difference_configuration(step, epsilon);
        $(
            $crate::macros::checks::check_differentiation::<_, $value, $operation_family>(
                &operation,
                step,
                epsilon,
                $crate::macros::checks::DifferentiationCase {
                    primals: vec![$(::core::convert::Into::into($primal)),+],
                    tangents: vec![$(::core::convert::Into::into($tangent)),+],
                    primal_outputs: vec![$(::core::convert::Into::into($primal_output)),+],
                    tangent_outputs: vec![$(::core::convert::Into::into($tangent_output)),+],
                    jvp: $crate::check_operation_differentiation!(@rendering $($jvp)?),
                },
            );
        )+
    }};

    // This internal branch records that a case declares no expected JVP program rendering.
    (@rendering) => {
        None
    };

    // This internal branch borrows the expected JVP program rendering declared by a case.
    (@rendering $rendering:expr) => {
        Some(::core::convert::AsRef::<str>::as_ref(&$rendering))
    };
}

/// Checks how a concrete [`Operation`](crate::Operation) behaves under transposition. Supported cases build a single
/// [`Instruction`](crate::Instruction) [`Program`](crate::Program), classify each input as `@linear` or `@known`,
/// transpose with respect to the linear inputs, and check the interpreted input cotangents. The pullback receives
/// output cotangents followed by the concrete known inputs in source-input order, and returns cotangents in
/// linear-input order. An optional `pullback` string checks the transformed program's symbolic form. Use `@exact`
/// for complete value equality or `@approx(epsilon = ...)` for approximate equality. The `@rejected` selector checks
/// that transposition reaches the operation's unsupported-transposition error. The default forms use the eager
/// [`Array`](crate::Array) reference backend, while `backend = (Value, Operation)` supports downstream value
/// and operation families.
///
/// # Example
///
/// This is an example of how to use this macro to check the elementwise [`MulOperation`](crate::MulOperation):
///
/// ```rust
/// # use indoc::indoc;
/// # use ryft_core::arrays::{ArrayType, DataType};
/// # use ryft_core::{Array, MulOperation, check_operation_transposition};
///
/// check_operation_transposition!(
///     @exact,
///     operation = MulOperation::new(),
///     cases = [{
///         inputs = [
///             (@known, Array::scalar(4.0).unwrap()),
///             (@linear(type = ArrayType::scalar(DataType::F64))),
///         ],
///         output_cotangents = [Array::scalar(3.0).unwrap()],
///         input_cotangents = [Array::scalar(12.0).unwrap()],
///         pullback = indoc! {"
///             lambda %0:f64[], %1:f64[] .
///             let %2:f64[] = mul %1 %0
///             in (%2)
///         "},
///     }],
/// );
/// ```
///
/// # Parameters
///
///   - `$selector`: Output comparison to perform for supported cases (`@exact` or `@approx(epsilon = ...)`), or the
///     `@rejected` unsupported-operation contract.
///   - `operation = $operation`: [`Operation`](crate::Operation) expression evaluated once per macro invocation.
///   - `cases = $cases`: Supported transposition cases declaring known and linear inputs, output cotangents, expected
///     input cotangents, and an optional `pullback` rendering.
///   - `input_types = $input_types`: Input types used to build the transposed program, in operation input order.
///   - `backend = ($value, $operation_family)`: Optional value and operation-family types used to construct a
///     transposition program for a downstream operation family.
#[macro_export]
macro_rules! check_operation_transposition {
    // This branch runs exact supported-transposition cases against the eager array reference backend.
    (
        @exact,
        operation = $operation:expr,
        cases = $cases:tt $(,)?
    ) => {
        $crate::check_operation_transposition!(
            @run (@exact),
            backend = (
                $crate::Array,
                $crate::ArrayOperation<$crate::Array>
            ),
            operation = $operation,
            cases = $cases,
        )
    };

    // This branch runs approximate supported-transposition cases against the eager array reference backend.
    (
        @approx(epsilon = $epsilon:expr),
        operation = $operation:expr,
        cases = $cases:tt $(,)?
    ) => {
        $crate::check_operation_transposition!(
            @run (@approx($epsilon)),
            backend = (
                $crate::Array,
                $crate::ArrayOperation<$crate::Array>
            ),
            operation = $operation,
            cases = $cases,
        )
    };

    // This branch accepts a caller-selected backend for exact supported-transposition cases.
    (
        @exact,
        backend = ($value:ty, $operation_family:ty),
        operation = $operation:expr,
        cases = $cases:tt $(,)?) => {
        $crate::check_operation_transposition!(
            @run (@exact),
            backend = ($value, $operation_family),
            operation = $operation,
            cases = $cases,
        )
    };

    // This branch accepts a caller-selected backend for approximate supported-transposition cases.
    (
        @approx(epsilon = $epsilon:expr),
        backend = ($value:ty, $operation_family:ty),
        operation = $operation:expr,
        cases = $cases:tt $(,)?) => {
        $crate::check_operation_transposition!(
            @run (@approx($epsilon)),
            backend = ($value, $operation_family),
            operation = $operation,
            cases = $cases,
        )
    };


    // This internal branch builds and executes each pullback, then dispatches the selected cotangent comparison.
    (
        @run $comparison:tt,
        backend = ($value:ty, $operation_family:ty),
        operation = $operation:expr,
        cases = [
            $(
                {
                    inputs = [$($input:tt),+ $(,)?],
                    output_cotangents = [$($output_cotangent:expr),+ $(,)?],
                    input_cotangents = [$($input_cotangent:expr),+ $(,)?]
                    $(, pullback = $pullback:expr)? $(,)?
                }
            ),+ $(,)?
        ] $(,)?) => {{
        let operation: $operation_family = ::core::convert::Into::into($operation);
        $(
            $crate::macros::checks::check_transposition::<_, $value, $operation_family, _>(
                &operation,
                $crate::macros::checks::TranspositionCase {
                    inputs: vec![$($crate::check_operation_transposition!(@input $value, $input)),+],
                    output_cotangents: vec![$(::core::convert::Into::into($output_cotangent)),+],
                    input_cotangents: vec![$(::core::convert::Into::into($input_cotangent)),+],
                    pullback: $crate::check_operation_transposition!(@rendering $($pullback)?),
                },
                &$crate::check_operation_transposition!(@comparison $comparison),
            );
        )+
    }};

    // This branch checks the standard unsupported-transposition diagnostic using the eager array reference backend.
    (
        @rejected,
        operation = $operation:expr,
        input_types = $input_types:tt $(,)?
    ) => {
        $crate::check_operation_transposition!(
            @rejected,
            backend = (
                $crate::Array,
                $crate::ArrayOperation<$crate::Array>
            ),
            operation = $operation,
            input_types = $input_types,
        )
    };

    // This branch checks unsupported transposition for a caller-selected backend family.
    (
        @rejected,
        backend = ($value:ty, $operation_family:ty),
        operation = $operation:expr,
        input_types = [$($input_type:expr),+ $(,)?] $(,)?
    ) => {
        $crate::macros::checks::check_transposition_rejection::<_, $value, $operation_family>(
            ::core::convert::Into::into($operation),
            vec![$($input_type),+],
        )
    };

    // This internal branch represents one linear input by type without supplying a known primal value.
    (@input $value:ty, (@linear(type = $r#type:expr))) => {
        ($r#type, true, Option::<$value>::None)
    };

    // This internal branch retains one known primal input for pullback interpretation.
    (@input $value:ty, (@known, $input:expr)) => {{
        let input: $value = ::core::convert::Into::into($input);
        ($crate::programs::types::Typed::r#type(&input).into_owned(), false, Some(input))
    }};

    // This internal branch records that a case declares no expected pullback program rendering.
    (@rendering) => {
        None
    };

    // This internal branch borrows the expected pullback program rendering declared by a case.
    (@rendering $rendering:expr) => {
        Some(::core::convert::AsRef::<str>::as_ref(&$rendering))
    };

    // This internal branch selects exact comparison of interpreted cotangents.
    (@comparison (@exact)) => {
        $crate::macros::checks::Exact
    };

    // This internal branch selects comparison of interpreted cotangents within the requested tolerance.
    (@comparison (@approx($epsilon:expr))) => {
        $crate::macros::checks::Approximate { epsilon: $epsilon }
    };
}

/// Asserts that the reverse mode gradient of a function at an input matches a central finite-difference estimate of its
/// derivative within an absolute tolerance. This is the standard oracle for testing operation gradient rules without
/// hand-deriving the expected derivative and without trusting the machinery under test (i.e., the gradient side runs
/// the function through [`DifferentiationBuilder::gradient`](crate::DifferentiationBuilder::gradient), while the
/// finite-difference side evaluates the function directly on concrete values at the perturbed points, never touching
/// the differentiation machinery that it is checking). That double instantiation is why this is a macro: the function
/// must be a closure literal (or a generic function), and the macro instantiates it once over
/// [`LinearizationTracer`](crate::LinearizationTracer) inputs and once over concrete [`Array`](crate::Array) inputs.
///
/// An `f64`-typed input estimates each ordinary partial derivative with `(f(x + h) - f(x - h)) / (2h)`, holding all
/// other elements fixed. Rank-zero arrays therefore cover scalar functions without requiring a separate scalar value
/// universe. A `c128`-typed input requires a ℂⁿ → ℝ function and estimates both real partials per element with central
/// differences along the real and imaginary axes, assembling `complex(∂f/∂re, -∂f/∂im)`, the conjugate steepest-ascent
/// gradient returned by the bilinear transposition pairing (e.g., `2z̄` for `f(z) = |z|²`). Other input data types
/// (including `c64`, whose `f32` precision cannot support a meaningful central difference) panic!
///
/// # Parameters
///
///   - `$function`: Closure literal (or generic function) to differentiate. The function may return its output value
///     either directly or wrapped in a [`Result`] whose error type converts into the differentiation machinery's error
///     types (which holds for the [`ProgramError`](crate::ProgramError) that the value capability traits return), so
///     fallible capability calls like `x.sin()` need no `.unwrap()`. Refer to [`MaybeFallible`](crate::MaybeFallible)
///     for the exact contract.
///   - `at = $input`: Expression convertible into the selected universe's value, at which the gradient is checked.
///   - `with = $capture`: Optional single non-differentiated runtime capture, convertible into an
///     [`Array`](crate::Array), that is passed as the function's second argument. The capture participates in the
///     concrete and differentiated evaluations but is excluded from the gradient parameter tree. Structured capture
///     trees are not accepted here and go through the builder API (i.e., `differentiate_at(...).with_captures(...)`)
///     directly.
///   - `step = $step`: Central finite-difference spacing `h`.
///   - `tolerance = $tolerance`: Absolute tolerance for the comparison. Pick one compatible with the `O($step²)`
///     truncation error of the central difference.
#[macro_export]
macro_rules! check_gradient {
    // This public branch evaluates an array function through reverse mode differentiation and concrete finite
    // differences. Rank-zero arrays represent scalar inputs and outputs.
    ($function:expr, at = $input:expr, step = $step:expr, tolerance = $tolerance:expr $(,)?) => {{
        // Closure parameter types flow one way in Rust. A closure literal takes its signature from the expected type at
        // the point where the closure expression appears, and function calls in its body require the parameter type to
        // already be known there (i.e., a later call of the bound closure cannot type the body retroactively). Each
        // "paste" of `$function` therefore flows through an identity function that supplies the expected signature at
        // the "paste" site. For this reason, `pin_eager` is load-bearing. Without it, the concrete copy is bound by a
        // plain `let` with no expected type and every call site fails with "type annotations needed". `pin_traced` is
        // belt-and-braces today as the `gradient` bounds let inference recover the signature from the concretely typed
        // input, but it pins the canonical eager reference context explicitly instead of leaving that choice to
        // inference through `Input::To<LinearizationTracer<V::Domain>>`, and it keeps closure-shape errors
        // anchored to one concrete expected signature.
        //
        // Both pins leave the function's output type generic so that `$function` may return its value either directly
        // or wrapped in a `Result` (refer to `MaybeFallible` for the exact contract). The traced copy's output is
        // consumed by `gradient`, which accepts both shapes natively, while `pin_eager` normalizes the concrete copy's
        // output into a `Result` through `MaybeFallible::into_result`, so that the shared assertion function always
        // receives the same function signature.
        let input: $crate::Array = ::core::convert::Into::into($input);
        let step: f64 = $step;
        let tolerance: f64 = $tolerance;
        let gradient = $crate::differentiation::differentiate_at(input.clone())
            .gradient($crate::macros::checks::pin_traced($function))
            .unwrap();

        $crate::macros::checks::check_gradient(
            gradient,
            &$crate::macros::checks::pin_eager($function),
            input,
            step,
            tolerance,
        )
    }};

    // This public branch evaluates an array function with non-differentiated runtime captures through reverse mode
    // differentiation and concrete finite differences.
    (
        $function:expr,
        at = $input:expr,
        with = $capture:expr,
        step = $step:expr,
        tolerance = $tolerance:expr $(,)?
    ) => {{
        let input: $crate::Array = ::core::convert::Into::into($input);
        let captures: $crate::Array = ::core::convert::Into::into($capture);
        let step: f64 = $step;
        let tolerance: f64 = $tolerance;
        let gradient = $crate::differentiation::differentiate_at(input.clone())
            .with_captures(captures.clone())
            .gradient($crate::macros::checks::pin_traced_with_captures($function))
            .unwrap();

        $crate::macros::checks::check_gradient(
            gradient,
            &move |input| $crate::macros::checks::pin_eager_with_captures($function)(input, captures.clone()),
            input,
            step,
            tolerance,
        )
    }};
}

/// Support functions that implement the operation test-check macros [`check_operation_type_inference!`],
/// [`check_operation_partial_evaluation!`], [`check_operation_batching!`], [`check_operation_differentiation!`],
/// [`check_operation_transposition!`], and [`check_gradient!`]. Each macro parses its declarative case syntax,
/// evaluates the case fixtures, converts them into the selected backend's value family, and then makes one call into
/// this module. The called function builds the single-instruction [`Program`](crate::Program) under test (where the
/// check needs one), applies the transformation being checked, and asserts on the results.
///
/// These functions are public because the exported macros expand to calls into them from the invoking crate, and
/// downstream crates that test their own operations or backend families may also call them directly (e.g., to build
/// cases programmatically instead of through the macro syntax). They are intended for test code only: every check
/// reports a failure by panicking rather than by returning an error, and the functions are `#[track_caller]` so that
/// the panic points at the macro invocation or at the direct call rather than at a line inside this module.
///
/// The functions exist to keep test executables small. When the macros expanded their assertion logic inline, every
/// invocation produced its own monomorphized copy of the program construction, transformation, and comparison code.
/// Sharing one generic body per check instead instantiates that code once per operation type or backend family.
pub mod checks {
    use std::fmt::Debug;
    use std::ops::{Add, Mul, Sub};

    use approx::AbsDiffEq;

    use crate::arrays::sharding::{LogicalMesh, MeshAxis, MeshAxisType, Sharding, ShardingDimension};
    use crate::arrays::{
        Array, ArrayBatch, ArrayBatchingPolicy, ArrayOperation, ArrayType, DataType, Dimension, Layout, Memory, Shape,
        StridedLayout,
    };
    use crate::batching::{BatchableOperation, BatchingContext, BatchingDriver, BatchingPolicy};
    use crate::contexts::{Context, Domain, EagerContext, StagingContext};
    use crate::differentiation::{
        DifferentiableOperation, DifferentiableType, DifferentiationError, LinearizationTracer, ResidualZeroProvider,
        TransposableOperation,
    };
    use crate::errors::MaybeFallible;
    use crate::interpretation::InterpretableOperation;
    use crate::operations::{
        AddOperation, Complex, GuardOperation, Imaginary, Real, ReferenceAddUpdateOperation, ReferenceNewOperation,
    };
    use crate::parameters::Placeholder;
    use crate::partial::{PartialEvaluationContext, PartialValue, PartiallyEvaluatableOperation};
    use crate::programs::{
        Operation, OperationProvider, ProgramBuilder, ProgramError, ReferenceAccessOperation, ReferenceMemberType,
        ReferenceTransform, Type, TypeError, Typed, Value,
    };
    use crate::tracing::TracingContext;

    /// Value comparison used by [`check_batching`] and [`check_transposition`] to compare actual with
    /// expected outputs. The `@exact` and `@approx(epsilon = ...)` selectors of [`check_operation_batching!`] and
    /// [`check_operation_transposition!`] expand to [`Exact`] and [`Approximate`], respectively. Downstream crates may
    /// implement this trait for their own value types or comparison policies.
    pub trait Comparison<V> {
        /// Asserts that `actual` matches `expected` under this comparison.
        ///
        /// # Panics
        ///
        /// Panics if `actual` does not match `expected`. Implementations should be `#[track_caller]` so that the panic
        /// reports the location of the check that requested the comparison.
        #[track_caller]
        fn assert_matches(&self, actual: &V, expected: &V);
    }

    /// [`Comparison`] that requires complete value equality (i.e., [`PartialEq`]) and is available for every value type
    /// that implements [`Debug`] and [`PartialEq`].
    #[derive(Clone, Copy, Debug)]
    pub struct Exact;

    impl<V: Debug + PartialEq> Comparison<V> for Exact {
        #[track_caller]
        fn assert_matches(&self, actual: &V, expected: &V) {
            assert_eq!(actual, expected);
        }
    }

    /// [`Comparison`] that requires numerical values to agree within the absolute tolerance [`Approximate::epsilon`].
    /// It compares [`Array`]s with [`approx::assert_abs_diff_eq!`]. For [`ArrayBatch`] vectors, it compares the number
    /// of batches and each batch's type and batch axis exactly, and only the `f64` conversions of the batch payloads
    /// within the tolerance.
    #[derive(Clone, Copy, Debug)]
    pub struct Approximate {
        /// Absolute comparison tolerance.
        pub epsilon: f64,
    }

    impl Comparison<Array> for Approximate {
        #[track_caller]
        fn assert_matches(&self, actual: &Array, expected: &Array) {
            approx::assert_abs_diff_eq!(actual, expected, epsilon = self.epsilon);
        }
    }

    impl Comparison<Vec<ArrayBatch<Array>>> for Approximate {
        #[track_caller]
        fn assert_matches(&self, actual: &Vec<ArrayBatch<Array>>, expected: &Vec<ArrayBatch<Array>>) {
            // Batch metadata must match exactly, while numerical payloads only need to agree within `epsilon`.
            let epsilon = self.epsilon;
            assert_eq!(actual.len(), expected.len());
            for (output_index, (actual, expected)) in actual.iter().zip(expected.iter()).enumerate() {
                assert_eq!(
                    Typed::r#type(actual),
                    Typed::r#type(expected),
                    "batching output {output_index} has the wrong type",
                );
                assert_eq!(
                    actual.batch_axis(),
                    expected.batch_axis(),
                    "batching output {output_index} has the wrong batch axis",
                );
                let actual_values = actual.value().to_f64s();
                let expected_values = expected.value().to_f64s();
                assert_eq!(actual_values.len(), expected_values.len());
                for (value_index, (actual, expected)) in actual_values.iter().zip(expected_values.iter()).enumerate() {
                    assert!(
                        (actual - expected).abs() <= epsilon,
                        "batching output {output_index} value {value_index} differs: {actual} vs {expected}",
                    );
                }
            }
        }
    }

    /// Checks one regionless typ -inference case of [`check_operation_type_inference!`] by inferring the output types
    /// of `operation` for `input_types` with no attached regions and comparing the complete result with `expected`.
    ///
    /// # Parameters
    ///
    ///   - `operation`: [`Operation`] under test.
    ///   - `input_types`: Input types, in operation input order.
    ///   - `expected`: Expected output types, in result order, or the expected [`TypeError`].
    ///
    /// # Panics
    ///
    /// Panics if the inference result differs from `expected`.
    #[track_caller]
    pub fn check_type_inference<O: Operation>(
        operation: &O,
        input_types: &[O::Type],
        expected: Result<Vec<O::Type>, TypeError>,
    ) {
        assert_eq!(Operation::infer_output_types(operation, input_types, &[]), expected);
    }

    /// Checks a successful unary element type case of [`check_operation_type_inference!`] in both the data type and
    /// the array type universes. The array type check uses a representative rank-2 [`ArrayType`] with explicit layout
    /// and memory metadata and expects every output to keep that metadata while taking its declared element type.
    ///
    /// # Parameters
    ///
    ///   - `data_operation`: Operation under test, instantiated for the [`DataType`] universe.
    ///   - `array_operation`: The same operation, instantiated for the [`ArrayType`] universe.
    ///   - `input_data_type`: Element type of the single input.
    ///   - `output_data_types`: Expected output element types, in result order.
    ///
    /// # Panics
    ///
    /// Panics if either universe infers a result other than the expected output types.
    #[track_caller]
    pub fn check_elementwise_unary_type_inference<D, A>(
        data_operation: &D,
        array_operation: &A,
        input_data_type: DataType,
        output_data_types: Vec<DataType>,
    ) where
        D: Operation<Type = DataType>,
        A: Operation<Type = ArrayType>,
    {
        assert_eq!(
            Operation::infer_output_types(data_operation, &[input_data_type], &[]),
            Ok(output_data_types.clone()),
        );
        let input_type = ArrayType::new(input_data_type, Shape::new(vec![Dimension::Static(2), Dimension::Static(3)]))
            .with_layout(Layout::Strided(StridedLayout::new(vec![3, 1])))
            .with_memory(Memory::Host { pinned: true });
        assert_eq!(
            Operation::infer_output_types(array_operation, std::slice::from_ref(&input_type), &[]),
            Ok(output_data_types
                .into_iter()
                .map(|output_data_type| input_type.clone().with_data_type(output_data_type))
                .collect::<Vec<_>>()),
        );
    }

    /// Checks a successful binary element type case of [`check_operation_type_inference!`] in both
    /// the data type and the array type universes. Both array inputs share the representative structure used by
    /// [`check_elementwise_unary_type_inference`], which isolates element type lifting from the separately tested
    /// shared broadcasting contract.
    ///
    /// # Parameters
    ///
    ///   - `data_operation`: Operation under test, instantiated for the [`DataType`] universe.
    ///   - `array_operation`: The same operation, instantiated for the [`ArrayType`] universe.
    ///   - `input_data_types`: Element types of the left and right inputs.
    ///   - `output_data_types`: Expected output element types, in result order.
    ///
    /// # Panics
    ///
    /// Panics if either universe infers a result other than the expected output types.
    #[track_caller]
    pub fn check_elementwise_binary_type_inference<D, A>(
        data_operation: &D,
        array_operation: &A,
        input_data_types: [DataType; 2],
        output_data_types: Vec<DataType>,
    ) where
        D: Operation<Type = DataType>,
        A: Operation<Type = ArrayType>,
    {
        let [left_data_type, right_data_type] = input_data_types;
        assert_eq!(
            Operation::infer_output_types(data_operation, &[left_data_type, right_data_type], &[]),
            Ok(output_data_types.clone()),
        );
        let left_type = ArrayType::new(left_data_type, Shape::new(vec![Dimension::Static(2), Dimension::Static(3)]))
            .with_layout(Layout::Strided(StridedLayout::new(vec![3, 1])))
            .with_memory(Memory::Host { pinned: true });
        let right_type = left_type.clone().with_data_type(right_data_type);
        assert_eq!(
            Operation::infer_output_types(array_operation, &[left_type.clone(), right_type], &[]),
            Ok(output_data_types
                .into_iter()
                .map(|output_data_type| left_type.clone().with_data_type(output_data_type))
                .collect::<Vec<_>>()),
        );
    }

    /// Checks the `@reject @unreduced` contract of [`check_operation_type_inference!`]: `operation` must reject
    /// `input_types` with the standard "does not support unreduced inputs" [`TypeError`] once every input carries a
    /// replicated sharding over a one-axis explicit mesh whose axis is marked unreduced.
    ///
    /// # Panics
    ///
    /// Panics if the generated sharding fixture cannot be applied to an input type or if inference does not return the
    /// expected diagnostic.
    #[track_caller]
    pub fn check_unreduced_input_rejection<O: Operation<Type = ArrayType>>(operation: &O, input_types: Vec<ArrayType>) {
        let descriptor = Operation::name(operation);
        let mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Explicit).unwrap()]).unwrap();
        let mut unreduced_input_types = Vec::with_capacity(input_types.len());
        for input_type in input_types {
            let dimensions = vec![ShardingDimension::Replicated; input_type.rank()];
            let sharding = Sharding::new(mesh.clone(), dimensions).unwrap().with_unreduced_axes(["x"]).unwrap();
            unreduced_input_types.push(input_type.with_sharding(sharding).unwrap());
        }
        assert_eq!(
            Operation::infer_output_types(operation, unreduced_input_types.as_slice(), &[]),
            Err(TypeError::invalid(format!("`{descriptor}` does not support unreduced inputs"))),
        );
    }

    /// Checks the `@reject @mismatched_reduced` contract of [`check_operation_type_inference!`]: binary `operation`
    /// must reject inputs whose reduced-axis markers differ with the standard "must be reduced over the same axes"
    /// [`TypeError`]. Both inputs carry a replicated sharding over a one-axis explicit mesh, and the check marks the
    /// mesh axis as reduced on the left input only and then on the right input only.
    ///
    /// # Parameters
    ///
    ///   - `operation`: Binary [`Operation`] under test.
    ///   - `left_type`: Left input type, before the generated sharding is applied.
    ///   - `right_type`: Right input type, before the generated sharding is applied.
    ///
    /// # Panics
    ///
    /// Panics if the generated sharding fixture cannot be applied to an input type or if either ordering does not
    /// return the expected diagnostic.
    #[track_caller]
    pub fn check_mismatched_reduced_input_rejection<O: Operation<Type = ArrayType>>(
        operation: &O,
        left_type: ArrayType,
        right_type: ArrayType,
    ) {
        let descriptor = Operation::name(operation);
        let mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Explicit).unwrap()]).unwrap();
        let left_sharding = Sharding::new(mesh.clone(), vec![ShardingDimension::Replicated; left_type.rank()]).unwrap();
        let left = left_type.with_sharding(left_sharding).unwrap();
        let right_sharding =
            Sharding::new(mesh.clone(), vec![ShardingDimension::Replicated; right_type.rank()]).unwrap();
        let right = right_type.with_sharding(right_sharding).unwrap();
        let reduced_left = left
            .clone()
            .with_sharding(left.sharding().unwrap().clone().with_reduced_axes(["x"]).unwrap())
            .unwrap();
        let reduced_right = right
            .clone()
            .with_sharding(right.sharding().unwrap().clone().with_reduced_axes(["x"]).unwrap())
            .unwrap();
        let expected = Err(TypeError::invalid(format!("`{descriptor}` inputs must be reduced over the same axes")));
        assert_eq!(Operation::infer_output_types(operation, &[reduced_left, right.clone()], &[]), expected.clone());
        assert_eq!(Operation::infer_output_types(operation, &[left, reduced_right], &[]), expected);
    }

    /// Checks the concise default-rule form of [`check_operation_partial_evaluation!`] on the eager [`Array`]
    /// reference backend: all-known inputs fold the single-output `operation`, every individual unknown-input position
    /// residualizes it, and an all-unknown input set does the same, with every replay producing `expected`.
    ///
    /// # Parameters
    ///
    ///   - `operation`: Single-output operation under test.
    ///   - `inputs`: Concrete inputs, in operation input order. They serve both as known values and as the replay
    ///     values supplied for unknown inputs.
    ///   - `expected`: Expected output for `inputs`.
    ///
    /// # Panics
    ///
    /// Panics if the program cannot be built, partially evaluated, or interpreted, if `operation` does not have exactly
    /// one output, or if any input classification folds, residualizes, or replays differently than described above.
    #[track_caller]
    pub fn check_default_partial_evaluation(operation: ArrayOperation<Array>, inputs: Vec<Array>, expected: Array) {
        let mut builder = ProgramBuilder::<Array, ArrayOperation<Array>>::new();
        let mut input_ids = Vec::with_capacity(inputs.len());
        for input in &inputs {
            input_ids.push(builder.add_input(Typed::r#type(input).into_owned()));
        }
        let output_ids = builder.add_instruction(operation, Vec::new(), input_ids, None).unwrap().to_vec();
        assert_eq!(output_ids.len(), 1);
        let program = builder
            .build::<Vec<Array>, Vec<Array>>(output_ids, vec![Placeholder; inputs.len()], vec![Placeholder])
            .unwrap();
        let context = EagerContext::<Array, ArrayOperation<Array>>::new();

        let known = inputs.iter().cloned().map(PartialValue::Known).collect::<Vec<_>>();
        let evaluation = program.partially_evaluate(known.as_slice()).unwrap();
        assert!(evaluation.program().instructions().is_empty());
        assert_eq!(evaluation.outputs().len(), 1);
        assert!(evaluation.outputs()[0].is_known());
        assert_eq!(evaluation.interpret(&context, &[]).unwrap(), vec![expected.clone()]);

        for unknown_index in 0..inputs.len() {
            let mut knowledge = known.clone();
            knowledge[unknown_index] = PartialValue::Unknown(Typed::r#type(&inputs[unknown_index]).into_owned());
            let evaluation = program.partially_evaluate(knowledge.as_slice()).unwrap();
            assert_eq!(evaluation.program().instructions().len(), 1);
            assert_eq!(evaluation.outputs().len(), 1);
            assert!(evaluation.outputs()[0].is_unknown());
            assert_eq!(
                evaluation.interpret(&context, &[inputs[unknown_index].clone()]).unwrap(),
                vec![expected.clone()],
            );
        }

        if inputs.len() > 1 {
            let unknown = inputs
                .iter()
                .map(|input| PartialValue::Unknown(Typed::r#type(input).into_owned()))
                .collect::<Vec<_>>();
            let evaluation = program.partially_evaluate(unknown.as_slice()).unwrap();
            assert_eq!(evaluation.program().instructions().len(), 1);
            assert_eq!(evaluation.outputs().len(), 1);
            assert!(evaluation.outputs()[0].is_unknown());
            assert_eq!(evaluation.interpret(&context, inputs.as_slice()).unwrap(), vec![expected]);
        }
    }

    /// Checks one explicit case of [`check_operation_partial_evaluation!`]. It partially evaluates a single-instruction
    /// program that applies `operation`, checks the residual instruction count and the known-ness of every output, and
    /// then interprets the partial evaluation with the replay values of the unknown inputs and compares the outputs.
    ///
    /// # Parameters
    ///
    ///   - `operation`: Operation under test.
    ///   - `inputs`: Inputs, in operation input order, each pairing its [`PartialValue`] with the replay value that is
    ///     supplied for it when it is unknown (`None` for known inputs).
    ///   - `expected_outputs`: Expected outputs, in result order, each pairing whether it is known with its expected
    ///     replayed value.
    ///   - `residual_instructions`: Expected number of instructions in the residual program.
    ///
    /// # Panics
    ///
    /// Panics if the program cannot be built, partially evaluated, or interpreted, or if the residual instruction
    /// count, an output classification, or a replayed output differs from the expectation.
    #[track_caller]
    pub fn check_partial_evaluation<
        T: Type,
        V: Value<Type = T> + Debug + PartialEq,
        O: Operation<Type = T>
            + InterpretableOperation<EagerContext<V, O>>
            + PartiallyEvaluatableOperation<EagerContext<V, O>>
            + PartiallyEvaluatableOperation<TracingContext<V, O>>,
    >(
        operation: &O,
        inputs: Vec<(PartialValue<V>, Option<V>)>,
        expected_outputs: Vec<(bool, V)>,
        residual_instructions: usize,
    ) where
        EagerContext<V, O>: Domain<Type = T, Value = V, Constant = V, Operation = O>,
        TracingContext<V, O>: StagingContext<Type = T, Constant = V, Operation = O>,
    {
        let mut builder = ProgramBuilder::<V, O>::new();
        let mut input_ids = Vec::with_capacity(inputs.len());
        for (input, _) in &inputs {
            input_ids.push(builder.add_input(Typed::r#type(input).into_owned()));
        }
        let output_ids = builder.add_instruction(operation.clone(), Vec::new(), input_ids, None).unwrap().to_vec();
        let output_count = output_ids.len();
        let program = builder
            .build::<Vec<V>, Vec<V>>(output_ids, vec![Placeholder; inputs.len()], vec![Placeholder; output_count])
            .unwrap();
        let knowledge = inputs.iter().map(|(input, _)| input.clone()).collect::<Vec<_>>();
        let evaluation = program.partially_evaluate(knowledge.as_slice()).unwrap();
        assert_eq!(evaluation.program().instructions().len(), residual_instructions);
        assert_eq!(evaluation.outputs().len(), expected_outputs.len());
        for (actual, (expected_known, _)) in evaluation.outputs().iter().zip(expected_outputs.iter()) {
            assert_eq!(actual.is_known(), *expected_known);
        }
        let unknown_inputs = inputs.into_iter().filter_map(|(_, replay)| replay).collect::<Vec<_>>();
        let actual_outputs = evaluation.interpret(&EagerContext::<V, O>::new(), unknown_inputs.as_slice()).unwrap();
        let expected_outputs = expected_outputs.into_iter().map(|(_, value)| value).collect::<Vec<_>>();
        assert_eq!(actual_outputs, expected_outputs);
    }

    /// Checks one case of [`check_operation_batching!`] by batching `operation` in `context` and comparing the
    /// resulting batches with `expected_outputs` under `comparison`.
    ///
    /// # Parameters
    ///
    ///   - `operation`: Operation under test.
    ///   - `context`: [`BatchingContext`] that owns the mapped axis and the parent context.
    ///   - `driver`: [`BatchingDriver`] used for any regions of `operation`.
    ///   - `inputs`: Input batches, in operation input order.
    ///   - `expected_outputs`: Expected output batches, in result order.
    ///   - `comparison`: [`Comparison`] applied to the complete output vector.
    ///
    /// # Panics
    ///
    /// Panics if batching fails or if `comparison` rejects the outputs.
    #[track_caller]
    pub fn check_batching<
        C: Context<Value = Array>,
        O: BatchableOperation<C, ArrayBatchingPolicy>,
        D: BatchingDriver<C, ArrayBatchingPolicy>,
        M: Comparison<Vec<ArrayBatch<Array>>>,
    >(
        operation: &O,
        context: &BatchingContext<C, ArrayBatchingPolicy>,
        driver: &D,
        inputs: Vec<ArrayBatch<Array>>,
        expected_outputs: Vec<ArrayBatch<Array>>,
        comparison: &M,
    ) where
        ArrayBatchingPolicy: BatchingPolicy<C, Batch = ArrayBatch<Array>>,
    {
        let actual_outputs = BatchableOperation::batch(operation, context, driver, inputs.as_slice()).unwrap();
        comparison.assert_matches(&actual_outputs, &expected_outputs);
    }

    /// Checks the finite-difference configuration of [`check_operation_differentiation!`], which passes the same
    /// `step` and `epsilon` to [`check_differentiation`] for every case.
    ///
    /// # Panics
    ///
    /// Panics if `step` is not positive or `epsilon` is negative.
    #[track_caller]
    pub fn check_finite_difference_configuration(step: f64, epsilon: f64) {
        assert!(step > 0.0, "finite-difference step must be positive");
        assert!(epsilon >= 0.0, "comparison epsilon must be non-negative");
    }

    /// Fixtures of one [`check_operation_differentiation!`] case, converted into the selected backend's value family
    /// and checked by [`check_differentiation`].
    pub struct DifferentiationCase<'r, V> {
        /// Primal inputs, in operation input order.
        pub primals: Vec<V>,

        /// Input tangents, one for each primal input.
        pub tangents: Vec<V>,

        /// Expected primal outputs, in result order.
        pub primal_outputs: Vec<V>,

        /// Expected output tangents, one for each primal output.
        pub tangent_outputs: Vec<V>,

        /// Optional expected rendering of the fused JVP program.
        pub jvp: Option<&'r str>,
    }

    /// Checks one case of [`check_operation_differentiation!`]. The case builds a single-instruction program, checks
    /// its fused JVP and its linearization against the declared outputs, and independently checks the fused output
    /// tangents against the central directional finite difference `(f(x + h·ẋ) - f(x - h·ẋ)) / (2h)` with spacing
    /// `h = step`.
    ///
    /// # Parameters
    ///
    ///   - `operation`: Operation under test.
    ///   - `step`: Central finite-difference spacing.
    ///   - `epsilon`: Absolute tolerance for every comparison of actual and expected values.
    ///   - `case`: Inputs, tangents, expected outputs, and optional expected JVP rendering of the case.
    ///
    /// # Panics
    ///
    /// Panics if the fixture counts are inconsistent, if the program cannot be built, transformed, or interpreted,
    /// if the Jacobian-Vector Product (JVP) rendering differs from the expected one, or if any fused, linearized,
    /// or finite-difference result differs from its expected value by more than `epsilon`.
    #[track_caller]
    pub fn check_differentiation<
        T: DifferentiableType,
        V: Value<Type = T> + AbsDiffEq<Epsilon = f64> + Debug + Add<Output = V> + Sub<Output = V> + Mul<f64, Output = V>,
        O: Operation<Type = T>
            + InterpretableOperation<EagerContext<V, O>>
            + OperationProvider<T, GuardOperation<T>, Operation = O>
            + PartiallyEvaluatableOperation<TracingContext<V, O>>
            + DifferentiableOperation<TracingContext<V, O>>
            + DifferentiableOperation<PartialEvaluationContext<TracingContext<V, O>>>
            + ResidualZeroProvider<T, Operation = O>,
    >(
        operation: &O,
        step: f64,
        epsilon: f64,
        case: DifferentiationCase<'_, V>,
    ) where
        EagerContext<V, O>: Domain<Type = T, Value = V, Constant = V, Operation = O>,
        TracingContext<V, O>: StagingContext<Type = T, Constant = V, Operation = O>,
    {
        // Every primal input and output must have a corresponding tangent so both differentiation paths can use the
        // same expected results.
        let DifferentiationCase {
            primals,
            tangents,
            primal_outputs: expected_primals,
            tangent_outputs: expected_tangents,
            jvp: jvp_rendering,
        } = case;
        assert_eq!(primals.len(), tangents.len(), "primal and tangent input counts differ");
        assert_eq!(expected_primals.len(), expected_tangents.len(), "primal and tangent output counts differ");

        // Build a single-operation program with input types inferred from the fixture. All operation outputs become
        // program outputs; the placeholders describe the flat input and output vector structures.
        let mut builder = ProgramBuilder::<V, O>::new();
        let mut input_ids = Vec::with_capacity(primals.len());
        for input in &primals {
            input_ids.push(builder.add_input(Typed::r#type(input).into_owned()));
        }
        let output_ids = builder.add_instruction(operation.clone(), Vec::new(), input_ids, None).unwrap().to_vec();
        assert_eq!(output_ids.len(), expected_primals.len(), "declared output count is incorrect");
        let output_count = output_ids.len();
        let program = builder
            .build::<Vec<V>, Vec<V>>(output_ids, vec![Placeholder; primals.len()], vec![Placeholder; output_count])
            .unwrap();

        // Construct the fused derivative and, when supplied, check its expected symbolic program as well.
        let jvp = program.jvp().unwrap();
        if let Some(jvp_rendering) = jvp_rendering {
            assert_eq!(jvp.to_string(), jvp_rendering.trim_end());
        }

        // The fused JVP takes all primals followed by all tangents and returns outputs in that same grouping. Check
        // both halves against the fixture before using its tangents in the numerical check below.
        let jvp_inputs = primals.iter().cloned().chain(tangents.iter().cloned()).collect::<Vec<_>>();
        let actual = jvp.interpret(jvp_inputs).unwrap();
        assert_eq!(actual.len(), 2 * output_count);
        let (actual_primals, actual_tangents) = actual.split_at(output_count);
        for (actual, expected) in actual_primals.iter().zip(expected_primals.iter()) {
            approx::assert_abs_diff_eq!(actual, expected, epsilon = epsilon);
        }
        for (actual, expected) in actual_tangents.iter().zip(expected_tangents.iter()) {
            approx::assert_abs_diff_eq!(actual, expected, epsilon = epsilon);
        }

        // Linearization exercises separate primal and tangent construction destinations. A rule that omits a required
        // primal-to-tangent transfer can pass fused execution but fail on this path.
        let linearization = program.linearize().unwrap();

        // The primal program returns public primal outputs followed by residuals saved for the tangent program.
        let separated_primals = linearization.primal().interpret(primals.clone()).unwrap();
        assert_eq!(separated_primals.len(), output_count + linearization.residual_count());
        for (actual, expected) in separated_primals[..output_count].iter().zip(expected_primals.iter()) {
            approx::assert_abs_diff_eq!(actual, expected, epsilon = epsilon);
        }

        // Supply input tangents followed by the saved residuals. The tangent program returns only output tangents,
        // which must agree with the same fixture used for fused execution.
        let separated_inputs =
            tangents.iter().cloned().chain(separated_primals[output_count..].iter().cloned()).collect();
        let separated_tangents = linearization.tangent().interpret(separated_inputs).unwrap();
        assert_eq!(separated_tangents.len(), expected_tangents.len());
        for (actual, expected) in separated_tangents.iter().zip(expected_tangents.iter()) {
            approx::assert_abs_diff_eq!(actual, expected, epsilon = epsilon);
        }

        // Perturb every primal along its input tangent in both directions. Evaluating the original program at these
        // points gives a numerical directional derivative independent of the differentiation rules.
        let mut plus_inputs = Vec::with_capacity(primals.len());
        for (primal, tangent) in primals.iter().cloned().zip(tangents.iter().cloned()) {
            plus_inputs.push(primal + tangent * step);
        }
        let mut minus_inputs = Vec::with_capacity(primals.len());
        for (primal, tangent) in primals.iter().cloned().zip(tangents.iter().cloned()) {
            minus_inputs.push(primal - tangent * step);
        }
        let plus_outputs = program.interpret(plus_inputs).unwrap();
        let minus_outputs = program.interpret(minus_inputs).unwrap();
        assert_eq!(plus_outputs.len(), output_count);
        assert_eq!(minus_outputs.len(), output_count);

        // Compare the fused JVP with the central difference (f(x + h*v) - f(x - h*v)) / (2*h). The separated path has
        // already been checked against the same expected tangent values above.
        for ((actual, plus), minus) in actual_tangents.iter().zip(plus_outputs).zip(minus_outputs) {
            let estimate = (plus - minus) * (1.0 / (2.0 * step));
            approx::assert_abs_diff_eq!(actual, &estimate, epsilon = epsilon);
        }
    }

    /// Fixtures of one supported [`check_operation_transposition!`] case, converted into the selected backend's value
    /// family and checked by [`check_transposition`].
    pub struct TranspositionCase<'r, V: Value> {
        /// Operation inputs in source-input order. Each input carries its type, whether it is linear, and, for a known
        /// input, its concrete value.
        pub inputs: Vec<(V::Type, bool, Option<V>)>,

        /// Output cotangents, in result order.
        pub output_cotangents: Vec<V>,

        /// Expected input cotangents, in linear-input order.
        pub input_cotangents: Vec<V>,

        /// Optional expected rendering of the pullback program.
        pub pullback: Option<&'r str>,
    }

    /// Checks one supported case of [`check_operation_transposition!`] by transposing a single-instruction program
    /// with respect to its linear inputs and comparing the interpreted input cotangents under `comparison`. The
    /// pullback receives the output cotangents followed by the known input values in source-input order, and returns
    /// input cotangents in linear-input order.
    ///
    /// # Parameters
    ///
    ///   - `operation`: Operation under test.
    ///   - `case`: Inputs, output cotangents, expected input cotangents, and optional expected pullback rendering of
    ///     the case.
    ///   - `comparison`: [`Comparison`] applied to each input cotangent.
    ///
    /// # Panics
    ///
    /// Panics if the case has no linear input or inconsistent fixture counts, if the program cannot be built,
    /// transposed, or interpreted, if the pullback rendering differs from the expected one, or if `comparison` rejects
    /// an input cotangent.
    #[track_caller]
    pub fn check_transposition<
        T: DifferentiableType + ReferenceMemberType,
        V: Value<Type = T>,
        O: TransposableOperation<V, O>
            + InterpretableOperation<EagerContext<V, O>>
            + OperationProvider<T, GuardOperation<T>, Operation = O>
            + ResidualZeroProvider<T, Operation = O>
            + ReferenceAccessOperation<Transform: ReferenceTransform<Referent = <T as ReferenceMemberType>::Referent>>
            + OperationProvider<T, ReferenceNewOperation<<T as ReferenceMemberType>::Referent, T>, Operation = O>
            + OperationProvider<
                T,
                ReferenceAddUpdateOperation<
                    <T as ReferenceMemberType>::Referent,
                    T,
                    <O as ReferenceAccessOperation>::Transform,
                >,
                Operation = O,
            > + OperationProvider<T, AddOperation<T>, Operation = O>,
        M: Comparison<V>,
    >(
        operation: &O,
        case: TranspositionCase<'_, V>,
        comparison: &M,
    ) where
        EagerContext<V, O>: Domain<Type = T, Value = V, Constant = V, Operation = O>,
        TracingContext<V, O>: StagingContext<Type = T, Constant = V, Operation = O>,
    {
        let TranspositionCase { inputs, output_cotangents, input_cotangents, pullback: pullback_rendering } = case;
        let mut linear_indices = Vec::new();
        for (index, (_, linear, _)) in inputs.iter().enumerate() {
            if *linear {
                linear_indices.push(index);
            }
        }
        assert!(!linear_indices.is_empty(), "a supported transposition case needs at least one linear input");

        let mut builder = ProgramBuilder::<V, O>::new();
        let mut input_ids = Vec::with_capacity(inputs.len());
        for (r#type, _, _) in &inputs {
            input_ids.push(builder.add_input(r#type.clone()));
        }
        let output_ids = builder.add_instruction(operation.clone(), Vec::new(), input_ids, None).unwrap().to_vec();
        let output_count = output_ids.len();
        let program = builder
            .build::<Vec<V>, Vec<V>>(output_ids, vec![Placeholder; inputs.len()], vec![Placeholder; output_count])
            .unwrap();
        let pullback = program.transpose_with_respect_to(linear_indices.as_slice(), &[]).unwrap();
        if let Some(pullback_rendering) = pullback_rendering {
            assert_eq!(pullback.to_string(), pullback_rendering.trim_end());
        }

        assert_eq!(output_cotangents.len(), output_count, "declared output cotangent count is incorrect");
        let expected = input_cotangents;
        assert_eq!(expected.len(), linear_indices.len(), "declared input cotangent count is incorrect");
        let pullback_inputs = output_cotangents
            .into_iter()
            .chain(inputs.into_iter().filter_map(|(_, _, value)| value))
            .collect::<Vec<_>>();
        let actual = pullback.interpret(pullback_inputs).unwrap();
        assert_eq!(actual.len(), expected.len());
        for (actual, expected) in actual.iter().zip(expected.iter()) {
            comparison.assert_matches(actual, expected);
        }
    }

    /// Checks the `@rejected` contract of [`check_operation_transposition!`]: transposing a single-instruction program
    /// that applies `operation` to inputs of `input_types` with respect to every input must fail with the standard
    /// "is not transposable" [`ProgramError::UnsupportedOperation`] error.
    ///
    /// # Panics
    ///
    /// Panics if the program cannot be built or if transposition does not return the expected error.
    #[track_caller]
    pub fn check_transposition_rejection<
        T: DifferentiableType + ReferenceMemberType,
        V: Value<Type = T>,
        O: TransposableOperation<V, O>
            + ResidualZeroProvider<T, Operation = O>
            + ReferenceAccessOperation<Transform: ReferenceTransform<Referent = <T as ReferenceMemberType>::Referent>>
            + OperationProvider<T, ReferenceNewOperation<<T as ReferenceMemberType>::Referent, T>, Operation = O>
            + OperationProvider<
                T,
                ReferenceAddUpdateOperation<
                    <T as ReferenceMemberType>::Referent,
                    T,
                    <O as ReferenceAccessOperation>::Transform,
                >,
                Operation = O,
            > + OperationProvider<T, AddOperation<T>, Operation = O>,
    >(
        operation: O,
        input_types: Vec<T>,
    ) where
        TracingContext<V, O>: StagingContext<Type = T, Constant = V, Operation = O>,
    {
        let descriptor = Operation::name(&operation);
        let mut builder = ProgramBuilder::<V, O>::new();
        let input_count = input_types.len();
        let mut input_ids = Vec::with_capacity(input_count);
        for input_type in input_types {
            input_ids.push(builder.add_input(input_type));
        }
        let output_ids = builder.add_instruction(operation, Vec::new(), input_ids, None).unwrap().to_vec();
        let output_count = output_ids.len();
        let program = builder
            .build::<Vec<V>, Vec<V>>(output_ids, vec![Placeholder; input_count], vec![Placeholder; output_count])
            .unwrap();
        let input_indices = (0..input_count).collect::<Vec<_>>();
        assert!(matches!(
            program.transpose_with_respect_to(input_indices.as_slice(), &[]),
            Err(DifferentiationError::Program(
                ProgramError::UnsupportedOperation { message },
            )) if message == format!("operation `{descriptor}` is not transposable"),
        ));
    }

    /// Returns `function` unchanged while pinning its input type to [`LinearizationTracer`]s over the canonical eager
    /// [`Array`] reference context. [`check_gradient!`] passes its traced copy of the function through this identity so
    /// that the closure literal's otherwise unconstrained input type is inferred for the gradient computation.
    pub fn pin_traced<F: Fn(LinearizationTracer<EagerContext<Array, ArrayOperation<Array>>>) -> Output, Output>(
        function: F,
    ) -> F {
        function
    }

    /// Variant of [`pin_traced`] for a [`check_gradient!`] function that takes a runtime capture as its second
    /// argument. It pins both arguments to [`LinearizationTracer`]s over the canonical eager [`Array`] reference
    /// context.
    pub fn pin_traced_with_captures<
        F: Fn(
            LinearizationTracer<EagerContext<Array, ArrayOperation<Array>>>,
            LinearizationTracer<EagerContext<Array, ArrayOperation<Array>>>,
        ) -> Output,
        Output,
    >(
        function: F,
    ) -> F {
        function
    }

    /// Pins the input type of the concrete copy of a [`check_gradient!`] function to [`Array`] and normalizes its
    /// direct or fallible output into a [`Result`] (see [`MaybeFallible`]), producing the `evaluate` argument of
    /// [`fn@check_gradient`].
    pub fn pin_eager<F: Fn(Array) -> Output, Output: MaybeFallible<Array, ProgramError>>(
        function: F,
    ) -> impl Fn(Array) -> Result<Array, ProgramError> {
        move |input| MaybeFallible::into_result(function(input))
    }

    /// Variant of [`pin_eager`] for a [`check_gradient!`] function that takes a runtime capture as its second argument.
    /// It pins both arguments to [`Array`] and normalizes the function's output into a [`Result`].
    pub fn pin_eager_with_captures<F: Fn(Array, Array) -> Output, Output: MaybeFallible<Array, ProgramError>>(
        function: F,
    ) -> impl Fn(Array, Array) -> Result<Array, ProgramError> {
        move |input, captures| MaybeFallible::into_result(function(input, captures))
    }

    /// Checks the reverse mode `gradient` of the ℝⁿ → ℝ or ℂⁿ → ℝ function `evaluate` at `input` (an array of any
    /// shape whose function output is a rank-0 real `f64` array) against the central finite-difference estimates of its
    /// partials, perturbing one input element at a time with all others held fixed. This implements the assertion half
    /// of [`check_gradient!`], which computes `gradient` itself before calling this function. For a `c128` input, the
    /// two real partials of each element assemble the conjugate steepest-ascent gradient `complex(∂f/∂re, -∂f/∂im)`.
    ///
    /// # Parameters
    ///
    ///   - `gradient`: Gradient under test, with the same type as `input`.
    ///   - `evaluate`: Function evaluated directly on concrete perturbed inputs.
    ///   - `input`: Point at which the gradient is checked. Its element type must be `f64` or `c128`.
    ///   - `step`: Central finite-difference spacing `h` in `(f(x + h) - f(x - h)) / (2h)`.
    ///   - `tolerance`: Absolute tolerance for comparing `gradient` with the finite-difference estimate.
    ///
    /// # Panics
    ///
    /// Panics if `input` has an element type other than `f64` or `c128`, if `evaluate` returns an error, or if
    /// `gradient` differs from the finite-difference estimate by more than `tolerance`.
    #[track_caller]
    pub fn check_gradient(
        gradient: Array,
        evaluate: &dyn Fn(Array) -> Result<Array, ProgramError>,
        input: Array,
        step: f64,
        tolerance: f64,
    ) {
        let input_type = Typed::r#type(&input).into_owned();
        let element_count = Array::element_count(&input_type).unwrap();
        match input_type.data_type() {
            DataType::F64 => {
                let mut estimates = Vec::with_capacity(element_count);
                for index in 0..element_count {
                    let plus = perturbed_real(&input, &input_type, index, step);
                    let minus = perturbed_real(&input, &input_type, index, -step);
                    estimates.push(central_difference(evaluate, plus, minus, step));
                }
                let estimate = Array::from_elements::<f64>(input_type.clone(), &estimates).unwrap();
                approx::assert_abs_diff_eq!(gradient, estimate, epsilon = tolerance);
            }
            DataType::C128 => {
                // Per input element, the two central differences estimate the real partials that assemble the
                // conjugate steepest-ascent gradient `complex(∂f/∂re, -∂f/∂im)`.
                let part_type = input_type.clone().with_data_type(DataType::F64);
                let real_values = Real::real(&input).unwrap().to_f64s();
                let imaginary_values = Imaginary::imaginary(&input).unwrap().to_f64s();
                let mut real_estimates = Vec::with_capacity(element_count);
                let mut imaginary_estimates = Vec::with_capacity(element_count);
                for index in 0..element_count {
                    real_estimates.push(central_difference(
                        evaluate,
                        perturbed_complex(&part_type, &real_values, &imaginary_values, index, step, 0.0),
                        perturbed_complex(&part_type, &real_values, &imaginary_values, index, -step, 0.0),
                        step,
                    ));
                    imaginary_estimates.push(-central_difference(
                        evaluate,
                        perturbed_complex(&part_type, &real_values, &imaginary_values, index, 0.0, step),
                        perturbed_complex(&part_type, &real_values, &imaginary_values, index, 0.0, -step),
                        step,
                    ));
                }
                let estimate = Complex::complex(
                    &Array::from_elements::<f64>(part_type.clone(), &real_estimates).unwrap(),
                    &Array::from_elements::<f64>(part_type, &imaginary_estimates).unwrap(),
                )
                .unwrap();
                approx::assert_abs_diff_eq!(gradient, estimate, epsilon = tolerance);
            }
            other => panic!("finite-difference gradient checking requires an f64 or c128 input but got {other}"),
        }
    }

    /// Evaluates the rank-0 real `f64` output of a [`check_gradient!`] function, panicking with the function's error
    /// if it fails.
    #[track_caller]
    fn evaluate_scalar(evaluate: &dyn Fn(Array) -> Result<Array, ProgramError>, input: Array) -> f64 {
        match evaluate(input) {
            Ok(output) => output.to_f64s()[0],
            Err(error) => panic!("{error}"),
        }
    }

    /// Returns the central finite-difference estimate `(f(plus) - f(minus)) / (2 * step)` of `evaluate`.
    #[track_caller]
    fn central_difference(
        evaluate: &dyn Fn(Array) -> Result<Array, ProgramError>,
        plus: Array,
        minus: Array,
        step: f64,
    ) -> f64 {
        (evaluate_scalar(evaluate, plus) - evaluate_scalar(evaluate, minus)) / (2.0 * step)
    }

    /// Returns the `f64` array `input` with its element at `index` shifted by `delta`.
    #[track_caller]
    fn perturbed_real(input: &Array, input_type: &ArrayType, index: usize, delta: f64) -> Array {
        let mut values = input.to_f64s();
        values[index] += delta;
        Array::from_elements::<f64>(input_type.clone(), &values).unwrap()
    }

    /// Returns the `c128` array with real parts `real_values` and imaginary parts `imaginary_values`, with the element
    /// at `index` shifted by `real_delta` and `imaginary_delta`, respectively.
    #[track_caller]
    fn perturbed_complex(
        part_type: &ArrayType,
        real_values: &[f64],
        imaginary_values: &[f64],
        index: usize,
        real_delta: f64,
        imaginary_delta: f64,
    ) -> Array {
        let mut real_values = real_values.to_vec();
        let mut imaginary_values = imaginary_values.to_vec();
        real_values[index] += real_delta;
        imaginary_values[index] += imaginary_delta;
        Complex::complex(
            &Array::from_elements::<f64>(part_type.clone(), &real_values).unwrap(),
            &Array::from_elements::<f64>(part_type.clone(), &imaginary_values).unwrap(),
        )
        .unwrap()
    }
}

pub use crate::{
    check_builders, check_count, check_gradient, check_operation_batching, check_operation_differentiation,
    check_operation_partial_evaluation, check_operation_transposition, check_operation_type_inference, check_sharding,
    check_types, define_arithmetic_dimension_capability, define_dimension_arithmetic_operation,
    define_elementwise_capability, define_elementwise_operation, dispatch_on_array_element_type,
    impl_array_elementwise_operation, impl_differentiable_elementwise_operation, impl_differentiable_operation,
    impl_guardless_operation, impl_non_differentiable_operation, impl_non_transposable_operation,
    impl_nullary_batchable_operation, impl_nullary_transposable_operation, impl_parameterwise_operator,
    impl_reference_dischargeable_operation, impl_tracer_operator,
};

#[cfg(test)]
mod tests {
    use std::fmt::{Debug, Display, Formatter};
    use std::marker::PhantomData;
    use std::rc::Rc;

    use indoc::indoc;
    use num_complex::Complex;

    use crate::arrays::{
        Array, ArrayBatch, ArrayBatchingPolicy, ArrayIrBatchingPolicy, ArrayIrOperation, ArrayIrType, ArrayIrValue,
        ArrayOperation, ArrayType, DataType, Device, DeviceMesh, Dimension, DimensionBounds, DimensionError,
        DimensionType, DimensionValue, LogicalMesh, MeshAxis, MeshAxisType, Shape, Sharding, ShardingDimension,
        ShardingError,
    };
    use crate::batching::{
        BatchAxis, BatchAxisSpecification, BatchableOperation, BatchingContext, BatchingError, BatchingTracer, batch,
    };
    use crate::contexts::{Context, Domain, EagerContext, StagingContext};
    use crate::differentiation::{
        DifferentiableOperation, DifferentiableType, DifferentiationContext, DifferentiationDual, DifferentiationError,
        DifferentiationTracer, ResidualZeroProvider, TransposableOperation, TranspositionContext,
    };
    use crate::interpretation::{InterpretableOperation, InterpretationDriver};
    use crate::operations::{
        Abs, AbsOperation, Add, AddOperation, ArithmeticDimensionOperation, BroadcastOperation, DivOperation,
        ElementwiseOperation, ExpOperation, GuardOperation, MulOperation, Neg, NegOperation, ParallelVaryOperation,
        Reduce, ReductionKind, SinOperation, Sub, SubOperation, TransposeOperation, ZeroOperation,
    };
    use crate::parameters::Parameter;
    use crate::partial::{
        PartialEvaluationContext, PartialEvaluationValue, PartialTracer, PartialValue, PartiallyEvaluatableOperation,
    };
    use crate::programs::{
        EmptyRegionDriver, MaybeZero, NoReferenceTransform, Operation, OperationProvider, ProgramError,
        ReferenceDischargeContext, ReferenceDischargePolicy, ReferenceDischargeValue, ReferenceDischargeableOperation,
        ReferenceType, RegionInterface, Type, TypeError, TypeIdentityRenaming, Typed, ValueProjection,
    };
    use crate::tracing::{Tracer, TracingContext};

    const TEST_UNARY_OPERATION_NAME: &str = "test_unary";
    const TEST_BINARY_OPERATION_NAME: &str = "test_binary";

    define_elementwise_operation!(
        @unary
        /// Unary operation used to test [`define_elementwise_operation!`].
        TestUnaryOperation,
        TEST_UNARY_OPERATION_NAME,
        Neg,
        neg,
        check_data_types = [@numeric @real],
        check_array_types = [@no_unreduced],
    );

    impl_non_differentiable_operation!(TestUnaryOperation<ArrayType>);
    impl_non_transposable_operation!(TestUnaryOperation<ArrayType>);
    impl_reference_dischargeable_operation!(@reference_free TestUnaryOperation<ArrayType>);

    impl OperationProvider<ArrayType, ParallelVaryOperation> for TestUnaryOperation<ArrayType> {
        type Operation = Self;

        fn provide(_request: ParallelVaryOperation, input_types: &[&ArrayType]) -> Result<Self, ProgramError> {
            check_count!("input", input_types, 1, ProgramError);
            Err(ProgramError::UnsupportedOperation {
                message: "test operation family cannot align manual variation".to_string(),
            })
        }
    }

    impl_guardless_operation!(<T> TestUnaryOperation<T> where T: Type);

    impl From<ZeroOperation<ArrayType>> for TestUnaryOperation<ArrayType> {
        fn from(_operation: ZeroOperation<ArrayType>) -> Self {
            Self::new()
        }
    }

    impl ResidualZeroProvider<ArrayType> for TestUnaryOperation<ArrayType> {}

    impl From<TransposeOperation> for TestUnaryOperation<ArrayType> {
        fn from(_operation: TransposeOperation) -> Self {
            Self::new()
        }
    }

    impl From<BroadcastOperation> for TestUnaryOperation<ArrayType> {
        fn from(_operation: BroadcastOperation) -> Self {
            Self::new()
        }
    }

    impl From<NegOperation<DataType>> for TestUnaryOperation<DataType> {
        fn from(_operation: NegOperation<DataType>) -> Self {
            Self::new()
        }
    }

    impl From<NegOperation<ArrayType>> for TestUnaryOperation<ArrayType> {
        fn from(_operation: NegOperation<ArrayType>) -> Self {
            Self::new()
        }
    }

    impl From<TestUnaryOperation<ArrayType>> for ArrayOperation<Array> {
        fn from(_operation: TestUnaryOperation<ArrayType>) -> Self {
            Self::Neg(NegOperation::new())
        }
    }

    define_elementwise_operation!(
        @binary
        /// Binary operation used to test [`define_elementwise_operation!`].
        TestBinaryOperation,
        TEST_BINARY_OPERATION_NAME,
        Add,
        add,
        check_data_types = [@numeric, @real],
        check_array_types = [@same_unreduced_axes, @same_reduced_axes],
    );

    impl_non_differentiable_operation!(TestBinaryOperation<ArrayType>);
    impl_reference_dischargeable_operation!(@local_reference <T> TestBinaryOperation<T> where T: Type);

    impl OperationProvider<ArrayType, ParallelVaryOperation> for TestBinaryOperation<ArrayType> {
        type Operation = Self;

        fn provide(_request: ParallelVaryOperation, input_types: &[&ArrayType]) -> Result<Self, ProgramError> {
            check_count!("input", input_types, 1, ProgramError);
            Err(ProgramError::UnsupportedOperation {
                message: "test operation family cannot align manual variation".to_string(),
            })
        }
    }

    impl_guardless_operation!(<T> TestBinaryOperation<T> where T: Type);

    impl From<ZeroOperation<ArrayType>> for TestBinaryOperation<ArrayType> {
        fn from(_operation: ZeroOperation<ArrayType>) -> Self {
            Self::new()
        }
    }

    impl ResidualZeroProvider<ArrayType> for TestBinaryOperation<ArrayType> {}

    impl From<TransposeOperation> for TestBinaryOperation<ArrayType> {
        fn from(_operation: TransposeOperation) -> Self {
            Self::new()
        }
    }

    impl From<BroadcastOperation> for TestBinaryOperation<ArrayType> {
        fn from(_operation: BroadcastOperation) -> Self {
            Self::new()
        }
    }

    impl From<AddOperation<DataType>> for TestBinaryOperation<DataType> {
        fn from(_operation: AddOperation<DataType>) -> Self {
            Self::new()
        }
    }

    impl From<AddOperation<ArrayType>> for TestBinaryOperation<ArrayType> {
        fn from(_operation: AddOperation<ArrayType>) -> Self {
            Self::new()
        }
    }

    impl From<TestBinaryOperation<ArrayType>> for ArrayOperation<Array> {
        fn from(_operation: TestBinaryOperation<ArrayType>) -> Self {
            Self::Add(AddOperation::new())
        }
    }

    const TEST_MAGNITUDE_OPERATION_NAME: &str = "test_magnitude";
    const TEST_STRICT_ADD_OPERATION_NAME: &str = "test_strict_add";

    define_elementwise_operation!(
        @unary
        /// Unary operation used to test custom data type inference.
        TestMagnitudeOperation,
        TEST_MAGNITUDE_OPERATION_NAME,
        Abs,
        abs,
        infer_data_types = |input_types: &[DataType]| {
            Ok(vec![match input_types[0] {
                DataType::C64 => DataType::F32,
                DataType::C128 => DataType::F64,
                input_type => input_type,
            }])
        },
    );

    define_elementwise_operation!(
        @binary
        /// Binary operation used to test custom array type inference.
        TestStrictAddOperation,
        TEST_STRICT_ADD_OPERATION_NAME,
        Add,
        add,
        infer_array_types = |input_types: &[ArrayType]| {
            if input_types[0] != input_types[1] {
                return Err(TypeError::invalid("test strict-add inputs must have identical array types".to_string()));
            }
            Ok(vec![input_types[0].clone()])
        },
        check_data_types = [@numeric],
    );

    define_elementwise_capability!(
        @unary
        /// Unary capability used to test [`define_elementwise_capability!`].
        TestUnary,
        /// Applies the test unary operation.
        test_unary,
        TestUnaryOperation,
    );

    define_elementwise_capability!(
        @binary
        /// Binary capability used to test [`define_elementwise_capability!`].
        TestBinary,
        /// Applies the test binary operation to this value and `other`.
        test_binary(other),
        TestBinaryOperation,
    );

    const TEST_ARITHMETIC_DIMENSION_OPERATION_NAME: &str = "test_arithmetic_dimension";

    define_dimension_arithmetic_operation!(
        /// Dimension-arithmetic operation used to test [`define_dimension_arithmetic_operation!`].
        TestArithmeticDimensionOperation,
        TEST_ARITHMETIC_DIMENSION_OPERATION_NAME,
        TestArithmeticDimension,
        test_arithmetic_dimension,
        output_name = |left: &DimensionType, right: &DimensionType| {
            format!("{} + {}", left.dimension(), right.dimension())
        },
        infer_bounds = |left: &DimensionType, right: &DimensionType| {
            let lower = left
                .bounds()
                .lower()
                .checked_add(right.bounds().lower())
                .ok_or_else(|| DimensionError::ArithmeticOverflow {
                    message: "test dimension bounds overflow".to_string(),
                })?;
            let upper = match (left.bounds().upper(), right.bounds().upper()) {
                (Some(left), Some(right)) => left.checked_add(right).and_then(|sum| sum.checked_sub(1)),
                _ => None,
            };
            Ok((DimensionBounds::new(lower, upper)?, false))
        },
        provider = TestBinaryOperation<DimensionType>,
    );

    impl_guardless_operation!(TestArithmeticDimensionOperation);

    define_arithmetic_dimension_capability!(
        /// Dimension-arithmetic capability used to test [`define_arithmetic_dimension_capability!`].
        TestArithmeticDimension,
        /// Adds this test dimension to `right`.
        test_arithmetic_dimension(right),
        TestArithmeticDimensionOperation,
    );

    const TEST_GENERATED_DIMENSION_OPERATION_NAME: &str = "test_generated_dimension";

    define_dimension_arithmetic_operation!(
        /// Dimension operation testing inline capability generation.
        TestGeneratedDimensionOperation,
        TEST_GENERATED_DIMENSION_OPERATION_NAME,
        TestGeneratedDimension,
        test_generated_dimension,
        output_name = |left: &DimensionType, _right: &DimensionType| left.dimension().to_string(),
        infer_bounds = |left: &DimensionType, _right: &DimensionType| -> Result<_, DimensionError> {
            Ok((left.bounds(), false))
        },
        capability = {
            /// Dimension capability generated together with its operation.
            trait;
            /// Returns a dimension with the same bounds as `self` after consuming `other`.
            fn(other);
        },
    );

    impl_guardless_operation!(TestGeneratedDimensionOperation);

    const TEST_DIFFERENTIABLE_OPERATION_NAME: &str = "test_differentiable";

    define_elementwise_operation!(
        @binary
        /// Binary operation used to test [`impl_differentiable_operation!`].
        TestDifferentiableOperation,
        TEST_DIFFERENTIABLE_OPERATION_NAME,
        Add,
        add,
        check_data_types = [@numeric],
        check_array_types = [@same_unreduced_axes, @same_reduced_axes],
    );

    impl_differentiable_operation! {
        TestDifferentiableOperation<ArrayType>,
        jvp<C>
        where
            C::Type: DifferentiableType,
        {
            |_operation, _context, _driver, inputs| {
                check_count!("input", inputs, 2, ProgramError);
                Ok(vec![DifferentiationDual::new(inputs[0].primal().clone(), inputs[0].tangent().clone())?])
            }
        },
        transpose<V, O> {
            |_operation, context, _driver, inputs, outputs, accumulators| {
                check_count!("input", inputs, 2, ProgramError);
                check_count!("output", outputs, 1, ProgramError);
                check_count!("accumulator", accumulators, 2, DifferentiationError);
                {
                    let contribution = outputs[0].clone();
                    accumulators[0].accumulate(context, contribution)?;
                    let contribution = outputs[0].clone();
                    accumulators[1].accumulate(context, contribution)?;
                    Ok(())
                }
            }
        },
    }

    impl_guardless_operation!(<T> TestDifferentiableOperation<T> where T: Type);

    const TEST_REVERSED_SUB_OPERATION_NAME: &str = "test_reversed_sub";
    const TEST_NEGATED_ADD_OPERATION_NAME: &str = "test_negated_add";

    define_elementwise_operation!(
        @binary
        /// Binary operation with a `[@negative, @positive]` differentiation rule used to test
        /// [`impl_differentiable_elementwise_operation!`]. Interpretation reuses [`Sub`] as a stand-in because only
        /// the generated differentiation and transposition rules are under test.
        TestReversedSubOperation,
        TEST_REVERSED_SUB_OPERATION_NAME,
        Sub,
        sub,
        check_data_types = [@numeric],
        check_array_types = [@same_unreduced_axes, @same_reduced_axes],
    );

    impl_differentiable_elementwise_operation! {
        @linear
        TestReversedSubOperation,
        rule = [@negative, @positive]
    }

    impl_guardless_operation!(<T> TestReversedSubOperation<T> where T: Type);

    define_elementwise_operation!(
        @binary
        /// Binary operation with a `[@negative, @negative]` differentiation rule used to test
        /// [`impl_differentiable_elementwise_operation!`]. Interpretation reuses [`Add`] as a stand-in because only
        /// the generated differentiation and transposition rules are under test.
        TestNegatedAddOperation,
        TEST_NEGATED_ADD_OPERATION_NAME,
        Add,
        add,
        check_data_types = [@numeric],
        check_array_types = [@same_unreduced_axes, @same_reduced_axes],
    );

    impl_differentiable_elementwise_operation! {
        @linear
        TestNegatedAddOperation,
        rule = [@negative, @negative]
    }

    impl_guardless_operation!(<T> TestNegatedAddOperation<T> where T: Type);

    /// Unary operator used to test [`impl_tracer_operator!`].
    trait TestUnaryOperator {
        /// Result of applying this operator.
        type Output;

        /// Applies the operator.
        fn apply_unary(self) -> Self::Output;
    }

    /// Binary operator used to test [`impl_tracer_operator!`].
    trait TestBinaryOperator {
        /// Result of applying this operator.
        type Output;

        /// Applies the operator.
        fn apply_binary(self, right: Self) -> Self::Output;
    }

    /// Binary operator used to test type-directed operation selection in [`impl_tracer_operator!`].
    trait TestProvidedBinaryOperator {
        /// Result of applying this operator.
        type Output;

        /// Applies the operator selected for this tracer's program type.
        fn apply_provided_binary(self, right: Self) -> Self::Output;
    }

    define_elementwise_capability!(
        @unary
        /// Fallible capability used by the unary operator macro fixture.
        TestUnaryCapability,
        /// Applies the fixture's unary operation.
        apply_unary_fallible,
        TestUnaryOperation,
    );

    define_elementwise_capability!(
        @binary
        /// Fallible capability used by the ordinary binary operator macro fixture.
        TestBinaryCapability,
        /// Applies the fixture's ordinary binary operation.
        apply_binary_fallible(right),
        TestBinaryOperation,
    );

    define_elementwise_capability!(
        @binary
        /// Fallible capability used by the type-directed binary operator macro fixture.
        TestProvidedBinaryCapability,
        /// Applies the fixture's type-directed binary operation.
        apply_provided_binary_fallible(right),
        TestBinaryOperation,
    );

    impl_tracer_operator!(
        @unary TestUnaryOperator,
        apply_unary,
        TestUnaryCapability,
        apply_unary_fallible,
    );

    impl_tracer_operator!(
        @binary TestBinaryOperator,
        apply_binary,
        TestBinaryCapability,
        apply_binary_fallible,
    );

    impl_tracer_operator!(
        @binary TestProvidedBinaryOperator,
        apply_provided_binary,
        TestProvidedBinaryCapability,
        apply_provided_binary_fallible,
    );

    /// Type-directed nullary operation used to execute generated transposition and batching rules.
    #[derive(Clone, Debug)]
    struct TestNullaryOperation<T: Type>(PhantomData<fn() -> T>);

    impl<T: Type> TestNullaryOperation<T> {
        /// Constructs a fixture operation for the `T` type universe.
        fn new() -> Self {
            Self(PhantomData)
        }
    }

    impl<T: Type> Display for TestNullaryOperation<T> {
        fn fmt(&self, formatter: &mut Formatter<'_>) -> std::fmt::Result {
            formatter.write_str("test_nullary")
        }
    }

    impl Operation for TestNullaryOperation<DataType> {
        type Type = DataType;

        fn name(&self) -> &'static str {
            "test_nullary"
        }

        fn infer_output_types(
            &self,
            input_types: &[DataType],
            _region_interfaces: &[RegionInterface<DataType>],
        ) -> Result<Vec<DataType>, TypeError> {
            check_count!("input", input_types, 0, TypeError);
            Ok(vec![DataType::F64, DataType::F64])
        }
    }

    impl Operation for TestNullaryOperation<ArrayType> {
        type Type = ArrayType;

        fn name(&self) -> &'static str {
            "test_nullary"
        }

        fn infer_output_types(
            &self,
            input_types: &[ArrayType],
            _region_interfaces: &[RegionInterface<ArrayType>],
        ) -> Result<Vec<ArrayType>, TypeError> {
            check_count!("input", input_types, 0, TypeError);
            Ok(vec![ArrayType::scalar(DataType::F64), ArrayType::scalar(DataType::F64)])
        }
    }

    impl InterpretableOperation<EagerContext<Array, TestNullaryOperation<ArrayType>>> for TestNullaryOperation<ArrayType> {
        fn interpret<D: InterpretationDriver<EagerContext<Array, TestNullaryOperation<ArrayType>>>>(
            &self,
            _context: &EagerContext<Array, TestNullaryOperation<ArrayType>>,
            _driver: &D,
            inputs: &[Array],
        ) -> Result<Vec<Array>, ProgramError> {
            check_count!("input", inputs, 0, ProgramError);
            Ok(vec![Array::scalar(3.0).unwrap(), Array::scalar(4.0).unwrap()])
        }
    }

    impl_nullary_transposable_operation!(<T> TestNullaryOperation<T> where T: Type);
    impl_nullary_batchable_operation!(@replicated <T> TestNullaryOperation<T> where T: Type);

    impl_guardless_operation!(<T> TestNullaryOperation<T> where T: Type);

    /// Generic nullary operation used to instantiate generic macro forms.
    struct TestGenericNullaryOperation<T>(PhantomData<fn() -> T>);

    impl<T> Clone for TestGenericNullaryOperation<T> {
        fn clone(&self) -> Self {
            Self(PhantomData)
        }
    }

    impl<T> Debug for TestGenericNullaryOperation<T> {
        fn fmt(&self, formatter: &mut Formatter<'_>) -> std::fmt::Result {
            formatter.write_str("TestGenericNullaryOperation")
        }
    }

    impl<T> Display for TestGenericNullaryOperation<T> {
        fn fmt(&self, formatter: &mut Formatter<'_>) -> std::fmt::Result {
            formatter.write_str("test_generic_nullary")
        }
    }

    impl<T: Type> Operation for TestGenericNullaryOperation<T> {
        type Type = T;

        fn name(&self) -> &'static str {
            "test_generic_nullary"
        }

        fn infer_output_types(
            &self,
            input_types: &[T],
            _region_interfaces: &[RegionInterface<T>],
        ) -> Result<Vec<T>, TypeError> {
            check_count!("input", input_types, 0, TypeError);
            Ok(Vec::new())
        }
    }

    impl<C: Domain> InterpretableOperation<C> for TestGenericNullaryOperation<C::Type> {
        fn interpret<D: InterpretationDriver<C>>(
            &self,
            _context: &C,
            _driver: &D,
            inputs: &[C::Value],
        ) -> Result<Vec<C::Value>, ProgramError> {
            check_count!("input", inputs, 0, ProgramError);
            Ok(Vec::new())
        }
    }

    impl_non_differentiable_operation!(<C> TestGenericNullaryOperation<C>);
    impl_nullary_transposable_operation!(<T> TestGenericNullaryOperation<T>);
    impl_nullary_batchable_operation!(@replicated <D> TestGenericNullaryOperation<D>);

    impl_guardless_operation!(<T> TestGenericNullaryOperation<T> where T: Type);

    /// Generic nullary operation used to instantiate generic-plus-`where` macro forms.
    struct TestBoundedNullaryOperation<T>(PhantomData<fn() -> T>);

    impl<T> Clone for TestBoundedNullaryOperation<T> {
        fn clone(&self) -> Self {
            Self(PhantomData)
        }
    }

    impl<T> Debug for TestBoundedNullaryOperation<T> {
        fn fmt(&self, formatter: &mut Formatter<'_>) -> std::fmt::Result {
            formatter.write_str("TestBoundedNullaryOperation")
        }
    }

    impl<T> Display for TestBoundedNullaryOperation<T> {
        fn fmt(&self, formatter: &mut Formatter<'_>) -> std::fmt::Result {
            formatter.write_str("test_bounded_nullary")
        }
    }

    impl<T: Type> Operation for TestBoundedNullaryOperation<T> {
        type Type = T;

        fn name(&self) -> &'static str {
            "test_bounded_nullary"
        }

        fn infer_output_types(
            &self,
            input_types: &[T],
            _region_interfaces: &[RegionInterface<T>],
        ) -> Result<Vec<T>, TypeError> {
            check_count!("input", input_types, 0, TypeError);
            Ok(Vec::new())
        }
    }

    impl<C: Domain> InterpretableOperation<C> for TestBoundedNullaryOperation<C::Type> {
        fn interpret<D: InterpretationDriver<C>>(
            &self,
            _context: &C,
            _driver: &D,
            inputs: &[C::Value],
        ) -> Result<Vec<C::Value>, ProgramError> {
            check_count!("input", inputs, 0, ProgramError);
            Ok(Vec::new())
        }
    }

    impl_non_differentiable_operation!(<V> TestBoundedNullaryOperation<V> where V: Clone);
    impl_nullary_transposable_operation!(<O> TestBoundedNullaryOperation<O> where O: Clone);
    impl_nullary_batchable_operation!(@replicated <C> TestBoundedNullaryOperation<C> where C: Clone);

    impl_guardless_operation!(<T> TestBoundedNullaryOperation<T> where T: Type);

    #[test]
    fn test_check_count() {
        let check_input = |values: &[usize]| -> Result<(), ProgramError> {
            check_count!("input", values, 1, ProgramError);
            Ok(())
        };
        let check_output = |values: &[usize]| -> Result<(), ProgramError> {
            check_count!("output", values, 2, ProgramError);
            Ok(())
        };
        let check_accumulator = |values: &[usize]| -> Result<(), DifferentiationError> {
            check_count!("accumulator", values, 1, DifferentiationError);
            Ok(())
        };
        let check_input_types = |values: &[usize], expected: usize| -> Result<(), TypeError> {
            check_count!("input", values, expected, TypeError);
            Ok(())
        };
        let check_program_input_types = |values: &[usize]| -> Result<(), ProgramError> {
            check_count!("input", values, 1, TypeError);
            Ok(())
        };
        let check_differentiation_input_types = |values: &[usize]| -> Result<(), DifferentiationError> {
            check_count!("input", values, 1, TypeError);
            Ok(())
        };
        assert_eq!(check_input(&[0]), Ok(()));
        assert_eq!(check_input(&[]), Err(ProgramError::InvalidInputCount { expected: 1, actual: 0 }));
        assert_eq!(check_output(&[0, 1]), Ok(()));
        assert_eq!(check_output(&[0]), Err(ProgramError::InvalidOutputCount { expected: 2, actual: 1 }));
        assert_eq!(check_accumulator(&[0]), Ok(()));
        assert_eq!(
            check_accumulator(&[]),
            Err(DifferentiationError::InvalidAccumulatorCount { expected: 1, actual: 0 }),
        );
        assert_eq!(
            check_accumulator(&[]).unwrap_err().to_string(),
            "invalid number of accumulators; expected 1 but got 0",
        );
        assert_eq!(check_input_types(&[0], 1), Ok(()));
        assert_eq!(check_input_types(&[], 1), Err(TypeError::invalid("expected 1 input but got 0".to_string())),);
        assert_eq!(check_input_types(&[0], 2), Err(TypeError::invalid("expected 2 inputs but got 1".to_string())),);
        assert_eq!(check_program_input_types(&[0]), Ok(()));
        assert_eq!(
            check_program_input_types(&[]),
            Err(ProgramError::Type(TypeError::invalid("expected 1 input but got 0"))),
        );
        assert_eq!(check_differentiation_input_types(&[0]), Ok(()));
        assert_eq!(
            check_differentiation_input_types(&[]),
            Err(DifferentiationError::Program(ProgramError::Type(TypeError::invalid("expected 1 input but got 0")))),
        );
    }

    #[test]
    fn test_check_types_same() {
        let check = |expected: &[DataType], actual: Vec<DataType>| -> Result<(), TypeError> {
            check_types!(@same, "test", [expected, actual]);
            Ok(())
        };
        let check_program = |expected: &[DataType], actual: Vec<DataType>| -> Result<(), ProgramError> {
            check_types!(@same, "test", [expected, actual]);
            Ok(())
        };
        let check_differentiation =
            |expected: &[DataType], actual: Vec<DataType>| -> Result<(), DifferentiationError> {
                check_types!(@same, "test", [expected, actual]);
                Ok(())
            };
        let expected = [DataType::F32, DataType::F64];
        let error = TypeError::invalid("test type signature mismatch: expected [f32, f64] but got [f32, i64]");
        assert_eq!(check(&expected, expected.to_vec()), Ok(()));
        assert_eq!(check(&expected, vec![DataType::F32, DataType::I64]), Err(error.clone()));
        assert_eq!(check_program(&expected, expected.to_vec()), Ok(()));
        assert_eq!(
            check_program(&expected, vec![DataType::F32, DataType::I64]),
            Err(ProgramError::Type(error.clone())),
        );
        assert_eq!(check_differentiation(&expected, expected.to_vec()), Ok(()));
        assert_eq!(
            check_differentiation(&expected, vec![DataType::F32, DataType::I64]),
            Err(DifferentiationError::Program(ProgramError::Type(error))),
        );
    }

    #[test]
    fn test_check_types_data_types() {
        let check_numeric = |types: &[DataType]| -> Result<(), TypeError> {
            check_types!(@numeric, "test", types);
            Ok(())
        };
        let check_real = |types: &[DataType]| -> Result<(), TypeError> {
            check_types!(@real, "test", types);
            Ok(())
        };
        let check_float = |types: &[DataType]| -> Result<(), TypeError> {
            check_types!(@float, "test", types);
            Ok(())
        };
        let check_numeric_then_real = |types: &[DataType]| -> Result<(), TypeError> {
            check_types!(@numeric @real, "test", types);
            Ok(())
        };
        let check_real_then_numeric = |types: &[DataType]| -> Result<(), TypeError> {
            check_types!(@real @numeric, "test", types);
            Ok(())
        };
        let check_float_then_real = |types: &[DataType]| -> Result<(), TypeError> {
            check_types!(@float @real, "test", types);
            Ok(())
        };
        let check_real_then_float = |types: &[DataType]| -> Result<(), TypeError> {
            check_types!(@real @float, "test", types);
            Ok(())
        };
        assert_eq!(check_numeric(&[DataType::I32, DataType::F64, DataType::C128]), Ok(()));
        for r#type in [DataType::Boolean, DataType::Token, DataType::Zero] {
            assert_eq!(
                check_numeric(&[DataType::F32, r#type]),
                Err(TypeError::invalid(format!("`test` does not support input data type `{type}`", type = r#type))),
            );
        }
        assert_eq!(check_real(&[DataType::I64, DataType::F32]), Ok(()));
        assert_eq!(
            check_real(&[DataType::C64]),
            Err(TypeError::invalid("`test` does not support input data type `c64`".to_string())),
        );
        assert_eq!(check_float(&[DataType::BF16, DataType::F64, DataType::C64]), Ok(()));
        assert_eq!(
            check_float(&[DataType::I64]),
            Err(TypeError::invalid("`test` does not support input data type `i64`".to_string())),
        );
        assert_eq!(check_numeric_then_real(&[DataType::I32, DataType::F64]), Ok(()));
        assert_eq!(check_real_then_numeric(&[DataType::I32, DataType::F64]), Ok(()));
        assert_eq!(
            check_numeric_then_real(&[DataType::C128]),
            Err(TypeError::invalid("`test` does not support input data type `c128`".to_string())),
        );
        assert_eq!(
            check_numeric_then_real(&[DataType::Boolean]),
            Err(TypeError::invalid("`test` does not support input data type `bool`".to_string())),
        );
        assert_eq!(check_float_then_real(&[DataType::BF16, DataType::F64]), Ok(()));
        assert_eq!(check_real_then_float(&[DataType::BF16, DataType::F64]), Ok(()));
        assert_eq!(
            check_float_then_real(&[DataType::C64]),
            Err(TypeError::invalid("`test` does not support input data type `c64`".to_string())),
        );
        assert_eq!(
            check_float_then_real(&[DataType::I64]),
            Err(TypeError::invalid("`test` does not support input data type `i64`".to_string())),
        );
    }

    #[test]
    fn test_check_types_data_types_integer() {
        let check_integer = |types: &[DataType]| -> Result<(), TypeError> {
            check_types!(@integer, "test", types);
            Ok(())
        };

        let check_integer_then_numeric = |types: &[DataType]| -> Result<(), TypeError> {
            check_types!(@integer @numeric @real @integer, "test", types);
            Ok(())
        };

        let check_numeric_then_integer = |types: &[DataType]| -> Result<(), TypeError> {
            check_types!(@real @numeric @integer, "test", types);
            Ok(())
        };

        let check_integer_then_float = |types: &[DataType]| -> Result<(), TypeError> {
            check_types!(@integer @float, "test", types);
            Ok(())
        };

        let check_float_then_integer = |types: &[DataType]| -> Result<(), TypeError> {
            check_types!(@float @integer, "test", types);
            Ok(())
        };

        let integers = [
            DataType::I1,
            DataType::I2,
            DataType::I4,
            DataType::I8,
            DataType::I16,
            DataType::I32,
            DataType::I64,
            DataType::U1,
            DataType::U2,
            DataType::U4,
            DataType::U8,
            DataType::U16,
            DataType::U32,
            DataType::U64,
        ];
        assert_eq!(check_integer(&integers), Ok(()));
        assert_eq!(check_integer_then_numeric(&integers), Ok(()));
        assert_eq!(check_numeric_then_integer(&integers), Ok(()));

        for data_type in [DataType::Boolean, DataType::F32, DataType::C64, DataType::Token, DataType::Zero] {
            assert_eq!(
                check_integer(&[data_type]),
                Err(TypeError::invalid(format!("`test` does not support input data type `{data_type}`"))),
            );
        }
        assert_eq!(
            check_integer_then_float(&[DataType::I32]),
            Err(TypeError::invalid("`test` does not support input data type `i32`")),
        );
        assert_eq!(
            check_float_then_integer(&[DataType::F32]),
            Err(TypeError::invalid("`test` does not support input data type `f32`")),
        );
    }

    #[test]
    fn test_check_types_array_types() {
        let mesh = LogicalMesh::new(vec![
            MeshAxis::new("x", 1, MeshAxisType::Explicit).unwrap(),
            MeshAxis::new("y", 1, MeshAxisType::Explicit).unwrap(),
        ])
        .unwrap();
        let plain = ArrayType::scalar(DataType::F32);
        let unreduced_x = plain
            .clone()
            .with_sharding(Sharding::new(mesh.clone(), vec![]).unwrap().with_unreduced_axes(["x"]).unwrap())
            .unwrap();
        let unreduced_y = plain
            .clone()
            .with_sharding(Sharding::new(mesh.clone(), vec![]).unwrap().with_unreduced_axes(["y"]).unwrap())
            .unwrap();
        let reduced_x = plain
            .clone()
            .with_sharding(Sharding::new(mesh.clone(), vec![]).unwrap().with_reduced_axes(["x"]).unwrap())
            .unwrap();
        let reduced_y = plain
            .clone()
            .with_sharding(Sharding::new(mesh, vec![]).unwrap().with_reduced_axes(["y"]).unwrap())
            .unwrap();
        let check_no_unreduced = |types: &[ArrayType]| -> Result<(), TypeError> {
            check_types!(@no_unreduced, "test", types);
            Ok(())
        };
        let check_unreduced_axes = |types: &[ArrayType]| -> Result<(), TypeError> {
            check_types!(@same_unreduced_axes, "test", types);
            Ok(())
        };
        let check_reduced_axes = |types: &[ArrayType]| -> Result<(), TypeError> {
            check_types!(@same_reduced_axes, "test", types);
            Ok(())
        };
        assert_eq!(check_no_unreduced(std::slice::from_ref(&plain)), Ok(()));
        assert_eq!(
            check_no_unreduced(std::slice::from_ref(&unreduced_x)),
            Err(TypeError::invalid("`test` does not support unreduced inputs".to_string())),
        );
        assert_eq!(check_unreduced_axes(&[unreduced_x.clone(), unreduced_x.clone()]), Ok(()));
        assert_eq!(
            check_unreduced_axes(&[unreduced_x, unreduced_y]),
            Err(TypeError::invalid("`test` inputs must be unreduced over the same axes".to_string())),
        );
        assert_eq!(
            check_unreduced_axes(std::slice::from_ref(&plain)),
            Err(TypeError::invalid("expected 2 inputs but got 1".to_string())),
        );
        assert_eq!(check_reduced_axes(&[reduced_x.clone(), reduced_x.clone()]), Ok(()));
        assert_eq!(
            check_reduced_axes(&[reduced_x, reduced_y]),
            Err(TypeError::invalid("`test` inputs must be reduced over the same axes".to_string())),
        );
        assert_eq!(
            check_reduced_axes(std::slice::from_ref(&plain)),
            Err(TypeError::invalid("expected 2 inputs but got 1".to_string())),
        );
    }

    #[test]
    fn test_check_sharding() {
        let expected_mesh = LogicalMesh::new(vec![MeshAxis::new("x", 1, MeshAxisType::Auto).unwrap()]).unwrap();
        let actual_mesh = LogicalMesh::new(vec![MeshAxis::new("y", 1, MeshAxisType::Auto).unwrap()]).unwrap();
        let device_mesh = DeviceMesh::new(expected_mesh.clone(), vec![Device::new(0, 0)]).unwrap();
        let retyped_mesh = LogicalMesh::new(vec![MeshAxis::new("x", 1, MeshAxisType::Manual).unwrap()]).unwrap();
        let matching = Sharding::new(expected_mesh.clone(), vec![]).unwrap();
        let retyped = Sharding::new(retyped_mesh, vec![]).unwrap();
        let mismatching = Sharding::new(actual_mesh.clone(), vec![]).unwrap();
        let check = |sharding: &Sharding| -> Result<(), ShardingError> {
            check_sharding!(&device_mesh, sharding);
            Ok(())
        };
        assert_eq!(check(&matching), Ok(()));
        assert_eq!(check(&retyped), Ok(()));
        assert_eq!(
            check(&mismatching),
            Err(ShardingError::MeshMismatch { expected: expected_mesh, actual: actual_mesh }),
        );
    }

    #[test]
    fn test_check_builders() {
        let reference = Rc::new(0);
        let same = Rc::clone(&reference);
        let different = Rc::new(0);
        assert_eq!(check_builders!(&reference, &same), Ok(()));
        assert_eq!(check_builders!(&reference, &different), Err(ProgramError::MismatchedProgramBuilders));
        assert_eq!(check_builders!(&reference, [std::iter::empty::<&Rc<i32>>()]), Ok(()));
        assert_eq!(check_builders!(&reference, [[&same, &reference].into_iter()]), Ok(()));
        assert_eq!(
            check_builders!(&reference, [[&same, &different].into_iter()]),
            Err(ProgramError::MismatchedProgramBuilders),
        );
    }

    #[test]
    fn test_define_dimension_arithmetic_operation() {
        let left_type = DimensionType::new("left", DimensionBounds::new(1, Some(4)).unwrap());
        let right_type = DimensionType::new("right", DimensionBounds::new(2, Some(6)).unwrap());
        let operation = TestArithmeticDimensionOperation::new(&left_type, &right_type).unwrap();

        // The generated operation owns stable input metadata and the result name and bounds needed to infer a fresh
        // program-atom identity.
        assert_eq!(format!("{operation}"), TEST_ARITHMETIC_DIMENSION_OPERATION_NAME);
        assert_eq!(operation.name(), TEST_ARITHMETIC_DIMENSION_OPERATION_NAME,);
        assert_eq!(operation.left_type(), &left_type);
        assert_eq!(operation.right_type(), &right_type);
        assert_eq!(operation.output_bounds(), DimensionBounds::new(3, Some(9)).unwrap());
        let result = Operation::infer_output_types(&operation, &[left_type.clone(), right_type.clone()], &[]).unwrap();
        assert_ne!(result[0].variable(), left_type.variable());
        assert_ne!(result[0].variable(), right_type.variable());
        assert_eq!(result[0].bounds(), operation.output_bounds());
        assert_eq!(
            Operation::infer_output_types(&operation, std::slice::from_ref(&left_type), &[]),
            Err(TypeError::invalid("expected 2 inputs but got 1".to_string())),
        );
        // Providers check arity before indexing and preserve the constructor's input metadata.
        let provided = TestBinaryOperation::<DimensionType>::provide((), &[&left_type, &right_type]).unwrap();
        assert_eq!(provided.left_type(), &left_type);
        assert_eq!(provided.right_type(), &right_type);
        assert_eq!(provided.output_bounds(), operation.output_bounds());
        for input_types in [&[][..], &[&left_type][..], &[&left_type, &right_type, &left_type][..]] {
            assert!(matches!(
                TestBinaryOperation::<DimensionType>::provide((), input_types),
                Err(ProgramError::InvalidInputCount { expected: 2, actual }) if actual == input_types.len(),
            ));
        }

        fn assert_arithmetic_dimension_operation<O: ArithmeticDimensionOperation>() {}
        assert_arithmetic_dimension_operation::<TestArithmeticDimensionOperation>();

        // The generated identity-renaming implementation rewrites both declared input identities while preserving the
        // result metadata from which the output atom's identity will be inferred.
        let renamed_left = DimensionType::new("renamed_left", left_type.bounds());
        let renamed_right = DimensionType::new("renamed_right", right_type.bounds());
        let mut renaming = TypeIdentityRenaming::new();
        renaming
            .insert(left_type.variable().unwrap().clone(), renamed_left.variable().unwrap().clone())
            .unwrap();
        renaming
            .insert(right_type.variable().unwrap().clone(), renamed_right.variable().unwrap().clone())
            .unwrap();
        let renamed = operation.rename_type_identities(&renaming).unwrap();
        assert_eq!(renamed.left_type(), &renamed_left);
        assert_eq!(renamed.right_type(), &renamed_right);
        assert_eq!(renamed.output_name(), operation.output_name());
        assert_eq!(renamed.output_bounds(), operation.output_bounds());

        // The macro supplies the ordinary partial-evaluation marker implementation for any compatible context.
        fn assert_partially_evaluatable<
            C: Context<Type = DimensionType, Operation = TestArithmeticDimensionOperation>,
        >()
        where
            TestArithmeticDimensionOperation: PartiallyEvaluatableOperation<C>,
        {
        }
        assert_partially_evaluatable::<TracingContext<DimensionValue, TestArithmeticDimensionOperation>>();
    }

    #[test]
    fn test_define_dimension_arithmetic_operation_capability() {
        let left_type = DimensionType::new("left", DimensionBounds::new(1, Some(4)).unwrap());
        let right_type = DimensionType::new("right", DimensionBounds::new(2, Some(6)).unwrap());
        let context = TracingContext::<DimensionValue, TestGeneratedDimensionOperation>::new();
        let left = context.input(left_type.clone());
        let right = context.input(right_type);
        let output = left.test_generated_dimension(&right).unwrap();
        assert_eq!(output.r#type().bounds(), left_type.bounds());
        let builder = output.builder().borrow();
        assert_eq!(builder.instructions().len(), 1);
        assert_eq!(builder.instructions()[0].operation().name(), TEST_GENERATED_DIMENSION_OPERATION_NAME);
        assert_eq!(builder.instructions()[0].inputs(), &[left.atom_id().unwrap(), right.atom_id().unwrap()]);
        assert_eq!(builder.instructions()[0].outputs(), &[output.atom_id().unwrap()]);
    }

    #[test]
    fn test_define_arithmetic_dimension_capability() {
        let left_type = DimensionType::new("left", DimensionBounds::new(1, Some(4)).unwrap());
        let right_type = DimensionType::new("right", DimensionBounds::new(2, Some(6)).unwrap());
        let context = TracingContext::<DimensionValue, TestArithmeticDimensionOperation>::new();
        let left = context.input(left_type);
        let right = context.input(right_type);
        let output = left.test_arithmetic_dimension(&right).unwrap();
        assert_eq!(output.r#type().bounds(), DimensionBounds::new(3, Some(9)).unwrap());
        let builder = output.builder().borrow();
        assert_eq!(builder.instructions().len(), 1);
        assert_eq!(builder.instructions()[0].operation().name(), TEST_ARITHMETIC_DIMENSION_OPERATION_NAME,);
        assert_eq!(builder.instructions()[0].inputs(), &[left.atom_id().unwrap(), right.atom_id().unwrap()]);
        assert_eq!(builder.instructions()[0].outputs(), &[output.atom_id().unwrap()]);
    }

    #[test]
    fn test_define_elementwise_operation_unary() {
        let data_operation = TestUnaryOperation::<DataType>::new();
        let array_operation = TestUnaryOperation::<ArrayType>::new();
        assert_eq!(size_of::<TestUnaryOperation<DataType>>(), 0);
        assert_eq!(size_of::<TestUnaryOperation<ArrayType>>(), 0);
        assert_eq!(TestUnaryOperation::<DataType>::default().to_string(), TEST_UNARY_OPERATION_NAME);
        assert_eq!(format!("{data_operation:?}"), "TestUnaryOperation");
        assert_eq!(format!("{data_operation}"), TEST_UNARY_OPERATION_NAME);
        assert_eq!(data_operation.name(), TEST_UNARY_OPERATION_NAME);
        assert_eq!(ElementwiseOperation::input_count(&array_operation), 1);
        assert_eq!(data_operation.infer_output_types(&[DataType::F32], &[]), Ok(vec![DataType::F32]));
        assert_eq!(
            data_operation.infer_output_types(&[], &[]),
            Err(TypeError::invalid("expected 1 input but got 0".to_string())),
        );
        assert_eq!(
            data_operation.infer_output_types(&[DataType::Boolean], &[]),
            Err(TypeError::invalid("`test_unary` does not support input data type `bool`".to_string())),
        );
        assert_eq!(data_operation.infer_output_types(&[DataType::I64], &[]), Ok(vec![DataType::I64]),);
        assert_eq!(
            data_operation.infer_output_types(&[DataType::C64], &[]),
            Err(TypeError::invalid("`test_unary` does not support input data type `c64`".to_string())),
        );
        assert_eq!(
            Operation::infer_output_types(&array_operation, &[ArrayType::scalar(DataType::F32)], &[]),
            Ok(vec![ArrayType::scalar(DataType::F32)]),
        );
        let matrix_type = ArrayType::new(DataType::F32, Shape::new(vec![Dimension::Static(2), Dimension::Static(3)]));
        assert_eq!(
            Operation::infer_output_types(&array_operation, std::slice::from_ref(&matrix_type), &[]),
            Ok(vec![matrix_type]),
        );
        assert_eq!(
            Operation::infer_output_types(&array_operation, &[ArrayType::scalar(DataType::C64)], &[]),
            Err(TypeError::invalid("`test_unary` does not support input data type `c64`".to_string())),
        );
        let mesh = LogicalMesh::new(vec![MeshAxis::new("x", 1, MeshAxisType::Explicit).unwrap()]).unwrap();
        let unreduced_type = ArrayType::scalar(DataType::F32)
            .with_sharding(Sharding::new(mesh, vec![]).unwrap().with_unreduced_axes(["x"]).unwrap())
            .unwrap();
        assert_eq!(
            Operation::infer_output_types(&array_operation, &[unreduced_type], &[]),
            Err(TypeError::invalid("`test_unary` does not support unreduced inputs".to_string())),
        );
        assert_eq!(
            InterpretableOperation::<EagerContext<Array, TestUnaryOperation<ArrayType>>>::interpret(
                &array_operation,
                &EagerContext::new(),
                &EmptyRegionDriver,
                &[Array::scalar(2.0f32).unwrap()],
            ),
            Ok(vec![Array::scalar(-2.0f32).unwrap()]),
        );
        assert_eq!(
            InterpretableOperation::<EagerContext<Array, TestUnaryOperation<ArrayType>>>::interpret(
                &array_operation,
                &EagerContext::new(),
                &EmptyRegionDriver,
                &[],
            ),
            Err(ProgramError::InvalidInputCount { expected: 1, actual: 0 }),
        );
        let context = PartialEvaluationContext::new(EagerContext::<Array, TestUnaryOperation<ArrayType>>::new());
        let outputs = array_operation
            .partially_evaluate(
                &context,
                &EmptyRegionDriver,
                &[PartialEvaluationValue::known(Array::scalar(2.0f32).unwrap())],
            )
            .unwrap();
        assert_eq!(outputs.len(), 1);
        assert_eq!(outputs[0].as_known(), Some(&Array::scalar(-2.0f32).unwrap()));
    }

    #[test]
    fn test_define_elementwise_operation_binary() {
        let data_operation = TestBinaryOperation::<DataType>::new();
        let array_operation = TestBinaryOperation::<ArrayType>::new();
        assert_eq!(size_of::<TestBinaryOperation<DataType>>(), 0);
        assert_eq!(size_of::<TestBinaryOperation<ArrayType>>(), 0);
        assert_eq!(TestBinaryOperation::<DataType>::default().to_string(), TEST_BINARY_OPERATION_NAME);
        assert_eq!(format!("{data_operation:?}"), "TestBinaryOperation");
        assert_eq!(format!("{data_operation}"), TEST_BINARY_OPERATION_NAME);
        assert_eq!(data_operation.name(), TEST_BINARY_OPERATION_NAME);
        assert_eq!(ElementwiseOperation::input_count(&array_operation), 2);
        assert_eq!(data_operation.infer_output_types(&[DataType::F32, DataType::F64], &[]), Ok(vec![DataType::F64]),);
        assert_eq!(
            data_operation.infer_output_types(&[DataType::F32], &[]),
            Err(TypeError::invalid("expected 2 inputs but got 1".to_string())),
        );
        assert_eq!(
            data_operation.infer_output_types(&[DataType::Boolean, DataType::Boolean], &[]),
            Err(TypeError::invalid("`test_binary` does not support input data type `bool`".to_string())),
        );
        assert_eq!(data_operation.infer_output_types(&[DataType::I64, DataType::I64], &[]), Ok(vec![DataType::I64]),);
        assert_eq!(
            data_operation.infer_output_types(&[DataType::C64, DataType::C64], &[]),
            Err(TypeError::invalid("`test_binary` does not support input data type `c64`".to_string())),
        );
        let scalar_type = ArrayType::scalar(DataType::F32);
        let vector_type = ArrayType::new(DataType::F64, Shape::new(vec![Dimension::Static(2)]));
        assert_eq!(
            Operation::infer_output_types(&array_operation, &[scalar_type, vector_type.clone()], &[]),
            Ok(vec![vector_type]),
        );
        assert_eq!(
            Operation::infer_output_types(
                &array_operation,
                &[ArrayType::scalar(DataType::C64), ArrayType::scalar(DataType::C64)],
                &[],
            ),
            Err(TypeError::invalid("`test_binary` does not support input data type `c64`".to_string())),
        );
        let mesh = LogicalMesh::new(vec![
            MeshAxis::new("x", 1, MeshAxisType::Explicit).unwrap(),
            MeshAxis::new("y", 1, MeshAxisType::Explicit).unwrap(),
        ])
        .unwrap();
        let unreduced_x = ArrayType::scalar(DataType::F32)
            .with_sharding(Sharding::new(mesh.clone(), vec![]).unwrap().with_unreduced_axes(["x"]).unwrap())
            .unwrap();
        let unreduced_y = ArrayType::scalar(DataType::F32)
            .with_sharding(Sharding::new(mesh, vec![]).unwrap().with_unreduced_axes(["y"]).unwrap())
            .unwrap();
        assert_eq!(
            Operation::infer_output_types(&array_operation, &[unreduced_x, unreduced_y], &[]),
            Err(TypeError::invalid("`test_binary` inputs must be unreduced over the same axes".to_string())),
        );
        assert_eq!(
            InterpretableOperation::<EagerContext<Array, TestBinaryOperation<ArrayType>>>::interpret(
                &array_operation,
                &EagerContext::new(),
                &EmptyRegionDriver,
                &[Array::scalar(2.0f32).unwrap(), Array::scalar(3.0f32).unwrap()],
            ),
            Ok(vec![Array::scalar(5.0f32).unwrap()]),
        );
        let context = PartialEvaluationContext::new(EagerContext::<Array, TestBinaryOperation<ArrayType>>::new());
        let outputs = array_operation
            .partially_evaluate(
                &context,
                &EmptyRegionDriver,
                &[
                    PartialEvaluationValue::known(Array::scalar(2.0f32).unwrap()),
                    PartialEvaluationValue::known(Array::scalar(3.0f32).unwrap()),
                ],
            )
            .unwrap();
        assert_eq!(outputs.len(), 1);
        assert_eq!(outputs[0].as_known(), Some(&Array::scalar(5.0f32).unwrap()));
    }

    #[test]
    fn test_define_elementwise_operation_custom_inference() {
        let data_magnitude = TestMagnitudeOperation::<DataType>::new();
        let array_magnitude = TestMagnitudeOperation::<ArrayType>::new();
        assert_eq!(data_magnitude.infer_output_types(&[DataType::C64], &[]), Ok(vec![DataType::F32]),);
        let complex_vector = ArrayType::new(DataType::C128, Shape::new(vec![Dimension::Static(2)]));
        let real_vector = ArrayType::new(DataType::F64, Shape::new(vec![Dimension::Static(2)]));
        assert_eq!(
            Operation::infer_output_types(&array_magnitude, std::slice::from_ref(&complex_vector), &[]),
            Ok(vec![real_vector.clone()]),
        );
        assert_eq!(
            ElementwiseOperation::infer_output_types(&array_magnitude, std::slice::from_ref(&complex_vector)),
            Ok(vec![real_vector]),
        );

        let data_strict_add = TestStrictAddOperation::<DataType>::new();
        let array_strict_add = TestStrictAddOperation::<ArrayType>::new();
        assert_eq!(data_strict_add.infer_output_types(&[DataType::F32, DataType::F64], &[]), Ok(vec![DataType::F64]),);
        let scalar = ArrayType::scalar(DataType::F32);
        assert_eq!(
            Operation::infer_output_types(&array_strict_add, &[scalar.clone(), scalar.clone()], &[]),
            Ok(vec![scalar.clone()]),
        );
        let vector = ArrayType::new(DataType::F32, Shape::new(vec![Dimension::Static(2)]));
        let expected = Err(TypeError::invalid("test strict-add inputs must have identical array types".to_string()));
        assert_eq!(
            Operation::infer_output_types(&array_strict_add, &[scalar.clone(), vector.clone()], &[]),
            expected.clone(),
        );
        assert_eq!(ElementwiseOperation::infer_output_types(&array_strict_add, &[scalar, vector]), expected);
    }

    #[test]
    fn test_define_elementwise_capability_unary() {
        let context = TracingContext::<Array, TestUnaryOperation<ArrayType>>::new();
        let output = context.input(ArrayType::scalar(DataType::F32)).test_unary().unwrap();
        let builder = output.builder().borrow();
        assert_eq!(builder.instructions().len(), 1);
        assert_eq!(builder.instructions()[0].operation().name(), TEST_UNARY_OPERATION_NAME);
        assert_eq!(builder.instructions()[0].inputs().len(), 1);
        assert_eq!(builder.instructions()[0].outputs(), &[output.atom_id().unwrap()]);
    }

    #[test]
    fn test_define_elementwise_capability_binary() {
        let context = TracingContext::<Array, TestBinaryOperation<ArrayType>>::new();
        let left = context.input(ArrayType::scalar(DataType::F32));
        let right = context.input(ArrayType::scalar(DataType::F32));
        let output = left.test_binary(&right).unwrap();
        let builder = output.builder().borrow();
        assert_eq!(builder.instructions().len(), 1);
        assert_eq!(builder.instructions()[0].operation().name(), TEST_BINARY_OPERATION_NAME);
        assert_eq!(builder.instructions()[0].inputs(), &[left.atom_id().unwrap(), right.atom_id().unwrap()]);
        assert_eq!(builder.instructions()[0].outputs(), &[output.atom_id().unwrap()]);
    }

    #[test]
    fn test_impl_guardless_operation() {
        // Both the generic and the non-generic forms reject every guard request with the family-independent message.
        let array_type = ArrayType::scalar(DataType::F64);
        let guard = GuardOperation::new("region", vec![array_type.clone()]);
        assert!(matches!(
            TestUnaryOperation::<ArrayType>::provide(guard, &[&array_type]),
            Err(ProgramError::UnsupportedOperation { message })
                if message == "the input types of `region` leave identity relationships unproven, but the operation \
                               family cannot represent the guard required to preserve these input checks",
        ));
        let dimension_type = DimensionValue::constant(2).unwrap().r#type().into_owned();
        let guard = GuardOperation::new("call", vec![dimension_type.clone()]);
        assert!(matches!(
            TestArithmeticDimensionOperation::provide(guard, &[&dimension_type]),
            Err(ProgramError::UnsupportedOperation { message })
                if message == "the input types of `call` leave identity relationships unproven, but the operation \
                               family cannot represent the guard required to preserve these input checks",
        ));
    }

    #[test]
    fn test_impl_reference_dischargeable_operation() {
        // The array universe has no reference-typed spelling, which is valid here because the generated rule only
        // replays ordinary instruction inputs and rejects every live reference handle before inspecting its type.
        #[derive(Copy, Clone, Debug, PartialEq)]
        struct WholeArray;

        #[derive(Copy, Clone, Debug)]
        struct TestArrayReferenceDischarge;

        impl<C: Domain<Type = ArrayType>> ReferenceDischargePolicy<C> for TestArrayReferenceDischarge {
            type Referent = ArrayType;
            type Transform = NoReferenceTransform<ArrayType, ArrayType>;
            type Alias = WholeArray;

            fn storage_alias(_referent: &ArrayType) -> WholeArray {
                WholeArray
            }

            fn read(_context: &C, current: &C::Value, _alias: &WholeArray) -> Result<C::Value, ProgramError> {
                Ok(current.clone())
            }

            fn write(
                _context: &C,
                _current: &C::Value,
                replacement: C::Value,
                _alias: &WholeArray,
            ) -> Result<C::Value, ProgramError> {
                Ok(replacement)
            }
        }

        let operation = TestUnaryOperation::<ArrayType>::new();
        let context = ReferenceDischargeContext::<
            EagerContext<Array, TestUnaryOperation<ArrayType>>,
            TestArrayReferenceDischarge,
        >::new(EagerContext::new());
        let inputs = [ReferenceDischargeValue::Value(Array::scalar(2.0f32).unwrap())];

        // A reference-free, region-free application replays verbatim through the destination, which executes it and
        // returns its outputs as ordinary carriers.
        assert_eq!(
            operation.discharge_references(&context, &EmptyRegionDriver, &inputs),
            Ok(vec![ReferenceDischargeValue::Value(Array::scalar(-2.0f32).unwrap())]),
        );

        // An instruction input that is a live reference handle is rejected too, because a reference-touching operation
        // owns its own rewrite. The handle's own rendering is spliced into the expected diagnostic because a top-level
        // environment identity is minted process-globally and is therefore not stable across runs.
        let reference = ReferenceDischargeValue::from(
            context
                .bind_discharged(ReferenceType::new(ArrayType::scalar(DataType::F32)), Array::scalar(1.0f32).unwrap())
                .unwrap(),
        );
        assert_eq!(
            operation.discharge_references(&context, &EmptyRegionDriver, std::slice::from_ref(&reference)),
            Err(ProgramError::MalformedProgram(format!(
                "reference discharge expected a value input 0 of `test_unary` but received {reference}",
            ))),
        );

        // The local-reference selector uses the same replay path for a region-free application, but rejects external
        // references with the local-state rule's boundary diagnostic rather than the reference-free replay error.
        let context = ReferenceDischargeContext::<
            EagerContext<Array, TestBinaryOperation<ArrayType>>,
            TestArrayReferenceDischarge,
        >::new(EagerContext::new());
        let operation = TestBinaryOperation::<ArrayType>::new();
        let inputs = [ReferenceDischargeValue::Value(Array::scalar(2.0f32).unwrap())];
        assert_eq!(
            operation.discharge_references(&context, &EmptyRegionDriver, &[inputs[0].clone(), inputs[0].clone()]),
            Ok(vec![ReferenceDischargeValue::Value(Array::scalar(4.0f32).unwrap())]),
        );
        let reference = context
            .bind_discharged(ReferenceType::new(ArrayType::scalar(DataType::F32)), Array::scalar(1.0f32).unwrap())
            .unwrap();
        assert_eq!(
            operation.discharge_references(&context, &EmptyRegionDriver, &[reference.into(), inputs[0].clone()]),
            Err(ProgramError::UnsupportedOperation {
                message: "`test_binary` does not thread external references through discharge, but input 0 is a \
                          reference; pass reference-free inputs or discharge external references first"
                    .to_string(),
            }),
        );
    }

    #[test]
    fn test_impl_differentiable_operation() {
        // The generic macro forwards every differentiation dual to the caller-provided JVP body without imposing
        // elementwise alignment or structural-zero handling.
        let inputs = [
            DifferentiationDual::new(Array::scalar(2.0f32).unwrap(), Array::scalar(4.0f32).unwrap()).unwrap(),
            DifferentiationDual::new(Array::scalar(3.0f32).unwrap(), Array::scalar(5.0f32).unwrap()).unwrap(),
        ];
        let outputs = TestDifferentiableOperation::<ArrayType>::new()
            .jvp(
                &DifferentiationContext::fused(EagerContext::<Array, TestDifferentiableOperation<ArrayType>>::new()),
                &EmptyRegionDriver,
                &inputs,
            )
            .unwrap();
        assert_eq!(outputs.len(), 1);
        assert_eq!(outputs[0].primal(), &Array::scalar(2.0f32).unwrap());
        assert!(
            matches!(outputs[0].tangent(), MaybeZero::Value(tangent) if tangent == &Array::scalar(4.0f32).unwrap())
        );

        // The generic transposition shell likewise forwards the complete partial-input and cotangent slices to the
        // supplied body and preserves the driver's static dispatch.
        let mut context = TranspositionContext::new(TracingContext::<Array, ArrayOperation<Array>>::new());
        let output_cotangent = context.input(ArrayType::scalar(DataType::F32));
        let output_cotangent_id = output_cotangent.atom_id();
        let inputs = [
            PartialValue::Unknown(ArrayType::scalar(DataType::F32)),
            PartialValue::Unknown(ArrayType::scalar(DataType::F32)),
        ];
        let accumulators = context.cotangent_accumulators(&inputs, &[]).unwrap();
        TestDifferentiableOperation::<ArrayType>::new()
            .transpose(&mut context, &EmptyRegionDriver, &inputs, &[MaybeZero::Value(output_cotangent)], &accumulators)
            .unwrap();
        let input_cotangents = context.take_cotangents(&accumulators).unwrap();
        assert_eq!(input_cotangents.len(), 2);
        assert!(input_cotangents.iter().all(
            |cotangent| matches!(cotangent, MaybeZero::Value(cotangent) if cotangent.atom_id() == output_cotangent_id)
        ));
    }

    #[test]
    fn test_impl_differentiable_elementwise_operation_linear() {
        let inputs = [
            DifferentiationDual::new(Array::scalar(2.0f32).unwrap(), Array::scalar(4.0f32).unwrap()).unwrap(),
            DifferentiationDual::new(Array::scalar(3.0f32).unwrap(), Array::scalar(5.0f32).unwrap()).unwrap(),
        ];
        let outputs = AddOperation::new()
            .jvp(
                &DifferentiationContext::fused(EagerContext::<Array, ArrayOperation<Array>>::new()),
                &EmptyRegionDriver,
                &inputs,
            )
            .unwrap();
        assert_eq!(outputs.len(), 1);
        assert_eq!(outputs[0].primal(), &Array::scalar(5.0f32).unwrap());
        assert!(
            matches!(outputs[0].tangent(), MaybeZero::Value(tangent) if tangent == &Array::scalar(9.0f32).unwrap())
        );

        let context = TracingContext::<Array, ArrayOperation<Array>>::new();
        let output_cotangent = context.input(ArrayType::scalar(DataType::F32));
        let output_cotangent_id = output_cotangent.atom_id();
        let input_cotangents = {
            let mut rule_context = TranspositionContext::new(context.clone());
            let rule_inputs = &[
                PartialValue::Unknown(ArrayType::scalar(DataType::F32)),
                PartialValue::Unknown(ArrayType::scalar(DataType::F32)),
            ];
            let accumulators = rule_context.cotangent_accumulators(rule_inputs, &[]).unwrap();
            <AddOperation<ArrayType> as TransposableOperation<Array, ArrayOperation<Array>>>::transpose(
                &AddOperation::new(),
                &mut rule_context,
                &EmptyRegionDriver,
                rule_inputs,
                &[MaybeZero::Value(output_cotangent.clone())],
                &accumulators,
            )
            .unwrap();
            rule_context.take_cotangents(&accumulators).unwrap()
        };
        assert_eq!(input_cotangents.len(), 2);
        assert!(matches!(
            &input_cotangents[0],
            MaybeZero::Value(cotangent) if cotangent.atom_id() == output_cotangent_id,
        ));
        assert!(matches!(
            &input_cotangents[1],
            MaybeZero::Value(cotangent) if cotangent.atom_id() == output_cotangent_id,
        ));
    }

    #[test]
    fn test_impl_differentiable_elementwise_operation_linear_negative_signs() {
        // A `[@negative, @positive]` rule combines both live tangents as `right - left` and negates a left-only
        // tangent. The primal values come from the stand-in `Sub` interpretation and are irrelevant to the rule.
        let context = EagerContext::<Array, TestReversedSubOperation<ArrayType>>::new();
        let inputs = [
            DifferentiationDual::new(Array::scalar(2.0f32).unwrap(), Array::scalar(4.0f32).unwrap()).unwrap(),
            DifferentiationDual::new(Array::scalar(3.0f32).unwrap(), Array::scalar(5.0f32).unwrap()).unwrap(),
        ];
        let outputs = TestReversedSubOperation::<ArrayType>::new()
            .jvp(&DifferentiationContext::fused(context), &EmptyRegionDriver, &inputs)
            .unwrap();
        assert_eq!(outputs.len(), 1);
        assert!(
            matches!(outputs[0].tangent(), MaybeZero::Value(tangent) if tangent == &Array::scalar(1.0f32).unwrap())
        );
        let inputs = [
            DifferentiationDual::new(Array::scalar(2.0f32).unwrap(), Array::scalar(4.0f32).unwrap()).unwrap(),
            DifferentiationDual::new_with_zero_tangent(Array::scalar(3.0f32).unwrap()).unwrap(),
        ];
        let outputs = TestReversedSubOperation::<ArrayType>::new()
            .jvp(&DifferentiationContext::fused(context), &EmptyRegionDriver, &inputs)
            .unwrap();
        assert!(
            matches!(outputs[0].tangent(), MaybeZero::Value(tangent) if tangent == &Array::scalar(-4.0f32).unwrap())
        );
        let inputs = [
            DifferentiationDual::new_with_zero_tangent(Array::scalar(2.0f32).unwrap()).unwrap(),
            DifferentiationDual::new(Array::scalar(3.0f32).unwrap(), Array::scalar(5.0f32).unwrap()).unwrap(),
        ];
        let outputs = TestReversedSubOperation::<ArrayType>::new()
            .jvp(&DifferentiationContext::fused(context), &EmptyRegionDriver, &inputs)
            .unwrap();
        assert!(
            matches!(outputs[0].tangent(), MaybeZero::Value(tangent) if tangent == &Array::scalar(5.0f32).unwrap())
        );

        // A `[@negative, @negative]` rule combines both live tangents as `-(left + right)`.
        let context = EagerContext::<Array, TestNegatedAddOperation<ArrayType>>::new();
        let inputs = [
            DifferentiationDual::new(Array::scalar(2.0f32).unwrap(), Array::scalar(4.0f32).unwrap()).unwrap(),
            DifferentiationDual::new(Array::scalar(3.0f32).unwrap(), Array::scalar(5.0f32).unwrap()).unwrap(),
        ];
        let outputs = TestNegatedAddOperation::<ArrayType>::new()
            .jvp(&DifferentiationContext::fused(context), &EmptyRegionDriver, &inputs)
            .unwrap();
        assert_eq!(outputs.len(), 1);
        assert!(
            matches!(outputs[0].tangent(), MaybeZero::Value(tangent) if tangent == &Array::scalar(-9.0f32).unwrap())
        );
        let inputs = [
            DifferentiationDual::new_with_zero_tangent(Array::scalar(2.0f32).unwrap()).unwrap(),
            DifferentiationDual::new(Array::scalar(3.0f32).unwrap(), Array::scalar(5.0f32).unwrap()).unwrap(),
        ];
        let outputs = TestNegatedAddOperation::<ArrayType>::new()
            .jvp(&DifferentiationContext::fused(context), &EmptyRegionDriver, &inputs)
            .unwrap();
        assert!(
            matches!(outputs[0].tangent(), MaybeZero::Value(tangent) if tangent == &Array::scalar(-5.0f32).unwrap())
        );
    }

    #[test]
    fn test_impl_differentiable_elementwise_operation_linear_negative_transposition() {
        // A negative coefficient stages a negation of the output cotangent while a positive coefficient passes it
        // through unchanged.
        let context = TracingContext::<Array, ArrayOperation<Array>>::new();
        let output_cotangent = context.input(ArrayType::scalar(DataType::F32));
        let output_cotangent_id = output_cotangent.atom_id();
        let input_cotangents = {
            let mut rule_context = TranspositionContext::new(context.clone());
            let rule_inputs = &[
                PartialValue::Unknown(ArrayType::scalar(DataType::F32)),
                PartialValue::Unknown(ArrayType::scalar(DataType::F32)),
            ];
            let accumulators = rule_context.cotangent_accumulators(rule_inputs, &[]).unwrap();
            <TestReversedSubOperation<ArrayType> as TransposableOperation<Array, ArrayOperation<Array>>>::transpose(
                &TestReversedSubOperation::<ArrayType>::new(),
                &mut rule_context,
                &EmptyRegionDriver,
                rule_inputs,
                &[MaybeZero::Value(output_cotangent.clone())],
                &accumulators,
            )
            .unwrap();
            rule_context.take_cotangents(&accumulators).unwrap()
        };
        assert_eq!(input_cotangents.len(), 2);
        assert!(matches!(
            &input_cotangents[0],
            MaybeZero::Value(cotangent) if cotangent.atom_id() != output_cotangent_id,
        ));
        assert!(matches!(
            &input_cotangents[1],
            MaybeZero::Value(cotangent) if cotangent.atom_id() == output_cotangent_id,
        ));
        {
            let builder = context.builder().borrow();
            assert_eq!(builder.instructions().len(), 1);
            assert_eq!(builder.instructions()[0].operation().name(), "neg");
        }

        // Both coefficients of a `[@negative, @negative]` rule stage negations.
        let context = TracingContext::<Array, ArrayOperation<Array>>::new();
        let output_cotangent = context.input(ArrayType::scalar(DataType::F32));
        let output_cotangent_id = output_cotangent.atom_id();
        let input_cotangents = {
            let mut rule_context = TranspositionContext::new(context.clone());
            let rule_inputs = &[
                PartialValue::Unknown(ArrayType::scalar(DataType::F32)),
                PartialValue::Unknown(ArrayType::scalar(DataType::F32)),
            ];
            let accumulators = rule_context.cotangent_accumulators(rule_inputs, &[]).unwrap();
            <TestNegatedAddOperation<ArrayType> as TransposableOperation<Array, ArrayOperation<Array>>>::transpose(
                &TestNegatedAddOperation::<ArrayType>::new(),
                &mut rule_context,
                &EmptyRegionDriver,
                rule_inputs,
                &[MaybeZero::Value(output_cotangent)],
                &accumulators,
            )
            .unwrap();
            rule_context.take_cotangents(&accumulators).unwrap()
        };
        assert_eq!(input_cotangents.len(), 2);
        for input_cotangent in &input_cotangents {
            assert!(matches!(
                input_cotangent,
                MaybeZero::Value(cotangent) if cotangent.atom_id() != output_cotangent_id,
            ));
        }
        let builder = context.builder().borrow();
        assert_eq!(builder.instructions().len(), 2);
        assert_eq!(builder.instructions()[0].operation().name(), "neg");
        assert_eq!(builder.instructions()[1].operation().name(), "neg");
    }

    #[test]
    fn test_impl_differentiable_elementwise_operation_unary_jvp_contributions() {
        let outputs = SinOperation::new()
            .jvp(
                &DifferentiationContext::fused(EagerContext::<Array, ArrayOperation<Array>>::new()),
                &EmptyRegionDriver,
                &[DifferentiationDual::new(Array::scalar(0.0f32).unwrap(), Array::scalar(4.0f32).unwrap()).unwrap()],
            )
            .unwrap();
        assert_eq!(outputs.len(), 1);
        assert_eq!(outputs[0].primal(), &Array::scalar(0.0f32).unwrap());
        assert!(
            matches!(outputs[0].tangent(), MaybeZero::Value(tangent) if tangent == &Array::scalar(4.0f32).unwrap())
        );

        let outputs = ExpOperation::new()
            .jvp(
                &DifferentiationContext::fused(EagerContext::<Array, ArrayOperation<Array>>::new()),
                &EmptyRegionDriver,
                &[DifferentiationDual::new(Array::scalar(0.0f32).unwrap(), Array::scalar(3.0f32).unwrap()).unwrap()],
            )
            .unwrap();
        assert_eq!(outputs.len(), 1);
        assert_eq!(outputs[0].primal(), &Array::scalar(1.0f32).unwrap());
        assert!(
            matches!(outputs[0].tangent(), MaybeZero::Value(tangent) if tangent == &Array::scalar(3.0f32).unwrap())
        );
    }

    #[test]
    fn test_impl_differentiable_elementwise_operation_binary_jvp_contributions() {
        let outputs = MulOperation::new()
            .jvp(
                &DifferentiationContext::fused(EagerContext::<Array, ArrayOperation<Array>>::new()),
                &EmptyRegionDriver,
                &[
                    DifferentiationDual::new(Array::scalar(2.0f32).unwrap(), Array::scalar(4.0f32).unwrap()).unwrap(),
                    DifferentiationDual::new(Array::scalar(3.0f32).unwrap(), Array::scalar(5.0f32).unwrap()).unwrap(),
                ],
            )
            .unwrap();
        assert_eq!(outputs.len(), 1);
        assert_eq!(outputs[0].primal(), &Array::scalar(6.0f32).unwrap());
        assert!(
            matches!(outputs[0].tangent(), MaybeZero::Value(tangent) if tangent == &Array::scalar(22.0f32).unwrap())
        );
    }

    #[test]
    fn test_impl_differentiable_elementwise_operation_symmetric_transposition_diagnostics() {
        let context = TracingContext::<Array, ArrayOperation<Array>>::new();
        let output_cotangent = context.input(ArrayType::scalar(DataType::F32));
        let outputs = [MaybeZero::Value(output_cotangent)];
        let inputs = [
            PartialValue::Unknown(ArrayType::scalar(DataType::F32)),
            PartialValue::Unknown(ArrayType::scalar(DataType::F32)),
        ];
        let mut transpose_context = TranspositionContext::new(context.clone());
        let accumulators = transpose_context.cotangent_accumulators(&inputs, &[]).unwrap();

        // Boundary counts are checked before input-linearity diagnostics, with output validation first.
        assert_eq!(
            MulOperation::<ArrayType>::new().transpose(&mut transpose_context, &EmptyRegionDriver, &inputs, &[], &[],),
            Err(DifferentiationError::Program(ProgramError::InvalidOutputCount { expected: 1, actual: 0 })),
        );
        assert_eq!(
            MulOperation::<ArrayType>::new().transpose(
                &mut transpose_context,
                &EmptyRegionDriver,
                &inputs,
                &outputs,
                &accumulators[..1],
            ),
            Err(DifferentiationError::InvalidAccumulatorCount { expected: 2, actual: 1 }),
        );

        assert!(matches!(
            <MulOperation<ArrayType> as TransposableOperation<Array, ArrayOperation<Array>>>::transpose(
                &MulOperation::new(),
                &mut transpose_context,
                &EmptyRegionDriver,
                &inputs,
                &outputs,
                &accumulators,
            ),
            Err(DifferentiationError::Program(ProgramError::UnsupportedOperation { message }))
                if message
                    == "operation `mul` does not support transposition for input pattern \
                        [left = linear, right = linear]",
        ));

        let left = context.input(ArrayType::scalar(DataType::F32));
        let right = context.input(ArrayType::scalar(DataType::F32));
        let inputs = [PartialValue::Known(left), PartialValue::Known(right)];
        let mut transpose_context = TranspositionContext::new(context.clone());
        let accumulators = transpose_context.cotangent_accumulators(&inputs, &[]).unwrap();
        assert!(matches!(
            <MulOperation<ArrayType> as TransposableOperation<Array, ArrayOperation<Array>>>::transpose(
                &MulOperation::new(),
                &mut transpose_context,
                &EmptyRegionDriver,
                &inputs,
                &outputs,
                &accumulators,
            ),
            Err(DifferentiationError::Program(ProgramError::UnsupportedOperation { message }))
                if message
                    == "operation `mul` does not support transposition for input pattern \
                        [left = known, right = known]",
        ));

        let right = context.input(ArrayType::scalar(DataType::I32));
        let output_cotangent = context.input(ArrayType::scalar(DataType::I32));
        let inputs = [PartialValue::Unknown(ArrayType::scalar(DataType::I32)), PartialValue::Known(right)];
        let mut transpose_context = TranspositionContext::new(context.clone());
        let accumulators = transpose_context.cotangent_accumulators(&inputs, &[]).unwrap();
        assert!(matches!(
            <MulOperation<ArrayType> as TransposableOperation<Array, ArrayOperation<Array>>>::transpose(
                &MulOperation::new(),
                &mut transpose_context,
                &EmptyRegionDriver,
                &inputs,
                &[MaybeZero::Value(output_cotangent)],
                &accumulators,
            ),
            Err(DifferentiationError::Program(ProgramError::UnsupportedOperation { message }))
                if message == "linear input `left` of operation `mul` has no cotangent space",
        ));
    }

    #[test]
    fn test_impl_differentiable_elementwise_operation_one_sided_transposition_diagnostics() {
        let context = TracingContext::<Array, ArrayOperation<Array>>::new();
        let output_cotangent = context.input(ArrayType::scalar(DataType::F32));
        let outputs = [MaybeZero::Value(output_cotangent)];
        let inputs = [
            PartialValue::Unknown(ArrayType::scalar(DataType::F32)),
            PartialValue::Unknown(ArrayType::scalar(DataType::F32)),
        ];
        let mut transpose_context = TranspositionContext::new(context.clone());
        let accumulators = transpose_context.cotangent_accumulators(&inputs, &[]).unwrap();
        assert!(matches!(
            <DivOperation<ArrayType> as TransposableOperation<Array, ArrayOperation<Array>>>::transpose(
                &DivOperation::new(),
                &mut transpose_context,
                &EmptyRegionDriver,
                &inputs,
                &outputs,
                &accumulators,
            ),
            Err(DifferentiationError::Program(ProgramError::UnsupportedOperation { message }))
                if message
                    == "operation `div` does not support transposition for input pattern \
                        [numerator = linear, denominator = linear]",
        ));

        let numerator = context.input(ArrayType::scalar(DataType::F32));
        let denominator = context.input(ArrayType::scalar(DataType::F32));
        let inputs = [PartialValue::Known(numerator), PartialValue::Known(denominator)];
        let mut transpose_context = TranspositionContext::new(context.clone());
        let accumulators = transpose_context.cotangent_accumulators(&inputs, &[]).unwrap();
        assert!(matches!(
            <DivOperation<ArrayType> as TransposableOperation<Array, ArrayOperation<Array>>>::transpose(
                &DivOperation::new(),
                &mut transpose_context,
                &EmptyRegionDriver,
                &inputs,
                &outputs,
                &accumulators,
            ),
            Err(DifferentiationError::Program(ProgramError::UnsupportedOperation { message }))
                if message
                    == "operation `div` does not support transposition for input pattern \
                        [numerator = known, denominator = known]",
        ));
    }

    #[test]
    fn test_impl_differentiable_elementwise_operation_skips_structural_zero_contributions() {
        let context = TracingContext::<Array, ArrayOperation<Array>>::new();
        let input = context.input(ArrayType::scalar(DataType::F32));
        let outputs = SinOperation::new()
            .jvp(
                &DifferentiationContext::fused(context.clone()),
                &EmptyRegionDriver,
                &[DifferentiationDual::new_with_zero_tangent(input).unwrap()],
            )
            .unwrap();
        assert_eq!(outputs.len(), 1);
        assert!(matches!(
            outputs[0].tangent(),
            MaybeZero::Zero(r#type) if r#type == &ArrayType::scalar(DataType::F32),
        ));
        let builder = context.builder().borrow();
        assert_eq!(builder.instructions().len(), 1);
        assert_eq!(builder.instructions()[0].operation().name(), "sin");
    }

    #[test]
    fn test_impl_non_differentiable_operation() {
        // The basic form replays the primal operation and replaces its live tangent with a structural zero.
        let inputs =
            [DifferentiationDual::new(Array::scalar(2.0f32).unwrap(), Array::scalar(1.0f32).unwrap()).unwrap()];
        let outputs = TestUnaryOperation::<ArrayType>::new()
            .jvp(
                &DifferentiationContext::fused(EagerContext::<Array, TestUnaryOperation<ArrayType>>::new()),
                &EmptyRegionDriver,
                &inputs,
            )
            .unwrap();
        assert_eq!(outputs.len(), 1);
        assert_eq!(outputs[0].primal(), &Array::scalar(-2.0f32).unwrap());
        assert!(matches!(
            outputs[0].tangent(),
            MaybeZero::Zero(r#type) if r#type == &ArrayType::scalar(DataType::F32),
        ));
        let context = TracingContext::<Array, TestUnaryOperation<ArrayType>>::new();
        let primal = context.input(ArrayType::scalar(DataType::F32));
        let tangent = context.input(ArrayType::scalar(DataType::F32));
        let inputs = [DifferentiationDual::new(primal, tangent).unwrap()];
        let outputs = TestUnaryOperation::<ArrayType>::new()
            .jvp(&DifferentiationContext::fused(context.clone()), &EmptyRegionDriver, &inputs)
            .unwrap();
        assert_eq!(context.builder().borrow().instructions().len(), 1);
        assert!(matches!(
            outputs[0].tangent(),
            MaybeZero::Zero(r#type) if r#type == &ArrayType::scalar(DataType::F32),
        ));

        // The generic form produces the same implementation shape without constraining its marker parameter.
        let operation = TestGenericNullaryOperation::<ArrayType>(PhantomData);
        let outputs = operation
            .jvp(
                &DifferentiationContext::fused(EagerContext::<Array, TestGenericNullaryOperation<ArrayType>>::new()),
                &EmptyRegionDriver,
                &[],
            )
            .unwrap();
        assert!(outputs.is_empty());

        // The `where` forms remain usable for both non-generic and generic operation types.
        fn assert_differentiable<O>()
        where
            O: Operation<Type = ArrayType>
                + InterpretableOperation<EagerContext<Array, O>>
                + DifferentiableOperation<EagerContext<Array, O>>
                + OperationProvider<ArrayType, GuardOperation<ArrayType>, Operation = O>,
            EagerContext<Array, O>: Domain<Type = ArrayType, Value = Array, Constant = Array, Operation = O>,
        {
        }

        assert_differentiable::<TestBoundedNullaryOperation<ArrayType>>();
    }

    #[test]
    fn test_impl_non_transposable_operation() {
        let context = TracingContext::<Array, TestUnaryOperation<ArrayType>>::new();
        let inputs: [PartialValue<Tracer<TracingContext<Array, TestUnaryOperation<ArrayType>>>>; 0] = [];
        let outputs: [MaybeZero<Tracer<TracingContext<Array, TestUnaryOperation<ArrayType>>>>; 0] = [];
        assert!(matches!(
            <TestUnaryOperation<ArrayType> as TransposableOperation<Array, TestUnaryOperation<ArrayType>>>::transpose(
                &TestUnaryOperation::<ArrayType>::new(),
                &mut TranspositionContext::new(context.clone()),
                &EmptyRegionDriver,
                &inputs,
                &outputs,
                &[],
            ),
            Err(DifferentiationError::Program(ProgramError::UnsupportedOperation { message }))
                if message == "operation `test_unary` is not transposable",
        ));
    }

    #[test]
    fn test_impl_nullary_transposable_operation() {
        let operation = TestNullaryOperation::<ArrayType>::new();
        let context = TracingContext::<Array, TestNullaryOperation<ArrayType>>::new();
        let inputs: [PartialValue<Tracer<TracingContext<Array, TestNullaryOperation<ArrayType>>>>; 0] = [];
        let outputs =
            [MaybeZero::Zero(ArrayType::scalar(DataType::F64)), MaybeZero::Zero(ArrayType::scalar(DataType::F64))];
        <TestNullaryOperation<ArrayType> as TransposableOperation<Array, TestNullaryOperation<ArrayType>>>::transpose(
            &operation,
            &mut TranspositionContext::new(context.clone()),
            &EmptyRegionDriver,
            &inputs,
            &outputs,
            &[],
        )
        .unwrap();
        assert_eq!((), ());
        let input = context.input(ArrayType::scalar(DataType::F64));
        assert!(matches!(
            <TestNullaryOperation<ArrayType> as TransposableOperation<Array, TestNullaryOperation<ArrayType>>>::transpose(
                &operation,
                &mut TranspositionContext::new(context.clone()),
                &EmptyRegionDriver,
                &[PartialValue::Known(input)],
                &outputs,
                &[],
            ),
            Err(DifferentiationError::Program(ProgramError::InvalidInputCount { expected: 0, actual: 1 })),
        ));
        assert!(matches!(
            <TestNullaryOperation<ArrayType> as TransposableOperation<Array, TestNullaryOperation<ArrayType>>>::transpose(
                &operation,
                &mut TranspositionContext::new(context.clone()),
                &EmptyRegionDriver,
                &inputs,
                &[],
                &[],
            ),
            Err(DifferentiationError::Program(ProgramError::InvalidOutputCount { expected: 2, actual: 0 })),
        ));

        fn assert_transposable<
            O: Operation<Type = ArrayType>
                + TransposableOperation<Array, O>
                + OperationProvider<ArrayType, GuardOperation<ArrayType>, Operation = O>,
        >() {
        }

        assert_transposable::<TestGenericNullaryOperation<ArrayType>>();
        assert_transposable::<TestBoundedNullaryOperation<ArrayType>>();
    }

    #[test]
    fn test_impl_nullary_batchable_operation() {
        let operation = TestNullaryOperation::<ArrayType>::new();
        let context = BatchingContext::new(EagerContext::<Array, TestNullaryOperation<ArrayType>>::new(), 2);
        let outputs = <TestNullaryOperation<ArrayType> as BatchableOperation<
            EagerContext<Array, TestNullaryOperation<ArrayType>>,
            ArrayBatchingPolicy,
        >>::batch(&operation, &context, &EmptyRegionDriver, &[])
        .unwrap();
        assert_eq!(outputs.len(), 2);
        assert_eq!(outputs[0].value(), &Array::scalar(3.0).unwrap());
        assert_eq!(outputs[1].value(), &Array::scalar(4.0).unwrap());
        assert!(outputs[0].batch_axis().is_replicated());
        assert!(outputs[1].batch_axis().is_replicated());
        assert!(matches!(
            <TestNullaryOperation<ArrayType> as BatchableOperation<
                EagerContext<Array, TestNullaryOperation<ArrayType>>,
                ArrayBatchingPolicy,
            >>::batch(
                &operation, &context, &EmptyRegionDriver, &[ArrayBatch::replicated(Array::scalar(1.0).unwrap())],
            ),
            Err(BatchingError::Program(ProgramError::InvalidInputCount { expected: 0, actual: 1 })),
        ));

        fn assert_batchable<O>()
        where
            EagerContext<Array, O>: Context<Type = ArrayType>,
            O: InterpretableOperation<EagerContext<Array, O>>
                + BatchableOperation<EagerContext<Array, O>, ArrayBatchingPolicy>
                + OperationProvider<ArrayType, GuardOperation<ArrayType>, Operation = O>,
        {
        }

        assert_batchable::<TestGenericNullaryOperation<ArrayType>>();
        assert_batchable::<TestBoundedNullaryOperation<ArrayType>>();
    }

    #[test]
    fn test_impl_tracer_operator_unary() {
        let context = TracingContext::<Array, TestUnaryOperation<ArrayType>>::new();
        let input = context.input(ArrayType::scalar(DataType::F32));
        let input_id = input.atom_id().unwrap();
        let output = input.apply_unary();
        let builder = output.builder().borrow();
        assert_eq!(builder.instructions().len(), 1);
        assert_eq!(builder.instructions()[0].operation().name(), TEST_UNARY_OPERATION_NAME);
        assert_eq!(builder.instructions()[0].inputs(), &[input_id]);
        drop(builder);

        let context = TracingContext::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
        let input = context.input(ArrayType::scalar(DataType::F32).into());
        let input = <Tracer<_> as ValueProjection<ArrayType>>::into_projected(input).unwrap();
        let output = input.apply_unary();
        let builder = context.builder().borrow();
        assert!(matches!(builder.instructions()[0].operation(), ArrayIrOperation::Array(ArrayOperation::Neg(_))));
        assert_eq!(output.value().atom_id(), Ok(builder.instructions()[0].outputs()[0]));
        drop(builder);

        let context = PartialEvaluationContext::new(EagerContext::<Array, TestUnaryOperation<ArrayType>>::new());
        let input = PartialTracer::new(context, PartialEvaluationValue::known(Array::scalar(2.0f32).unwrap()));
        assert_eq!(input.apply_unary().into_value().unwrap().as_known(), Some(&Array::scalar(-2.0f32).unwrap()));

        let context = BatchingContext::new(EagerContext::<Array, TestUnaryOperation<ArrayType>>::new(), 2);
        let input = BatchingTracer::new(context, ArrayBatch::replicated(Array::scalar(2.0f32).unwrap()));
        let output = input.apply_unary().into_batch();
        assert_eq!(output.value(), &Array::scalar(-2.0f32).unwrap());
        assert!(output.batch_axis().is_replicated());

        let context = DifferentiationContext::fused(EagerContext::<Array, TestUnaryOperation<ArrayType>>::new());
        let input = DifferentiationTracer::new(
            DifferentiationDual::new(Array::scalar(2.0f32).unwrap(), Array::scalar(1.0f32).unwrap()).unwrap(),
            context,
        );
        let output = input.apply_unary().into_dual();
        assert_eq!(output.primal(), &Array::scalar(-2.0f32).unwrap());
        assert!(matches!(
            output.tangent(),
            MaybeZero::Zero(r#type) if r#type == &ArrayType::scalar(DataType::F32),
        ));
    }

    #[test]
    fn test_impl_tracer_operator_binary() {
        let context = TracingContext::<Array, TestBinaryOperation<ArrayType>>::new();
        let left = context.input(ArrayType::scalar(DataType::F32));
        let right = context.input(ArrayType::scalar(DataType::F32));
        let input_ids = [left.atom_id().unwrap(), right.atom_id().unwrap()];
        let output = left.apply_binary(right);
        let builder = output.builder().borrow();
        assert_eq!(builder.instructions().len(), 1);
        assert_eq!(builder.instructions()[0].operation().name(), TEST_BINARY_OPERATION_NAME);
        assert_eq!(builder.instructions()[0].inputs(), &input_ids);
        drop(builder);

        let context = TracingContext::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
        let left = context.input(ArrayType::scalar(DataType::F32).into());
        let right = context.input(ArrayType::scalar(DataType::F32).into());
        let left = <Tracer<_> as ValueProjection<ArrayType>>::into_projected(left).unwrap();
        let right = <Tracer<_> as ValueProjection<ArrayType>>::into_projected(right).unwrap();
        let output = left.apply_binary(right);
        let builder = context.builder().borrow();
        assert!(matches!(builder.instructions()[0].operation(), ArrayIrOperation::Array(ArrayOperation::Add(_))));
        assert_eq!(output.value().atom_id(), Ok(builder.instructions()[0].outputs()[0]));
        drop(builder);

        let context = PartialEvaluationContext::new(EagerContext::<Array, TestBinaryOperation<ArrayType>>::new());
        let left = PartialTracer::new(context.clone(), PartialEvaluationValue::known(Array::scalar(2.0f32).unwrap()));
        let right = PartialTracer::new(context, PartialEvaluationValue::known(Array::scalar(3.0f32).unwrap()));
        assert_eq!(left.apply_binary(right).into_value().unwrap().as_known(), Some(&Array::scalar(5.0f32).unwrap()),);

        let context = BatchingContext::new(EagerContext::<Array, TestBinaryOperation<ArrayType>>::new(), 2);
        let left = BatchingTracer::new(context.clone(), ArrayBatch::replicated(Array::scalar(2.0f32).unwrap()));
        let right = BatchingTracer::new(context, ArrayBatch::replicated(Array::scalar(3.0f32).unwrap()));
        let output = left.apply_binary(right).into_batch();
        assert_eq!(output.value(), &Array::scalar(5.0f32).unwrap());
        assert!(output.batch_axis().is_replicated());

        let context = DifferentiationContext::fused(EagerContext::<Array, TestBinaryOperation<ArrayType>>::new());
        let left = DifferentiationTracer::new(
            DifferentiationDual::new(Array::scalar(2.0f32).unwrap(), Array::scalar(1.0f32).unwrap()).unwrap(),
            context.clone(),
        );
        let right = DifferentiationTracer::new(
            DifferentiationDual::new(Array::scalar(3.0f32).unwrap(), Array::scalar(1.0f32).unwrap()).unwrap(),
            context,
        );
        let output = left.apply_binary(right).into_dual();
        assert_eq!(output.primal(), &Array::scalar(5.0f32).unwrap());
        assert!(matches!(
            output.tangent(),
            MaybeZero::Zero(r#type) if r#type == &ArrayType::scalar(DataType::F32),
        ));
    }

    #[test]
    fn test_impl_tracer_operator_binary_array_ir_values() {
        type ArrayIrContext = TracingContext<ArrayIrValue<Array>, ArrayIrOperation<Array>>;
        type EagerArrayIrContext = EagerContext<ArrayIrValue<Array>, ArrayIrOperation<Array>>;

        // Array IR tracers stage operators through the array IR capabilities, and a failed capability poisons the
        // trace, which reports the error at its boundary.
        let array_type = ArrayIrType::Array(ArrayType::new_static(DataType::F32, [2]));
        let (_, program) = ArrayIrContext::trace(
            |inputs: Vec<Tracer<ArrayIrContext>>| Ok(inputs[0].clone() * inputs[1].clone() - inputs[1].clone()),
            vec![array_type.clone(), array_type.clone()],
        )
        .unwrap();
        assert_eq!(
            program.to_string(),
            indoc! {"
                lambda %0:f32[2], %1:f32[2] .
                let %2:f32[2] = mul %0 %1
                    %3:f32[2] = sub %2 %1
                in (%3)"
            },
        );
        assert!(matches!(
            ArrayIrContext::trace(
                |inputs: Vec<Tracer<ArrayIrContext>>| Ok(inputs[0].clone() + inputs[1].clone()),
                vec![
                    array_type,
                    ArrayIrType::Dimension(DimensionType::new("n", DimensionBounds::new(0, Some(4)).unwrap())),
                ],
            ),
            Err(ProgramError::Type(error)) if error == TypeError::invalid("expected array type but got dimension type"),
        ));

        // Concrete array IR values and array IR batching tracers apply the operators to their array members.
        let left = ArrayIrValue::Array(Array::vector(vec![1.0f32, 2.0]).unwrap());
        let right = ArrayIrValue::Array(Array::vector(vec![3.0f32, 4.0]).unwrap());
        assert_eq!(left.clone() + right.clone(), ArrayIrValue::Array(Array::vector(vec![4.0f32, 6.0]).unwrap()));
        assert_eq!(left.clone() - right.clone(), ArrayIrValue::Array(Array::vector(vec![-2.0f32, -2.0]).unwrap()));
        assert_eq!(left * right, ArrayIrValue::Array(Array::vector(vec![3.0f32, 8.0]).unwrap()));
        assert_eq!(
            batch(
                |item: BatchingTracer<EagerArrayIrContext, ArrayIrBatchingPolicy>| Ok(item.clone() * item),
                ArrayIrValue::Array(Array::matrix(2, 2, vec![1.0f32, 2.0, 3.0, 4.0]).unwrap()),
                BatchAxis::new(0),
                BatchAxis::new(0),
                BatchAxisSpecification::default(),
            ),
            Ok(ArrayIrValue::Array(Array::matrix(2, 2, vec![1.0f32, 4.0, 9.0, 16.0]).unwrap())),
        );
    }

    #[test]
    #[should_panic(expected = "expected array type but got dimension type")]
    fn test_impl_tracer_operator_binary_array_ir_value_failure() {
        // Concrete array IR values have no deferral point, and so a failed capability panics immediately.
        let _ = ArrayIrValue::Array(Array::scalar(1.0f32).unwrap())
            + ArrayIrValue::<Array>::Dimension(DimensionValue::constant(2).unwrap());
    }

    #[test]
    fn test_impl_tracer_operator_binary_with_provider() {
        // The array universe selects the ordinary elementwise test operation.
        let context = TracingContext::<Array, TestBinaryOperation<ArrayType>>::new();
        let left = context.input(ArrayType::scalar(DataType::F32));
        let right = context.input(ArrayType::scalar(DataType::F32));
        let input_ids = [left.atom_id().unwrap(), right.atom_id().unwrap()];
        let output = left.apply_provided_binary(right);
        let builder = output.builder().borrow();
        assert_eq!(builder.instructions().len(), 1);
        assert_eq!(builder.instructions()[0].operation().name(), TEST_BINARY_OPERATION_NAME,);
        assert_eq!(builder.instructions()[0].inputs(), &input_ids);
        drop(builder);

        let context = TracingContext::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
        let left = context.input(ArrayType::scalar(DataType::F32).into());
        let right = context.input(ArrayType::scalar(DataType::F32).into());
        let left = <Tracer<_> as ValueProjection<ArrayType>>::into_projected(left).unwrap();
        let right = <Tracer<_> as ValueProjection<ArrayType>>::into_projected(right).unwrap();
        let output = left.apply_provided_binary(right);
        let builder = context.builder().borrow();
        assert!(matches!(builder.instructions()[0].operation(), ArrayIrOperation::Array(ArrayOperation::Add(_))));
        assert_eq!(output.value().atom_id(), Ok(builder.instructions()[0].outputs()[0]));
        drop(builder);

        // The same operator implementation selects the nominal dimension operation in the dimension universe.
        let left_type = DimensionType::new("left", DimensionBounds::new(1, Some(4)).unwrap());
        let right_type = DimensionType::new("right", DimensionBounds::new(2, Some(6)).unwrap());
        let context = TracingContext::<DimensionValue, TestArithmeticDimensionOperation>::new();
        let left = context.input(left_type);
        let right = context.input(right_type);
        let output = left.apply_provided_binary(right);
        assert_eq!(output.r#type().bounds(), DimensionBounds::new(3, Some(9)).unwrap());
        let builder = output.builder().borrow();
        assert_eq!(builder.instructions().len(), 1);
        assert_eq!(builder.instructions()[0].operation().name(), TEST_ARITHMETIC_DIMENSION_OPERATION_NAME);
    }

    #[test]
    fn test_check_operation_type_inference() {
        #[derive(Clone, Debug)]
        struct TestMultiOutputOperation<T: Type>(PhantomData<fn() -> T>);

        impl<T: Type> TestMultiOutputOperation<T> {
            const fn new() -> Self {
                Self(PhantomData)
            }
        }

        impl<T: Type> Display for TestMultiOutputOperation<T> {
            fn fmt(&self, formatter: &mut Formatter<'_>) -> std::fmt::Result {
                formatter.write_str("test_multi_output")
            }
        }

        impl<T: Type> Operation for TestMultiOutputOperation<T> {
            type Type = T;

            fn name(&self) -> &'static str {
                "test_multi_output"
            }

            fn infer_output_types(
                &self,
                input_types: &[T],
                _region_interfaces: &[RegionInterface<T>],
            ) -> Result<Vec<T>, TypeError> {
                check_count!("input", input_types, 1, TypeError);
                Ok(vec![input_types[0].clone(), input_types[0].clone()])
            }
        }

        impl ElementwiseOperation for TestMultiOutputOperation<ArrayType> {
            fn input_count(&self) -> usize {
                1
            }

            fn infer_output_types(&self, input_types: &[ArrayType]) -> Result<Vec<ArrayType>, TypeError> {
                Operation::infer_output_types(self, input_types, &[])
            }
        }

        check_operation_type_inference!(
            @elementwise @unary,
            operation = TestMultiOutputOperation,
            cases = [{
                input_data_types = [DataType::F64],
                output_data_types = [DataType::F64, DataType::F64],
            }],
        );

        check_operation_type_inference!(
            @elementwise @unary,
            operation = AbsOperation,
            cases = [
                {
                    input_data_types = [DataType::C64],
                    output_data_types = [DataType::F32],
                },
                {
                    input_data_types = [DataType::Boolean],
                    error = "cannot compute the absolute value of a value of data type `bool`",
                },
            ],
        );

        check_operation_type_inference!(
            @elementwise @binary,
            operation = AddOperation,
            cases = [
                {
                    input_data_types = [DataType::F32, DataType::F64],
                    output_data_types = [DataType::F64],
                },
                {
                    input_data_types = [DataType::Boolean, DataType::Boolean],
                    error = "`add` does not support input data type `bool`",
                },
            ],
        );

        check_operation_type_inference!(
            operation = AddOperation::<DataType>::new(),
            cases = [
                {
                    input_types = [DataType::F32, DataType::F64],
                    output_types = [DataType::F64],
                },
                {
                    type = DataType,
                    input_types = [],
                    error = "expected 2 inputs but got 0",
                },
                {
                    input_types = [DataType::Boolean, DataType::Boolean],
                    error = "`add` does not support input data type `bool`",
                },
            ],
        );

        check_operation_type_inference!(
            operation = AddOperation::<ArrayType>::new(),
            cases = [{
                input_types = [ArrayType::scalar(DataType::F32), ArrayType::scalar(DataType::F64)],
                output_types = [ArrayType::scalar(DataType::F64)],
            }],
        );

        check_operation_type_inference!(
            @reject @unreduced,
            operation = SinOperation::<ArrayType>::new(),
            input_types = [ArrayType::scalar(DataType::F64)],
        );

        check_operation_type_inference!(
            @reject @mismatched_reduced,
            operation = AddOperation::<ArrayType>::new(),
            input_types = [ArrayType::scalar(DataType::F64), ArrayType::scalar(DataType::F64)],
        );
    }

    #[test]
    fn test_check_operation_partial_evaluation() {
        check_operation_partial_evaluation!(
            operation = NegOperation::new(),
            inputs = [Array::scalar(2.0).unwrap()],
            expected = Array::scalar(-2.0).unwrap(),
        );
        check_operation_partial_evaluation!(
            operation = AddOperation::new(),
            cases = [
                {
                    inputs = [
                        (@known, Array::scalar(2.0).unwrap()),
                        (@known, Array::scalar(3.5).unwrap()),
                    ],
                    outputs = [
                        (@known, Array::scalar(5.5).unwrap()),
                    ],
                    residual_instructions = 0,
                },
                {
                    inputs = [
                        (@unknown(type = ArrayType::scalar(DataType::F64), replay = Array::scalar(2.0).unwrap())),
                        (@known, Array::scalar(3.5).unwrap()),
                    ],
                    outputs = [
                        (@residual, Array::scalar(5.5).unwrap()),
                    ],
                    residual_instructions = 1,
                },
                {
                    inputs = [
                        (@known, Array::scalar(2.0).unwrap()),
                        (@unknown(type = ArrayType::scalar(DataType::F64), replay = Array::scalar(3.5).unwrap())),
                    ],
                    outputs = [
                        (@residual, Array::scalar(5.5).unwrap()),
                    ],
                    residual_instructions = 1,
                },
                {
                    inputs = [
                        (@unknown(type = ArrayType::scalar(DataType::F64), replay = Array::scalar(2.0).unwrap())),
                        (@unknown(type = ArrayType::scalar(DataType::F64), replay = Array::scalar(3.5).unwrap())),
                    ],
                    outputs = [
                        (@residual, Array::scalar(5.5).unwrap()),
                    ],
                    residual_instructions = 1,
                },
            ],
        );
    }

    #[test]
    fn test_check_operation_batching() {
        #[derive(Clone)]
        struct TestPairOperation;

        impl Operation for TestPairOperation {
            type Type = ArrayType;

            fn name(&self) -> &'static str {
                "test_pair"
            }

            fn infer_output_types(
                &self,
                input_types: &[ArrayType],
                _region_interfaces: &[RegionInterface<ArrayType>],
            ) -> Result<Vec<ArrayType>, TypeError> {
                check_count!("input", input_types, 1, TypeError);
                Ok(vec![input_types[0].clone(), input_types[0].clone()])
            }
        }

        impl ElementwiseOperation for TestPairOperation {
            fn input_count(&self) -> usize {
                1
            }

            fn infer_output_types(&self, input_types: &[ArrayType]) -> Result<Vec<ArrayType>, TypeError> {
                Operation::infer_output_types(self, input_types, &[])
            }
        }

        impl<C: Domain<Type = ArrayType>> InterpretableOperation<C> for TestPairOperation {
            fn interpret<D: InterpretationDriver<C>>(
                &self,
                _context: &C,
                _driver: &D,
                inputs: &[C::Value],
            ) -> Result<Vec<C::Value>, ProgramError> {
                check_count!("input", inputs, 1, ProgramError);
                Ok(vec![inputs[0].clone(), inputs[0].clone()])
            }
        }

        check_operation_batching!(
            @exact,
            operation = ZeroOperation::new(ArrayType::scalar(DataType::F64)),
            axis_size = 2,
            cases = [{
                inputs = [],
                outputs = [(@replicated, Array::scalar(0.0).unwrap())],
            }],
        );

        check_operation_batching!(
            @exact,
            context = EagerContext::<Array>::new(),
            driver = &EmptyRegionDriver,
            operation = TestPairOperation,
            axis_size = 2,
            axis_sharding = ShardingDimension::Replicated,
            cases = [
                {
                    inputs = [
                        (@mapped(axis = 1), Array::matrix(2, 2, vec![1.0, 2.0, 3.0, 4.0]).unwrap()),
                    ],
                    outputs = [
                        (@mapped(axis = 1), Array::matrix(2, 2, vec![1.0, 2.0, 3.0, 4.0]).unwrap()),
                        (@mapped(axis = 1), Array::matrix(2, 2, vec![1.0, 2.0, 3.0, 4.0]).unwrap()),
                    ],
                },
                {
                    inputs = [
                        (@replicated, Array::scalar(3.0).unwrap()),
                    ],
                    outputs = [
                        (@replicated, Array::scalar(3.0).unwrap()),
                        (@replicated, Array::scalar(3.0).unwrap()),
                    ],
                },
            ],
        );

        check_operation_batching!(
            @approx(epsilon = 1e-9),
            operation = SubOperation::new(),
            axis_size = 2,
            cases = [
                {
                    inputs = [
                        (@mapped(axis = 0), Array::vector(vec![1.0, -2.0]).unwrap()),
                        (@replicated, Array::scalar(3.0).unwrap()),
                    ],
                    outputs = [
                        (@mapped(axis = 0), Array::vector(vec![-2.0, -5.0]).unwrap()),
                    ],
                },
                {
                    inputs = [
                        (@replicated, Array::scalar(3.0).unwrap()),
                        (@mapped(axis = 0), Array::vector(vec![1.0, -2.0]).unwrap()),
                    ],
                    outputs = [
                        (@mapped(axis = 0), Array::vector(vec![2.0, 5.0]).unwrap()),
                    ],
                },
                {
                    inputs = [
                        (@mapped(axis = 0), Array::vector(vec![1.0, -2.0]).unwrap()),
                        (@mapped(axis = 0), Array::vector(vec![4.0, 1.0]).unwrap()),
                    ],
                    outputs = [
                        (@mapped(axis = 0), Array::vector(vec![-3.0, -3.0]).unwrap()),
                    ],
                },
                {
                    inputs = [
                        (@replicated, Array::scalar(3.0).unwrap()),
                        (@replicated, Array::scalar(1.0).unwrap()),
                    ],
                    outputs = [
                        (@replicated, Array::scalar(2.0).unwrap()),
                    ],
                },
            ],
        );

        check_operation_batching!(
            @approx(epsilon = 1e-9),
            operation = SinOperation::new(),
            axis_size = 2,
            cases = [
                {
                    inputs = [
                        (@mapped(axis = 0), Array::vector(vec![0.5, -1.0]).unwrap()),
                    ],
                    outputs = [
                        (@mapped(axis = 0), Array::vector(vec![0.5f64.sin(), (-1.0f64).sin()]).unwrap()),
                    ],
                },
            ],
        );
    }

    #[test]
    fn test_check_operation_differentiation() {
        check_operation_differentiation!(
            @approx(step = 1e-6, epsilon = 1e-6),
            backend = (Array, ArrayOperation<Array>),
            operation = MulOperation::new(),
            cases = [
                {
                    primals = [Array::scalar(2.0).unwrap(), Array::scalar(5.0).unwrap()],
                    tangents = [Array::scalar(3.0).unwrap(), Array::scalar(-1.0).unwrap()],
                    primal_outputs = [Array::scalar(10.0).unwrap()],
                    tangent_outputs = [Array::scalar(13.0).unwrap()],
                    jvp = indoc! {"
                        lambda %0:f64[], %1:f64[], %2:f64[], %3:f64[] .
                        let %4:f64[] = mul %0 %1
                            %5:f64[] = mul %1 %2
                            %6:f64[] = mul %0 %3
                            %7:f64[] = add %5 %6
                        in (%4, %7)
                    "},
                },
                {
                    primals = [Array::scalar(2.0).unwrap(), Array::vector(vec![1.0, 3.0]).unwrap()],
                    tangents = [Array::scalar(0.5).unwrap(), Array::vector(vec![2.0, -1.0]).unwrap()],
                    primal_outputs = [Array::vector(vec![2.0, 6.0]).unwrap()],
                    tangent_outputs = [Array::vector(vec![4.5, -0.5]).unwrap()],
                },
            ],
        );
    }

    #[test]
    fn test_check_operation_transposition() {
        check_operation_transposition!(
            @exact,
            backend = (Array, ArrayOperation<Array>),
            operation = MulOperation::new(),
            cases = [{
                inputs = [
                    (@known, Array::scalar(4.0).unwrap()),
                    (@linear(type = ArrayType::scalar(DataType::F64))),
                ],
                output_cotangents = [Array::scalar(3.0).unwrap()],
                input_cotangents = [Array::scalar(12.0).unwrap()],
                pullback = indoc! {"
                    lambda %0:f64[], %1:f64[] .
                    let %2:f64[] = mul %1 %0
                    in (%2)
                "},
            }],
        );
        check_operation_transposition!(
            @approx(epsilon = 1e-9),
            operation = AddOperation::new(),
            cases = [{
                inputs = [
                    (@linear(type = ArrayType::scalar(DataType::F64))),
                    (@linear(type = ArrayType::scalar(DataType::F64))),
                ],
                output_cotangents = [Array::scalar(3.0).unwrap()],
                input_cotangents = [Array::scalar(3.0).unwrap(), Array::scalar(3.0).unwrap()],
            }],
        );
        check_operation_transposition!(
            @rejected,
            operation = SinOperation::<ArrayType>::new(),
            input_types = [ArrayType::scalar(DataType::F64)],
        );
    }

    #[test]
    fn test_check_gradient_rank_zero_array() {
        fn square<V: Clone + std::ops::Mul<Output = V>>(input: V) -> V {
            input.clone() * input
        }

        check_gradient!(square, at = Array::scalar(0.7).unwrap(), step = 1e-6, tolerance = 1e-6);
        check_gradient!(
            |input| input.abs(),
            at = Array::scalar(Complex::new(0.7f64, -0.3)).unwrap(),
            step = 1e-6,
            tolerance = 1e-6,
        );
    }

    #[test]
    fn test_check_gradient_array() {
        fn square<V: Clone + std::ops::Mul<Output = V>>(input: V) -> V {
            input.clone() * input
        }

        check_gradient!(
            |input| square(input).reduce(&[0], ReductionKind::Sum).unwrap(),
            at = Array::vector(vec![0.7f64, -1.3, 2.1]).unwrap(),
            step = 1e-6,
            tolerance = 1e-6,
        );
        check_gradient!(
            |input| input.abs().map(|magnitudes| magnitudes.reduce(&[0], ReductionKind::Sum).unwrap()),
            at = Array::vector(vec![Complex::new(0.7f64, -0.3), Complex::new(-1.2f64, 0.8)]).unwrap(),
            step = 1e-6,
            tolerance = 1e-6,
        );
    }

    #[test]
    fn test_check_gradient_with_captures() {
        fn scaled_sum_squares<V: Clone + std::ops::Mul<Output = V> + Reduce>(input: V, scale: V) -> V {
            (input.clone() * input).reduce(&[0], ReductionKind::Sum).unwrap() * scale
        }

        check_gradient!(
            scaled_sum_squares,
            at = Array::vector(vec![0.7f64, -1.3, 2.1]).unwrap(),
            with = Array::scalar(2.5).unwrap(),
            step = 1e-6,
            tolerance = 1e-6,
        );
    }

    #[test]
    #[should_panic(expected = "finite-difference gradient checking requires an f64 or c128 input but got f32")]
    fn test_check_gradient_rank_zero_array_unsupported_input_type() {
        check_gradient!(|input| input, at = Array::scalar(0.7f32).unwrap(), step = 1e-3, tolerance = 1e-3);
    }

    #[test]
    #[should_panic(expected = "finite-difference gradient checking requires an f64 or c128 input but got f32")]
    fn test_check_gradient_array_unsupported_input_type() {
        check_gradient!(
            |input| input.reduce(&[0], ReductionKind::Sum).unwrap(),
            at = Array::vector(vec![0.7f32, -1.3]).unwrap(),
            step = 1e-3,
            tolerance = 1e-3,
        );
    }
}
