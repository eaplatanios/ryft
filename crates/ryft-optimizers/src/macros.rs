//! Define optimizer states that Ryft can traverse, pass through a compiled step and save by path.
//! [`parameterized_state!`] generates the same traversal order for borrowed, mutable and owned leaves so that
//! rebuilding a state preserves the correspondence between each statistic and its parameter.

// TODO(eaplatanios): Review this module.

/// Defines a state with private fields and implements [`Parameterized`](ryft_core::Parameterized) for it. The calling
/// module supplies constructors and accessors.
///
/// The first type parameter, `P`, is the leaf type. The remaining types are parameterized structures with leaves of
/// type `P`. For example, a state can use `P` for a rank-0 counter, `S` for statistics with the same structure as the
/// parameters and `I` for an inner optimizer's state. Each field must implement
/// [`Parameterized<P>`](ryft_core::Parameterized) whenever the structure types do. The derive macro would treat a field
/// of type `S` as ordinary data because its type does not mention `P`. Here the field contributes all its leaves.
///
/// As in the [`Vec`] implementation in `ryft-core`, changing the leaf type to `T` also changes the leaf type inside
/// each nested structure. The zero-sized [`ParameterizedFamily`](ryft_core::ParameterizedFamily) marker named after
/// `with family` describes this substitution. The generated code reserves `T` and `Remainder`, so choose other names
/// for the structure types.
///
/// Traversal visits fields in declaration order and prefixes each path with its field name. For example, the moment for
/// `$.weights` in `first_moments` has path `$.first_moments.weights`. If a type parameter would otherwise go unused,
/// supply a field name after `and marker`. For `<P, S>`, the generated field has type `PhantomData<fn() -> (P, (S,))>`.
/// The inner tuple includes all the structure types. Initialize the field with `PhantomData`. It contributes no leaves.
///
/// # Example
///
/// ```ignore
/// parameterized_state! {
///     /// State of a transformation that tracks a step count and one statistic per leaf.
///     #[derive(Clone, Debug, PartialEq, Eq, Hash)]
///     pub struct ExampleState<P, S> with family ExampleStateFamily {
///         /// Rank-0 `i32` array that holds the number of updates applied so far.
///         count: P,
///
///         /// Statistics with the structure of the parameters.
///         statistics: S,
///     }
/// }
/// ```
macro_rules! parameterized_state {
    // Generate the state, its family marker and both trait implementations. The optional marker cannot repeat the
    // structure types inside its own repetition, so `@define` receives them again as one token tree, `$structures`.
    (
        @define $structures:tt
        $(#[$attribute:meta])*
        $visibility:vis struct $name:ident<P, $($structure:ident),+> with family $family:ident
            $(and marker $marker:ident)? {
            $($(#[$field_attribute:meta])* $field:ident: $field_type:ty),+
        }
    ) => {
        $(#[$attribute])*
        $visibility struct $name<P: ::ryft_core::Parameter, $($structure),+> {
            $($(#[$field_attribute])* $field: $field_type,)+
            $(
                /// Keeps unused type parameters on the state without adding leaves or owning values of those types.
                $marker: ::std::marker::PhantomData<fn() -> (P, $structures)>,
            )?
        }

        #[doc = concat!(
            "[`ParameterizedFamily`](::ryft_core::ParameterizedFamily) of [`",
            stringify!($name),
            "`], which is public only because it is the family of its public ",
            "[`Parameterized`](::ryft_core::Parameterized) implementation.",
        )]
        #[doc(hidden)]
        $visibility struct $family<$($structure),+>(::std::marker::PhantomData<fn() -> ($($structure,)+)>);

        impl<T, $($structure),+> ::ryft_core::ParameterizedFamily<T> for $family<$($structure),+>
        where
            T: ::ryft_core::Parameter,
            $(
                $structure: ::ryft_core::ParameterizedFamily<T>
                    + ::ryft_core::ParameterizedFamily<::ryft_core::Placeholder>,
            )+
        {
            type To = $name<T, $(<$structure as ::ryft_core::ParameterizedFamily<T>>::To),+>;
        }

        impl<P, $($structure),+> ::ryft_core::Parameterized<P> for $name<P, $($structure),+>
        where
            P: ::ryft_core::Parameter,
            $($structure: ::ryft_core::Parameterized<P>,)+
        {
            type Family = $family<$(<$structure as ::ryft_core::Parameterized<P>>::Family),+>;

            type To<T: ::ryft_core::Parameter>
                = <Self::Family as ::ryft_core::ParameterizedFamily<T>>::To
            where
                Self::Family: ::ryft_core::ParameterizedFamily<T>;

            type ParameterStructure = Self::To<::ryft_core::Placeholder>;

            type ParameterIterator<'t, T: 't + ::ryft_core::Parameter>
                = $crate::macros::parameterized_state!(
                    @iterator_type ParameterIterator('t, T), &'t T; $($field_type),+
                )
            where
                Self: 't;

            type ParameterIteratorMut<'t, T: 't + ::ryft_core::Parameter>
                = $crate::macros::parameterized_state!(
                    @iterator_type ParameterIteratorMut('t, T), &'t mut T; $($field_type),+
                )
            where
                Self: 't;

            type ParameterIntoIterator<T: ::ryft_core::Parameter>
                = $crate::macros::parameterized_state!(
                    @iterator_type ParameterIntoIterator(T), T; $($field_type),+
                );

            type NamedParameterIterator<'t, T: 't + ::ryft_core::Parameter>
                = $crate::macros::parameterized_state!(
                    @named_iterator_type NamedParameterIterator('t, T), &'t T; $($field_type),+
                )
            where
                Self: 't;

            type NamedParameterIteratorMut<'t, T: 't + ::ryft_core::Parameter>
                = $crate::macros::parameterized_state!(
                    @named_iterator_type NamedParameterIteratorMut('t, T), &'t mut T; $($field_type),+
                )
            where
                Self: 't;

            type NamedParameterIntoIterator<T: ::ryft_core::Parameter>
                = $crate::macros::parameterized_state!(
                    @named_iterator_type NamedParameterIntoIterator(T), T; $($field_type),+
                );

            fn parameter_count(&self) -> usize {
                let Self { $($field),+, .. } = self;
                0usize $(+ <$field_type as ::ryft_core::Parameterized<P>>::parameter_count($field))+
            }

            fn parameter_structure(&self) -> Self::ParameterStructure {
                let Self { $($field),+, .. } = self;
                $name {
                    $($field: <$field_type as ::ryft_core::Parameterized<P>>::parameter_structure($field),)+
                    $($marker: ::std::marker::PhantomData,)?
                }
            }

            fn parameters(&self) -> Self::ParameterIterator<'_, P> {
                let Self { $($field),+, .. } = self;
                $crate::macros::parameterized_state!(@iterator parameters; $($field: $field_type),+)
            }

            fn parameters_mut(&mut self) -> Self::ParameterIteratorMut<'_, P> {
                let Self { $($field),+, .. } = self;
                $crate::macros::parameterized_state!(@iterator parameters_mut; $($field: $field_type),+)
            }

            fn into_parameters(self) -> Self::ParameterIntoIterator<P> {
                let Self { $($field),+, .. } = self;
                $crate::macros::parameterized_state!(@iterator into_parameters; $($field: $field_type),+)
            }

            fn named_parameters(&self) -> Self::NamedParameterIterator<'_, P> {
                let Self { $($field),+, .. } = self;
                $crate::macros::parameterized_state!(@named_iterator named_parameters; $($field: $field_type),+)
            }

            fn named_parameters_mut(&mut self) -> Self::NamedParameterIteratorMut<'_, P> {
                let Self { $($field),+, .. } = self;
                $crate::macros::parameterized_state!(@named_iterator named_parameters_mut; $($field: $field_type),+)
            }

            fn into_named_parameters(self) -> Self::NamedParameterIntoIterator<P> {
                let Self { $($field),+, .. } = self;
                $crate::macros::parameterized_state!(@named_iterator into_named_parameters; $($field: $field_type),+)
            }

            fn paths(&self) -> ::std::vec::Vec<::ryft_core::ParameterPath> {
                let Self { $($field),+, .. } = self;
                let mut paths = vec![::ryft_core::ParameterPath::root()];
                $(paths.extend(
                    ::ryft_core::PathPrefixedParameterIterator::new(
                        <$field_type as ::ryft_core::Parameterized<P>>::paths($field)
                            .into_iter()
                            .map(|path| (path, ())),
                        ::ryft_core::ParameterPathSegment::Field(::std::borrow::Cow::Borrowed(stringify!($field))),
                    )
                    .map(|(path, _)| path),
                );)+
                paths
            }

            fn from_parameters_with_remainder<Remainder: Iterator<Item = P>>(
                structure: Self::ParameterStructure,
                parameters: &mut Remainder,
            ) -> Result<Self, ::ryft_core::ParameterError> {
                let $name { $($field),+, .. } = structure;
                $(let $field = <$field_type as ::ryft_core::Parameterized<P>>::from_parameters_with_remainder(
                    $field,
                    parameters,
                )?;)+
                Ok(Self { $($field,)+ $($marker: ::std::marker::PhantomData,)? })
            }
        }
    };

    // Group the structure types into a single tuple for the optional marker in `@define`.
    (
        $(#[$attribute:meta])*
        $visibility:vis struct $name:ident<P, $($structure:ident),+> with family $family:ident
            $(and marker $marker:ident)? {
            $($(#[$field_attribute:meta])* $field:ident: $field_type:ty),+ $(,)?
        }
    ) => {
        $crate::macros::parameterized_state! {
            @define ($($structure,)+)
            $(#[$attribute])*
            $visibility struct $name<P, $($structure),+> with family $family $(and marker $marker)? {
                $($(#[$field_attribute])* $field: $field_type),+
            }
        }
    };

    // The shared, mutable and consuming iterators differ only in the associated type and the item they yield.
    (@iterator_type $iterator:ident $arguments:tt, $item:ty;) => { ::std::iter::Empty<$item> };
    (@iterator_type $iterator:ident ($($argument:tt)*), $item:ty; $head:ty $(, $tail:ty)*) => {
        ::std::iter::Chain<
            <$head as ::ryft_core::Parameterized<P>>::$iterator<$($argument)*>,
            $crate::macros::parameterized_state!(@iterator_type $iterator ($($argument)*), $item; $($tail),*),
        >
    };

    // Named traversal prefixes each field's paths before chaining its iterator with the remaining fields.
    (@named_iterator_type $iterator:ident $arguments:tt, $item:ty;) => {
        ::std::iter::Empty<(::ryft_core::ParameterPath, $item)>
    };
    (@named_iterator_type $iterator:ident ($($argument:tt)*), $item:ty; $head:ty $(, $tail:ty)*) => {
        ::std::iter::Chain<
            ::ryft_core::PathPrefixedParameterIterator<
                $item,
                <$head as ::ryft_core::Parameterized<P>>::$iterator<$($argument)*>,
            >,
            $crate::macros::parameterized_state!(@named_iterator_type $iterator ($($argument)*), $item; $($tail),*),
        >
    };

    // Nest the calls to `chain` in the same order as the iterator types above for all three forms of traversal.
    (@iterator $function:ident;) => { ::std::iter::empty() };
    (@iterator $function:ident; $head:ident: $head_type:ty $(, $tail:ident: $tail_type:ty)*) => {
        <$head_type as ::ryft_core::Parameterized<P>>::$function($head)
            .chain($crate::macros::parameterized_state!(@iterator $function; $($tail: $tail_type),*))
    };

    // Prefix each path before chaining so that identical paths in different fields stay distinct.
    (@named_iterator $function:ident;) => { ::std::iter::empty() };
    (@named_iterator $function:ident; $head:ident: $head_type:ty $(, $tail:ident: $tail_type:ty)*) => {
        ::ryft_core::PathPrefixedParameterIterator::new(
            <$head_type as ::ryft_core::Parameterized<P>>::$function($head),
            ::ryft_core::ParameterPathSegment::Field(::std::borrow::Cow::Borrowed(stringify!($head))),
        )
        .chain($crate::macros::parameterized_state!(@named_iterator $function; $($tail: $tail_type),*))
    };
}

pub(crate) use parameterized_state;

/// Shares Adam's moment settings across [`Adam`](crate::Adam), [`AdamW`](crate::AdamW) and [`Lamb`](crate::Lamb).
macro_rules! adam_builders {
    // Forward each setting through the field that owns the moments, preserving the other optimizer defaults.
    ($field:ident) => {
        /// Sets the decay of the moving average of gradients. A larger `beta1` gives older gradients more influence.
        ///
        /// # Errors
        ///
        /// Returns [`OptimizerError::InvalidConfiguration`] if `beta1` is not in `[0, 1)`.
        pub fn with_beta1(mut self, beta1: f64) -> Result<Self, $crate::OptimizerError> {
            self.$field = self.$field.with_beta1(beta1)?;
            Ok(self)
        }

        /// Sets the decay of the moving average of squared gradients. A larger `beta2` retains the influence of large
        /// gradients for longer.
        ///
        /// # Errors
        ///
        /// Returns [`OptimizerError::InvalidConfiguration`] if `beta2` is not in `[0, 1)`.
        pub fn with_beta2(mut self, beta2: f64) -> Result<Self, $crate::OptimizerError> {
            self.$field = self.$field.with_beta2(beta2)?;
            Ok(self)
        }

        /// Adds `epsilon` to the denominator after taking the square root. A positive value prevents division by zero.
        ///
        /// # Errors
        ///
        /// Returns [`OptimizerError::InvalidConfiguration`] if `epsilon` is negative or not finite.
        pub fn with_epsilon(mut self, epsilon: f64) -> Result<Self, $crate::OptimizerError> {
            self.$field = self.$field.with_epsilon(epsilon)?;
            Ok(self)
        }

        /// Adds `epsilon_root` before taking the square root. A positive value keeps the derivative of the square root
        /// finite at a zero second moment.
        ///
        /// # Errors
        ///
        /// Returns [`OptimizerError::InvalidConfiguration`] if `epsilon_root` is negative or not finite.
        pub fn with_epsilon_root(mut self, epsilon_root: f64) -> Result<Self, $crate::OptimizerError> {
            self.$field = self.$field.with_epsilon_root(epsilon_root)?;
            Ok(self)
        }

        /// Stores first moments in `data_type` between steps. By default, `f64` parameters use `f64` storage and
        /// others use `f32`. The second moments and the precision of the current calculation stay unchanged.
        ///
        /// # Errors
        ///
        /// Returns [`OptimizerError::InvalidConfiguration`] if `data_type` is not a signed floating-point data type.
        pub fn with_first_moment_data_type(
            mut self,
            data_type: ryft_core::DataType,
        ) -> Result<Self, $crate::OptimizerError> {
            self.$field = self.$field.with_first_moment_data_type(data_type)?;
            Ok(self)
        }

        /// Enables Nesterov momentum when `nesterov` is `true`.
        #[inline]
        pub fn with_nesterov(mut self, nesterov: bool) -> Self {
            self.$field = self.$field.with_nesterov(nesterov);
            self
        }
    };
}

pub(crate) use adam_builders;

/// Generates one test per builder, each with a fresh copy of the initial configuration.
#[cfg(test)]
macro_rules! check_optimizer_builders {
    // Run each named assertion on a fresh optimizer so a previous setting cannot mask a missing assignment.
    (let $optimizer:ident = $new:expr; $($test:ident => $check:expr;)+) => {
        $(
            #[test]
            fn $test() {
                let $optimizer = $new;
                $check;
            }
        )+
    };
}

#[cfg(test)]
pub(crate) use check_optimizer_builders;

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use pretty_assertions::assert_eq;
    use ryft_core::{Array, ArrayType, DataType, FillLike, Parameterized, Typed};

    use crate::{Optimizer, ScaleByAdam, ScaleByAdamState};

    #[test]
    fn test_parameterized_state() {
        // Adam stores a scalar count alongside two nested structures of moments, so this exercises both kinds of
        // fields.
        let parameters = BTreeMap::from([
            ("bias", Array::scalar(1.0f32).unwrap()),
            ("weights", Array::vector(vec![2.0f32, 3.0]).unwrap()),
        ]);
        let mut state = ScaleByAdam::new().initialize(&parameters).unwrap();
        assert_eq!(
            state.named_parameters().map(|(path, _)| path.to_string()).collect::<Vec<_>>(),
            vec![
                "$.count",
                "$.first_moments[\"bias\"]",
                "$.first_moments[\"weights\"]",
                "$.second_moments[\"bias\"]",
                "$.second_moments[\"weights\"]",
            ],
        );
        assert_eq!(
            state.paths().iter().map(|path| path.to_string()).collect::<Vec<_>>(),
            vec![
                "$",
                "$.count",
                "$.first_moments",
                "$.first_moments[\"bias\"]",
                "$.first_moments[\"weights\"]",
                "$.second_moments",
                "$.second_moments[\"bias\"]",
                "$.second_moments[\"weights\"]",
            ],
        );
        assert_eq!(state.parameter_count(), 5);

        // Give each leaf a distinct value so swapping first and second moments of the same shape changes the state.
        for (index, parameter) in state.parameters_mut().enumerate() {
            *parameter = parameter.fill_like(index as i32).unwrap();
        }
        let named = state.named_parameters().map(|(path, value)| (path, value.clone())).collect::<Vec<_>>();
        assert_eq!(state.named_parameters_mut().map(|(path, value)| (path, value.clone())).collect::<Vec<_>>(), named);
        assert_eq!(state.clone().into_named_parameters().collect::<Vec<_>>(), named);

        let rebuilt = ScaleByAdamState::from_parameters(state.parameter_structure(), state.clone().into_parameters());
        assert_eq!(rebuilt, Ok(state.clone()));

        // Checkpoint readers can return the leaves in a different order from the generated field iterators.
        let rebuilt = ScaleByAdamState::from_named_parameters(state.parameter_structure(), named.into_iter().rev());
        assert_eq!(rebuilt, Ok(state.clone()));

        let types = state.map_parameters(|leaf| leaf.r#type().into_owned()).unwrap();
        assert_eq!(types.count(), &ArrayType::scalar(DataType::I32));
        assert_eq!(types.first_moments()["weights"], ArrayType::new_static(DataType::F32, [2]));
    }
}
