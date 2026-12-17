//! Member views of composite functions. Only the arguments and results of user functions are projected. The composite,
//! its traces and its registrations belong to the enclosing operation family, which may contain operations (e.g., a
//! kernel call) that the member family cannot express.
//!
//! [Projected composites](ProjectedComposite) retain their callbacks for later specialization. The tracing methods
//! on [`TracingContext`] instead run borrowed callbacks immediately in a fresh trace in the caller's scope. Both
//! routes validate projected values and preserve the enclosing operation family.

use std::borrow::Cow;
use std::hash::Hash;
use std::marker::PhantomData;

use crate::batching::{BatchAxis, BatchableType, BatchingLevelExtent};
use crate::contexts::StagingContext;
use crate::differentiation::{CotangentAccumulator, DifferentiableType, TranspositionContext};
use crate::macros::check_builders;
use crate::operations::collectives::CollectiveOperation;
use crate::operations::composites::builders::{Composite, CompositeCallContext, CompositeParameter, composite, sealed};
use crate::operations::composites::configurations::{
    AccumulatingVjp, BroadcastInvariantBatching, BroadcastSensitiveBatching, CompositeBatching, CompositeJvp,
    CompositeVjp, DefaultBatching, DefaultJvp, DefaultVjp, ExplicitJvp, ExplicitVjp, JvpFromPrimal, SequentialBatching,
    SymbolicZeroJvp, SymbolicZeroVjp,
};
use crate::operations::composites::rules::{CompositeKey, CustomRuleDefinition, CustomRuleTracer};
use crate::parameters::{Parameterized, ParameterizedFamily};
use crate::programs::{
    MaybeZero, Operation, ParameterProjection, Program, ProgramError, ProjectedValue, Type, TypeError, Typed, Value,
    ValueProjection,
};
use crate::tracing::{Tracer, TracingContext, TracingScope};

/// A member view of a [`Composite`], constructed with [`composite`]. The function and its rules use the member type
/// `T`. The input and output types describe the same trees in the enclosing operation family. The underlying composite
/// owns all registrations and specialization caches.
///
/// The caller supplies a tree of projected values with the structure of the primal's input. The input, output, and
/// residual trees use a single member type. For heterogeneous signatures, pass full tracers to [`composite`].
///
/// For example, an array member can call a kernel available only in the enclosing operation family. The projected call
/// lifts the arguments, binds the composite in that family and projects the outputs back. A rule receives the same
/// projected arrays as the primal. Dynamic batching extents, transposition contexts and cotangent accumulators keep
/// their original types.
///
/// ```rust
/// # use ryft_core::{Array, ArrayIrOperation, ArrayIrValue, ArrayType, CustomRuleTracer, ProjectedValue, composite};
/// type A = ProjectedValue<ArrayType, CustomRuleTracer<ArrayIrValue<Array>, ArrayIrOperation<Array>>>;
/// let square = composite(|x: A| Ok(x.clone() * x))
///     .with_jvp(|x, dx| Ok((x.clone() * x.clone(), (x.clone() + x) * dx)));
/// ```
#[derive(Debug)]
pub struct ProjectedComposite<
    T: Type,
    V: Value,
    O: Operation<Type = V::Type>,
    Input: Parameterized<CustomRuleTracer<V, O>>,
    Output: Parameterized<CustomRuleTracer<V, O>>,
    Jvp = DefaultJvp,
    Vjp = DefaultVjp,
    Batching = DefaultBatching,
> where
    TracingContext<V, O>: StagingContext<Type = V::Type, Constant = V, Operation = O>,
{
    /// Composite whose closures lift their outputs back into the enclosing operation family.
    composite: Composite<V, O, Input, Output, Jvp, Vjp, Batching>,

    /// Member type used at the call boundary.
    marker: PhantomData<fn() -> T>,
}

impl<T: Type, V: Value, O: Operation<Type = V::Type>, Input, Output, Jvp, Vjp, Batching>
    ProjectedComposite<T, V, O, Input, Output, Jvp, Vjp, Batching>
where
    TracingContext<V, O>: StagingContext<Type = V::Type, Constant = V, Operation = O>,
    Input: Parameterized<CustomRuleTracer<V, O>>,
    Output: Parameterized<CustomRuleTracer<V, O>>,
{
    /// Wraps a composite whose callbacks already perform their own projections.
    fn new(composite: Composite<V, O, Input, Output, Jvp, Vjp, Batching>) -> Self {
        Self { composite, marker: PhantomData }
    }

    /// Configures a named composite. Its signature rule uses the enclosing family's types, just like
    /// [`Composite::with_named_composite`].
    #[inline]
    pub fn with_named_composite<R>(self, key: CompositeKey, output_types: R) -> Self
    where
        R: 'static + Fn(Input::To<V::Type>) -> Result<Output::To<V::Type>, ProgramError> + Send + Sync,
        Input::Family: ParameterizedFamily<V::Type>,
        Input::To<V::Type>: Parameterized<V::Type, Family = Input::Family, To<CustomRuleTracer<V, O>> = Input>,
        Output::Family: ParameterizedFamily<V::Type>,
        Output::To<V::Type>: Parameterized<V::Type, Family = Output::Family, To<CustomRuleTracer<V, O>> = Output>,
    {
        Self::new(self.composite.with_named_composite(key, output_types))
    }

    /// Selects a named composite key per input structure as in [`Composite::with_named_composite_per_structure`].
    #[inline]
    pub fn with_named_composite_per_structure<K, R>(self, key: K, output_types: R) -> Self
    where
        K: 'static + Fn(&Input::ParameterStructure) -> CompositeKey + Send + Sync,
        R: 'static + Fn(Input::To<V::Type>) -> Result<Output::To<V::Type>, ProgramError> + Send + Sync,
        Input::Family: ParameterizedFamily<V::Type>,
        Input::To<V::Type>: Parameterized<V::Type, Family = Input::Family, To<CustomRuleTracer<V, O>> = Input>,
        Output::Family: ParameterizedFamily<V::Type>,
        Output::To<V::Type>: Parameterized<V::Type, Family = Output::Family, To<CustomRuleTracer<V, O>> = Output>,
    {
        Self::new(self.composite.with_named_composite_per_structure(key, output_types))
    }

    /// Excludes the leading `count` leaves from differentiation as in [`Composite::with_non_differentiated_count`].
    #[inline]
    pub fn with_non_differentiated_count(self, count: usize) -> Self {
        Self::new(self.composite.with_non_differentiated_count(count))
    }

    /// Sets the name used in diagnostics and traces.
    #[inline]
    pub fn with_name(self, name: impl Into<Cow<'static, str>>) -> Self {
        Self::new(self.composite.with_name(name))
    }

    /// Declares the named axes available to the rules as in [`Composite::with_rule_axes`].
    #[inline]
    pub fn with_rule_axes<A: Into<String>>(self, axis_names: impl IntoIterator<Item = A>) -> Self
    where
        V::Type: Eq + Hash,
        O: CollectiveOperation,
    {
        Self::new(self.composite.with_rule_axes(axis_names))
    }

    /// Returns the underlying [`Composite`] for calls on full values, including eager values whose members
    /// contain their own data instead of holding a [`ProjectedValue`] view.
    #[inline]
    pub fn composite(&self) -> &Composite<V, O, Input, Output, Jvp, Vjp, Batching> {
        &self.composite
    }

    /// Returns the declared rule axes.
    #[inline]
    pub fn rule_axes(&self) -> Option<&[String]> {
        self.composite.rule_axes()
    }

    /// Calls this composite on projected values in the caller's enclosing context.
    ///
    /// # Errors
    ///
    /// Returns a [`ProgramError`] for inconsistent projections, invalid input trees or any failure of
    /// [`Composite::call`], including an empty input tree.
    #[inline]
    pub fn call<C, A, Arguments>(&self, input: Arguments) -> Result<Output::To<ProjectedValue<T, A>>, ProgramError>
    where
        C: CompositeCallContext<Type = V::Type, Value = A, Constant = V, Operation = O>,
        A: Value<Type = V::Type, Domain = C> + ValueProjection<T, Projected = ProjectedValue<T, A>>,
        Arguments: Parameterized<ProjectedValue<T, A>, Family = Input::Family>,
        Arguments::To<A>: Parameterized<A, To<V::Type> = Input::To<V::Type>>,
        V: 'static,
        O: 'static,
        V::Type: BatchableType,
        Input: 'static,
        Output: 'static,
        Input::Family: ParameterizedFamily<A> + ParameterizedFamily<V::Type> + ParameterizedFamily<V>,
        Input::To<V::Type>: Clone + Parameterized<V::Type, Family = Input::Family, To<CustomRuleTracer<V, O>> = Input>,
        Input::ParameterStructure: PartialEq + Send,
        Output::Family: ParameterizedFamily<V::Type>
            + ParameterizedFamily<V>
            + ParameterizedFamily<A>
            + ParameterizedFamily<ProjectedValue<T, A>>,
        Output::To<V::Type>: Parameterized<V::Type, Family = Output::Family, To<CustomRuleTracer<V, O>> = Output>,
        Output::ParameterStructure: PartialEq + Send,
        CustomRuleDefinition<V, O>: CompositeJvp<Jvp, CustomRuleTracer<V, O>, Input, Output>
            + CompositeVjp<Vjp, CustomRuleTracer<V, O>, Input, Output>
            + CompositeBatching<Batching, CustomRuleTracer<V, O>, Input, Output>,
    {
        input.parameters().try_for_each(ProjectedValue::validate_type)?;
        let outputs = self.composite.call::<A, _, C>(input.lift_parameters::<A>()?)?;
        Ok(Output::To::<ProjectedValue<T, A>>::from_parameters(
            outputs.parameter_structure(),
            outputs.into_parameters().map(A::into_projected).collect::<Result<Vec<_>, _>>()?,
        )?)
    }
}

impl<T: Type, V: Value, O: Operation<Type = V::Type>, Input, Output, Vjp, Batching>
    ProjectedComposite<T, V, O, Input, Output, DefaultJvp, Vjp, Batching>
where
    TracingContext<V, O>: StagingContext<Type = V::Type, Constant = V, Operation = O>,
    CustomRuleTracer<V, O>: ValueProjection<T, Projected = Member<T, V, O>>,
    Input: Parameterized<CustomRuleTracer<V, O>, Family: ParameterizedFamily<Member<T, V, O>>>,
    Input::To<Member<T, V, O>>: Parameterized<Member<T, V, O>, To<CustomRuleTracer<V, O>> = Input>,
    Output: Parameterized<CustomRuleTracer<V, O>, Family: ParameterizedFamily<Member<T, V, O>>>,
    Output::To<Member<T, V, O>>: Parameterized<Member<T, V, O>, To<CustomRuleTracer<V, O>> = Output>,
{
    /// Specifies a projected [Jacobian-vector product](Composite::with_jvp).
    #[inline]
    pub fn with_jvp(
        self,
        jvp: impl 'static
        + Fn(
            Input::To<Member<T, V, O>>,
            Input::To<Member<T, V, O>>,
        ) -> Result<(Output::To<Member<T, V, O>>, Output::To<Member<T, V, O>>), ProgramError>
        + Send
        + Sync,
    ) -> ProjectedComposite<T, V, O, Input, Output, ExplicitJvp<Input, Output>, Vjp, Batching> {
        ProjectedComposite::new(self.composite.with_jvp(move |x, dx| {
            let outputs = jvp(x.project_parameters::<T>()?, dx.project_parameters::<T>()?)?;
            outputs.parameters().try_for_each(ProjectedValue::validate_type)?;
            outputs.lift_parameters::<CustomRuleTracer<V, O>>()
        }))
    }

    /// Derives the JVP from the primal using [`Composite::with_jvp_from_primal`].
    #[inline]
    pub fn with_jvp_from_primal(self) -> ProjectedComposite<T, V, O, Input, Output, JvpFromPrimal, Vjp, Batching> {
        ProjectedComposite::new(self.composite.with_jvp_from_primal())
    }

    /// Applies a [symbolic-zero JVP](Composite::with_symbolic_zero_jvp) without materializing missing tangents.
    #[inline]
    pub fn with_symbolic_zero_jvp(
        self,
        jvp: impl 'static
        + Fn(
            Input::To<Member<T, V, O>>,
            Input::To<MaybeZero<Member<T, V, O>>>,
        ) -> Result<(Output::To<Member<T, V, O>>, Output::To<MaybeZero<Member<T, V, O>>>), ProgramError>
        + Send
        + Sync,
    ) -> ProjectedComposite<T, V, O, Input, Output, SymbolicZeroJvp<V, O, Input, Output>, Vjp, Batching>
    where
        V::Type: From<T>,
        for<'t> &'t T: TryFrom<&'t V::Type, Error = TypeError>,
        Input::Family:
            ParameterizedFamily<MaybeZero<CustomRuleTracer<V, O>>> + ParameterizedFamily<MaybeZero<Member<T, V, O>>>,
        Input::To<MaybeZero<CustomRuleTracer<V, O>>>: Parameterized<
                MaybeZero<CustomRuleTracer<V, O>>,
                To<MaybeZero<Member<T, V, O>>> = Input::To<MaybeZero<Member<T, V, O>>>,
            >,
        Output::Family:
            ParameterizedFamily<MaybeZero<CustomRuleTracer<V, O>>> + ParameterizedFamily<MaybeZero<Member<T, V, O>>>,
        Output::To<MaybeZero<Member<T, V, O>>>: Parameterized<
                MaybeZero<Member<T, V, O>>,
                To<MaybeZero<CustomRuleTracer<V, O>>> = Output::To<MaybeZero<CustomRuleTracer<V, O>>>,
            >,
    {
        ProjectedComposite::new(self.composite.with_symbolic_zero_jvp(move |x, dx| {
            let x = x.project_parameters::<T>()?;
            let dx = dx.try_map_parameters(|value| value.project::<T>().map_err(ProgramError::from))?;
            let (y, dy) = jvp(x, dx)?;
            y.parameters().try_for_each(ProjectedValue::validate_type)?;
            let y = y.lift_parameters::<CustomRuleTracer<V, O>>()?;
            let dy = dy.try_map_parameters::<_, ProgramError, _>(|value| match value {
                MaybeZero::Zero(r#type) => Ok(MaybeZero::Zero(r#type.into())),
                MaybeZero::Value(value) => {
                    value.validate_type()?;
                    Ok(MaybeZero::Value(CustomRuleTracer::<V, O>::from_projected(value)))
                }
            })?;
            Ok((y, dy))
        }))
    }
}

impl<T: Type, V: Value, O: Operation<Type = V::Type>, Input, Output, Jvp, Batching>
    ProjectedComposite<T, V, O, Input, Output, Jvp, DefaultVjp, Batching>
where
    TracingContext<V, O>: StagingContext<Type = V::Type, Constant = V, Operation = O>,
    CustomRuleTracer<V, O>: ValueProjection<T, Projected = Member<T, V, O>>,
    Input: Parameterized<CustomRuleTracer<V, O>, Family: ParameterizedFamily<Member<T, V, O>>>,
    Input::To<Member<T, V, O>>: Parameterized<Member<T, V, O>, To<CustomRuleTracer<V, O>> = Input>,
    Output: Parameterized<CustomRuleTracer<V, O>, Family: ParameterizedFamily<Member<T, V, O>>>,
    Output::To<Member<T, V, O>>: Parameterized<Member<T, V, O>, To<CustomRuleTracer<V, O>> = Output>,
{
    /// Projects the forward and backward rules for [`Composite::with_vjp`].
    pub fn with_vjp<Residual, Forward, Backward>(
        self,
        forward: Forward,
        backward: Backward,
    ) -> ProjectedComposite<
        T,
        V,
        O,
        Input,
        Output,
        Jvp,
        ExplicitVjp<Input, Output, Residual::To<CustomRuleTracer<V, O>>>,
        Batching,
    >
    where
        Residual: Parameterized<Member<T, V, O>, Family: ParameterizedFamily<CustomRuleTracer<V, O>>>,
        Residual::To<CustomRuleTracer<V, O>>: Parameterized<CustomRuleTracer<V, O>, To<Member<T, V, O>> = Residual>,
        Forward: 'static
            + Fn(Input::To<Member<T, V, O>>) -> Result<(Output::To<Member<T, V, O>>, Residual), ProgramError>
            + Send
            + Sync,
        Backward: 'static
            + Fn(Residual, Output::To<Member<T, V, O>>) -> Result<Input::To<Member<T, V, O>>, ProgramError>
            + Send
            + Sync,
    {
        ProjectedComposite::new(self.composite.with_vjp(
            move |x| {
                let (y, residual) = forward(x.project_parameters::<T>()?)?;
                y.parameters().chain(residual.parameters()).try_for_each(ProjectedValue::validate_type)?;
                Ok((
                    y.lift_parameters::<CustomRuleTracer<V, O>>()?,
                    residual.lift_parameters::<CustomRuleTracer<V, O>>()?,
                ))
            },
            move |residual: Residual::To<CustomRuleTracer<V, O>>, dy| {
                let residual = residual.project_parameters::<T>()?;
                let dx = backward(residual, dy.project_parameters::<T>()?)?;
                dx.parameters().try_for_each(ProjectedValue::validate_type)?;
                dx.lift_parameters::<CustomRuleTracer<V, O>>()
            },
        ))
    }

    /// Projects the forward and backward rules for [`Composite::with_symbolic_zero_vjp`].
    pub fn with_symbolic_zero_vjp<Residual, Forward, Backward>(
        self,
        forward: Forward,
        backward: Backward,
    ) -> ProjectedComposite<
        T,
        V,
        O,
        Input,
        Output,
        Jvp,
        SymbolicZeroVjp<V, O, Input, Output, Residual::To<CustomRuleTracer<V, O>>>,
        Batching,
    >
    where
        Residual: Parameterized<Member<T, V, O>, Family: ParameterizedFamily<CustomRuleTracer<V, O>>>,
        Residual::To<CustomRuleTracer<V, O>>: Parameterized<CustomRuleTracer<V, O>, To<Member<T, V, O>> = Residual>,
        V::Type: From<T>,
        Input::Family:
            ParameterizedFamily<MaybeZero<CustomRuleTracer<V, O>>> + ParameterizedFamily<MaybeZero<Member<T, V, O>>>,
        Input::To<MaybeZero<Member<T, V, O>>>: Parameterized<
                MaybeZero<Member<T, V, O>>,
                To<MaybeZero<CustomRuleTracer<V, O>>> = Input::To<MaybeZero<CustomRuleTracer<V, O>>>,
            >,
        Output::Family:
            ParameterizedFamily<MaybeZero<CustomRuleTracer<V, O>>> + ParameterizedFamily<MaybeZero<Member<T, V, O>>>,
        Output::To<MaybeZero<CustomRuleTracer<V, O>>>: Parameterized<
                MaybeZero<CustomRuleTracer<V, O>>,
                To<MaybeZero<Member<T, V, O>>> = Output::To<MaybeZero<Member<T, V, O>>>,
            >,
        Forward: 'static
            + Fn(Input::To<Member<T, V, O>>) -> Result<(Output::To<Member<T, V, O>>, Residual), ProgramError>
            + Send
            + Sync,
        Backward: 'static
            + Fn(
                Residual,
                Output::To<MaybeZero<Member<T, V, O>>>,
            ) -> Result<Input::To<MaybeZero<Member<T, V, O>>>, ProgramError>
            + Send
            + Sync,
        for<'t> &'t T: TryFrom<&'t V::Type, Error = TypeError>,
    {
        ProjectedComposite::new(self.composite.with_symbolic_zero_vjp(
            move |x| {
                let (y, residual) = forward(x.project_parameters::<T>()?)?;
                y.parameters().chain(residual.parameters()).try_for_each(ProjectedValue::validate_type)?;
                Ok((
                    y.lift_parameters::<CustomRuleTracer<V, O>>()?,
                    residual.lift_parameters::<CustomRuleTracer<V, O>>()?,
                ))
            },
            move |residual: Residual::To<CustomRuleTracer<V, O>>, dy| {
                let residual = residual.project_parameters::<T>()?;
                let dy = dy.try_map_parameters(|value| value.project::<T>().map_err(ProgramError::from))?;
                backward(residual, dy)?.try_map_parameters(|value| match value {
                    MaybeZero::Zero(r#type) => Ok(MaybeZero::Zero(r#type.into())),
                    MaybeZero::Value(value) => {
                        value.validate_type()?;
                        Ok(MaybeZero::Value(CustomRuleTracer::<V, O>::from_projected(value)))
                    }
                })
            },
        ))
    }

    /// Projects the forward and backward rules for [`Composite::with_accumulating_vjp`].
    pub fn with_accumulating_vjp<Residual, Forward, Backward>(
        self,
        forward: Forward,
        backward: Backward,
    ) -> ProjectedComposite<
        T,
        V,
        O,
        Input,
        Output,
        Jvp,
        AccumulatingVjp<V, O, Input, Output, Residual::To<CustomRuleTracer<V, O>>>,
        Batching,
    >
    where
        Residual: Parameterized<Member<T, V, O>, Family: ParameterizedFamily<CustomRuleTracer<V, O>>>,
        Residual::To<CustomRuleTracer<V, O>>: Parameterized<CustomRuleTracer<V, O>, To<Member<T, V, O>> = Residual>,
        for<'t> &'t T: TryFrom<&'t V::Type, Error = TypeError>,
        Input::Family: ParameterizedFamily<CotangentAccumulator>,
        Output::Family:
            ParameterizedFamily<MaybeZero<CustomRuleTracer<V, O>>> + ParameterizedFamily<MaybeZero<Member<T, V, O>>>,
        Output::To<MaybeZero<CustomRuleTracer<V, O>>>: Parameterized<
                MaybeZero<CustomRuleTracer<V, O>>,
                To<MaybeZero<Member<T, V, O>>> = Output::To<MaybeZero<Member<T, V, O>>>,
            >,
        Forward: 'static
            + Fn(Input::To<Member<T, V, O>>) -> Result<(Output::To<Member<T, V, O>>, Residual), ProgramError>
            + Send
            + Sync,
        Backward: 'static
            + Fn(
                &mut TranspositionContext<V, O>,
                Residual,
                Output::To<MaybeZero<Member<T, V, O>>>,
                Input::To<CotangentAccumulator>,
            ) -> Result<(), ProgramError>
            + Send
            + Sync,
    {
        ProjectedComposite::new(self.composite.with_accumulating_vjp(
            move |x| {
                let (y, residual) = forward(x.project_parameters::<T>()?)?;
                y.parameters().chain(residual.parameters()).try_for_each(ProjectedValue::validate_type)?;
                Ok((
                    y.lift_parameters::<CustomRuleTracer<V, O>>()?,
                    residual.lift_parameters::<CustomRuleTracer<V, O>>()?,
                ))
            },
            move |context, residual: Residual::To<CustomRuleTracer<V, O>>, dy, accumulators| {
                let residual = residual.project_parameters::<T>()?;
                let dy = dy.try_map_parameters(|value| value.project::<T>().map_err(ProgramError::from))?;
                backward(context, residual, dy, accumulators)
            },
        ))
    }
}

impl<T: Type, V: Value, O: Operation<Type = V::Type>, Input, Output, Jvp, Residual, Batching>
    ProjectedComposite<T, V, O, Input, Output, Jvp, ExplicitVjp<Input, Output, Residual>, Batching>
where
    TracingContext<V, O>: StagingContext<Type = V::Type, Constant = V, Operation = O>,
    Input: Parameterized<CustomRuleTracer<V, O>>,
    Output: Parameterized<CustomRuleTracer<V, O>>,
{
    /// Defers the forward rule to the backward pass.
    #[inline]
    pub fn with_deferred_forward(self) -> Self {
        Self::new(self.composite.with_deferred_forward())
    }
}

impl<T: Type, V: Value, O: Operation<Type = V::Type>, Input, Output, Jvp, Residual, Batching>
    ProjectedComposite<T, V, O, Input, Output, Jvp, SymbolicZeroVjp<V, O, Input, Output, Residual>, Batching>
where
    TracingContext<V, O>: StagingContext<Type = V::Type, Constant = V, Operation = O>,
    Input: Parameterized<CustomRuleTracer<V, O>>,
    Output: Parameterized<CustomRuleTracer<V, O>>,
    Input::Family: ParameterizedFamily<MaybeZero<CustomRuleTracer<V, O>>>,
    Output::Family: ParameterizedFamily<MaybeZero<CustomRuleTracer<V, O>>>,
{
    /// Defers the forward rule to the backward pass.
    #[inline]
    pub fn with_deferred_forward(self) -> Self {
        Self::new(self.composite.with_deferred_forward())
    }
}

impl<T: Type, V: Value, O: Operation<Type = V::Type>, Input, Output, Jvp, Residual, Batching>
    ProjectedComposite<T, V, O, Input, Output, Jvp, AccumulatingVjp<V, O, Input, Output, Residual>, Batching>
where
    TracingContext<V, O>: StagingContext<Type = V::Type, Constant = V, Operation = O>,
    Input: Parameterized<CustomRuleTracer<V, O>>,
    Output: Parameterized<CustomRuleTracer<V, O>>,
    Input::Family: ParameterizedFamily<CotangentAccumulator>,
    Output::Family: ParameterizedFamily<MaybeZero<CustomRuleTracer<V, O>>>,
{
    /// Defers the forward rule to the backward pass.
    #[inline]
    pub fn with_deferred_forward(self) -> Self {
        Self::new(self.composite.with_deferred_forward())
    }
}

impl<T: Type, V: Value, O: Operation<Type = V::Type>, Input, Output, Jvp, Vjp>
    ProjectedComposite<T, V, O, Input, Output, Jvp, Vjp, DefaultBatching>
where
    TracingContext<V, O>: StagingContext<Type = V::Type, Constant = V, Operation = O>,
    CustomRuleTracer<V, O>: ValueProjection<T, Projected = Member<T, V, O>>,
    Input: Parameterized<CustomRuleTracer<V, O>, Family: ParameterizedFamily<Member<T, V, O>>>,
    Input::To<Member<T, V, O>>: Parameterized<Member<T, V, O>, To<CustomRuleTracer<V, O>> = Input>,
    Output: Parameterized<CustomRuleTracer<V, O>, Family: ParameterizedFamily<Member<T, V, O>>>,
    Output::To<Member<T, V, O>>: Parameterized<Member<T, V, O>, To<CustomRuleTracer<V, O>> = Output>,
{
    /// Adapts [`Composite::with_batching`] while keeping the batch extent in the enclosing family.
    #[inline]
    pub fn with_batching(
        self,
        rule: impl 'static
        + Fn(
            Input::To<Member<T, V, O>>,
            Input::To<BatchAxis>,
            BatchingLevelExtent<CustomRuleTracer<V, O>>,
        ) -> Result<(Output::To<Member<T, V, O>>, Output::To<BatchAxis>), ProgramError>
        + Send
        + Sync,
    ) -> ProjectedComposite<T, V, O, Input, Output, Jvp, Vjp, BroadcastInvariantBatching<V, O, Input, Output>>
    where
        Input::Family: ParameterizedFamily<BatchAxis>,
        Output::Family: ParameterizedFamily<BatchAxis>,
    {
        ProjectedComposite::new(self.composite.with_batching(move |x, axes, extent| {
            let (y, axes) = rule(x.project_parameters::<T>()?, axes, extent)?;
            y.parameters().try_for_each(ProjectedValue::validate_type)?;
            Ok((y.lift_parameters::<CustomRuleTracer<V, O>>()?, axes))
        }))
    }

    /// Adapts [`Composite::with_broadcast_sensitive_batching`] while keeping the batch extent in the enclosing family.
    #[inline]
    pub fn with_broadcast_sensitive_batching(
        self,
        rule: impl 'static
        + Fn(
            Input::To<Member<T, V, O>>,
            Input::To<BatchAxis>,
            BatchingLevelExtent<CustomRuleTracer<V, O>>,
        ) -> Result<(Output::To<Member<T, V, O>>, Output::To<BatchAxis>), ProgramError>
        + Send
        + Sync,
    ) -> ProjectedComposite<T, V, O, Input, Output, Jvp, Vjp, BroadcastSensitiveBatching<V, O, Input, Output>>
    where
        Input::Family: ParameterizedFamily<BatchAxis>,
        Output::Family: ParameterizedFamily<BatchAxis>,
    {
        ProjectedComposite::new(self.composite.with_broadcast_sensitive_batching(move |x, axes, extent| {
            let (y, axes) = rule(x.project_parameters::<T>()?, axes, extent)?;
            y.parameters().try_for_each(ProjectedValue::validate_type)?;
            Ok((y.lift_parameters::<CustomRuleTracer<V, O>>()?, axes))
        }))
    }

    /// Batches the primal one item at a time as in [`Composite::with_sequential_batching`].
    #[inline]
    pub fn with_sequential_batching(self) -> ProjectedComposite<T, V, O, Input, Output, Jvp, Vjp, SequentialBatching> {
        ProjectedComposite::new(self.composite.with_sequential_batching())
    }

    /// Declares the axes of a structurally batched call as in [`Composite::with_batched_output_axes`].
    #[inline]
    pub fn with_batched_output_axes(self, axes: Vec<BatchAxis>) -> Self {
        Self::new(self.composite.with_batched_output_axes(axes))
    }
}

/// A tracer viewed as the member of type `T` in the enclosing operation family.
type Member<T, V, O> = ProjectedValue<T, CustomRuleTracer<V, O>>;

impl<T: Type, V: Value, O: Operation<Type = V::Type>, Input, Output> CompositeParameter<V, O, Input, Output>
    for Member<T, V, O>
where
    TracingContext<V, O>: StagingContext<Type = V::Type, Constant = V, Operation = O>,
    CustomRuleTracer<V, O>: ValueProjection<T, Projected = Self>,
    Input: Parameterized<Self, Family: ParameterizedFamily<CustomRuleTracer<V, O>>>,
    Input::To<CustomRuleTracer<V, O>>: Parameterized<CustomRuleTracer<V, O>, To<Self> = Input>,
    Output: Parameterized<Self, Family: ParameterizedFamily<CustomRuleTracer<V, O>>>,
{
    type Builder = ProjectedComposite<T, V, O, Input::To<CustomRuleTracer<V, O>>, Output::To<CustomRuleTracer<V, O>>>;

    #[inline]
    fn build(
        _: sealed::Token,
        primal: impl 'static + Fn(Input) -> Result<Output, ProgramError> + Send + Sync,
    ) -> Self::Builder {
        ProjectedComposite::new(composite(move |input: Input::To<CustomRuleTracer<V, O>>| {
            let output = primal(input.project_parameters::<T>()?)?;
            output.parameters().try_for_each(ProjectedValue::validate_type)?;
            output.lift_parameters::<CustomRuleTracer<V, O>>()
        }))
    }
}

impl<V: Value, O: Operation<Type = V::Type>> TracingContext<V, O>
where
    Self: StagingContext<Type = V::Type, Constant = V, Operation = O>,
{
    /// Traces a function on fresh projected inputs with the structure, types and placement of `inputs`. The returned
    /// program has flat inputs and outputs in parameter order. Use the supplied fresh context to construct constants,
    /// including for a function with no inputs.
    ///
    /// # Errors
    ///
    /// Returns a [`ProgramError`] if an input belongs to another trace, a projection is invalid, the function captures
    /// a tracer from outside its trace or tracing the function fails.
    pub fn trace_projected<T: Type, Input, Output>(
        &self,
        inputs: &Input,
        function: impl FnOnce(&Self, Input) -> Result<Output, ProgramError>,
    ) -> Result<Program<V, O, Vec<V>, Vec<V>>, ProgramError>
    where
        Tracer<Self>: ValueProjection<T, Projected = ProjectedValue<T, Tracer<Self>>>,
        Input: Parameterized<ProjectedValue<T, Tracer<Self>>>,
        Output: Parameterized<ProjectedValue<T, Tracer<Self>>>,
    {
        let types = self.projected_input_types(inputs)?;
        let (_, program) = Self::trace_with_context_in_scope(
            |context, values| {
                let inputs = Input::from_parameters(inputs.parameter_structure(), values.project_parameters::<T>()?)?;
                function(context, inputs)?
                    .into_parameters()
                    .map(|value| {
                        value.validate_type()?;
                        Ok(Tracer::<Self>::from_projected(value))
                    })
                    .collect::<Result<Vec<_>, ProgramError>>()
            },
            types,
            TracingScope::from_context(self),
        )?;
        Ok(program)
    }

    /// Traces a Jacobian-vector product immediately. The program takes the primals followed by all their tangents and
    /// returns the primal outputs followed by the output tangents, including structural zeros.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`Self::trace_projected`], or an error if tangent types cannot be constructed or the
    /// primal and tangent output trees differ.
    pub fn trace_projected_jvp<T: Type, Input, Output>(
        &self,
        inputs: &Input,
        rule: impl FnOnce(Input, Input) -> Result<(Output, Output), ProgramError>,
    ) -> Result<Program<V, O, Vec<V>, Vec<V>>, ProgramError>
    where
        V::Type: DifferentiableType,
        Input: Parameterized<ProjectedValue<T, Tracer<Self>>>,
        Output: Parameterized<ProjectedValue<T, Tracer<Self>>>,
        Output::ParameterStructure: PartialEq,
        Tracer<Self>: ValueProjection<T, Projected = ProjectedValue<T, Tracer<Self>>>,
    {
        let types = self.projected_input_types(inputs)?;
        let tangents = types.iter().map(DifferentiableType::tangent).collect::<Result<Vec<_>, _>>()?;
        let structure = inputs.parameter_structure();
        let (_, program) = Self::trace_in_scope(
            |(x, dx)| {
                let x = Input::from_parameters(structure.clone(), x.project_parameters::<T>()?)?;
                let dx = Input::from_parameters(structure, dx.project_parameters::<T>()?)?;
                let (y, dy) = rule(x, dx)?;
                if y.parameter_structure() != dy.parameter_structure() {
                    return Err(TypeError::invalid("JVP outputs and tangents must have the same structure").into());
                }
                let into_tracer = |value: ProjectedValue<T, Tracer<Self>>| -> Result<_, ProgramError> {
                    value.validate_type()?;
                    Ok(Tracer::<Self>::from_projected(value))
                };
                let y = y.into_parameters().map(into_tracer).collect::<Result<Vec<_>, _>>()?;
                let dy = dy.into_parameters().map(into_tracer).collect::<Result<Vec<_>, _>>()?;
                Ok((y, dy))
            },
            (types, tangents),
            TracingScope::from_context(self),
        )?;
        Ok(program.into_flat_program())
    }

    /// Traces forward and backward rules immediately. The forward program returns the primal results followed by the
    /// residuals. The backward program receives those residuals followed by the output cotangents. The caller supplies
    /// the expected number of primal outputs so an equally typed residual cannot be mistaken for a missing primal
    /// result after flattening.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`Self::trace_projected`], [`ProgramError::InvalidOutputCount`] for a wrong forward result
    /// count, or an error if the input cotangents have the wrong structure or a cotangent type cannot be constructed.
    #[allow(clippy::type_complexity)]
    pub fn trace_projected_vjp<T: Type, Input, Output, Residual>(
        &self,
        inputs: &Input,
        output_count: usize,
        forward: impl FnOnce(Input) -> Result<(Output, Residual), ProgramError>,
        backward: impl FnOnce(Residual, Output) -> Result<Input, ProgramError>,
    ) -> Result<(Program<V, O, Vec<V>, Vec<V>>, Program<V, O, Vec<V>, Vec<V>>), ProgramError>
    where
        V::Type: DifferentiableType,
        Input: Parameterized<ProjectedValue<T, Tracer<Self>>>,
        Input::ParameterStructure: PartialEq,
        Output: Parameterized<ProjectedValue<T, Tracer<Self>>>,
        Residual: Parameterized<ProjectedValue<T, Tracer<Self>>>,
        Tracer<Self>: ValueProjection<T, Projected = ProjectedValue<T, Tracer<Self>>>,
    {
        let structure = inputs.parameter_structure();
        let types = self.projected_input_types(inputs)?;
        let scope = TracingScope::from_context(self);
        let mut boundary = None;
        let into_tracer = |value: ProjectedValue<T, Tracer<Self>>| -> Result<_, ProgramError> {
            value.validate_type()?;
            Ok(Tracer::<Self>::from_projected(value))
        };
        let ((outputs, residuals), forward) = Self::trace_in_scope(
            |x| {
                let x = Input::from_parameters(structure.clone(), x.project_parameters::<T>()?)?;
                let (y, residual) = forward(x)?;
                boundary = Some((y.parameter_structure(), residual.parameter_structure()));
                let y = y.into_parameters().map(into_tracer).collect::<Result<Vec<_>, _>>()?;
                let residual = residual.into_parameters().map(into_tracer).collect::<Result<Vec<_>, _>>()?;
                Ok((y, residual))
            },
            types,
            scope.clone(),
        )?;

        if outputs.len() != output_count {
            return Err(ProgramError::InvalidOutputCount { expected: output_count, actual: outputs.len() });
        }

        let (output_structure, residual_structure) = boundary
            .ok_or_else(|| ProgramError::MalformedProgram("VJP forward trace did not record its outputs".to_owned()))?;
        let cotangents = outputs.iter().map(DifferentiableType::cotangent).collect::<Result<Vec<_>, _>>()?;
        let (_, backward) = Self::trace_in_scope(
            |(residual, dy)| {
                let residual = Residual::from_parameters(residual_structure, residual.project_parameters::<T>()?)?;
                let dy = Output::from_parameters(output_structure, dy.project_parameters::<T>()?)?;
                let dx = backward(residual, dy)?;
                if dx.parameter_structure() != structure {
                    return Err(TypeError::invalid("VJP cotangents must match the input structure").into());
                }
                dx.into_parameters().map(into_tracer).collect::<Result<Vec<_>, _>>()
            },
            (residuals, cotangents),
            scope,
        )?;

        Ok((forward.into_flat_program(), backward.into_flat_program()))
    }

    /// Checks the complete input boundary before invoking any user callback.
    fn projected_input_types<T: Type>(
        &self,
        inputs: &impl Parameterized<ProjectedValue<T, Tracer<Self>>>,
    ) -> Result<Vec<V::Type>, ProgramError>
    where
        Tracer<Self>: ValueProjection<T, Projected = ProjectedValue<T, Tracer<Self>>>,
    {
        check_builders!(self.builder(), [inputs.parameters().map(|input| input.value().builder())])?;
        inputs
            .parameters()
            .map(|input| {
                input.validate_type()?;
                Ok(input.value().r#type().into_owned())
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use std::cell::Cell;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use pretty_assertions::assert_eq;

    use crate::arrays::{
        Array, ArrayIrOperation, ArrayIrType, ArrayIrValue, ArrayType, DataType, DimensionValue, LogicalMesh, Memory,
        MeshAxis, MeshAxisType, Sharding, ShardingDimension,
    };
    use crate::axes::NamedAxis;
    use crate::batching::{BatchedProgram, ProgramBatchingOutputAxesPolicy};
    use crate::contexts::Context;
    use crate::differentiation::{DifferentiationError, differentiate_at};
    use crate::programs::{FlatProgram, TypedProgram};

    use super::*;

    /// Array IR context used to test the member boundary independently of a backend.
    type TestContext = TracingContext<ArrayIrValue<Array>, ArrayIrOperation<Array>>;

    /// An array in a trace carrying full array IR values.
    type ArrayTracer = ProjectedValue<ArrayType, Tracer<TestContext>>;

    /// Creates a floating-point scalar in the enclosing family.
    fn scalar(value: f32) -> ArrayIrValue<Array> {
        ArrayIrValue::Array(Array::scalar(value).unwrap())
    }

    /// Creates one scalar input in the given trace.
    fn scalar_input(context: &TestContext) -> ArrayTracer {
        context.input(ArrayIrType::Array(ArrayType::scalar(DataType::F32))).into_projected().unwrap()
    }

    /// Traces an array function in the full family.
    fn trace(f: impl FnOnce(ArrayTracer) -> Result<ArrayTracer, ProgramError>) -> FlatProgram<TestContext> {
        TestContext::trace(
            |x: Tracer<TestContext>| Ok(f(x.into_projected()?)?.into_value()),
            scalar(0.0).r#type().into_owned(),
        )
        .unwrap()
        .1
        .into_flat_program()
    }

    #[test]
    fn test_composite_projected_tree() {
        let function = composite(|(x, (ys, ())): (ArrayTracer, (Vec<ArrayTracer>, ()))| Ok((ys, x)));
        let context = TestContext::new();
        let x = context.input(scalar(0.0).r#type().into_owned());
        let array = ValueProjection::<ArrayType>::into_projected(x).unwrap();
        let (ys, result) = function.call((array.clone(), (vec![array.clone(), array.clone()], ()))).unwrap();
        assert_eq!(ys.len(), 2);
        assert_eq!(result.r#type(), array.r#type());
        let (ys, _) = function.call((array, (Vec::<ArrayTracer>::new(), ()))).unwrap();
        assert!(ys.is_empty());
    }

    #[test]
    fn test_composite_projected_parameter() {
        type Full = Tracer<TestContext>;
        type Projected = ProjectedComposite<ArrayType, ArrayIrValue<Array>, ArrayIrOperation<Array>, Full, Full>;

        let identity: fn(ArrayTracer) -> Result<ArrayTracer, ProgramError> = Ok;
        let inferred: Projected = composite(identity);
        let explicit: Projected = composite::<_, _, _, _, ArrayTracer>(|x: ArrayTracer| Ok(x));
        let program = trace(|x| explicit.call(inferred.call(x)?));
        assert_eq!(program.interpret(vec![scalar(3.0)]), Ok(vec![scalar(3.0)]));
    }

    #[test]
    fn test_projected_composite_composite() {
        let function = composite(|x: ArrayTracer| Ok(x.clone() * x));
        assert_eq!(function.composite().call(scalar(3.0)), Ok(scalar(9.0)));
    }

    #[test]
    fn test_projected_composite_with_named_composite() {
        let traces = Arc::new(AtomicUsize::new(0));
        let function = composite({
            let traces = traces.clone();
            move |x: ArrayTracer| {
                traces.fetch_add(1, Ordering::SeqCst);
                Ok(x.clone() * x)
            }
        })
        .with_named_composite(CompositeKey::new("ryft.tests.projected_square", 1), Ok);
        let program = trace(|x| function.call(function.call(x)?));
        assert_eq!(traces.load(Ordering::SeqCst), 1);
        assert_eq!(program.interpret(vec![scalar(2.0)]), Ok(vec![scalar(16.0)]));
    }

    #[test]
    fn test_projected_composite_with_named_composite_per_structure() {
        let function = composite(|xs: Vec<ArrayTracer>| Ok(xs)).with_named_composite_per_structure(
            |xs| CompositeKey::new("ryft.tests.projected_identity", 1).with_attribute("count", xs.len()),
            Ok,
        );
        let program = trace(|x| {
            let mut pair = function.call(vec![x.clone(), x])?;
            let first = pair.remove(0);
            Ok(first + function.call(pair)?.remove(0))
        });
        assert_eq!(program.interpret(vec![scalar(2.0)]), Ok(vec![scalar(4.0)]));
    }

    #[test]
    fn test_projected_composite_with_named_composite_placement() {
        let calls = Arc::new(AtomicUsize::new(0));
        let function = composite({
            let calls = calls.clone();
            move |x: ArrayTracer| {
                calls.fetch_add(1, Ordering::SeqCst);
                Ok(x)
            }
        })
        .with_named_composite(CompositeKey::new("ryft.tests.projected_placement", 1), Ok);
        let scalar = ArrayType::scalar(DataType::F32);
        let pinned = scalar.clone().with_memory(Memory::Host { pinned: true });
        for r#type in [scalar.clone(), pinned.clone(), scalar, pinned] {
            let context = TestContext::new();
            let x = context.input(ArrayIrType::Array(r#type.clone()));
            let y = function.call(ValueProjection::<ArrayType>::into_projected(x).unwrap()).unwrap();
            assert_eq!(y.r#type().as_ref(), &r#type);
        }
        assert_eq!(calls.load(Ordering::SeqCst), 2);
    }

    #[test]
    fn test_projected_composite_with_non_differentiated_count() {
        let function = composite(|(x, y): (ArrayTracer, ArrayTracer)| Ok(x * y))
            .with_jvp(|(x, y), (_, dy)| Ok((x.clone() * y, x * dy)))
            .with_non_differentiated_count(1);
        let r#type = scalar(0.0).r#type().into_owned();
        let (_, program) =
            TestContext::trace(|inputs| function.composite().call(inputs), (r#type.clone(), r#type)).unwrap();
        let jvp = program.into_flat_program().jvp_with_respect_to(&[1]).unwrap();
        assert_eq!(jvp.interpret(vec![scalar(2.0), scalar(3.0), scalar(4.0)]), Ok(vec![scalar(6.0), scalar(8.0)]));
    }

    #[test]
    fn test_projected_composite_with_name() {
        let function = composite(|x: ArrayTracer| Ok(x)).with_name("array_identity");
        let expected = composite(|x: Tracer<TestContext>| Ok(x)).with_name("array_identity");
        let program = trace(|x| function.call(x));
        let full = trace(|x| Ok(expected.call(x.into_value())?.into_projected()?));
        assert_eq!(program.to_string(), full.to_string());
    }

    #[test]
    fn test_projected_composite_with_rule_axes() {
        let function = composite(|x: ArrayTracer| Ok(x));
        assert_eq!(function.rule_axes(), None);
        let function = function.with_rule_axes(["x", "y"]).with_jvp(|x, dx| Ok((x, dx)));
        assert_eq!(function.rule_axes(), Some(["x".to_owned(), "y".to_owned()].as_slice()));
    }

    #[test]
    fn test_projected_composite_call() {
        let function = composite(|x: ArrayTracer| Ok(x.clone() * x));
        let program = trace(|x| function.call(x));
        assert_eq!(program.interpret(vec![scalar(3.0)]), Ok(vec![scalar(9.0)]));
        let result = differentiate_at(scalar(3.0)).jvp(scalar(2.0), |x| {
            let x = ValueProjection::<ArrayType>::into_projected(x)?;
            Ok(function.call(x)?.into_value())
        });
        assert_eq!(result, Ok((scalar(9.0), scalar(12.0))));
    }

    #[test]
    fn test_projected_composite_call_invalid_projection() {
        let context = TestContext::new();
        let x = context.input(scalar(0.0).r#type().into_owned());
        let wrong = ProjectedValue::new(x.clone(), ArrayType::scalar(DataType::I32));
        let function = composite(|x: ArrayTracer| Ok(x));
        let error = ProgramError::Type(TypeError::invalid("inconsistent projected member type"));
        assert_eq!(function.call(wrong).unwrap_err(), error);
        let function =
            composite(|x: ArrayTracer| Ok(ProjectedValue::new(x.into_value(), ArrayType::scalar(DataType::I32))));
        assert_eq!(function.call(ValueProjection::<ArrayType>::into_projected(x).unwrap()).unwrap_err(), error);
    }

    #[test]
    fn test_projected_composite_call_mixed_traces() {
        let first = TestContext::new();
        let second = TestContext::new();
        let x = first.input(scalar(0.0).r#type().into_owned());
        let y = second.input(scalar(0.0).r#type().into_owned());
        let function = composite(|(x, y): (ArrayTracer, ArrayTracer)| Ok(x + y));
        let inputs = (x, y).project_parameters::<ArrayType>().unwrap();
        assert_eq!(function.call(inputs).unwrap_err(), ProgramError::MismatchedProgramBuilders);
    }

    #[test]
    fn test_projected_composite_with_jvp() {
        let traces = Arc::new(AtomicUsize::new(0));
        let function = composite(|x: ArrayTracer| Ok(x)).with_jvp({
            let traces = traces.clone();
            move |x, dx| {
                traces.fetch_add(1, Ordering::SeqCst);
                Ok((x, dx.clone() + dx))
            }
        });
        let program = trace(|x| function.call(x));
        assert_eq!(traces.load(Ordering::SeqCst), 0);
        let pushforward = program.jvp().unwrap();
        assert_eq!(pushforward.interpret(vec![scalar(3.0), scalar(2.0)]), Ok(vec![scalar(3.0), scalar(4.0)]));
        assert_eq!(program.jvp().unwrap().to_string(), pushforward.to_string());
        assert_eq!(traces.load(Ordering::SeqCst), 1);

        // The registration owns the cache. The staged operation can still trace the rule after it expires.
        drop(function);
        assert_eq!(program.jvp().unwrap().to_string(), pushforward.to_string());
        assert_eq!(traces.load(Ordering::SeqCst), 2);
    }

    #[test]
    fn test_projected_composite_with_jvp_invalid_tangent() {
        let function = composite(|x: ArrayTracer| Ok(x))
            .with_jvp(|x, dx| Ok((x, ProjectedValue::new(dx.into_value(), ArrayType::scalar(DataType::I32)))));
        let program = trace(|x| function.call(x));
        assert_eq!(
            program.jvp().unwrap_err(),
            DifferentiationError::Program(ProgramError::Type(TypeError::invalid("inconsistent projected member type"))),
        );
    }

    #[test]
    fn test_projected_composite_with_jvp_and_vjp() {
        // Distinct factors identify the rule selected by each transformation.
        let function = composite(|x: ArrayTracer| Ok(x))
            .with_jvp(|x, dx| Ok((x, dx.clone() + dx)))
            .with_vjp(|x| Ok((x, ())), |(), dy| Ok(dy.clone() + dy.clone() + dy));
        let primal = trace(|x| function.call(x));
        assert_eq!(primal.jvp().unwrap().interpret(vec![scalar(3.0), scalar(2.0)]), Ok(vec![scalar(3.0), scalar(4.0)]));
        let (_, pullback) = differentiate_at(scalar(3.0))
            .vjp(|x| {
                let x = ValueProjection::<ArrayType>::into_projected(x)?;
                Ok(function.call(x)?.into_value())
            })
            .unwrap();
        assert_eq!(pullback.apply(scalar(2.0)), Ok(MaybeZero::Value(scalar(6.0))));
    }

    #[test]
    fn test_projected_composite_with_jvp_from_primal() {
        let function = composite(|x: ArrayTracer| Ok(x.clone() * x)).with_jvp_from_primal();
        let program = trace(|x| function.call(x)).jvp().unwrap();
        assert_eq!(program.interpret(vec![scalar(3.0), scalar(2.0)]), Ok(vec![scalar(9.0), scalar(12.0)]));
    }

    #[test]
    fn test_projected_composite_with_symbolic_zero_jvp() {
        let function =
            composite(|(x, y): (ArrayTracer, ArrayTracer)| Ok(x + y)).with_symbolic_zero_jvp(|(x, y), (dx, dy)| {
                assert_eq!(dy, MaybeZero::Zero(ArrayType::scalar(DataType::F32)));
                Ok((x + y, dx))
            });
        let (_, program) = TestContext::trace(
            |inputs| function.composite().call(inputs),
            (
                ArrayIrType::Array(ArrayType::scalar(DataType::F32)),
                ArrayIrType::Array(ArrayType::scalar(DataType::F32)),
            ),
        )
        .unwrap();
        let jvp = program.into_flat_program().jvp_with_respect_to(&[0]).unwrap();
        assert_eq!(jvp.interpret(vec![scalar(2.0), scalar(4.0), scalar(3.0)]), Ok(vec![scalar(6.0), scalar(3.0)]));
    }

    #[test]
    fn test_projected_composite_with_vjp() {
        let function = composite(|x: ArrayTracer| Ok(x.clone() * x))
            .with_vjp(|x| Ok((x.clone() * x.clone(), (vec![x], ()))), |(mut xs, ()), dy| Ok(xs.remove(0) * dy));
        let (value, pullback) = differentiate_at(scalar(3.0)).vjp(|x| function.composite().call(x)).unwrap();
        assert_eq!(value, scalar(9.0));
        assert_eq!(pullback.apply(scalar(2.0)), Ok(MaybeZero::Value(scalar(6.0))));
    }

    #[test]
    fn test_projected_composite_with_symbolic_zero_vjp() {
        let function = composite(|x: ArrayTracer| Ok((x.clone(), x)))
            .with_symbolic_zero_vjp(
                |x| Ok(((x.clone(), x), ())),
                |(), (first, second)| {
                    assert_eq!(second, MaybeZero::Zero(ArrayType::scalar(DataType::F32)));
                    Ok(first)
                },
            )
            .with_deferred_forward();
        let (_, pullback) = differentiate_at(scalar(3.0)).vjp(|x| Ok(function.composite().call(x)?.0)).unwrap();
        assert_eq!(pullback.apply(scalar(2.0)), Ok(MaybeZero::Value(scalar(2.0))));
    }

    #[test]
    fn test_projected_composite_with_accumulating_vjp() {
        let function = composite(|x: ArrayTracer| Ok(x))
            .with_accumulating_vjp(
                |x| Ok((x, ())),
                |context, (), seed, accumulator| {
                    if let MaybeZero::Value(seed) = seed {
                        accumulator.accumulate(context, MaybeZero::Value((seed.clone() + seed).into_value()))?;
                    }
                    Ok(())
                },
            )
            .with_deferred_forward();
        let (_, pullback) = differentiate_at(scalar(3.0)).vjp(|x| function.composite().call(x)).unwrap();
        assert_eq!(pullback.apply(scalar(2.0)), Ok(MaybeZero::Value(scalar(4.0))));
    }

    #[test]
    fn test_projected_composite_with_deferred_forward() {
        let function = composite(|x: ArrayTracer| Ok(x))
            .with_vjp(|x| Ok((x, ())), |(), dy| Ok(dy.clone() + dy))
            .with_deferred_forward();
        let (_, pullback) = differentiate_at(scalar(3.0)).vjp(|x| function.composite().call(x)).unwrap();
        assert_eq!(pullback.apply(scalar(2.0)), Ok(MaybeZero::Value(scalar(4.0))));
    }

    #[test]
    fn test_projected_composite_with_batching() {
        let function = composite(|x: ArrayTracer| Ok(x)).with_batching(|x, axis, extent| {
            let BatchingLevelExtent::Dynamic(size) = extent else { panic!("expected a threaded extent") };
            assert_eq!(
                size.r#type().as_ref(),
                &ArrayIrType::Dimension(DimensionValue::constant(2).unwrap().r#type().into_owned())
            );
            Ok((x.clone() + x, axis))
        });
        let program = trace(|x| function.call(x));
        let (batched, axes) = program
            .batched_with_threaded_extent(
                DimensionValue::constant(2).unwrap().r#type().into_owned(),
                ShardingDimension::Replicated,
                &[BatchAxis::new(0)],
                ProgramBatchingOutputAxesPolicy::Natural,
            )
            .unwrap()
            .into_parts();
        assert_eq!(axes, vec![BatchAxis::new(0)]);
        let extent = ArrayIrValue::Dimension(DimensionValue::constant(2).unwrap());
        let input = ArrayIrValue::Array(Array::vector(vec![2.0f32, 3.0]).unwrap());
        let expected = ArrayIrValue::Array(Array::vector(vec![4.0f32, 6.0]).unwrap());
        assert_eq!(batched.interpret(vec![extent.clone(), input]), Ok(vec![extent, expected]));
    }

    #[test]
    fn test_projected_composite_with_batching_and_differentiation() {
        let function =
            composite(|x: ArrayTracer| Ok(x.clone() * x)).with_batching(|x, axis, _| Ok((x.clone() * x, axis)));
        let primal = trace(|x| function.call(x));
        let extent = DimensionValue::constant(2).unwrap();
        let batch = |program: &FlatProgram<TestContext>| {
            let axes = program
                .input_types()
                .iter()
                .map(|r#type| match r#type {
                    ArrayIrType::Array(_) => BatchAxis::new(0),
                    _ => BatchAxis::replicated(),
                })
                .collect::<Vec<_>>();
            let (program, outputs) = program
                .batched_with_threaded_extent(
                    extent.r#type().into_owned(),
                    ShardingDimension::Replicated,
                    &axes,
                    ProgramBatchingOutputAxesPolicy::Natural,
                )
                .unwrap()
                .into_parts();
            assert_eq!(outputs.last(), Some(&BatchAxis::new(0)));
            program
        };
        let vector = |x: f32, y: f32| ArrayIrValue::Array(Array::vector(vec![x, y]).unwrap());
        let size = ArrayIrValue::Dimension(extent.clone());
        for program in [batch(&primal.jvp().unwrap()), batch(&primal).jvp().unwrap()] {
            assert_eq!(
                program.interpret(vec![size.clone(), vector(2.0, 3.0), vector(1.0, 2.0)]),
                Ok(vec![size.clone(), vector(4.0, 9.0), vector(4.0, 12.0)]),
            );
        }
        let second = batch(&primal.jvp().unwrap().jvp().unwrap());
        assert_eq!(
            second.interpret(vec![
                size.clone(),
                vector(2.0, 3.0),
                vector(1.0, 2.0),
                vector(1.0, 1.0),
                vector(0.0, 0.0)
            ]),
            Ok(vec![size, vector(4.0, 9.0), vector(4.0, 12.0), vector(4.0, 6.0), vector(2.0, 4.0)]),
        );
        let nested = batch(&batch(&primal));
        assert_eq!(
            nested.output_types().last(),
            Some(&ArrayIrType::Array(ArrayType::new_static(DataType::F32, [2, 2])))
        );
    }

    #[test]
    fn test_projected_composite_with_broadcast_sensitive_batching() {
        let function =
            composite(|x: ArrayTracer| Ok(x)).with_broadcast_sensitive_batching(|x, axis, _| Ok((x.clone() + x, axis)));
        let program = trace(|x| function.call(x));
        let (batched, axes) = program
            .batched_with_threaded_extent(
                DimensionValue::constant(2).unwrap().r#type().into_owned(),
                ShardingDimension::Replicated,
                &[BatchAxis::new(0)],
                ProgramBatchingOutputAxesPolicy::Natural,
            )
            .unwrap()
            .into_parts();
        assert_eq!(axes, vec![BatchAxis::new(0)]);
        assert_eq!(batched.output_count(), 2);
    }

    #[test]
    fn test_projected_composite_with_sequential_batching() {
        let function = composite(|x: ArrayTracer| Ok(x.clone() + x)).with_sequential_batching();
        let program = trace(|x| function.call(x));
        let (batched, axes) = program
            .batched_with_threaded_extent(
                DimensionValue::constant(2).unwrap().r#type().into_owned(),
                ShardingDimension::Replicated,
                &[BatchAxis::new(0)],
                ProgramBatchingOutputAxesPolicy::Natural,
            )
            .unwrap()
            .into_parts();
        assert_eq!(axes, vec![BatchAxis::new(0)]);
        let extent = ArrayIrValue::Dimension(DimensionValue::constant(2).unwrap());
        let input = ArrayIrValue::Array(Array::vector(vec![2.0f32, 3.0]).unwrap());
        let expected = ArrayIrValue::Array(Array::vector(vec![4.0f32, 6.0]).unwrap());
        assert_eq!(batched.interpret(vec![extent.clone(), input]), Ok(vec![extent, expected]));
    }

    #[test]
    fn test_projected_composite_with_batched_output_axes() {
        let function = composite(|(x, y): (ArrayTracer, ArrayTracer)| Ok((x, y)))
            .with_batched_output_axes(vec![BatchAxis::new(0), BatchAxis::replicated()]);
        let scalar = ArrayIrType::Array(ArrayType::scalar(DataType::F32));
        let (_, program) =
            TestContext::trace(|inputs| function.composite().call(inputs), (scalar.clone(), scalar)).unwrap();
        let (_, axes) = program
            .into_flat_program()
            .batched_with_threaded_extent(
                DimensionValue::constant(2).unwrap().r#type().into_owned(),
                ShardingDimension::Replicated,
                &[BatchAxis::new(0), BatchAxis::replicated()],
                ProgramBatchingOutputAxesPolicy::Natural,
            )
            .unwrap()
            .into_parts();
        assert_eq!(axes, vec![BatchAxis::new(0), BatchAxis::replicated()]);
    }

    #[test]
    fn test_tracing_context_trace_projected() {
        let context = TestContext::new();
        let x = scalar_input(&context);
        let calls = Cell::new(0);
        let program = context
            .trace_projected(&(x.clone(), vec![x]), |inner, (x, ys)| {
                calls.set(calls.get() + 1);
                assert_eq!(inner.builder().as_ptr(), x.value().builder().as_ptr());
                assert_ne!(inner.builder().as_ptr(), context.builder().as_ptr());
                Ok((ys, x))
            })
            .unwrap();
        assert_eq!(calls.get(), 1);
        assert_eq!(program.output_ids(), &[program.input_ids()[1], program.input_ids()[0]]);
        let empty = context.trace_projected::<ArrayType, _, _>(&(), |_, ()| Ok(())).unwrap();
        assert_eq!(empty.input_count(), 0);
        assert_eq!(empty.output_count(), 0);
    }

    #[test]
    fn test_tracing_context_trace_projected_no_inputs() {
        let context = TestContext::new();
        let one = ArrayIrValue::Array(Array::scalar(1.0f32).unwrap());
        let program = context
            .trace_projected::<ArrayType, _, _>(&(), |inner, ()| Ok(inner.lift(one.clone())?.into_projected()?))
            .unwrap();
        assert_eq!(program.interpret(vec![]), Ok(vec![one]));
    }

    #[test]
    fn test_tracing_context_trace_projected_invalid_inputs() {
        let context = TestContext::new();
        let x = scalar_input(&context);
        let other = scalar_input(&TestContext::new());
        let inputs = (x.clone(), other);
        assert_eq!(
            context.trace_projected::<_, _, ArrayTracer>(&inputs, |_, _| unreachable!()).unwrap_err(),
            ProgramError::MismatchedProgramBuilders,
        );
        let capture = x.clone();
        assert_eq!(
            context.trace_projected(&x, |_, _| Ok(capture)).unwrap_err(),
            ProgramError::MismatchedProgramBuilders,
        );
        let invalid = ProjectedValue::new(x.into_value(), ArrayType::scalar(DataType::I32));
        assert_eq!(
            context.trace_projected::<_, _, ArrayTracer>(&invalid, |_, _| unreachable!()).unwrap_err(),
            ProgramError::Type(TypeError::invalid("inconsistent projected member type")),
        );
    }

    #[test]
    fn test_tracing_context_trace_projected_jvp() {
        let context = TestContext::new();
        let calls = Cell::new(0);
        let x = scalar_input(&context);
        let program = context
            .trace_projected_jvp(&x, |x, dx| {
                calls.set(calls.get() + 1);
                Ok((x, dx.clone() + dx))
            })
            .unwrap();
        assert_eq!(calls.get(), 1);
        let scalar = ArrayIrType::Array(ArrayType::scalar(DataType::F32));
        assert_eq!(program.input_types().as_ref(), &[scalar.clone(), scalar.clone()]);
        assert_eq!(program.output_types().as_ref(), &[scalar.clone(), scalar]);
        assert_eq!(
            context.trace_projected_jvp(&x, |x, _| Ok((vec![x], vec![]))).unwrap_err(),
            ProgramError::Type(TypeError::invalid("JVP outputs and tangents must have the same structure")),
        );
    }

    #[test]
    fn test_tracing_context_trace_projected_jvp_manual_variation() {
        let mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Manual).unwrap()]).unwrap();
        let sharding = Sharding::replicated(mesh.clone(), 0).with_varying_manual_axes(["x"]).unwrap();
        let scalar = ArrayType::scalar(DataType::F32).with_sharding(sharding).unwrap();
        let axis = NamedAxis::Mesh { mesh: mesh.clone(), axis: 0, size: 2, checks_manual_variation: true };
        let scope = TracingScope::new(vec![("x".to_owned(), axis)], Some(mesh));
        TestContext::trace_with_context_in_scope(
            |context, input: Tracer<TestContext>| {
                let x = ValueProjection::<ArrayType>::into_projected(input)?;
                context.trace_projected_jvp(&x, |x, dx| {
                    assert_eq!(TracingScope::from_context(x.value().context()), scope);
                    assert_eq!(x.r#type().as_ref(), &scalar);
                    assert_eq!(dx.r#type().as_ref(), &scalar);
                    Ok((x, dx))
                })?;
                context.trace_projected(&x, |inner, x| {
                    assert_eq!(TracingScope::from_context(inner), scope);
                    assert_eq!(x.r#type().as_ref(), &scalar);
                    Ok(x)
                })?;
                Ok(x.into_value())
            },
            ArrayIrType::Array(scalar.clone()),
            scope.clone(),
        )
        .unwrap();
    }

    #[test]
    fn test_tracing_context_trace_projected_vjp() {
        let context = TestContext::new();
        let calls = Cell::new(0);
        let (forward, backward) = context
            .trace_projected_vjp(
                &scalar_input(&context),
                1,
                |x| {
                    calls.set(1);
                    Ok((x.clone(), (x.clone(), vec![x])))
                },
                |(a, rest), dy| {
                    assert_eq!(calls.get(), 1);
                    calls.set(2);
                    assert_eq!(rest.len(), 1);
                    Ok((a + rest[0].clone()) * dy)
                },
            )
            .unwrap();
        assert_eq!(calls.get(), 2);
        assert_eq!(forward.output_count(), 3);
        assert_eq!(backward.input_count(), 3);
        assert_eq!(backward.output_count(), 1);
    }

    #[test]
    fn test_tracing_context_trace_projected_vjp_invalid_residual_boundary() {
        // Both signatures flatten to the same two results. Exactly one should be a primal result.
        let context = TestContext::new();
        let x = scalar_input(&context);
        let extra = context.trace_projected_vjp(
            &x,
            1,
            |x| Ok(((x.clone(), x), ())),
            |(), (_, _)| unreachable!("the forward rule must fail first"),
        );
        assert_eq!(extra.unwrap_err(), ProgramError::InvalidOutputCount { expected: 1, actual: 2 });
        let missing = context.trace_projected_vjp(
            &x,
            1,
            |x| Ok(((), (x.clone(), x))),
            |(_, _), ()| unreachable!("the forward rule must fail first"),
        );
        assert_eq!(missing.unwrap_err(), ProgramError::InvalidOutputCount { expected: 1, actual: 0 });
        let mismatch = context.trace_projected_vjp(
            &vec![vec![x], vec![]],
            1,
            |mut x| Ok((x.remove(0).remove(0), ())),
            |(), dy| Ok(vec![vec![], vec![dy]]),
        );
        assert_eq!(
            mismatch.unwrap_err(),
            ProgramError::Type(TypeError::invalid("VJP cotangents must match the input structure"))
        );
    }
}
