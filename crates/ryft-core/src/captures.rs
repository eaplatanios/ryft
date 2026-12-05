//! Represents runtime values captured by staged [`Program`]s and brings them into calling contexts without embedding
//! those values in reusable intermediate representation.
//!
//! A captured program has two coordinated parts. Constant atoms in the staged program carry lifetime-free, typed
//! [`CaptureReference`] indices, while the concrete values they name live in a side table owned by [`ClosedProgram`].
//! The program therefore depends on capture types and positions rather than concrete data. Large arrays stay out of the
//! Intermediate Representation (IR), device buffers remain device-resident, and compiled executables can be reused with
//! different captured values of compatible types. Refer to [`ClosedProgram`] for a diagram of this representation and
//! its compilation boundary. The compilation lifecycle built on these types lives in the
//! [`compilation`](crate::compilation) module.
//!
//! # Capturing During Tracing
//!
//! [`CapturingContext::capture`] registers one closed-over runtime value in the capture-owning trace and returns the
//! staged constant payload that refers to its new table slot. [`TracingContext`] owns the table. Nested tracing,
//! batching, differentiation, partial evaluation, and projected contexts delegate registration through their parent,
//! so a nested transform does not create a competing capture scope or embed a backend value as a literal.
//!
//! Multiple program atoms may refer to the same slot, and references may appear in any region of the program. The table
//! order is registration order and becomes the capture-argument order used by compilation.
//!
//! # Importing Captures into a Caller
//!
//! Calling a staged or compiled function requires bringing its captured runtime values into the calling context, where
//! they become inputs to the call operation. [`ImportingContext::import`] performs this adaptation and returns a value
//! flowing in the caller. [`CapturingContext::capture`] instead registers a value in the capture table and returns a
//! staged constant payload. These capabilities live together because importing connects a captured program's runtime
//! environment to the context that invokes it.
//!
//! A capture-owning trace imports a runtime value by registering it through [`CapturingContext::capture`] and lifting
//! the resulting payload through [`Context::lift`]. Transform contexts import through their parent and then wrap the
//! result as a replicated batch, a value with a structural zero tangent, or a known partial evaluation value. A value
//! that already belongs to the caller is returned unchanged. Importing can also follow a backend-specific route, so
//! [`ImportingContext`] does not require [`CapturingContext`] or a capture table.
//!
//! # Constant Families
//!
//! [`CaptureReference`] is the canonical constant representation for a purely capture-backed program.
//! [`CaptureConstant`] also supports sum-like backend constant families that can hold either a capture reference or an
//! immediate host-sized payload. Immediate constants return no capture index, carry their own data, and bypass capture
//! validation, pruning, and lifting. Every such family can still be constructed from a plain capture reference, which
//! is the payload returned when a runtime value is registered.
//!
//! # Closed-Program Invariant
//!
//! [`ClosedProgram::new`] is the sole construction boundary. It walks every region in the program arena and verifies
//! that each capture-referencing constant names an existing table entry with exactly the declared type. The program and
//! table are immutable afterward, so interpretation and transformation can rely on this invariant without rechecking
//! individual references.
//!
//! # Pruning and Transform Identity
//!
//! [`ClosedProgram::without_unused_captures`] removes table entries that no constant atom references and renumbers
//! surviving references into a contiguous table while preserving their relative order. A renumbered constant changes
//! the contents of its region, so that region and every transitive attaching ancestor discard retained program
//! transform artifacts. Unchanged siblings and descendants retain theirs. Removing only unused trailing captures
//! rewrites no reference and therefore preserves all region transform caches.
//!
//! # Lifting Captures for Compilation
//!
//! [`ClosedProgram::to_program_with_lifted_captures`] derives an open program whose leading inputs correspond to the
//! capture table and whose remaining inputs are the original public inputs. Every reference to one capture is rewritten
//! to the same leading input, while immediate constants remain constants. Compilation supplies arguments in
//! `[captures..., public inputs...]` order. The original closed program remains unchanged.
//!
//! # Extending Capture Support
//!
//! A new staged constant family implements [`CaptureConstant`] by exposing and rewriting only its reference-bearing
//! variants. A new capture-owning trace implements [`CapturingContext`] by storing concrete values and returning typed
//! staged references. Context wrappers should delegate capture registration to their parent unless they intentionally
//! establish a new closed-program boundary.

use std::borrow::Cow;
use std::fmt::{Debug, Display};
use std::marker::PhantomData;

use serde::Serialize;

use ryft_macros::Parameter;

use crate::batching::{BatchingContext, BatchingPolicy, BatchingTracer};
use crate::contexts::{Context, ContextProjection, Domain, EagerContext, ProjectedContext};
use crate::differentiation::{
    DifferentiableType, DifferentiationContext, DifferentiationDual, DifferentiationPolicy, DifferentiationTracer,
};
use crate::parameters::{Parameter, Parameterized, Placeholder};
use crate::partial::{PartialEvaluationContext, PartialEvaluationValue, PartialTracer};
use crate::programs::{
    Atom, AtomId, Instruction, Operation, Program, ProgramBuilder, ProgramError, ProjectedValue, RegionArena, Type,
    TypeError, TypeIdentityRenaming, Typed, Value, ValueDirectDispatch, ValueProjection,
};
use crate::tracing::{NestedTracingContext, TracingContext};

/// Reference to a value captured outside a staged [`Program`]. A program stores only this lifetime-free reference
/// in its [`Atom`] table. The corresponding runtime value lives at [`index`](Self::index) in the surrounding
/// [`ClosedProgram`]'s capture table. This keeps concrete runtime values in the closed program's side environment
/// instead of embedding them in reusable staged IR.
///
/// [`ValueProjection`] preserves the capture index while narrowing its type. The borrowed type conversion may return
/// any error convertible into [`TypeError`], including [`std::convert::Infallible`] for a same-type projection.
///
/// # Why capture by reference instead of baking in a literal?
///
/// Closed-over runtime values (e.g., the arrays a just-in-time-compiled function closes over) are recorded as captures
/// and handed to the compiled program as runtime arguments, rather than embedded as literal constants in its IR. The
/// compiled program therefore depends only on the captured values' abstract types and never on their concrete data,
/// which buys three things:
///
///   - **Executable Reuse:** Compiled executables are cached by input type and shape, not by value, so a single
///     compilation serves any captured value of a given type. Baking a value in as a literal would make the executable
///     value-specific and force a recompilation whenever the captured data changes.
///   - **On-Device Buffers:** Captured values are typically device (e.g., GPU) buffers. Passing them as arguments keeps
///     them resident on-device, whereas embedding them as literals would require copying them back to the host first.
///   - **Compact IR:** Large captured arrays never bloat the program IR or the serialized executables.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Parameter)]
pub struct CaptureReference<T: Type> {
    /// Index of this [`CaptureReference`] into the surrounding capture table.
    index: usize,

    /// [`Type`] of the underlying captured value.
    r#type: T,
}

impl<T: Type> CaptureReference<T> {
    /// Creates a new [`CaptureReference`].
    #[inline]
    pub fn new(index: usize, r#type: T) -> Self {
        Self { index, r#type }
    }

    /// Returns the index of this [`CaptureReference`] into the surrounding capture table.
    #[inline]
    pub fn index(&self) -> usize {
        self.index
    }
}

impl<T: Type> Display for CaptureReference<T> {
    #[inline]
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(formatter, "capture#{}:{}", self.index, self.r#type)
    }
}

impl<T: Type> Typed for CaptureReference<T> {
    type Type = T;

    #[inline]
    fn r#type(&self) -> Cow<'_, T> {
        Cow::Borrowed(&self.r#type)
    }
}

impl<T: Type> Value for CaptureReference<T> {
    type Dispatch = ValueDirectDispatch;
    type Domain = EagerContext<Self>;

    #[inline]
    fn domain(&self) -> EagerContext<Self> {
        EagerContext::new()
    }

    #[inline]
    fn rename_type_identities(&self, renaming: &TypeIdentityRenaming<T::Identity>) -> Result<Self, TypeError> {
        Ok(Self::new(self.index, self.r#type.rename_identities(renaming)?))
    }

    #[inline]
    fn capture_index(&self) -> Option<usize> {
        Some(self.index)
    }
}

impl<T: Type + From<P>, P: Type> ValueProjection<P> for CaptureReference<T>
where
    for<'a> &'a P: TryFrom<&'a T>,
    for<'a> <&'a P as TryFrom<&'a T>>::Error: Into<TypeError>,
{
    type Projected = CaptureReference<P>;
    type ProjectedRef<'v>
        = ProjectedValue<P, &'v Self>
    where
        Self: 'v,
        P: 'v;

    #[inline]
    fn from_projected(value: Self::Projected) -> Self {
        Self::new(value.index, value.r#type.into())
    }

    #[inline]
    fn projected<'v>(&'v self) -> Result<Self::ProjectedRef<'v>, TypeError>
    where
        P: 'v,
    {
        Ok(ProjectedValue::new(self, <&P>::try_from(&self.r#type).map_err(Into::<TypeError>::into)?.clone()))
    }

    #[inline]
    fn into_projected(self) -> Result<Self::Projected, TypeError> {
        let r#type = <&P>::try_from(&self.r#type).map_err(Into::<TypeError>::into)?.clone();
        Ok(CaptureReference::new(self.index, r#type))
    }
}

/// Constant payload that a [`ClosedProgram`] can store in its [`Atom`] table. A payload is either a _capture reference_
/// that names a runtime value in the surrounding capture table (the canonical [`CaptureReference`] case, which keeps
/// concrete data out of reusable staged intermediate representation) or an _immediate_ that carries its own host-sized
/// data and therefore never participates in capture bookkeeping. Backends that stage host-sized payloads directly
/// (e.g., a first-class dimension extent staged inside a manual `shard_map` region, where no capture table is
/// reachable) model their constant family as a sum of the two and report [`None`] from [`Value::capture_index`] for
/// the immediate variants.
///
/// Capture validation, dead-capture elimination, and capture lifting are all expressed through [`Value::capture_index`]
/// together with this trait's renumbering function, and so extending a constant family to support both captured and
/// directly stored values preserves the capture-table invariant that [`ClosedProgram`] upholds. Every such family must
/// be able to represent a plain capture reference, which is what [`CapturingContext::capture`] hands back when a trace
/// registers a runtime value.
pub trait CaptureConstant: Value + From<CaptureReference<Self::Type>> {
    /// Returns this constant with its capture-table index replaced by the result of applying `map` to it. Immediate
    /// payloads carry no index and are returned unchanged.
    fn map_capture_index<F: FnOnce(usize) -> usize>(&self, map: F) -> Self;
}

impl<T: Type> CaptureConstant for CaptureReference<T> {
    #[inline]
    fn map_capture_index<F: FnOnce(usize) -> usize>(&self, map: F) -> Self {
        Self::new(map(self.index), self.r#type.clone())
    }
}

/// Policy for the type with which a function that is being traced receives an array that enters its trace from outside
/// (i.e., an array that it captures explicitly or that its trace, or a trace nested in it, imports). It is part of the
/// [`TracingScope`](crate::TracingScope) of a trace, which every trace nested in it inherits (refer to
/// [`CapturePlacementContext::capture_placement`]). [`CapturingContext::capture`] consults the policy
/// before registering a runtime value in the capture table.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize)]
pub enum CapturePlacement {
    /// The array keeps its own type, including its sharding. This is the policy of plain traces and eager regions.
    #[default]
    Preserve,

    /// The array follows the call of the function that captures it. A backend may receive an array whose type records
    /// nothing beyond replication with its type stripped of its sharding, so that the function runs where its call
    /// runs whatever the devices of the array, while an array whose type records a split, a pending reduction, or
    /// manual variation keeps its type. Functions staged for compilation by a backend that places their captures
    /// (refer to [`CompilationDomain::capture_placement`](crate::CompilationDomain::capture_placement)) are traced
    /// with this policy, and the mesh on which the function receives such arrays comes from its compilation options
    /// when it is lowered.
    FollowCall,
}

/// Context that reports the [`CapturePlacement`] in scope for captures and imports. Fresh traces copy this policy
/// through [`TracingScope::from_context`](crate::TracingScope::from_context). Root traces use their seeded policy.
/// Nested traces inherit their parent's policy unless seeded with [`CapturePlacement::FollowCall`], and transforms
/// forward the policy of the context in which they import values. Mesh retyping leaves the policy unchanged.
pub trait CapturePlacementContext: Context {
    /// Returns the effective policy for the type with which this context receives an array from outside its trace.
    /// The default, [`CapturePlacement::Preserve`], keeps the array's type in an eager context or a plain trace.
    #[inline]
    fn capture_placement(&self) -> CapturePlacement {
        CapturePlacement::Preserve
    }
}

impl<V: Value, O: Operation<Type = V::Type>> CapturePlacementContext for EagerContext<V, O> where Self: Context {}

impl<C: CapturePlacementContext + ContextProjection<T>, T: Type> CapturePlacementContext for ProjectedContext<C, T> {
    #[inline]
    fn capture_placement(&self) -> CapturePlacement {
        self.parent().capture_placement()
    }
}

impl<V: Value, O: Operation<Type = V::Type>, Capture> CapturePlacementContext for TracingContext<V, O, Capture>
where
    Self: Context,
{
    #[inline]
    fn capture_placement(&self) -> CapturePlacement {
        self.local_capture_placement()
    }
}

impl<C: CapturePlacementContext> CapturePlacementContext for NestedTracingContext<C> {
    #[inline]
    fn capture_placement(&self) -> CapturePlacement {
        match self.local_capture_placement() {
            CapturePlacement::Preserve => self.parent().capture_placement(),
            CapturePlacement::FollowCall => CapturePlacement::FollowCall,
        }
    }
}

impl<C: CapturePlacementContext> CapturePlacementContext for PartialEvaluationContext<C>
where
    Self: Context,
{
    #[inline]
    fn capture_placement(&self) -> CapturePlacement {
        self.parent().capture_placement()
    }
}

impl<C: CapturePlacementContext, P: BatchingPolicy<C>> CapturePlacementContext for BatchingContext<C, P>
where
    Self: Context,
{
    #[inline]
    fn capture_placement(&self) -> CapturePlacement {
        self.parent().capture_placement()
    }
}

impl<C: CapturePlacementContext, P: DifferentiationPolicy<C>> CapturePlacementContext for DifferentiationContext<C, P>
where
    Self: Context,
{
    #[inline]
    fn capture_placement(&self) -> CapturePlacement {
        self.primal().capture_placement()
    }
}

/// [`Context`] that can register runtime values as captures (e.g., for a [`Program`] that is being built). The returned
/// value is the context's staged constant payload. For captured-program backends this is usually a lifetime-free
/// [`CaptureReference`] into a side table owned by the surrounding compiled function. Stackable transform contexts
/// delegate registration to their parent so captures follow the same nesting path as ordinary staged operations.
/// Capturing a closed-over value instead of staging it as a literal keeps the program independent of concrete data,
/// enabling executable reuse across captured values, retaining device buffers on-device, and keeping the IR compact.
pub trait CapturingContext: Context {
    /// Concrete runtime value type that this [`CapturingContext`] registers in its capture table. This is deliberately
    /// distinct from both [`Value`](crate::Domain::Value) (i.e., the value type flowing through the context, which is
    /// typically a [`Tracer`](crate::Tracer) while capturing) and [`Constant`](crate::Domain::Constant) (i.e., the
    /// staged payload that [`capture`](Self::capture) returns).
    type Capture: Value<Type = Self::Type>;

    /// Returns the constant payload through which the program that this [`CapturingContext`] builds holds `value`.
    /// That is usually a reference to a new entry for `value` that this function appends to the current captures
    /// table. A trace that stages a function under [`CapturePlacement::FollowCall`] first asks the domain that it
    /// compiles for whether the function holds `value` as a constant of its own instead (refer to
    /// [`CompilationDomain::capture_constant`](crate::CompilationDomain::capture_constant)), and when the domain
    /// gives one (e.g., the XLA backend gives a session constant for an array whose type records nothing beyond
    /// replication), this function returns that constant and appends nothing to the captures table.
    fn capture(&self, value: Self::Capture) -> Result<Self::Constant, ProgramError>;
}

impl<C: CapturingContext, T: Type> CapturingContext for ProjectedContext<C, T>
where
    C: ContextProjection<T>,
    C::Capture: ValueProjection<T, Projected: Value<Type = T>>,
{
    type Capture = <C::Capture as ValueProjection<T>>::Projected;

    #[inline]
    fn capture(&self, value: Self::Capture) -> Result<Self::Constant, ProgramError> {
        self.parent()
            .capture(<C::Capture as ValueProjection<T>>::from_projected(value))?
            .into_projected()
            .map_err(Into::into)
    }
}

// Any traced constant family that can embed a `CaptureReference` registers captures the same way: the runtime value
// is appended to the trace's capture table and the staged payload is the reference to its slot. Constant families that
// also carry immediate payloads therefore inherit capture registration unchanged.
impl<T: Type, V: Value<Type = T> + From<CaptureReference<T>>, O: Operation<Type = T>, Capture: Value<Type = T>>
    CapturingContext for TracingContext<V, O, Capture>
where
    Self: Context<Type = T, Constant = V>,
{
    type Capture = Capture;

    #[inline]
    fn capture(&self, value: Capture) -> Result<Self::Constant, ProgramError> {
        // A trace that stages a function under `CapturePlacement::FollowCall` holds the constant that its domain gives
        // a runtime value that enters it, if any, whether the function captures it explicitly or its trace imports it.
        if let Some(constant) = self.capture_constant(&value)? {
            return Ok(constant);
        }
        let mut captures = self.captures().borrow_mut();
        let constant = CaptureReference::new(captures.len(), value.r#type().into_owned());
        captures.push(value);
        Ok(constant.into())
    }
}

impl<C: CapturingContext> CapturingContext for NestedTracingContext<C>
where
    Self: Context<Type = C::Type, Constant = C::Constant>,
{
    type Capture = C::Capture;

    #[inline]
    fn capture(&self, value: Self::Capture) -> Result<Self::Constant, ProgramError> {
        self.parent().capture(value)
    }
}

impl<C: CapturingContext> CapturingContext for PartialEvaluationContext<C>
where
    Self: Context<Type = C::Type, Constant = C::Constant>,
{
    type Capture = C::Capture;

    #[inline]
    fn capture(&self, value: Self::Capture) -> Result<Self::Constant, ProgramError> {
        self.parent().capture(value)
    }
}

impl<C: CapturingContext, P: BatchingPolicy<C>> CapturingContext for BatchingContext<C, P>
where
    Self: Context<Type = C::Type, Constant = C::Constant>,
{
    type Capture = C::Capture;

    #[inline]
    fn capture(&self, value: Self::Capture) -> Result<Self::Constant, ProgramError> {
        self.parent().capture(value)
    }
}

impl<C: CapturingContext, P: DifferentiationPolicy<C>> CapturingContext for DifferentiationContext<C, P>
where
    Self: Context<Type = C::Type, Constant = C::Constant>,
{
    type Capture = C::Capture;

    #[inline]
    fn capture(&self, value: Self::Capture) -> Result<Self::Constant, ProgramError> {
        self.primal().capture(value)
    }
}

/// Import path of a value that already belongs to the importing [`Context`].
/// Refer to the documentation of [`ImportingContext`] for more information.
pub struct SameContext;

/// Import path of a value that belongs to an ancestor of the importing [`Context`], which is reached through the
/// importing context's parent along `Path`. Refer to the documentation of [`ImportingContext`] for more information.
pub struct ThroughParent<Path>(PhantomData<Path>);

/// Import path of a runtime value of the root eager domain, which a root trace registers in its capture table.
/// Refer to the documentation of [`ImportingContext`] for more information.
pub struct ThroughCapture;

/// [`Context`] that can bring an existing value of the `Source` domain into itself as a value flowing in this context.
/// Calls of staged and compiled functions use it to bring their captured runtime values into the calling context, and
/// it is what lets those calls work under an eager parent, a staging parent, and any stack of transforms over either.
///
/// Importing differs from [`Context::lift`], which turns a staged constant payload into a value. An import takes a
/// value that already exists elsewhere and gives it the meaning that every transform assigns to values it did not
/// produce. An eager context uses the value itself. A root trace registers it in its capture table, as
/// [`CapturingContext::capture`] does, and lifts the resulting constant. Transform contexts import it through their
/// parent and then wrap it the way they wrap constants (i.e., as a replicated batch, with a structurally zero tangent,
/// or as a known partial evaluation value).
///
/// `Path` records how the value reaches this context. It is [`SameContext`] when the value already belongs to this
/// context, [`ThroughCapture`] when a root trace captures a runtime value of `Source`, and [`ThroughParent`] when a
/// transform context imports it through its parent. Each importing context implements this trait once per path, so the
/// implementations never overlap, and callers never name `Path` because inference finds the unique route from `Source`
/// to the importing context. Implementors of custom contexts implement the trait for the [`ThroughParent`] path when
/// their values can wrap values of their parent.
///
/// A [`ProjectedContext`] imports from the same `Source` as its parent through [`ThroughParent`], then projects the
/// imported result to its member kind. The source value is still in the parent's import universe, and importing a
/// different member kind returns a projection error. Calls whose operations require the parent universe (e.g., a
/// compiled function call with heterogeneous captures) continue to import and bind in the parent context.
pub trait ImportingContext<Source: Domain, Path>: Context {
    /// Brings `value`, a value of the `Source` domain, into this [`Context`].
    fn import(&self, value: Source::Value) -> Result<Self::Value, ProgramError>;

    /// Borrows `value` as a value of the `Source` domain when it already has that representation. A [`SameContext`]
    /// import can lend the value directly. A transform context lends the source value of the parent value that it wraps
    /// (i.e., the known value of a partial evaluation, the primal of a dual, or the packed value of a batch, whose type
    /// has the mapped axis in addition to the item type of `value`), so a call under a transform sees the runtime facts
    /// (e.g., placement commitment) of its input as the same call outside the transform does. The default supplies no
    /// source value.
    #[inline]
    fn as_source_value<'v>(&self, value: &'v Self::Value) -> Option<&'v Source::Value> {
        let _ = value;
        None
    }
}

impl<C: Context> ImportingContext<C, SameContext> for C {
    #[inline]
    fn import(&self, value: C::Value) -> Result<C::Value, ProgramError> {
        Ok(value)
    }

    #[inline]
    fn as_source_value<'v>(&self, value: &'v C::Value) -> Option<&'v C::Value> {
        Some(value)
    }
}

impl<T: Type, S: Domain, Path, C: ContextProjection<T> + ImportingContext<S, Path>>
    ImportingContext<S, ThroughParent<Path>> for ProjectedContext<C, T>
{
    #[inline]
    fn import(&self, value: S::Value) -> Result<Self::Value, ProgramError> {
        self.parent().import(value)?.into_projected().map_err(Into::into)
    }
}

impl<S: Domain<Value = Capture>, T: Type, V: Value<Type = T>, O: Operation<Type = T>, Capture: Value<Type = T>>
    ImportingContext<S, ThroughCapture> for TracingContext<V, O, Capture>
where
    Self: Context<Type = T, Constant = V> + CapturingContext<Capture = Capture>,
{
    #[inline]
    fn import(&self, value: Capture) -> Result<Self::Value, ProgramError> {
        // A root trace registers the runtime value in its capture table and stages the reference to that slot as
        // a constant, which is how a staged function's captures enter an enclosing trace without becoming literals.
        let constant = self.capture(value)?;
        self.lift(constant)
    }
}

impl<S: Domain<Value = C::Capture>, C: CapturingContext> ImportingContext<S, ThroughCapture> for NestedTracingContext<C>
where
    Self: Context<Type = C::Type, Constant = C::Constant> + CapturingContext<Capture = C::Capture>,
{
    #[inline]
    fn import(&self, value: C::Capture) -> Result<Self::Value, ProgramError> {
        // A nested trace (e.g., a control-flow body) registers runtime values in the capture table of the root trace
        // that owns it, exactly as its `CapturingContext` implementation does, and lifts the resulting constant into
        // its own trace.
        let constant = self.capture(value)?;
        self.lift(constant)
    }
}

impl<S: Domain, Path, C: ImportingContext<S, Path>> ImportingContext<S, ThroughParent<Path>>
    for PartialEvaluationContext<C>
where
    Self: Context<Type = C::Type, Value = PartialTracer<C>>,
{
    #[inline]
    fn import(&self, value: S::Value) -> Result<Self::Value, ProgramError> {
        // An imported value is available to the known side, so it enters as a known value of the parent's import.
        Ok(PartialTracer::new(self.clone(), PartialEvaluationValue::known(self.parent().import(value)?)))
    }

    #[inline]
    fn as_source_value<'v>(&self, value: &'v Self::Value) -> Option<&'v S::Value> {
        self.parent().as_source_value(value.value().ok()?.as_known()?)
    }
}

impl<S: Domain, Path, C: ImportingContext<S, Path>, P: BatchingPolicy<C>> ImportingContext<S, ThroughParent<Path>>
    for BatchingContext<C, P>
where
    Self: Context<Type = C::Type, Value = BatchingTracer<C, P>>,
{
    #[inline]
    fn import(&self, value: S::Value) -> Result<Self::Value, ProgramError> {
        // An imported value does not vary across the batch, so it enters as a replicated batch of the parent's import.
        Ok(BatchingTracer::new(self.clone(), P::replicated(self.parent().import(value)?)))
    }

    #[inline]
    fn as_source_value<'v>(&self, value: &'v Self::Value) -> Option<&'v S::Value> {
        self.parent().as_source_value(P::value(value.batch()))
    }
}

impl<S: Domain, Path, C: ImportingContext<S, Path>, P: DifferentiationPolicy<C>>
    ImportingContext<S, ThroughParent<Path>> for DifferentiationContext<C, P>
where
    C::Type: DifferentiableType,
    Self: Context<Type = C::Type, Value = DifferentiationTracer<C, P>>,
{
    #[inline]
    fn import(&self, value: S::Value) -> Result<Self::Value, ProgramError> {
        // An imported value is not a function of the differentiated inputs, so it enters with a structurally
        // zero tangent.
        let primal = self.primal().import(value)?;
        Ok(DifferentiationTracer::new(DifferentiationDual::new_with_zero_tangent(primal)?, self.clone()))
    }

    #[inline]
    fn as_source_value<'v>(&self, value: &'v Self::Value) -> Option<&'v S::Value> {
        self.primal().as_source_value(value.primal())
    }
}

/// A [`Program`] paired with the concrete runtime values referenced by its captured constants. Concrete values live
/// only in [`captures`](Self::captures). Program constant atoms carry lifetime-free [`CaptureConstant`] payloads,
/// including [`CaptureReference`] indices and any immediate variants admitted by the backend's constant family.
/// [`new`](Self::new) validates every reference across the complete region arena before constructing the pair.
///
/// # Capture Representation
///
/// ```text
/// ┌───────────────────────────────────────────┐
/// │ Closed-Over Runtime Value                 │
/// └─────────────────────┬─────────────────────┘
///                       │ capture
///                       ▼
/// ┌───────────────────────────────────────────┐   ┌───────────────────────────────────────────┐
/// │ Capturing Context                         ├──▶│ Append Value to Runtime Capture Table     ├─┐
/// └─────────────────────┬─────────────────────┘   └───────────────────────────────────────────┘ │
///                       ▼                                                                       │
/// ┌───────────────────────────────────────────┐                                                 │
/// │ Return Typed Capture Reference            │                                                 │
/// └─────────────────────┬─────────────────────┘                                                 │
///                       ▼                                                                       │
/// ┌───────────────────────────────────────────┐   ┌───────────────────────────────────────────┐ │
/// │ Program Constant Atom                     │◀──┤ Immediate Host-Sized Constant             │ │
/// └─────────────────────┬─────────────────────┘   └───────────────────────────────────────────┘ │
///                       ▼                                                                       │
/// ┌───────────────────────────────────────────┐                                                 │
/// │ Staged Program with Complete Region Arena │                                                 │
/// └─────────────────────┬─────────────────────┘                                                 │
///                       ▼                                                                       │
/// ┌───────────────────────────────────────────┐                                                 │
/// │ `ClosedProgram::new` Validates References │◀────────────────────────────────────────────────┘
/// └─────────────────────┬─────────────────────┘
///                       ▼
/// ┌───────────────────────────────────────────┐
/// │ Validated Closed Program                  ├───────────────┐
/// └─────────────────────┬─────────────────────┘               │
///                       │                                     │ `to_program_with_lifted_captures`
///                       ▼                                     ▼
/// ┌───────────────────────────────────────────┐   ┌───────────────────────────────────────────┐
/// │ Reusable Staged IR plus Concrete Captures │   │ Leading Capture Inputs then Public Inputs │
/// └───────────────────────────────────────────┘   └─────────────────────┬─────────────────────┘
///                                                                       ▼
///                                                 ┌───────────────────────────────────────────┐
///                                                 │ Compilation Boundary                      │
///                                                 └───────────────────────────────────────────┘
/// ```
///
/// One capture table scopes the entry region and every attached region. Immediate constants participate in the program
/// but not in the table, while repeated capture references continue to name one table slot and one lifted input.
pub struct ClosedProgram<
    C: Value,
    V: CaptureConstant<Type = C::Type>,
    O,
    Input: Parameterized<V>,
    Output: Parameterized<V>,
> {
    /// [`Program`] whose constants are [`CaptureConstant`] payloads.
    program: Program<V, O, Input, Output>,

    /// Captured values referenced by [`Value::capture_index`] indices in [`Self::program`].
    captures: Vec<C>,
}

impl<
    C: Value,
    V: CaptureConstant<Type = C::Type>,
    O: Operation<Type = C::Type>,
    Input: Parameterized<V>,
    Output: Parameterized<V>,
> ClosedProgram<C, V, O, Input, Output>
{
    /// Creates a [`ClosedProgram`] from a capture-referenced `program` and its concrete `captures`, validating that
    /// every capture-referencing constant in the program references an existing capture whose type matches the type
    /// stored in the reference. Immediate constants carry their own data and are skipped. This is the sole construction
    /// path and both the program and its capture table are immutable after construction, and so every [`ClosedProgram`]
    /// upholds this capture-table invariant for its entire lifetime and no separate re-validation is ever needed.
    pub fn new(program: Program<V, O, Input, Output>, captures: Vec<C>) -> Result<Self, ProgramError> {
        // Every region in the arena participates in the single capture scope, so validation walks all of them.
        for region in program.regions().iter() {
            for (atom_index, atom) in region.atoms().iter().enumerate() {
                let Atom::Constant(value) = atom else {
                    continue;
                };
                let Some(index) = value.capture_index() else {
                    continue;
                };
                let capture = captures.get(index).ok_or_else(|| {
                    ProgramError::MalformedProgram(format!(
                        "captured constant atom %{atom_index} references missing capture #{index}",
                    ))
                })?;
                let expected_type = value.r#type();
                let actual_type = capture.r#type();
                if expected_type.as_ref() != actual_type.as_ref() {
                    return Err(ProgramError::MalformedProgram(format!(
                        "captured constant atom %{} references capture #{} with type {}, but the atom has type {}",
                        atom_index, index, actual_type, expected_type,
                    )));
                }
            }
        }
        Ok(Self { program, captures })
    }

    /// Returns the underlying [`Program`].
    #[inline]
    pub fn program(&self) -> &Program<V, O, Input, Output> {
        &self.program
    }

    /// Returns the underlying captures table.
    #[inline]
    pub fn captures(&self) -> &[C] {
        self.captures.as_slice()
    }

    /// Removes captures that no [`Atom`] of the underlying [`Program`] references and re-indexes the survivors into
    /// a contiguous capture table. This is _dead-capture elimination_: any capture whose index never appears in an
    /// [`Atom::Constant`] is dropped, and the remaining captures are renumbered to occupy `0..captures().len()` in
    /// their original relative order. The program structure (i.e., inputs, instructions, and outputs) is preserved
    /// and only capture-referencing constant atoms are rewritten to carry their new indices; immediate constants are
    /// index-free and pass through untouched. This function consumes `self` so that the surviving captures, the
    /// instruction operations, and the input/output structures can all be moved into the rebuilt program instead of
    /// being cloned. Retained per-region transforms survive wherever the rewrite provably changed nothing (a region
    /// detaches from them only when one of its own constant atoms was renumbered or when a region attached to it
    /// detached).
    pub fn without_unused_captures(self) -> Result<Self, ProgramError> {
        let Self { program, captures } = self;

        // Mark the captures that at least one constant atom references. Every region participates in the program's
        // single capture scope, so the marking pass walks all of them. Indexing into `is_referenced` cannot fail
        // because `new` validated every capture reference at construction time.
        let mut is_referenced = vec![false; captures.len()];
        for region in program.regions().iter() {
            for atom in region.atoms() {
                if let Atom::Constant(constant) = atom
                    && let Some(index) = constant.capture_index()
                {
                    is_referenced[index] = true;
                }
            }
        }

        // Move the referenced captures into a contiguous table that preserves their original relative order,
        // recording each survivor's new index. Captures that are never referenced are dropped here.
        let mut capture_index_map = vec![None; captures.len()];
        let mut filtered_captures = Vec::new();
        for (source_index, capture) in captures.into_iter().enumerate() {
            if is_referenced[source_index] {
                capture_index_map[source_index] = Some(filtered_captures.len());
                filtered_captures.push(capture);
            }
        }

        // Rewrite every capture-referencing constant atom in place, across every region, to carry its capture's new
        // index. The program structure (i.e., atoms, identifiers, instructions, regions, and boundaries) is preserved
        // exactly. The `capture_index_map` lookups cannot fail because the marking pass above assigns a slot to every
        // capture referenced by any constant atom. Note that renumbering a capture reference changes what the region's
        // constants denote, so a region whose atoms actually change detaches from the transforms derived from its
        // previous contents, and so does every region that attaches such a region, because a transform of a region
        // consumes its attached descendants too. Regions precede the regions that reference them, which makes this one
        // ascending pass enough to propagate that. Every other subtree keeps its transforms: dropping captures that
        // shift no survivor (i.e., trailing unused ones) rewrites no reference at all, and renumbering one region's
        // references leaves regions that reference no renumbered capture reusable.
        let Program { input_structure, output_structure, regions, entry, .. } = program;
        let mut regions = regions.into_regions();
        let mut is_invalidated = vec![false; regions.len()];
        for (region_index, region) in regions.iter_mut().enumerate() {
            let mut is_rewritten = false;
            for atom in &mut region.atoms {
                if let Atom::Constant(constant) = atom
                    && let Some(source_index) = constant.capture_index()
                {
                    let destination_index = capture_index_map[source_index].unwrap();
                    if destination_index != source_index {
                        *constant = constant.map_capture_index(|_| destination_index);
                        is_rewritten = true;
                    }
                }
            }
            let invalidates = is_rewritten
                || region
                    .instructions()
                    .iter()
                    .flat_map(|instruction| instruction.regions())
                    .any(|attached| is_invalidated.get(attached.index()).copied().unwrap_or(true));
            if invalidates {
                region.invalidate_transform_cache();
            }
            is_invalidated[region_index] = invalidates;
        }

        // Re-sealing preserves each region's retained transforms because this rebuild moves the complete source arena
        // in its original order, so every attached identifier still names the same body. The regions whose reachable
        // contents actually changed detached from their transforms above.
        let program = Program::new_preserving_transform_caches(input_structure, output_structure, regions, entry)?;

        // Constructing through `new` re-validates the rewritten references against the pruned capture table.
        Self::new(program, filtered_captures)
    }

    /// Returns a [`Program`] where the captures have been lifted into explicit leading inputs that are followed by
    /// the original program inputs. The [`ClosedProgram`] itself is unchanged. The returned program is a derived
    /// view used by compilation, which supplies arguments in `[captures..., public inputs...]` order.
    pub fn to_program_with_lifted_captures(&self) -> Result<Program<V, O, Vec<V>, Vec<V>>, ProgramError> {
        /// Materializes the rebuilt atom identifiers for `atom_ids`, resolving each atom either through `mapped_atoms`
        /// (which memoizes the rebuilt identifiers of program inputs, instruction outputs, and re-added immediate
        /// constants) or, for a capture-referencing constant, to the leading capture input that `capture_inputs`
        /// records for the capture the constant references. The `capture_inputs` lookup cannot fail because
        /// [`ClosedProgram::new`] validated that every capture reference names an existing capture, and one leading
        /// input exists per capture.
        fn map_atoms<Constant: CaptureConstant>(
            atoms: &[Atom<Constant>],
            mapped_atoms: &[Option<AtomId>],
            capture_inputs: &[AtomId],
            atom_ids: &[AtomId],
        ) -> Result<Vec<AtomId>, ProgramError> {
            atom_ids
                .iter()
                .copied()
                .map(|atom_id| {
                    if let Some(mapped) = mapped_atoms.get(atom_id.index()).copied().flatten() {
                        return Ok(mapped);
                    }
                    match atoms.get(atom_id.index()) {
                        Some(Atom::Constant(constant)) => constant.capture_index().map(|index| capture_inputs[index]),
                        Some(Atom::Variable(_)) => None,
                        None => return Err(ProgramError::UnboundAtomId { id: atom_id }),
                    }
                    .ok_or_else(|| {
                        ProgramError::MalformedProgram(format!(
                            "atom {atom_id} has no mapped input, instruction output, or capture argument",
                        ))
                    })
                })
                .collect()
        }

        // Add one leading input per capture, in capture-table order and unconditionally (a capture that no atom
        // references still occupies its input slot), because execution supplies arguments positionally in
        // `[captures..., public inputs...]` order. Entry-region constant atoms referencing capture `k` resolve to
        // `capture_inputs[k]` during the replay below. Constants inside attached regions are preserved verbatim
        // (backend-specific lowering like XLA lowering will resolve capture references against the same hidden capture
        // argument prefix while lowering those regions, and materialize immediate constants in place). Nested regions
        // are imported verbatim ahead of the replay. Their identifiers are arena indices assigned in order, so copying
        // them in order preserves every entry-instruction region reference, which is also why re-sealing them keeps the
        // transforms already derived from their contents.
        let mut builder = ProgramBuilder::new();
        builder.regions = RegionArena::from_regions_preserving_transform_caches(
            self.program.regions().iter().take(self.program.entry().index()).cloned().collect(),
        )?;
        let capture_inputs = self
            .captures
            .iter()
            .map(|capture| builder.add_input(capture.r#type().into_owned()))
            .collect::<Vec<_>>();

        // The original program inputs follow the capture inputs and must be re-added before any instruction is replayed
        // so that instruction inputs referencing them resolve through `mapped_atoms` instead of being treated as
        // unmapped atoms. `mapped_atoms` tracks the rebuilt `AtomId` of every source atom so that an atom shared across
        // instructions maps to a single rebuilt atom instead of being duplicated.
        let mut mapped_atoms = vec![None; self.program.atoms().len()];
        for input_id in self.program.input_ids().iter().copied() {
            let input =
                self.program.atoms().get(input_id.index()).ok_or(ProgramError::UnboundAtomId { id: input_id })?;
            let Atom::Variable(input_type) = input else {
                return Err(ProgramError::MalformedProgram("program input atom was not a variable".to_string()));
            };
            mapped_atoms[input_id.index()] = Some(builder.add_input(input_type.clone()));
        }

        // Immediate constants carry their own data instead of naming a capture slot, and so they are re-added to the
        // rebuilt entry region as constant atoms rather than resolving to a leading capture argument.
        for (atom_index, atom) in self.program.atoms().iter().enumerate() {
            if let Atom::Constant(constant) = atom
                && constant.capture_index().is_none()
            {
                mapped_atoms[atom_index] = Some(builder.add_constant(constant.clone()));
            }
        }

        // Replay the instructions in order, mapping their inputs and recording their rebuilt outputs so that later
        // instructions (and the program outputs) can resolve them. This borrows `self`, and so the operations are
        // cloned into the rebuilt program (cheaply, since nested regions are copied by arena splicing with sharing
        // preserved).
        for instruction in self.program.instructions() {
            let inputs = map_atoms(
                self.program.atoms(),
                mapped_atoms.as_slice(),
                capture_inputs.as_slice(),
                instruction.inputs(),
            )?;

            // This relocation does not change any input type or reference identity as capture types were checked
            // against their declarations when this closed program was constructed. Preserve the accepted output types
            // instead of running inference again, which can create fresh dimension definitions and leave the verbatim
            // nested-region signatures referring to the original definitions.
            let outputs = instruction
                .outputs()
                .iter()
                .map(|id| builder.add_variable(self.program.atoms()[id.index()].r#type().into_owned()))
                .collect::<Vec<_>>();
            builder.add_instruction_unchecked(
                Instruction::new(
                    instruction.operation().clone(),
                    inputs,
                    outputs.clone(),
                    instruction.regions().to_vec(),
                )
                .with_provenance(instruction.provenance().clone()),
            );

            for (source_output, rebuilt_output) in instruction.outputs().iter().copied().zip(outputs) {
                let mapped = mapped_atoms
                    .get_mut(source_output.index())
                    .ok_or(ProgramError::UnboundAtomId { id: source_output })?;
                *mapped = Some(rebuilt_output);
            }
        }

        // Program outputs may be original inputs, instruction outputs, or captured constants,
        // and so they are resolved through the same atom mapping as instruction inputs.
        let output_ids = map_atoms(
            self.program.atoms(),
            mapped_atoms.as_slice(),
            capture_inputs.as_slice(),
            self.program.output_ids(),
        )?;

        // The lifted program is flat. Its input and output boundaries are placeholder vectors sized to the
        // `[captures..., public inputs...]` argument convention and the original outputs, respectively.
        builder.build::<Vec<V>, Vec<V>>(
            output_ids,
            vec![Placeholder; self.captures.len() + self.program.input_ids().len()],
            vec![Placeholder; self.program.output_ids().len()],
        )
    }
}

impl<C: Value, V: CaptureConstant<Type = C::Type>, O: Clone, Input: Parameterized<V>, Output: Parameterized<V>> Clone
    for ClosedProgram<C, V, O, Input, Output>
{
    #[inline]
    fn clone(&self) -> Self {
        Self { program: self.program.clone(), captures: self.captures.clone() }
    }
}

impl<C: Value, V: CaptureConstant<Type = C::Type>, O, Input: Parameterized<V>, Output: Parameterized<V>> Debug
    for ClosedProgram<C, V, O, Input, Output>
{
    #[inline]
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("ClosedProgram")
            .field("captures", &self.captures.len())
            .finish_non_exhaustive()
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use indoc::indoc;
    use pretty_assertions::assert_eq;

    use crate::arrays::{
        Array, ArrayBatchingPolicy, ArrayIrBatchingPolicy, ArrayIrOperation, ArrayIrType, ArrayIrValue, ArrayOperation,
        ArrayType, DataType, Dimension, DimensionBounds, DimensionType, DimensionValue, DimensionVariable, LogicalMesh,
        MeshAxis, MeshAxisType, Shape,
    };
    use crate::axes::MeshContext;
    use crate::batching::BatchAxis;
    use crate::contexts::StagingContext;
    use crate::interpretation::InterpretableOperation;
    use crate::operations::{
        AddOperation, CompareOperation, ComparisonDirection, DimensionSizeOperation, WhileOperation,
    };
    use crate::parameters::Placeholder;
    use crate::programs::{
        EmptyRegionDriver, MaybeZero, ProgramBuilder, ProgramError, ReferenceType, RegionId, RegionSlot,
        TypeIdentityRenaming, TypedProgram, ValueDirectDispatch, ValueProjection,
    };
    use crate::tests::{TestArrayContext, TestArrayTracingContext, TestRegionOperation};
    use crate::tracing::{NestedTracingContext, Tracer, TracingContext, TracingScope};

    use super::*;

    /// Trace whose imported runtime arrays are retained as capture references.
    type ImportTrace = TracingContext<CaptureReference<ArrayType>, ArrayOperation<CaptureReference<ArrayType>>, Array>;

    /// Eager source domain of heterogeneous runtime values imported through projected contexts.
    type ImportArrayIrContext = EagerContext<ArrayIrValue<Array>, ArrayIrOperation<Array>>;

    /// Heterogeneous trace whose projected imports share one capture table.
    type ImportArrayIrTrace = TracingContext<
        CaptureReference<ArrayIrType>,
        ArrayIrOperation<CaptureReference<ArrayType>>,
        ArrayIrValue<Array>,
    >;

    /// Finalizes imported outputs and validates their references against the owning trace's capture table.
    fn finish_imports(
        context: &ImportTrace,
        outputs: Vec<Tracer<ImportTrace>>,
    ) -> ClosedProgram<
        Array,
        CaptureReference<ArrayType>,
        ArrayOperation<CaptureReference<ArrayType>>,
        Vec<CaptureReference<ArrayType>>,
        Vec<CaptureReference<ArrayType>>,
    > {
        let output_atoms = outputs.iter().map(Tracer::atom_id).collect::<Result<Vec<_>, _>>().unwrap();
        let program = context
            .builder()
            .borrow()
            .clone()
            .build(output_atoms, Vec::<Placeholder>::new(), vec![Placeholder; outputs.len()])
            .unwrap();
        ClosedProgram::new(program, context.captures().borrow().clone()).unwrap()
    }

    #[test]
    fn test_capture_reference_identity_renaming_preserves_capture_index() {
        let bounds = DimensionBounds::non_negative(Some(16)).unwrap();
        let source = DimensionVariable::new("source", bounds);
        let target = DimensionVariable::new("target", bounds);
        let capture = CaptureReference::new(
            3,
            ArrayType::new(DataType::F32, Shape::new(vec![Dimension::Dynamic(source.clone())])),
        );
        let mut renaming = TypeIdentityRenaming::new();
        renaming.insert(source, target.clone()).unwrap();

        let renamed = capture.rename_type_identities(&renaming).unwrap();
        assert_eq!(renamed.index(), 3);
        assert_eq!(
            renamed.r#type().as_ref(),
            &ArrayType::new(DataType::F32, Shape::new(vec![Dimension::Dynamic(target)])),
        );
    }

    #[test]
    fn test_capture_placement_context() {
        assert_eq!(TestArrayContext::new().capture_placement(), CapturePlacement::Preserve);
        assert_eq!(TestArrayTracingContext::new().capture_placement(), CapturePlacement::Preserve);
        assert_eq!(NestedTracingContext::new(TestArrayContext::new()).capture_placement(), CapturePlacement::Preserve);

        // The capture placement is seeded independently of the meshes, every wrapper context forwards it, a nested
        // trace inherits it unless its scope selects `FollowCall`, a scope captured from a context carries it, so that
        // a body traced in that scope (e.g., the body of a `rematerialize` call) sees it, and mesh retypings leave it.
        let mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Explicit).unwrap()]).unwrap();
        let retyped = mesh.with_axis_types(["x"], MeshAxisType::Auto).unwrap();
        let follow_call = CapturePlacement::FollowCall;
        let (_, program) = TestArrayTracingContext::trace_with_context_in_scope(
            |context, ()| {
                assert_eq!(context.default_mesh(), None);
                assert_eq!(context.capture_placement(), follow_call);
                assert_eq!(ProjectedContext::<_, ArrayType>::new(context.clone()).capture_placement(), follow_call);
                assert_eq!(PartialEvaluationContext::new(context.clone()).capture_placement(), follow_call);
                assert_eq!(BatchingContext::new(context.clone(), 3).capture_placement(), follow_call);
                assert_eq!(DifferentiationContext::fused(context.clone()).capture_placement(), follow_call);
                let primal = PartialEvaluationContext::new(context.clone());
                assert_eq!(DifferentiationContext::partitioned(primal).capture_placement(), follow_call);
                assert_eq!(NestedTracingContext::new(context.clone()).capture_placement(), follow_call);
                assert_eq!(TracingScope::from_context(context).capture_placement(), follow_call);
                let (_, nested) = NestedTracingContext::trace_in_scope(
                    context.clone(),
                    |inputs: Vec<Tracer<_>>| {
                        assert_eq!(inputs[0].context().capture_placement(), follow_call);
                        Ok(inputs)
                    },
                    vec![ArrayType::scalar(DataType::F64)],
                    TracingScope::default(),
                )
                .unwrap();
                assert_eq!(nested.to_string(), "lambda %0:f64[] .\nin (%0)");
                let (_, root) = TestArrayTracingContext::trace_with_context_in_scope(
                    |body, ()| {
                        assert_eq!(body.capture_placement(), follow_call);
                        Ok(())
                    },
                    (),
                    TracingScope::from_context(context),
                )
                .unwrap();
                assert_eq!(root.to_string(), "lambda  .\nin ()");
                context.with_retyped_mesh(&mesh, &retyped, || {
                    assert_eq!(context.capture_placement(), follow_call);
                });
                Ok(())
            },
            (),
            TracingScope::default().with_capture_placement(follow_call),
        )
        .unwrap();
        assert_eq!(program.to_string(), "lambda  .\nin ()");

        // A nested trace whose scope selects `FollowCall` reports it inside a parent that preserves capture types.
        let (_, program) = TestArrayTracingContext::trace_with_context_in_scope(
            |context, ()| {
                assert_eq!(context.capture_placement(), CapturePlacement::Preserve);
                let (_, nested) = NestedTracingContext::trace_in_scope(
                    context.clone(),
                    |inputs: Vec<Tracer<_>>| {
                        assert_eq!(inputs[0].context().capture_placement(), follow_call);
                        Ok(inputs)
                    },
                    vec![ArrayType::scalar(DataType::F64)],
                    TracingScope::default().with_capture_placement(follow_call),
                )
                .unwrap();
                assert_eq!(nested.to_string(), "lambda %0:f64[] .\nin (%0)");
                Ok(())
            },
            (),
            TracingScope::default(),
        )
        .unwrap();
        assert_eq!(program.to_string(), "lambda  .\nin ()");
    }

    #[test]
    fn test_capture_reference_projection_preserves_capture_index() {
        let array_type = ArrayType::scalar(DataType::F32);
        let capture = CaptureReference::new(3, ArrayIrType::Array(array_type.clone()));
        let projected = <CaptureReference<ArrayIrType> as ValueProjection<ArrayType>>::projected(&capture).unwrap();
        assert_eq!(projected.value().index(), 3);
        assert_eq!(projected.r#type().as_ref(), &array_type);

        let projected = <CaptureReference<ArrayIrType> as ValueProjection<ArrayType>>::into_projected(capture).unwrap();
        assert_eq!(projected.index(), 3);
        assert_eq!(projected.r#type().as_ref(), &array_type);
        let lifted = <CaptureReference<ArrayIrType> as ValueProjection<ArrayType>>::from_projected(projected);
        assert_eq!(lifted.index(), 3);
        assert_eq!(lifted.r#type().as_ref(), &ArrayIrType::Array(array_type));

        assert_eq!(
            <CaptureReference<ArrayIrType> as ValueProjection<DimensionType>>::projected(&lifted),
            Err(TypeError::invalid("expected dimension type but got array type")),
        );

        let reference_type = ReferenceType::new(ArrayType::scalar(DataType::F32));
        let capture = CaptureReference::new(5, ArrayIrType::Reference(reference_type.clone()));
        let projected =
            <CaptureReference<ArrayIrType> as ValueProjection<ReferenceType<ArrayType>>>::projected(&capture).unwrap();
        assert_eq!(projected.value().index(), 5);
        assert_eq!(projected.r#type().as_ref(), &reference_type);
        let projected =
            <CaptureReference<ArrayIrType> as ValueProjection<ReferenceType<ArrayType>>>::into_projected(capture)
                .unwrap();
        assert_eq!(projected.index(), 5);
        assert_eq!(projected.r#type().as_ref(), &reference_type);
        let lifted =
            <CaptureReference<ArrayIrType> as ValueProjection<ReferenceType<ArrayType>>>::from_projected(projected);
        assert_eq!(lifted.index(), 5);
        assert_eq!(lifted.r#type().as_ref(), &ArrayIrType::Reference(reference_type));
    }

    #[test]
    fn test_capture_reference_projection_preserves_homogeneous_type() {
        let array_type = ArrayType::new_static(DataType::F32, [2]);
        let capture = CaptureReference::new(3, array_type.clone());
        let borrowed = <CaptureReference<ArrayType> as ValueProjection<ArrayType>>::projected(&capture).unwrap();
        assert!(std::ptr::eq(*borrowed.value(), &capture));
        assert_eq!(borrowed.r#type().as_ref(), &array_type);

        let projected =
            <CaptureReference<ArrayType> as ValueProjection<ArrayType>>::into_projected(capture.clone()).unwrap();
        assert_eq!(projected.index(), 3);
        assert_eq!(projected.r#type().as_ref(), &array_type);
        assert_eq!(<CaptureReference<ArrayType> as ValueProjection<ArrayType>>::from_projected(projected), capture,);
    }

    #[test]
    fn test_projected_context_capture_delegates_to_parent_capture_table() {
        /// Checks forwarding with only its public bounds.
        fn capture_projected<T: Type, C: CapturingContext + ContextProjection<T>>(
            context: &ProjectedContext<C, T>,
            value: <C::Capture as ValueProjection<T>>::Projected,
        ) -> Result<<C::Constant as ValueProjection<T>>::Projected, ProgramError>
        where
            C::Capture: ValueProjection<T, Projected: Value<Type = T>>,
        {
            context.capture(value)
        }

        let parent =
            TracingContext::<CaptureReference<ArrayIrType>, ArrayIrOperation<Array>, ArrayIrValue<Array>>::new();
        let array_context = ProjectedContext::<_, ArrayType>::new(parent.clone());
        let array = Array::scalar(3f32).unwrap();
        let array_reference = capture_projected(&array_context, array.clone()).unwrap();
        assert_eq!(array_reference.index(), 0);
        assert_eq!(array_reference.r#type(), array.r#type());
        let dimension_context = ProjectedContext::<_, DimensionType>::new(parent.clone());
        let dimension = DimensionValue::constant(7).unwrap();
        let dimension_reference = capture_projected(&dimension_context, dimension.clone()).unwrap();
        assert_eq!(dimension_reference.index(), 1);
        assert_eq!(dimension_reference.r#type().as_ref(), dimension.r#type().as_ref());
        assert_eq!(
            parent.captures().borrow().as_slice(),
            &[ArrayIrValue::Array(array), ArrayIrValue::Dimension(dimension),],
        );
    }

    #[test]
    fn test_importing_context_import() {
        let eager = TestArrayContext::new();
        let array = Array::scalar(u64::MAX).unwrap();
        assert_eq!(ImportingContext::<TestArrayContext, SameContext>::import(&eager, array.clone()), Ok(array));

        let (_, program) = TestArrayTracingContext::trace(
            |input| {
                let imported =
                    ImportingContext::<TestArrayTracingContext, SameContext>::import(input.context(), input.clone())?;
                assert_eq!(imported.atom_id(), input.atom_id());
                Ok(imported)
            },
            ArrayType::scalar(DataType::F32),
        )
        .unwrap();
        assert_eq!(
            program.to_string(),
            indoc! {"
                lambda %0:f32[] .
                in (%0)"
            },
        );
    }

    #[test]
    fn test_importing_context_import_same_context_preserves_tangent() {
        let context = DifferentiationContext::<TestArrayContext>::fused(TestArrayContext::new());
        let dual =
            DifferentiationDual::new(Array::scalar(3f32).unwrap(), MaybeZero::Value(Array::scalar(5f32).unwrap()))
                .unwrap();
        let value = DifferentiationTracer::new(dual, context.clone());
        let imported = ImportingContext::<_, SameContext>::import(&context, value).unwrap();
        assert_eq!(imported.primal(), &Array::scalar(3f32).unwrap());
        assert_eq!(imported.tangent(), &MaybeZero::Value(Array::scalar(5f32).unwrap()));
    }

    #[test]
    fn test_importing_context_import_projected_context() {
        let parent = ImportArrayIrContext::new();
        let context = ProjectedContext::<_, ArrayType>::new(parent);
        let array = Array::scalar(u64::MAX).unwrap();
        assert_eq!(
            ImportingContext::<ImportArrayIrContext, _>::import(&context, ArrayIrValue::Array(array.clone())),
            Ok(array),
        );

        let context = ProjectedContext::<_, DimensionType>::new(parent);
        let dimension = DimensionValue::constant(7).unwrap();
        assert_eq!(
            ImportingContext::<ImportArrayIrContext, _>::import(&context, ArrayIrValue::Dimension(dimension.clone())),
            Ok(dimension),
        );
    }

    #[test]
    fn test_importing_context_import_projected_context_wrong_member() {
        let context = ProjectedContext::<_, ArrayType>::new(ImportArrayIrContext::new());
        assert_eq!(
            ImportingContext::<ImportArrayIrContext, _>::import(
                &context,
                ArrayIrValue::Dimension(DimensionValue::constant(7).unwrap()),
            ),
            Err(TypeError::invalid("expected array type but got dimension type").into()),
        );
    }

    #[test]
    fn test_importing_context_import_projected_context_preserves_identity() {
        let (_, program) = ImportArrayIrTrace::trace(
            |input| {
                let context = ProjectedContext::<_, ArrayType>::new(input.domain());
                let imported = ImportingContext::<ImportArrayIrTrace, _>::import(&context, input.clone())?;
                assert_eq!(imported.value().atom_id(), input.atom_id());

                // Importing an already projected value still infers the unique same-context route.
                let imported =
                    ImportingContext::<ProjectedContext<ImportArrayIrTrace, ArrayType>, _>::import(&context, imported)?;
                assert_eq!(imported.value().atom_id(), input.atom_id());
                Ok(imported.into_value())
            },
            ArrayIrType::Array(ArrayType::scalar(DataType::F32)),
        )
        .unwrap();
        assert_eq!(
            program.to_string(),
            indoc! {"
                lambda %0:f32[] .
                in (%0)"
            },
        );
    }

    #[test]
    fn test_importing_context_import_projected_context_capture_table() {
        let parent = ImportArrayIrTrace::new();
        let arrays = ProjectedContext::<_, ArrayType>::new(parent.clone());
        let dimensions = ProjectedContext::<_, DimensionType>::new(parent.clone());
        let array = ArrayIrValue::Array(Array::scalar(3f32).unwrap());
        let dimension = ArrayIrValue::Dimension(DimensionValue::constant(7).unwrap());
        let imported_array = ImportingContext::<ImportArrayIrContext, _>::import(&arrays, array.clone()).unwrap();
        let imported_dimension =
            ImportingContext::<ImportArrayIrContext, _>::import(&dimensions, dimension.clone()).unwrap();
        assert_eq!(imported_array.r#type().as_ref(), &ArrayType::scalar(DataType::F32));
        assert_eq!(imported_dimension.r#type().as_ref(), &DimensionType::from(Dimension::Static(7)));
        let program = parent
            .builder()
            .borrow()
            .clone()
            .build::<Vec<CaptureReference<ArrayIrType>>, Vec<CaptureReference<ArrayIrType>>>(
                vec![
                    imported_array.into_value().atom_id().unwrap(),
                    imported_dimension.into_value().atom_id().unwrap(),
                ],
                Vec::new(),
                vec![Placeholder; 2],
            )
            .unwrap();
        let closed = ClosedProgram::new(program, parent.captures().borrow().clone()).unwrap();
        assert_eq!(closed.captures(), &[array, dimension]);
        assert_eq!(
            closed.program().to_string(),
            indoc! {"
                lambda  .
                let %0:f32[] = const capture#0:f32[]
                    %1:dimension<7> = const capture#1:dimension<7>
                in (%0, %1)"
            },
        );
    }

    #[test]
    fn test_importing_context_import_projected_context_preserves_live_tangent() {
        let parent = DifferentiationContext::fused(ImportArrayIrContext::new());
        let primal = ArrayIrValue::Array(Array::scalar(3f32).unwrap());
        let tangent = ArrayIrValue::Array(Array::scalar(5f32).unwrap());
        let value = DifferentiationTracer::new(
            DifferentiationDual::new(primal.clone(), MaybeZero::Value(tangent.clone())).unwrap(),
            parent.clone(),
        );
        let context = ProjectedContext::<_, ArrayType>::new(parent);
        let imported =
            ImportingContext::<DifferentiationContext<ImportArrayIrContext>, _>::import(&context, value).unwrap();
        let imported = imported.into_value();
        assert_eq!(imported.primal(), &primal);
        assert_eq!(imported.tangent(), &MaybeZero::Value(tangent));
    }

    #[test]
    fn test_importing_context_import_projected_context_composed_parent_routes() {
        let partial = PartialEvaluationContext::new(ImportArrayIrContext::new());
        let extent = PartialTracer::new(
            partial.clone(),
            PartialEvaluationValue::known(ArrayIrValue::Dimension(DimensionValue::constant(2).unwrap())),
        );
        let batch = BatchingContext::<_, ArrayIrBatchingPolicy>::new(partial, extent);
        let context = ProjectedContext::<_, ArrayType>::new(DifferentiationContext::fused(batch));
        let array = ArrayIrValue::Array(Array::scalar(3f32).unwrap());
        let imported = ImportingContext::<ImportArrayIrContext, _>::import(&context, array.clone()).unwrap();
        let imported = imported.into_value();
        assert_eq!(imported.r#type().as_ref(), &ArrayIrType::Array(ArrayType::scalar(DataType::F32)));
        assert_eq!(imported.tangent(), &MaybeZero::Zero(ArrayIrType::Array(ArrayType::scalar(DataType::F32))));
        assert_eq!(imported.primal().batch().batch_axis(), BatchAxis::replicated());
        assert_eq!(imported.primal().batch().value().value().unwrap().as_known(), Some(&array));
    }

    #[test]
    fn test_importing_context_import_tracing_context() {
        let context = ImportTrace::new();
        let array = Array::scalar(3f32).unwrap();
        let integer = Array::scalar(u64::MAX).unwrap();
        let first = ImportingContext::<TestArrayContext, _>::import(&context, array.clone()).unwrap();
        let second = ImportingContext::<TestArrayContext, _>::import(&context, integer.clone()).unwrap();
        assert_eq!(first.r#type().as_ref(), &ArrayType::scalar(DataType::F32));
        assert_eq!(second.r#type().as_ref(), &ArrayType::scalar(DataType::U64));
        let program = finish_imports(&context, vec![first, second]);
        assert_eq!(program.captures(), &[array, integer]);
        assert_eq!(
            program.program().to_string(),
            indoc! {"
                lambda  .
                let %0:f32[] = const capture#0:f32[]
                    %1:u64[] = const capture#1:u64[]
                in (%0, %1)"
            },
        );
    }

    #[test]
    fn test_importing_context_import_nested_tracing_context() {
        let context = ImportTrace::new();
        let first_array = Array::scalar(3f32).unwrap();
        let second_array = Array::scalar(7f32).unwrap();
        let first = ImportingContext::<TestArrayContext, _>::import(&context, first_array.clone()).unwrap();
        let (_, nested) = NestedTracingContext::trace(
            context.clone(),
            |inputs: Vec<Tracer<_>>| {
                let imported =
                    ImportingContext::<TestArrayContext, _>::import(inputs[0].context(), second_array.clone())?;
                Ok(vec![imported])
            },
            vec![ArrayType::scalar(DataType::F32)],
        )
        .unwrap();
        assert_eq!(context.captures().borrow().as_slice(), &[first_array.clone(), second_array.clone()]);
        let nested = ClosedProgram::new(nested, context.captures().borrow().clone()).unwrap();
        assert_eq!(
            nested.program().to_string(),
            indoc! {"
                lambda %0:f32[] .
                let %1:f32[] = const capture#1:f32[]
                in (%1)"
            },
        );
        let program = finish_imports(&context, vec![first]);
        assert_eq!(program.captures(), &[first_array, second_array]);
        assert_eq!(
            program.program().to_string(),
            indoc! {"
                lambda  .
                let %0:f32[] = const capture#0:f32[]
                in (%0)"
            },
        );
    }

    #[test]
    fn test_importing_context_import_partial_evaluation_context() {
        let root = ImportTrace::new();
        let context = PartialEvaluationContext::new(root.clone());
        let array = Array::scalar(3f32).unwrap();
        let imported = ImportingContext::<TestArrayContext, _>::import(&context, array.clone()).unwrap();
        assert_eq!(imported.r#type().as_ref(), &ArrayType::scalar(DataType::F32));
        let known = imported.value().unwrap().as_known().unwrap().clone();
        let program = finish_imports(&root, vec![known]);
        assert_eq!(program.captures(), &[array]);
        assert_eq!(
            program.program().to_string(),
            indoc! {"
                lambda  .
                let %0:f32[] = const capture#0:f32[]
                in (%0)"
            },
        );
    }

    #[test]
    fn test_importing_context_import_batching_context() {
        let root = ImportTrace::new();
        let context = BatchingContext::<ImportTrace, ArrayBatchingPolicy>::new(root.clone(), 2);
        let array = Array::scalar(3f32).unwrap();
        let imported = ImportingContext::<TestArrayContext, _>::import(&context, array.clone()).unwrap();
        assert_eq!(imported.r#type().as_ref(), &ArrayType::scalar(DataType::F32));
        assert_eq!(imported.batch().batch_axis(), BatchAxis::replicated());
        let program = finish_imports(&root, vec![imported.batch().value().clone()]);
        assert_eq!(program.captures(), &[array]);
        assert_eq!(
            program.program().to_string(),
            indoc! {"
                lambda  .
                let %0:f32[] = const capture#0:f32[]
                in (%0)"
            },
        );
    }

    #[test]
    fn test_importing_context_import_differentiation_context() {
        let root = ImportTrace::new();
        let context = DifferentiationContext::<ImportTrace>::fused(root.clone());
        let array = Array::scalar(3f32).unwrap();
        let imported = ImportingContext::<TestArrayContext, _>::import(&context, array.clone()).unwrap();
        assert!(matches!(
            imported.tangent(),
            MaybeZero::Zero(tangent_type) if tangent_type == &ArrayType::scalar(DataType::F32),
        ));
        let program = finish_imports(&root, vec![imported.primal().clone()]);
        assert_eq!(program.captures(), &[array]);
        assert_eq!(
            program.program().to_string(),
            indoc! {"
                lambda  .
                let %0:f32[] = const capture#0:f32[]
                in (%0)"
            },
        );
    }

    #[test]
    fn test_importing_context_import_composed_parent_routes() {
        let root = ImportTrace::new();
        let partial = PartialEvaluationContext::new(root.clone());
        let batch = BatchingContext::<_, ArrayBatchingPolicy>::new(partial, 2);
        let context = DifferentiationContext::fused(batch);
        let array = Array::scalar(3f32).unwrap();
        let imported = ImportingContext::<TestArrayContext, _>::import(&context, array.clone()).unwrap();
        assert!(matches!(
            imported.tangent(),
            MaybeZero::Zero(tangent_type) if tangent_type == &ArrayType::scalar(DataType::F32),
        ));
        assert_eq!(imported.primal().batch().batch_axis(), BatchAxis::replicated());
        let known = imported.primal().batch().value().value().unwrap().as_known().unwrap().clone();
        let program = finish_imports(&root, vec![known]);
        assert_eq!(program.captures(), &[array]);
        assert_eq!(
            program.program().to_string(),
            indoc! {"
                lambda  .
                let %0:f32[] = const capture#0:f32[]
                in (%0)"
            },
        );
    }

    #[test]
    fn test_importing_context_import_rejects_discarded_capture_table() {
        let result = ImportTrace::trace_with_context_and_named_axes(
            |context, ()| ImportingContext::<TestArrayContext, _>::import(context, Array::scalar(3f32).unwrap()),
            (),
            Vec::new(),
        );
        assert!(matches!(result, Err(ProgramError::DiscardedCaptures { count: 1 })));
    }

    #[test]
    fn test_closed_program_without_unused_captures() {
        // Construction rejects references to missing captures.
        let mut builder = ProgramBuilder::<CaptureReference<ArrayType>, ArrayOperation<Array>>::new();
        let capture = builder.add_constant(CaptureReference::new(1, ArrayType::scalar(DataType::F64)));
        let program = builder
            .build::<Vec<CaptureReference<ArrayType>>, Vec<CaptureReference<ArrayType>>>(
                vec![capture],
                Vec::<Placeholder>::new(),
                vec![Placeholder],
            )
            .unwrap();
        assert!(matches!(
            ClosedProgram::new(program, vec![Array::scalar(3.0).unwrap()]),
            Err(ProgramError::MalformedProgram(message))
                if message == "captured constant atom %0 references missing capture #1",
        ));

        // Construction rejects references whose declared type differs from their capture's runtime type.
        let mut builder = ProgramBuilder::<CaptureReference<ArrayType>, ArrayOperation<Array>>::new();
        let capture = builder.add_constant(CaptureReference::new(0, ArrayType::scalar(DataType::I64)));
        let program = builder
            .build::<Vec<CaptureReference<ArrayType>>, Vec<CaptureReference<ArrayType>>>(
                vec![capture],
                Vec::<Placeholder>::new(),
                vec![Placeholder],
            )
            .unwrap();
        assert!(matches!(
            ClosedProgram::new(program, vec![Array::scalar(3.0).unwrap()]),
            Err(ProgramError::MalformedProgram(message))
                if message
                    == "captured constant atom %0 references capture #0 with type f64[], but the atom has type i64[]",
        ));

        // Pruning drops the dead capture #0 and re-indexes the surviving capture #1 into a contiguous table
        // while preserving the program structure.
        let mut builder = ProgramBuilder::<CaptureReference<ArrayType>, ArrayOperation<Array>>::new();
        let input = builder.add_input(ArrayType::scalar(DataType::F64));
        let capture = builder.add_constant(CaptureReference::new(1, ArrayType::scalar(DataType::F64)));
        let output = builder.add_instruction(AddOperation::new(), Vec::new(), vec![input, capture], None).unwrap()[0];
        let program = builder
            .build::<Vec<CaptureReference<ArrayType>>, Vec<CaptureReference<ArrayType>>>(
                vec![output],
                vec![Placeholder],
                vec![Placeholder],
            )
            .unwrap();
        let program =
            ClosedProgram::new(program, vec![Array::scalar(3.0).unwrap(), Array::scalar(99.0).unwrap()]).unwrap();
        let pruned = program.without_unused_captures().unwrap();
        assert_eq!(pruned.captures(), &[Array::scalar(99.0).unwrap()]);
        let capture_indices = pruned
            .program()
            .atoms()
            .iter()
            .filter_map(|atom| atom.as_constant().map(CaptureReference::index))
            .collect::<Vec<_>>();
        assert_eq!(capture_indices, vec![0]);
        assert_eq!(
            pruned.program().to_string(),
            indoc! {"
                        lambda %0:f64[] .
                        let %1:f64[] = const capture#0:f64[]
                            %2:f64[] = add %0 %1
                        in (%2)
                    "}
            .trim_end(),
        );

        // Pruning a program whose captures are all referenced is an identity transformation.
        let repruned = pruned.clone().without_unused_captures().unwrap();
        assert_eq!(repruned.captures(), pruned.captures());
        assert_eq!(repruned.program().to_string(), pruned.program().to_string());

        // The pruned program interprets equivalently through the re-indexed capture table.
        let output = pruned
            .program()
            .interpret_with(
                vec![Array::scalar(2.0).unwrap()],
                |_, reference| Ok::<_, ProgramError>(pruned.captures()[reference.index()].clone()),
                |instruction, inputs| {
                    instruction.operation().interpret(&TestArrayContext::new(), &EmptyRegionDriver, inputs)
                },
            )
            .unwrap();
        assert_eq!(output, vec![Array::scalar(101.0).unwrap()]);
    }

    #[test]
    fn test_closed_program_without_unused_captures_invalidates_only_on_renumbering() {
        /// Array-captured program family this test prunes.
        type TestClosedProgram = ClosedProgram<
            Array,
            CaptureReference<ArrayType>,
            ArrayOperation<Array>,
            Vec<CaptureReference<ArrayType>>,
            Vec<CaptureReference<ArrayType>>,
        >;

        /// Builds `input + capture#<used_capture>` over a two-entry capture table.
        fn closed_program(used_capture: usize) -> TestClosedProgram {
            let mut builder = ProgramBuilder::<CaptureReference<ArrayType>, ArrayOperation<Array>>::new();
            let input = builder.add_input(ArrayType::scalar(DataType::F64));
            let capture = builder.add_constant(CaptureReference::new(used_capture, ArrayType::scalar(DataType::F64)));
            let output =
                builder.add_instruction(AddOperation::new(), Vec::new(), vec![input, capture], None).unwrap()[0];
            let program = builder
                .build::<Vec<CaptureReference<ArrayType>>, Vec<CaptureReference<ArrayType>>>(
                    vec![output],
                    vec![Placeholder],
                    vec![Placeholder],
                )
                .unwrap();
            ClosedProgram::new(program, vec![Array::scalar(3.0).unwrap(), Array::scalar(99.0).unwrap()]).unwrap()
        }

        // Dropping an unused trailing capture shifts no surviving capture, so no constant atom is rewritten and every
        // region keeps the transforms already derived from its contents.
        let closed = closed_program(0);
        let retained = closed.program().entry_region_ref().retained_identity_transform();
        let pruned = closed.without_unused_captures().unwrap();
        assert_eq!(pruned.captures(), &[Array::scalar(3.0).unwrap()]);
        let artifact = pruned.program().entry_region_ref().retained_identity_transform();
        assert!(Arc::ptr_eq(&artifact, &retained));

        // Dropping an unused leading capture renumbers the survivor, which changes what the rewritten constant atoms
        // denote and must therefore discard every transform retained for the region.
        let closed = closed_program(1);
        let retained = closed.program().entry_region_ref().retained_identity_transform();
        let pruned = closed.without_unused_captures().unwrap();
        assert_eq!(pruned.captures(), &[Array::scalar(99.0).unwrap()]);
        let artifact = pruned.program().entry_region_ref().retained_identity_transform();
        assert!(!Arc::ptr_eq(&artifact, &retained));
    }

    #[test]
    fn test_closed_program_without_unused_captures_invalidates_only_affected_regions() {
        // Capture #0 survives at index 0 and is referenced only by the first attached region, capture #1 is unused and
        // dropped, and capture #2 is referenced only by the second attached region and renumbers to #1. Only the
        // second sibling's contents therefore change, and the entry region inherits that through the attachment.
        let scalar_type = ArrayType::scalar(DataType::F64);
        let mut unchanged_builder = ProgramBuilder::<CaptureReference<ArrayType>, TestRegionOperation>::new();
        let unchanged_constant = unchanged_builder.add_constant(CaptureReference::new(0, scalar_type.clone()));
        let unchanged_program = unchanged_builder
            .build::<Vec<CaptureReference<ArrayType>>, Vec<CaptureReference<ArrayType>>>(
                vec![unchanged_constant],
                Vec::<Placeholder>::new(),
                vec![Placeholder],
            )
            .unwrap();
        let mut renumbered_builder = ProgramBuilder::<CaptureReference<ArrayType>, TestRegionOperation>::new();
        let renumbered_constant = renumbered_builder.add_constant(CaptureReference::new(2, scalar_type.clone()));
        let renumbered_program = renumbered_builder
            .build::<Vec<CaptureReference<ArrayType>>, Vec<CaptureReference<ArrayType>>>(
                vec![renumbered_constant],
                Vec::<Placeholder>::new(),
                vec![Placeholder],
            )
            .unwrap();
        let mut builder = ProgramBuilder::<CaptureReference<ArrayType>, TestRegionOperation>::new();
        let unchanged_region = builder.import_region(unchanged_program.entry_region_ref());
        let renumbered_region = builder.import_region(renumbered_program.entry_region_ref());
        let input = builder.add_input(scalar_type);
        let output = builder
            .add_instruction(
                TestRegionOperation::WithRegions(
                    const { &[RegionSlot::computation("first"), RegionSlot::computation("second")] },
                ),
                vec![unchanged_region, renumbered_region],
                vec![input],
                None,
            )
            .unwrap()[0];
        let program = builder
            .build::<Vec<CaptureReference<ArrayType>>, Vec<CaptureReference<ArrayType>>>(
                vec![output],
                vec![Placeholder],
                vec![Placeholder],
            )
            .unwrap();
        let closed = ClosedProgram::new(
            program,
            vec![Array::scalar(1.0).unwrap(), Array::scalar(2.0).unwrap(), Array::scalar(3.0).unwrap()],
        )
        .unwrap();
        let unchanged_retained = closed.program().region_ref(RegionId::new(0)).unwrap().retained_identity_transform();
        let renumbered_retained = closed.program().region_ref(RegionId::new(1)).unwrap().retained_identity_transform();
        let entry_retained = closed.program().entry_region_ref().retained_identity_transform();

        // The untouched sibling keeps both its reference and its retained transform, while the rewritten sibling and
        // the entry region that attaches it discard theirs.
        let pruned = closed.without_unused_captures().unwrap();
        assert_eq!(pruned.captures(), &[Array::scalar(1.0).unwrap(), Array::scalar(3.0).unwrap()]);
        assert_eq!(pruned.program().regions()[0].atoms()[0].as_constant().map(CaptureReference::index), Some(0));
        assert_eq!(pruned.program().regions()[1].atoms()[0].as_constant().map(CaptureReference::index), Some(1));
        let unchanged = pruned.program().region_ref(RegionId::new(0)).unwrap().retained_identity_transform();
        let renumbered = pruned.program().region_ref(RegionId::new(1)).unwrap().retained_identity_transform();
        let entry = pruned.program().entry_region_ref().retained_identity_transform();
        assert!(Arc::ptr_eq(&unchanged, &unchanged_retained));
        assert!(!Arc::ptr_eq(&renumbered, &renumbered_retained));
        assert!(!Arc::ptr_eq(&entry, &entry_retained));
    }

    #[test]
    fn test_closed_program_without_unused_captures_with_attached_regions() {
        // Captures referenced only inside an attached region survive pruning, and reference indices rewrite in every
        // region. Capture #0 is unused (dropped), #1 is referenced only by the nested region (kept, becomes #0), and
        // #2 is referenced only by the entry region (kept, becomes #1).
        let mut builder = ProgramBuilder::<CaptureReference<ArrayType>, TestRegionOperation>::new();
        let mut region_builder = ProgramBuilder::<CaptureReference<ArrayType>, TestRegionOperation>::new();
        let nested_capture = region_builder.add_constant(CaptureReference::new(1, ArrayType::scalar(DataType::F64)));
        let region_program = region_builder
            .build::<Vec<CaptureReference<ArrayType>>, Vec<CaptureReference<ArrayType>>>(
                vec![nested_capture],
                Vec::<Placeholder>::new(),
                vec![Placeholder],
            )
            .unwrap();
        let sealed = builder.import_region(region_program.entry_region_ref());
        let entry_capture = builder.add_constant(CaptureReference::new(2, ArrayType::scalar(DataType::F64)));
        let output = builder
            .add_instruction(
                TestRegionOperation::WithRegions(const { &[RegionSlot::computation("body")] }),
                vec![sealed],
                vec![entry_capture],
                None,
            )
            .unwrap()[0];
        let program = builder
            .build::<Vec<CaptureReference<ArrayType>>, Vec<CaptureReference<ArrayType>>>(
                vec![output],
                Vec::<Placeholder>::new(),
                vec![Placeholder],
            )
            .unwrap();
        let program = ClosedProgram::new(
            program,
            vec![Array::scalar(1.0).unwrap(), Array::scalar(2.0).unwrap(), Array::scalar(3.0).unwrap()],
        )
        .unwrap();
        let pruned = program.without_unused_captures().unwrap();
        assert_eq!(pruned.captures(), &[Array::scalar(2.0).unwrap(), Array::scalar(3.0).unwrap()]);
        let nested_indices = pruned.program().regions()[0]
            .atoms()
            .iter()
            .filter_map(|atom| atom.as_constant().map(CaptureReference::index))
            .collect::<Vec<_>>();
        assert_eq!(nested_indices, vec![0]);
        let entry_indices = pruned
            .program()
            .atoms()
            .iter()
            .filter_map(|atom| atom.as_constant().map(CaptureReference::index))
            .collect::<Vec<_>>();
        assert_eq!(entry_indices, vec![1]);
    }

    #[test]
    fn test_closed_program_to_program_with_lifted_captures() {
        // The program computes `(input + capture#0) + capture#0` through one shared constant atom, and capture #1 is
        // never referenced, so the lift covers shared references and dead captures at once.
        let mut builder = ProgramBuilder::<CaptureReference<ArrayType>, ArrayOperation<Array>>::new();
        let input = builder.add_input(ArrayType::scalar(DataType::F64));
        let capture = builder.add_constant(CaptureReference::new(0, ArrayType::scalar(DataType::F64)));
        let sum = builder.add_instruction(AddOperation::new(), Vec::new(), vec![input, capture], None).unwrap()[0];
        let output = builder.add_instruction(AddOperation::new(), Vec::new(), vec![sum, capture], None).unwrap()[0];
        let program = builder
            .build::<Vec<CaptureReference<ArrayType>>, Vec<CaptureReference<ArrayType>>>(
                vec![output],
                vec![Placeholder],
                vec![Placeholder],
            )
            .unwrap();
        let program =
            ClosedProgram::new(program, vec![Array::scalar(3.0).unwrap(), Array::scalar(7.0).unwrap()]).unwrap();

        // Captures become leading inputs in capture-table order (one per capture, dead ones included), followed by
        // the original program input, and no captured-constant atoms remain. The shared constant atom maps to a
        // single capture input.
        let lifted = program.to_program_with_lifted_captures().unwrap();
        assert_eq!(lifted.input_ids().len(), 3);
        assert!(lifted.atoms().iter().all(|atom| !atom.is_constant()));
        assert_eq!(
            lifted.to_string(),
            indoc! {"
                        lambda %0:f64[], %1:f64[], %2:f64[] .
                        let %3:f64[] = add %2 %0
                            %4:f64[] = add %3 %0
                        in (%4)
                    "}
            .trim_end(),
        );

        // The closed program is unchanged: the lift is a derived view.
        assert_eq!(program.captures().len(), 2);
        assert_eq!(program.program().atoms().iter().filter(|atom| atom.is_constant()).count(), 1);

        // The lifted program interprets with arguments supplied in `[captures..., public inputs...]` order.
        let output = lifted
            .interpret_with::<Array, ProgramError, _, _>(
                vec![Array::scalar(3.0).unwrap(), Array::scalar(7.0).unwrap(), Array::scalar(2.0).unwrap()],
                |_, _| unreachable!("the lifted program contains no captured-constant atoms"),
                |instruction, inputs| {
                    instruction.operation().interpret(&TestArrayContext::new(), &EmptyRegionDriver, inputs)
                },
            )
            .unwrap();
        assert_eq!(output, vec![Array::scalar(8.0).unwrap()]);

        // Capture lifting is structural, including when fresh inference would allocate a new nominal dimension.
        // The size payload was constructed for a broad bound, so inferring it again against this static capture
        // would produce a different definition with the same exact extent.
        let declared = ArrayType::new(
            DataType::F64,
            Shape::new(vec![Dimension::Dynamic(DimensionVariable::new(
                "extent",
                DimensionBounds::non_negative(Some(8)).unwrap(),
            ))]),
        );
        let captured = Array::from_elements(ArrayType::new_static(DataType::F64, [3]), &[1_f64, 2., 3.]).unwrap();
        let mut builder = ProgramBuilder::<CaptureReference<ArrayIrType>, ArrayIrOperation<Array>>::new();
        let capture = builder.add_constant(CaptureReference::new(0, captured.r#type().into_owned().into()));
        let output = builder
            .add_instruction(DimensionSizeOperation::new(&declared, 0).unwrap(), Vec::new(), vec![capture], None)
            .unwrap()[0];
        let source = builder
            .build::<Vec<CaptureReference<ArrayIrType>>, Vec<CaptureReference<ArrayIrType>>>(
                vec![output],
                vec![],
                vec![Placeholder],
            )
            .unwrap();
        let source_types = source.output_types().into_owned();
        let closed = ClosedProgram::new(source, vec![ArrayIrValue::Array(captured)]).unwrap();
        let lifted = closed.to_program_with_lifted_captures().unwrap();
        assert_eq!(lifted.output_types(), source_types);
        assert_eq!(closed.program().output_types(), source_types);
    }

    #[test]
    fn test_closed_program_immediate_constants_bypass_the_capture_table() {
        /// Constant family that mixes capture references with immediate literals, mirroring how a backend extends
        /// its constant universe with payloads that carry their own host-sized data.
        #[derive(Clone, Debug, PartialEq)]
        enum TestConstant {
            /// Reference into the surrounding capture table.
            Captured(CaptureReference<ArrayType>),

            /// Immediate literal that carries its own data.
            Immediate(Array),
        }

        impl Parameter for TestConstant {}

        impl Display for TestConstant {
            fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                match self {
                    Self::Captured(value) => Display::fmt(value, formatter),
                    Self::Immediate(value) => Display::fmt(value, formatter),
                }
            }
        }

        impl Typed for TestConstant {
            type Type = ArrayType;

            fn r#type(&self) -> Cow<'_, ArrayType> {
                match self {
                    Self::Captured(value) => value.r#type(),
                    Self::Immediate(value) => value.r#type(),
                }
            }
        }

        impl Value for TestConstant {
            type Dispatch = ValueDirectDispatch;
            type Domain = EagerContext<Self>;

            fn domain(&self) -> EagerContext<Self> {
                EagerContext::new()
            }

            fn rename_type_identities(
                &self,
                renaming: &TypeIdentityRenaming<<ArrayType as Type>::Identity>,
            ) -> Result<Self, TypeError> {
                match self {
                    Self::Captured(value) => Ok(Self::Captured(value.rename_type_identities(renaming)?)),
                    Self::Immediate(value) => Ok(Self::Immediate(value.rename_type_identities(renaming)?)),
                }
            }

            fn capture_index(&self) -> Option<usize> {
                match self {
                    Self::Captured(value) => Some(value.index()),
                    Self::Immediate(_) => None,
                }
            }
        }

        impl From<CaptureReference<ArrayType>> for TestConstant {
            fn from(value: CaptureReference<ArrayType>) -> Self {
                Self::Captured(value)
            }
        }

        impl CaptureConstant for TestConstant {
            fn map_capture_index<F: FnOnce(usize) -> usize>(&self, map: F) -> Self {
                match self {
                    Self::Captured(value) => Self::Captured(value.map_capture_index(map)),
                    Self::Immediate(value) => Self::Immediate(value.clone()),
                }
            }
        }

        // The program computes `(input + capture#1) + immediate`, capture #0 is dead, and the immediate constant
        // carries its own literal instead of naming a capture slot.
        let scalar_type = ArrayType::scalar(DataType::F64);
        let mut builder = ProgramBuilder::<TestConstant, ArrayOperation<Array>>::new();
        let input = builder.add_input(scalar_type.clone());
        let capture = builder.add_constant(TestConstant::Captured(CaptureReference::new(1, scalar_type.clone())));
        let immediate = builder.add_constant(TestConstant::Immediate(Array::scalar(5.0).unwrap()));
        let sum = builder.add_instruction(AddOperation::new(), Vec::new(), vec![input, capture], None).unwrap()[0];
        let output = builder.add_instruction(AddOperation::new(), Vec::new(), vec![sum, immediate], None).unwrap()[0];
        let program = builder
            .build::<Vec<TestConstant>, Vec<TestConstant>>(vec![output], vec![Placeholder], vec![Placeholder])
            .unwrap();

        // Construction validates only the capture-referencing constant, so an immediate never has to name a slot.
        let closed =
            ClosedProgram::new(program, vec![Array::scalar(3.0).unwrap(), Array::scalar(7.0).unwrap()]).unwrap();

        // Dead-capture elimination renumbers the surviving reference and leaves the immediate untouched.
        let closed = closed.without_unused_captures().unwrap();
        assert_eq!(closed.captures(), &[Array::scalar(7.0).unwrap()]);
        let constants =
            closed.program().atoms().iter().filter_map(|atom| atom.as_constant()).cloned().collect::<Vec<_>>();
        assert_eq!(
            constants,
            vec![
                TestConstant::Captured(CaptureReference::new(0, scalar_type)),
                TestConstant::Immediate(Array::scalar(5.0).unwrap()),
            ],
        );

        // Lifting turns the capture reference into a leading argument while the immediate stays a constant atom, and
        // so the lifted program takes `[capture, input]` and still folds its own literal in.
        let lifted = closed.to_program_with_lifted_captures().unwrap();
        assert_eq!(lifted.input_ids().len(), 2);
        assert_eq!(
            lifted.to_string(),
            indoc! {"
                        lambda %0:f64[], %1:f64[] .
                        let %2:f64[] = const 5.0
                            %3:f64[] = add %1 %0
                            %4:f64[] = add %3 %2
                        in (%4)
                    "}
            .trim_end(),
        );
        let output = lifted
            .interpret_with::<Array, ProgramError, _, _>(
                vec![Array::scalar(7.0).unwrap(), Array::scalar(2.0).unwrap()],
                |_, constant| match constant {
                    TestConstant::Captured(_) => unreachable!("capture references are lifted into inputs"),
                    TestConstant::Immediate(value) => Ok(value.clone()),
                },
                |instruction, inputs| {
                    instruction.operation().interpret(&TestArrayContext::new(), &EmptyRegionDriver, inputs)
                },
            )
            .unwrap();
        assert_eq!(output, vec![Array::scalar(14.0).unwrap()]);
    }

    #[test]
    fn test_closed_program_to_program_with_lifted_captures_with_attached_regions() {
        // Lifting supports capture-free attached regions (imported verbatim ahead of the entry replay) and rejects
        // nested-region capture references until region boundaries can thread them.
        let mut builder = ProgramBuilder::<CaptureReference<ArrayType>, TestRegionOperation>::new();
        let mut region_builder = ProgramBuilder::<CaptureReference<ArrayType>, TestRegionOperation>::new();
        let region_input = region_builder.add_input(ArrayType::scalar(DataType::F64));
        let region_program = region_builder
            .build::<Vec<CaptureReference<ArrayType>>, Vec<CaptureReference<ArrayType>>>(
                vec![region_input],
                vec![Placeholder],
                vec![Placeholder],
            )
            .unwrap();
        let sealed = builder.import_region(region_program.entry_region_ref());
        let entry_capture = builder.add_constant(CaptureReference::new(0, ArrayType::scalar(DataType::F64)));
        let output = builder
            .add_instruction(
                TestRegionOperation::WithRegions(const { &[RegionSlot::computation("body")] }),
                vec![sealed],
                vec![entry_capture],
                None,
            )
            .unwrap()[0];
        let program = builder
            .build::<Vec<CaptureReference<ArrayType>>, Vec<CaptureReference<ArrayType>>>(
                vec![output],
                Vec::<Placeholder>::new(),
                vec![Placeholder],
            )
            .unwrap();
        let program = ClosedProgram::new(program, vec![Array::scalar(1.0).unwrap()]).unwrap();
        let lifted = program.to_program_with_lifted_captures().unwrap();
        assert_eq!(lifted.regions().len(), 2);
        assert_eq!(lifted.input_ids().len(), 1);
        assert_eq!(lifted.instructions()[0].regions(), &[RegionId::new(0)]);

        // A nested region that references a capture keeps that reference for backends that resolve nested constants
        // against the lifted capture prefix while lowering attached regions.
        let mut builder = ProgramBuilder::<CaptureReference<ArrayType>, TestRegionOperation>::new();
        let mut region_builder = ProgramBuilder::<CaptureReference<ArrayType>, TestRegionOperation>::new();
        let nested_capture = region_builder.add_constant(CaptureReference::new(0, ArrayType::scalar(DataType::F64)));
        let region_program = region_builder
            .build::<Vec<CaptureReference<ArrayType>>, Vec<CaptureReference<ArrayType>>>(
                vec![nested_capture],
                Vec::<Placeholder>::new(),
                vec![Placeholder],
            )
            .unwrap();
        let sealed = builder.import_region(region_program.entry_region_ref());
        let entry_input = builder.add_input(ArrayType::scalar(DataType::F64));
        let output = builder
            .add_instruction(
                TestRegionOperation::WithRegions(const { &[RegionSlot::computation("body")] }),
                vec![sealed],
                vec![entry_input],
                None,
            )
            .unwrap()[0];
        let program = builder
            .build::<Vec<CaptureReference<ArrayType>>, Vec<CaptureReference<ArrayType>>>(
                vec![output],
                vec![Placeholder],
                vec![Placeholder],
            )
            .unwrap();
        let program = ClosedProgram::new(program, vec![Array::scalar(1.0).unwrap()]).unwrap();
        let lifted = program.to_program_with_lifted_captures().unwrap();
        assert_eq!(lifted.input_ids().len(), 2);
        assert_eq!(lifted.instructions()[0].regions(), &[RegionId::new(0)]);
        assert_eq!(lifted.regions()[0].atoms()[0].as_constant().map(CaptureReference::index), Some(0));
    }

    #[test]
    fn test_capturing_context_nested_trace_preserves_nested_only_captures() {
        // A capture registered through a nested trace is referenced only by a constant inside an attached region.
        // Region-aware capture discovery must still keep it when pruning unused captures.
        let root =
            TracingContext::<CaptureReference<ArrayType>, ArrayOperation<CaptureReference<ArrayType>>, Array>::new();
        let state = root.input(ArrayType::scalar(DataType::F64));

        // The condition is set to `state < state` (always false) and it is traced as a nested payload program.
        let (_, condition) = NestedTracingContext::trace(
            root.clone(),
            |inputs: Vec<Tracer<_>>| {
                inputs[0].context().bind(
                    CompareOperation::new(ComparisonDirection::LessThan),
                    Vec::new(),
                    &[inputs[0].clone(), inputs[0].clone()],
                )
            },
            vec![ArrayType::scalar(DataType::F64)],
        )
        .unwrap();

        // The body is set to `state + capture#0`, with the capture registered through the *nested* trace,
        // and so its reference constant is staged only into the nested body program.
        let (_, body) = NestedTracingContext::trace(
            root.clone(),
            |inputs: Vec<Tracer<_>>| {
                let context = inputs[0].context().clone();
                let reference = context.capture(Array::scalar(3.0).unwrap())?;
                let captured = StagingContext::constant(&context, reference);
                context.bind(AddOperation::new(), Vec::new(), &[inputs[0].clone(), captured])
            },
            vec![ArrayType::scalar(DataType::F64)],
        )
        .unwrap();
        let operation = WhileOperation::new();
        let outputs = root
            .bind(ArrayOperation::While(operation), vec![condition, body], std::slice::from_ref(&state))
            .unwrap();

        // The top-level program holds no capture-reference atoms. The only reference lives in the while body.
        let output_ids = outputs.iter().map(Tracer::atom_id).collect::<Result<Vec<_>, _>>().unwrap();
        let builder = root.builder().borrow().clone();
        let captures = root.captures().borrow().clone();
        let program = builder
            .build::<Vec<CaptureReference<ArrayType>>, Vec<CaptureReference<ArrayType>>>(
                output_ids,
                vec![Placeholder],
                vec![Placeholder],
            )
            .unwrap();
        let closed = ClosedProgram::new(program, captures).unwrap();
        assert!(closed.program().atoms().iter().all(|atom| !atom.is_constant()));
        assert_eq!(closed.captures(), &[Array::scalar(3.0).unwrap()]);

        // The while body is an attached region, so capture-use discovery walks into it and pruning keeps the
        // nested-only capture.
        let pruned = closed.clone().without_unused_captures().unwrap();
        assert_eq!(pruned.captures(), &[Array::scalar(3.0).unwrap()]);
    }
}
