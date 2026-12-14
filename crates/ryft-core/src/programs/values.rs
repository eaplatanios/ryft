use std::borrow::Cow;
use std::fmt::{Debug, Display};
use std::hash::Hasher;

use ryft_macros::Parameter;

use crate::arrays::{ArrayBatch, ArrayIrBatch, ArrayIrType, ArrayType};
use crate::batching::{BatchingPolicy, BatchingTracer};
use crate::captures::CaptureReference;
use crate::contexts::{Context, Domain, ProjectedContext};
use crate::differentiation::{DifferentiationPolicy, DifferentiationTracer};
use crate::parameters::{Parameter, Parameterized, ParameterizedFamily};
use crate::partial::{PartialTracer, PartialValue};
use crate::programs::ProgramError;
use crate::programs::atoms::AtomId;
use crate::programs::identities::TypeIdentityRenaming;
use crate::programs::operations::OperationProjection;
use crate::programs::references::ReferenceId;
use crate::programs::regions::RegionId;
use crate::programs::types::{Type, TypeError, Typed};
use crate::tracing::Tracer;

/// Kind of a [`Value`]'s [`Dispatch`](Value::Dispatch) marker, which decides whether the blanket capability
/// implementations that bind operations through a value's [`Domain`](Value::Domain) apply to that value. The
/// trait is sealed, so [`ValueDomainDispatch`] and [`ValueDirectDispatch`] are its only implementors.
pub trait ValueDispatch: sealed::Sealed {}

/// [`ValueDispatch`] of values whose capability functions bind their operations through the value's
/// [`Domain`](Value::Domain) via the blanket capability implementations (e.g., staged [`Tracer`]s,
/// transform tracers, and backend values whose domain executes operations eagerly).
pub struct ValueDomainDispatch;

/// [`ValueDispatch`] of values that implement the domain-binding capabilities directly (e.g., the host
/// [`Array`](crate::Array), whose direct implementations are the eager computations that interpretation bottoms out
/// in). It excludes the value only from the blanket capability implementations that bind operations through its domain:
/// blanket implementations that compose other capabilities or project onto another type universe still apply, so it
/// does not mean that every capability has a direct implementation. Values defined in downstream crates can use it
/// as well, because the marker keeps their direct implementations disjoint from the blanket ones.
pub struct ValueDirectDispatch;

impl ValueDispatch for ValueDomainDispatch {}

impl ValueDispatch for ValueDirectDispatch {}

/// Seals [`ValueDispatch`] to [`ValueDomainDispatch`] and [`ValueDirectDispatch`].
mod sealed {
    /// Super-trait of [`ValueDispatch`](super::ValueDispatch) that only this module implements.
    pub trait Sealed {}

    impl Sealed for super::ValueDomainDispatch {}

    impl Sealed for super::ValueDirectDispatch {}
}

/// Location of one Single Static Assignment (SSA) value in a multi-region [`Program`](crate::Program), identified by
/// its containing [`Region`](crate::Region) and its region-local [`AtomId`].
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ValueId {
    /// [`Region`](crate::Region) containing the atom.
    region: RegionId,

    /// Region-local [`AtomId`] of the value.
    atom: AtomId,
}

impl ValueId {
    /// Creates a new [`ValueId`] from the provided containing region and region-local atom identifier.
    #[inline]
    pub fn new(region: RegionId, atom: AtomId) -> Self {
        Self { region, atom }
    }

    /// Returns the [`RegionId`] of the [`Region`](crate::Region) containing the atom.
    #[inline]
    pub fn region(self) -> RegionId {
        self.region
    }

    /// Returns the region-local [`AtomId`] of the value.
    #[inline]
    pub fn atom(self) -> AtomId {
        self.atom
    }
}

/// Represents leaf values that can participate in traced [`Program`](crate::Program)s. [`Value`] is implemented by
/// every type that can appear as a leaf in a staged [`Program`](crate::Program): both concrete data types such as
/// `f32`, `f64`, and backend arrays, and tracing wrappers such as [`Tracer`]. It inherits its associated [`Type`] from
/// [`Typed`], so generic code recovers the type as `V::Type` and pinning sites write `V: Value<Type = ArrayType>`. It
/// additionally requires [`Debug`] and [`Display`] so that diagnostics, constants, and [`Operation`](crate::Operation)
/// metadata can render their carried values directly.
///
/// # Rendering Contract
///
/// [`Display`] must be deterministic and semantically complete for values that can be stored as
/// [`Atom::Constant`](crate::Atom::Constant)s (i.e., two constants with the same rendered [`Type`] but different
/// program semantics must render differently). [`Program`](crate::Program) combines this payload with the atom's
/// separately rendered type, so shape and other type-level semantics need not be duplicated in the payload. Program
/// constants are expected to be small and synchronously renderable. Large or device-resident values must instead be
/// represented by a compact semantic reference such as [`CaptureReference`], whose displayed table index and type
/// identify the program-level constant without reading back its runtime payload.
pub trait Value: Clone + Debug + Display + Parameter + Typed + Sized {
    /// [`ValueDispatch`] marker that decides whether the blanket capability implementations that bind operations
    /// through this value's [`Domain`](Self::Domain) apply to it. Blanket capability implementations (e.g., the
    /// value-level arithmetic sugar) require [`ValueDomainDispatch`] and bind their operation through
    /// [`domain`](Self::domain), using the domain's operation universe only to decide whether that
    /// operation can be bound. Values follow one of two strategies:
    ///
    ///   - **Through the Domain (i.e., [`ValueDomainDispatch`]):** Staged and transform values (e.g., a staged
    ///     [`Tracer`] or a [`BatchingTracer`]) bind every capability into the live context that they flow through,
    ///     and concrete values of downstream backend crates that execute eagerly (e.g., the XLA backend's arrays)
    ///     bind every capability into their backend's domain, which executes it op by op. Such backend values must
    ///     carry the state that their domain requires in every member and in every projected representation (e.g.,
    ///     the XLA backend's array IR values carry their session in their array, dimension, and reference members),
    ///     because [`ValueProjection::from_projected`] is infallible and receives no state.
    ///   - **Direct Implementations (i.e., [`ValueDirectDispatch`]):** Concrete values that implement
    ///     capabilities directly (e.g., [`Array`](crate::Array), [`ArrayIrValue`](crate::ArrayIrValue), and
    ///     [`DimensionValue`](crate::DimensionValue), whose direct implementations are the eager computations that
    ///     interpretation bottoms out in) are excluded from the domain-binding blanket implementations, which is
    ///     what keeps those blanket implementations coherent with (i.e., disjoint from) the direct ones. Blanket
    ///     implementations that compose other capabilities or project onto another type universe still apply.
    ///     Values of downstream crates can use this strategy as well. Constant and metadata values that cannot
    ///     bind operations at all (e.g., [`CaptureReference`]) are also [`ValueDirectDispatch`].
    type Dispatch: ValueDispatch;

    /// [`Domain`] in which operations involving this [`Value`] bind and execute. For staged and transform values,
    /// it is the live context that the value flows through (e.g., a staged [`Tracer`]'s trace or a [`BatchingTracer`]'s
    /// batching level). For concrete values, it is an operation-executing eager domain (e.g., the reference
    /// backend's [`EagerContext`](crate::EagerContext) over [`ArrayOperation`](crate::ArrayOperation) for
    /// [`Array`](crate::Array)), so free entry points such as [`batch`](crate::batching::batch) serve top-level
    /// concrete values. A value whose operation-executing domain requires state that cannot be derived from the
    /// value (e.g., a client handle) uses the constant-only [`EagerContext`](crate::EagerContext) instead,
    /// which means that free entry points do not serve it and an explicit context must be used.
    type Domain: Domain<Type = Self::Type, Value = Self>;

    /// Returns the [`Domain`](Self::Domain) in which operations involving this [`Value`] bind and execute.
    fn domain(&self) -> Self::Domain;

    /// Returns the type under which this value enters a transform, or [`None`] when it enters with its own type.
    /// A value that is free to be placed elsewhere (e.g., an uncommitted array, which a call moves onto the devices
    /// where it runs) declares no placement that it only happens to have, so this type is one that its own type refines
    /// (refer to [`Type::is_refined_by`]) and that omits that placement. An eager linearization (e.g., of an eager
    /// Vector-Jacobian Product) declares each known input that it creates from a concrete value with this type and
    /// derives the tangent and cotangent types of that input from it, leaving those derivatives free to move as well.
    /// A pullback checks the seed's actual type with
    /// [`accepts_cotangent_seed`](crate::DifferentiableType::accepts_cotangent_seed).
    #[inline]
    fn relocatable_type(&self) -> Option<Self::Type> {
        None
    }

    /// Returns whether this value can be admitted at a boundary with `declared_type` by allowing it to relocate.
    /// This holds when the value has a [`relocatable_type`](Self::relocatable_type) that `declared_type`
    /// [refines](Type::is_refined_by).
    #[inline]
    fn is_relocatable_to(&self, r#type: &Self::Type) -> bool {
        self.relocatable_type().is_some_and(|declaration| declaration.is_refined_by(r#type))
    }

    /// Returns an equivalent value whose type-identity metadata has been simultaneously renamed according to
    /// `renaming`. [`Value`] represents every kind of leaf that can participate in a [`Program`](crate::Program), not
    /// only concrete runtime payloads. Some values, such as metadata-only values and captured-value references, store
    /// their [`Type`](Typed::Type) or other type metadata directly. When a program or region is instantiated under
    /// renamed [`TypeIdentity`](crate::TypeIdentity)s, that metadata must be renamed together with atom types and
    /// [`Operation`](crate::Operation) metadata so that the `r#type` function on [`Typed`] cannot continue to expose
    /// stale identities.
    ///
    /// This compiler-managed operation must preserve the represented runtime data, Single Static Assignment (SSA)
    /// identity, and execution semantics; it may only reconstruct metadata that depends on the value's type. The
    /// default implementation clones values whose type is unchanged by [`Type::rename_identities`] and rejects
    /// changes to that metadata. Value types that can safely reconstruct their stored type metadata must override
    /// this method.
    fn rename_type_identities(
        &self,
        renaming: &TypeIdentityRenaming<<Self::Type as Type>::Identity>,
    ) -> Result<Self, TypeError> {
        rename_type_identities_by_rejection(self, renaming)
    }

    /// Validates that this value can be stored as an [`Atom::Constant`](crate::Atom::Constant) or a literal payload
    /// of [`ConstantOperation`](crate::ConstantOperation). Such values must satisfy the following rendering contract:
    /// their [`Display`] output must be deterministic and semantically complete, because program renderings double as
    /// structural fingerprints. Values that cannot satisfy it (most notably mutable references, whose runtime identity
    /// is process-local and deliberately absent from their deterministic rendering) must reject constant storage here
    /// and enter programs through inputs or captures instead. [`Region`](crate::Region) sealing enforces this for every
    /// stored constant in every region, so all construction paths (i.e., program builders,
    /// [`Program::new`](crate::Program::new), and region imports alike) are covered.
    /// [`ConstantOperation`](crate::ConstantOperation) also enforces this contract during type inference
    /// and direct interpretation, preventing a literal instruction from bypassing constant-atom validation. This does
    /// not prohibit captures: their runtime payloads remain outside the program, with capture references identifying
    /// their positions in the capture table. The default implementation accepts all values.
    #[inline]
    fn validate_as_constant(&self) -> Result<(), TypeError> {
        Ok(())
    }

    /// Returns whether this value is provably zero without executing operations or reading back device data.
    /// A `true` result permits transforms to replace the value with a structural zero of the same type. A `false`
    /// result means that zero has not been established, including for opaque values, tracers, and references; it
    /// does not establish that the value is non-zero. Concrete host values may override the conservative default.
    #[inline]
    fn is_zero(&self) -> bool {
        false
    }

    /// Returns the unique value inhabiting `r#type` when that type admits exactly one value, and [`None`] when it
    /// admits several values or when this value family cannot materialize the unique one. A first-class dimension type
    /// whose bounds are a singleton interval is the canonical example: it denotes exactly one extent, so the
    /// corresponding [`DimensionValue`](crate::DimensionValue) is fully determined by the type. Folding rules that
    /// return [`OperationFoldOutput::Singleton`](crate::OperationFoldOutput::Singleton) rely on this function to
    /// replace an instruction whose inferred output type is a singleton with a program constant of that exact type, so
    /// implementations must return a value whose type exactly matches the requested type, including its identity. Only
    /// value families that store concrete payloads can materialize singletons; staged values such as tracers keep the
    /// default, which returns [`None`], because their payload lives in a context rather than in the value.
    #[inline]
    fn singleton(r#type: &Self::Type) -> Option<Self> {
        let _ = r#type;
        None
    }

    /// Returns the capture-table position that this value names when it is a compact reference to a runtime value in
    /// the surrounding capture table (e.g., a [`CaptureReference`]), or [`None`] for every other value, including
    /// immediate constants that carry their own data. This is the one canonical capture query: capture validation,
    /// dead-capture elimination, capture lifting, reference discharge, and reference analysis all resolve captures
    /// through it, so a constant family that can name captures must override it, and families that cannot leave the
    /// default, which returns [`None`].
    #[inline]
    fn capture_index(&self) -> Option<usize> {
        None
    }

    /// Returns the process-local [`ReferenceId`] of the mutable reference allocation that this value is a live handle
    /// to, or [`None`] when it is not a live reference handle. Runtime alias validation at public transform boundaries
    /// uses this identity to detect one allocation arriving at two positions of a flattened signature, which
    /// [`Type::is_reference`] cannot see because it identifies references structurally only. Exactly the concrete
    /// runtime handles report an identity: a staged tracer reports [`None`] even when its type is a reference, and a
    /// reference-typed value whose family does not override this function is rejected by that validation instead of
    /// being silently accepted. The default returns [`None`].
    #[inline]
    fn reference_id(&self) -> Option<ReferenceId> {
        None
    }
}

/// Supports extracting this value as a concrete host-side value of type `V`. Concretization is distinct from a staged
/// value conversion as it makes data observable to Rust code and may therefore require synchronization, device-to-host
/// transfer, or another backend-specific readback. It fails with [`ProgramError::Concretization`] when the value is
/// symbolic, inaccessible, or incompatible with the requested representation. A value may implement this trait for
/// multiple concrete representations. Implementations should consequently be target-specific (e.g.,
/// [`Concretizable<bool>`]) rather than blanket implementations that claim support for every `V` and fail at runtime.
pub trait Concretizable<V> {
    /// Extracts this value as a concrete host-side value of type `V`. Returns a [`ProgramError::Concretization`] error
    /// if concretization fails.
    fn concretize(&self) -> Result<V, ProgramError>;
}

impl<C: Context> Concretizable<bool> for Tracer<C> {
    #[inline]
    fn concretize(&self) -> Result<bool, ProgramError> {
        Err(ProgramError::Concretization { message: "cannot extract a concrete boolean from a tracer".to_string() })
    }
}

impl<T: Type> Concretizable<bool> for CaptureReference<T> {
    #[inline]
    fn concretize(&self) -> Result<bool, ProgramError> {
        // A captured constant is a reference into a side table, not the concrete predicate value itself. Control-flow
        // staging must keep predicates in the IR or add a transform-specific rule instead of trying to branch here.
        Err(ProgramError::Concretization {
            message: "cannot extract a concrete boolean from a captured constant reference".to_string(),
        })
    }
}

impl<C: Context<Value: Concretizable<bool>>> Concretizable<bool> for PartialTracer<C> {
    #[inline]
    fn concretize(&self) -> Result<bool, ProgramError> {
        // A partial evaluation value delegates concrete Boolean extraction to its known payload. This lets host control
        // flow branch on values known under an eager inner context, while unknown values report that they cannot be
        // concretized. Also, a poisoned value surfaces its deferred error here, since branching on it cannot proceed
        // anyway.
        match self.value()?.value() {
            PartialValue::Known(known) => known.concretize(),
            PartialValue::Unknown(_) => Err(ProgramError::Concretization {
                message: "cannot extract a concrete boolean from an unknown partial-evaluation value".to_string(),
            }),
        }
    }
}

impl<C: Context, P: BatchingPolicy<C, Batch: Concretizable<bool>>> Concretizable<bool> for BatchingTracer<C, P> {
    #[inline]
    fn concretize(&self) -> Result<bool, ProgramError> {
        // The policy-selected carrier owns whether this value is replicated and therefore concretizable. Keeping that
        // decision on the carrier lets every batching policy participate without exposing axis metadata generically.
        self.batch().concretize()
    }
}

impl<C: Context<Value: Concretizable<bool>>, P: DifferentiationPolicy<C>> Concretizable<bool>
    for DifferentiationTracer<C, P>
{
    #[inline]
    fn concretize(&self) -> Result<bool, ProgramError> {
        // A differentiation tracer delegates concrete Boolean extraction to its primal, so host branching succeeds
        // exactly when that primal is concrete.
        self.primal().concretize()
    }
}

impl<V: Value<Type = ArrayType> + Concretizable<bool>> Concretizable<bool> for ArrayBatch<V> {
    #[inline]
    fn concretize(&self) -> Result<bool, ProgramError> {
        if let Some(axis) = self.batch_axis().axis() {
            return Err(ProgramError::Concretization {
                message: format!("cannot extract a concrete boolean from a value batched along axis {axis}"),
            });
        }
        self.value().concretize()
    }
}

impl<V: Value<Type = ArrayIrType> + Concretizable<bool>> Concretizable<bool> for ArrayIrBatch<V> {
    #[inline]
    fn concretize(&self) -> Result<bool, ProgramError> {
        if let Some(axis) = self.batch_axis().axis() {
            return Err(ProgramError::Concretization {
                message: format!("cannot extract a concrete boolean from a value batched along axis {axis}"),
            });
        }
        self.value().concretize()
    }
}

/// Provides checked access to one member kind of a heterogeneous [`Value`]. Some program families store several kinds
/// of values in one [`Value`] type so that all of them can flow through the same [`Program`](crate::Program). For
/// example, [`ArrayIrValue`](crate::ArrayIrValue) may be a backend array, a first-class runtime dimension, or an array
/// reference, mirroring the three member types of [`ArrayIrType`]. Most operations and transform rules, however,
/// are written against exactly one member kind (e.g., array-only rules consume values with `Value<Type = ArrayType>`),
/// and `ValueProjection<T>` is what lets them accept a heterogeneous value. [`Self::projected`] returns a read-only
/// view of the value as its `T`-typed member, [`Self::into_projected`] consumes the value and returns an owned member
/// representation, and [`Self::from_projected`] embeds a member representation back into the heterogeneous value type.
/// Both projection methods fail with a [`TypeError`] when the value holds a different member kind than the requested
/// one. The associated representations depend on how a value relates to its member:
///
///   - Values that contain their member directly, such as [`ArrayIrValue`](crate::ArrayIrValue), project to the member
///     itself (e.g., `&A` and `A` for the array member), so no payload is ever cloned or copied.
///   - Values that refer to a program instead of containing data (e.g, a [`Tracer`] naming an [`Atom`](crate::Atom),
///     or a [`CaptureReference`] naming a capture-table entry) have no member payload to extract. They project to
///     [`ProjectedValue`] views over the value itself or over a borrow of it (or to a retyped copy of themselves, as
///     [`CaptureReference`] does for its owned form), which keep the original value and the program identity it
///     carries intact and only narrow the type it reports.
pub trait ValueProjection<T: Type>: Value {
    /// Owned representation of this [`Value`]'s `T`-typed member.
    type Projected: Typed<Type = T>;

    /// Read-only representation of this [`Value`]'s `T`-typed member. `T: 'v` limits the view to a lifetime for which
    /// borrowed member-type metadata remains valid without requiring every projected type to be `'static`.
    type ProjectedRef<'v>: Typed<Type = T>
    where
        Self: 'v,
        T: 'v;

    /// Embeds an owned `T`-typed member representation back into this heterogeneous [`Value`] type.
    fn from_projected(value: Self::Projected) -> Self;

    /// Returns a read-only view of this [`Value`] as its `T`-typed member, without cloning any member payload.
    /// Returns a [`TypeError`] when this value holds a different member kind.
    fn projected<'v>(&'v self) -> Result<Self::ProjectedRef<'v>, TypeError>
    where
        T: 'v;

    /// Consumes this [`Value`] and returns an owned representation of its `T`-typed member, transferring rather than
    /// copying any contained payload. Returns a [`TypeError`] when this value holds a different member kind.
    fn into_projected(self) -> Result<Self::Projected, TypeError>;

    /// Returns the [relocatable type](Value::relocatable_type) of this [`Value`]'s `T`-typed member, which is
    /// the relocatable type of this value when that type is of the `T` member kind, and [`None`] otherwise. A
    /// [`ProjectedValue`] reports it as its own relocatable type, so that the member rules of a heterogeneous universe
    /// admit a value that is free to be placed elsewhere as the rules of the member universe do. The default returns
    /// [`None`], which is right for a value that is never free to be placed elsewhere (e.g., a staged [`Tracer`]).
    #[inline]
    fn projected_relocatable_type(&self) -> Option<T> {
        None
    }
}

/// Extension trait applying [`ValueProjection`] to a whole [`Parameterized`] tree at a boundary, rather than
/// value by value. Code that receives a tree of heterogeneous values (e.g., a model, a batch of inputs, a tuple of
/// intermediates) projects it once with [`project_parameters`](Self::project_parameters), computes with ordinary member
/// capabilities, and lifts the result back with [`lift_parameters`](Self::lift_parameters). Both directions preserve
/// the tree's structure exactly, and projection fails with the member-kind [`TypeError`] as soon as any leaf holds a
/// different member kind.
///
/// This trait is blanket-implemented for every [`Parameterized`] tree and has no items of its own to implement. Its
/// parameter `P` is the tree's leaf type, which plays a different role in each direction: it is the heterogeneous
/// [`Value`] being projected for [`project_parameters`](Self::project_parameters), and the member representation being
/// lifted for [`lift_parameters`](Self::lift_parameters). Each method's `where` clause carries the remaining
/// requirements, so whether a particular direction is available for a particular tree is decided per method at the call
/// site. The member [`Type`] is a method-level parameter, which keeps each call site down to a single turbofish: the
/// projected member type for one direction and the heterogeneous value type for the other.
///
/// # Examples
///
/// ```rust
/// # use ryft_core::{Array, ArrayIrValue, ArrayType, Mul, ParameterProjection, ProgramError};
/// #
/// # fn main() -> Result<(), ProgramError> {
/// let model = vec![ArrayIrValue::Array(Array::vector(vec![1.0, 2.0]).unwrap())];
/// let arrays = model.project_parameters::<ArrayType>()?;
/// let squared = arrays.iter().map(|array| array.mul(array)).collect::<Result<Vec<_>, _>>()?;
/// let squared = squared.lift_parameters::<ArrayIrValue<Array>>()?;
/// assert_eq!(squared, vec![ArrayIrValue::Array(Array::vector(vec![1.0, 4.0]).unwrap())]);
/// # Ok(())
/// # }
/// ```
pub trait ParameterProjection<P: Parameter>: Parameterized<P> {
    /// Projects every heterogeneous value [`Parameter`] of this [`Parameterized`] instance onto its `T`-typed member,
    /// preserving the [`Parameterized`] structure. This corresponds to [`ValueProjection::into_projected`] applied to
    /// every parameter, and it fails with that method's member-kind [`TypeError`] as soon as any parameter holds a
    /// different member kind.
    fn project_parameters<T: Type>(self) -> Result<Self::To<P::Projected>, ProgramError>
    where
        P: ValueProjection<T, Projected: Parameter>,
        Self::Family: ParameterizedFamily<P::Projected>,
    {
        let structure = self.parameter_structure();
        let parameters =
            self.into_parameters().map(ValueProjection::<T>::into_projected).collect::<Result<Vec<_>, _>>()?;
        Ok(Self::To::<P::Projected>::from_parameters(structure, parameters)?)
    }

    /// Lifts every member representation [`Parameter`] of this [`Parameterized`] instance back into the heterogeneous
    /// value type `V`, preserving the [`Parameterized`] structure. This function is the inverse of
    /// [`project_parameters`](Self::project_parameters) and is infallible per parameter, since
    /// [`ValueProjection::from_projected`] always accepts a member representation. The member [`Type`] is recovered
    /// from the parameters themselves (i.e., `P::Type`), so only the heterogeneous value type has to be named.
    fn lift_parameters<V: ValueProjection<P::Type, Projected = P>>(self) -> Result<Self::To<V>, ProgramError>
    where
        P: Typed,
        Self::Family: ParameterizedFamily<V>,
    {
        let structure = self.parameter_structure();
        let parameters = self.into_parameters().map(V::from_projected);
        Ok(Self::To::<V>::from_parameters(structure, parameters)?)
    }
}

impl<P: Parameter, Values: Parameterized<P>> ParameterProjection<P> for Values {}

/// A [`Value`] whose reported [`Type`] has been narrowed to one member kind of its heterogeneous type, as returned by
/// [`ValueProjection::projected`] and [`ValueProjection::into_projected`]. This wrapper exists for values that refer
/// to a program rather than containing a member payload, such as a [`Tracer`] naming a Single Static Assignment (SSA)
/// [`Atom`](crate::Atom) or a [`PartialTracer`] carrying known/unknown state. Such a value cannot be split into its
/// member the way an enum of payloads can, so projecting it keeps the value intact (i.e., preserving the program
/// identity it carries) and pairs it with the member type it was validated against. [`Typed`] consequently reports
/// that member type rather than the value's original heterogeneous type. The wrapped value is owned for
/// [`ValueProjection::Projected`] and borrowed (i.e., `ProjectedValue<T, &V>`) for [`ValueProjection::ProjectedRef`],
/// so one type covers both the owned and the read-only projection.
///
/// The projection alone does not define how [`Operation`](crate::Operation)s on the wrapped value dispatch.
/// [`ProjectedContext`] provides that behavior through this type's blanket [`Value`] implementation whenever the
/// surrounding heterogeneous domains expose the corresponding [`OperationProjection`].
#[derive(Clone, Debug, PartialEq, Eq, Hash, Parameter)]
pub struct ProjectedValue<T: Type, V> {
    /// Original value, kept intact so the program identity it carries is preserved.
    value: V,

    /// Member [`Type`] reported by this view.
    r#type: T,
}

impl<T: Type, V> ProjectedValue<T, V> {
    /// Creates a new [`ProjectedValue`] after the caller has validated `type` against `value`. Use
    /// [`Self::validate_type`] to check a view received from another caller before discarding its member type.
    #[inline]
    pub fn new(value: V, r#type: T) -> Self {
        Self { value, r#type }
    }

    /// Borrows the original value.
    #[inline]
    pub fn value(&self) -> &V {
        &self.value
    }

    /// Checks that the member type reported by this view matches the one obtained by projecting the wrapped value.
    ///
    /// # Errors
    ///
    /// Returns a [`TypeError`] if the value cannot be projected onto `T` or if the two member types differ.
    #[inline]
    pub fn validate_type(&self) -> Result<(), TypeError>
    where
        V: ValueProjection<T>,
    {
        if self.value.projected()?.r#type().as_ref() != &self.r#type {
            return Err(TypeError::invalid("inconsistent projected member type"));
        }
        Ok(())
    }

    /// Consumes this [`ProjectedValue`] and returns the original value.
    #[inline]
    pub fn into_value(self) -> V {
        self.value
    }
}

impl<T: Type, V: Display> Display for ProjectedValue<T, V> {
    #[inline]
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.value.fmt(formatter)
    }
}

impl<T: Type, V> Typed for ProjectedValue<T, V> {
    type Type = T;

    #[inline]
    fn r#type(&self) -> Cow<'_, T> {
        Cow::Borrowed(&self.r#type)
    }
}

// The projected domain is bounded by the parts of `DomainProjection<T>` that this implementation needs rather than by
// the trait itself: `DomainProjection<T>` also requires that the domain's values project onto a `Value`, and that
// projected value is this `ProjectedValue`, so proving it would require this very implementation (i.e., the trait
// solver overflows). The capability-dispatch marker is forwarded from the projected value.
impl<T: Type, V: ValueProjection<T, Projected = Self>> Value for ProjectedValue<T, V>
where
    <V::Domain as Domain>::Type: From<T>,
    <V::Domain as Domain>::Constant: ValueProjection<T, Projected: Value<Type = T>>,
    <V::Domain as Domain>::Operation: OperationProjection<T>,
{
    type Dispatch = V::Dispatch;
    type Domain = ProjectedContext<V::Domain, T>;

    #[inline]
    fn domain(&self) -> Self::Domain {
        ProjectedContext::new(self.value.domain())
    }

    #[inline]
    fn capture_index(&self) -> Option<usize> {
        self.value.capture_index()
    }

    #[inline]
    fn reference_id(&self) -> Option<ReferenceId> {
        self.value.reference_id()
    }

    #[inline]
    fn relocatable_type(&self) -> Option<T> {
        // A member of a value that is free to be placed elsewhere is free to be placed elsewhere too,
        // and the projection of the value knows how to narrow its relocatable type to that member.
        <V as ValueProjection<T>>::projected_relocatable_type(&self.value)
    }
}

impl<T: Type, C, V: Concretizable<C>> Concretizable<C> for ProjectedValue<T, V> {
    #[inline]
    fn concretize(&self) -> Result<C, ProgramError> {
        self.value.concretize()
    }
}

/// Exact identity of a literal stored in an operation attribute, such as the value of a
/// [`ConstantOperation`](crate::ConstantOperation) or the fill value of a [`GatherMode::Fill`](crate::GatherMode::Fill)
/// instance. Operations compare and hash their stored literals through this trait so that operation equality is a
/// faithful key of what backends receive (i.e., two literals are identical exactly when they have the same type and the
/// same encoded payload, which is what lowering emits). This is stricter than numeric value equality, which treats
/// `-0.0` and `+0.0` as equal and NaN as unequal to itself, and is why [`Array`](crate::Array) implements this trait
/// bitwise even though its [`PartialEq`] implementation compares values.
///
/// Implementations must make [`Self::literal_eq`] an equivalence relation and keep [`Self::literal_hash`] consistent
/// with it (i.e., identical literals must feed identical data into the hasher).
pub trait LiteralIdentity {
    /// Returns whether `self` and `other` are the same literal.
    fn literal_eq(&self, other: &Self) -> bool;

    /// Feeds the identity of this literal into `state`, consistently with [`Self::literal_eq`].
    fn literal_hash<H: Hasher>(&self, state: &mut H);
}

/// Renames a value's type-identity metadata by _rejection_ meaning that identity renamings and renamings that leave
/// the value's [`Type`] unchanged clone the value, while identity-changing renamings fail because the value has no
/// value-specific reconstruction. This one helper backs the [`Value::rename_type_identities`] default implementation
/// and array IR member arms that deliberately keep the same semantics (e.g., eager references, whose shared
/// state must not be renamed through one alias), so the rejection policy and diagnostic have exactly one home.
pub(crate) fn rename_type_identities_by_rejection<V: Typed + Clone>(
    value: &V,
    renaming: &TypeIdentityRenaming<<V::Type as Type>::Identity>,
) -> Result<V, TypeError> {
    if renaming.is_identity() {
        return Ok(value.clone());
    }
    let current_type = value.r#type();
    let renamed_type = current_type.rename_identities(renaming)?;
    if current_type.as_ref() != &renamed_type {
        return Err(TypeError::invalid(format!(
            "cannot rename type identities in value of type {} without a value-specific \
            reconstruction implementation",
            current_type.as_ref(),
        )));
    }
    Ok(value.clone())
}

#[cfg(test)]
mod tests {
    use std::borrow::Cow;

    use pretty_assertions::assert_eq;

    use crate::arrays::{
        Array, ArrayIrValue, DataType, Dimension, DimensionBounds, DimensionType, DimensionValue, DimensionVariable,
        Shape,
    };
    use crate::contexts::EagerContext;
    use crate::operations::{Add, Mul};
    use crate::tests::{ProjectedMemberOperation, ProjectedMemberType, ProjectedMemberValue};

    use super::*;

    type SyntheticProjectionParent = ProjectedMemberType<4>;
    type SyntheticProjectionMember = ProjectedMemberType<3>;

    impl From<SyntheticProjectionMember> for SyntheticProjectionParent {
        fn from(_: SyntheticProjectionMember) -> Self {
            ProjectedMemberType
        }
    }

    impl From<ProjectedMemberOperation<3>> for ProjectedMemberOperation<4> {
        fn from(operation: ProjectedMemberOperation<3>) -> Self {
            match operation {
                ProjectedMemberOperation::Identity => Self::Identity,
                ProjectedMemberOperation::Add => Self::Add,
                ProjectedMemberOperation::Scoped => Self::Scoped,
            }
        }
    }

    impl OperationProjection<SyntheticProjectionMember> for ProjectedMemberOperation<4> {
        type Projected = ProjectedMemberOperation<3>;
    }

    impl ValueProjection<SyntheticProjectionMember> for ProjectedMemberValue<4> {
        type Projected = ProjectedMemberValue<3>;
        type ProjectedRef<'v> = Self::Projected;

        fn from_projected(value: Self::Projected) -> Self {
            Self(value.0)
        }

        fn projected<'v>(&'v self) -> Result<Self::ProjectedRef<'v>, TypeError>
        where
            SyntheticProjectionMember: 'v,
        {
            Ok(ProjectedMemberValue(self.0))
        }

        fn into_projected(self) -> Result<Self::Projected, TypeError> {
            Ok(ProjectedMemberValue(self.0))
        }
    }

    #[test]
    fn test_value() {
        #[derive(Clone, Debug, PartialEq)]
        struct TestValue {
            r#type: ArrayType,
        }

        impl Display for TestValue {
            fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                Display::fmt(&self.r#type, formatter)
            }
        }

        impl Parameter for TestValue {}

        impl Typed for TestValue {
            type Type = ArrayType;

            fn r#type(&self) -> Cow<'_, ArrayType> {
                Cow::Borrowed(&self.r#type)
            }
        }

        impl Value for TestValue {
            type Dispatch = ValueDirectDispatch;
            type Domain = EagerContext<Self>;

            fn domain(&self) -> Self::Domain {
                EagerContext::new()
            }
        }

        let bounds = DimensionBounds::positive(Some(9)).unwrap();
        let source = DimensionVariable::new("source", bounds);
        let target = DimensionVariable::new("target", bounds);
        let value =
            TestValue { r#type: ArrayType::new(DataType::F32, Shape::new(vec![Dimension::Dynamic(source.clone())])) };
        assert_eq!(value.validate_as_constant(), Ok(()));
        assert!(!value.is_zero());
        assert_eq!(value.relocatable_type(), None);
        assert_eq!(value.rename_type_identities(&TypeIdentityRenaming::new()), Ok(value.clone()));

        let mut renaming = TypeIdentityRenaming::new();
        renaming.insert(source, target).unwrap();
        assert_eq!(
            value.rename_type_identities(&renaming),
            Err(TypeError::invalid(
                "cannot rename type identities in value of type f32[source] without a value-specific reconstruction \
                 implementation",
            )),
        );
    }

    #[test]
    fn test_parameter_projection() {
        // A handwritten array IR boundary projects its whole parameter tree once, computes with ordinary array
        // capabilities, and lifts the result back. The following example uses the Multi-Layer Perceptron (MLP) shape
        // where a model tree of weights and biases enters as array IR values, and the layer arithmetic is homogeneous
        // array math.
        let model = (
            ArrayIrValue::<Array>::Array(Array::matrix(2, 2, vec![1.0_f64, 2.0, 3.0, 4.0]).unwrap()),
            vec![ArrayIrValue::<Array>::Array(Array::vector(vec![5.0_f64, 6.0]).unwrap())],
        );
        let (weights, biases) = model.project_parameters::<ArrayType>().unwrap();
        let weights = weights.mul(&weights).unwrap();
        let biases = biases.iter().map(|bias| bias.add(bias)).collect::<Result<Vec<_>, _>>().unwrap();
        let scaled = (weights, biases).lift_parameters::<ArrayIrValue<Array>>().unwrap();
        assert_eq!(
            scaled,
            (
                ArrayIrValue::Array(Array::matrix(2, 2, vec![1.0_f64, 4.0, 9.0, 16.0]).unwrap()),
                vec![ArrayIrValue::Array(Array::vector(vec![10.0_f64, 12.0]).unwrap())],
            ),
        );

        // A leaf holding a different member kind fails the projection with the canonical member diagnostic,
        // and the tree structure itself is preserved exactly across a projection round trip.
        let mixed = vec![
            ArrayIrValue::<Array>::Array(Array::scalar(1.0_f64).unwrap()),
            ArrayIrValue::Dimension(DimensionValue::constant(3).unwrap()),
        ];
        assert_eq!(
            mixed.clone().project_parameters::<ArrayType>(),
            Err(ProgramError::Type(TypeError::invalid("expected array type but got dimension type"))),
        );
        let dimensions = vec![mixed[1].clone()].project_parameters::<DimensionType>().unwrap();
        let lifted = dimensions.lift_parameters::<ArrayIrValue<Array>>().unwrap();
        assert_eq!(lifted, vec![mixed[1].clone()]);
    }

    #[test]
    fn test_projected_value() {
        let r#type = ArrayType::scalar(DataType::F32);
        let value = "value".to_string();

        // Owned form, as returned by `ValueProjection::into_projected`.
        let projected = ProjectedValue::new(value.clone(), r#type.clone());
        assert_eq!(projected.value(), &value);
        assert_eq!(projected.r#type(), Cow::Borrowed(&r#type));
        assert_eq!(projected.to_string(), value);
        assert_eq!(projected.into_value(), "value");

        // Borrowed form, as returned by `ValueProjection::projected`.
        let projected = ProjectedValue::new(&value, r#type.clone());
        assert_eq!(projected.value(), &&value);
        assert_eq!(projected.r#type(), Cow::Borrowed(&r#type));
        assert_eq!(projected.to_string(), value);
        assert_eq!(projected.into_value(), &value);
    }

    #[test]
    fn test_projected_value_validate_type() {
        let value = ArrayIrValue::Array(Array::scalar(1.0f32).unwrap());
        let scalar = ArrayType::scalar(DataType::F32);
        assert_eq!(ProjectedValue::new(value.clone(), scalar.clone()).validate_type(), Ok(()));
        assert_eq!(
            ProjectedValue::new(value, ArrayType::scalar(DataType::I32)).validate_type(),
            Err(TypeError::invalid("inconsistent projected member type")),
        );

        let dimension = ArrayIrValue::<Array>::Dimension(DimensionValue::constant(3).unwrap());
        assert_eq!(
            ProjectedValue::new(dimension, scalar).validate_type(),
            Err(TypeError::invalid("expected array type but got dimension type")),
        );
    }

    #[test]
    fn test_projected_value_synthesizes_member_type() {
        // The parent has its own type and constructs member metadata from scratch.
        type Parent = SyntheticProjectionParent;
        type Member = SyntheticProjectionMember;

        #[derive(Clone, Debug)]
        struct View(usize);

        impl Display for View {
            fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                Display::fmt(&self.0, formatter)
            }
        }

        impl Parameter for View {}

        impl Typed for View {
            type Type = Parent;

            fn r#type(&self) -> Cow<'_, Parent> {
                Cow::Owned(ProjectedMemberType)
            }
        }

        struct ViewDomain;

        impl Domain for ViewDomain {
            type Type = Parent;
            type Value = View;
            type Constant = ProjectedMemberValue<4>;
            type Operation = ProjectedMemberOperation<4>;
        }

        impl Value for View {
            type Dispatch = ValueDirectDispatch;
            type Domain = ViewDomain;

            fn domain(&self) -> Self::Domain {
                ViewDomain
            }
        }

        impl ValueProjection<Member> for View {
            type Projected = ProjectedValue<Member, Self>;
            type ProjectedRef<'v> = ProjectedValue<Member, &'v Self>;

            fn from_projected(value: Self::Projected) -> Self {
                value.into_value()
            }

            fn projected<'v>(&'v self) -> Result<Self::ProjectedRef<'v>, TypeError>
            where
                Member: 'v,
            {
                Ok(ProjectedValue::new(self, ProjectedMemberType))
            }

            fn into_projected(self) -> Result<Self::Projected, TypeError> {
                Ok(ProjectedValue::new(self, ProjectedMemberType))
            }
        }

        let projected = View(7).into_projected().unwrap();
        assert_eq!(projected.validate_type(), Ok(()));
        assert_eq!(projected.r#type().into_owned(), ProjectedMemberType::<3>);
        assert_eq!(Value::relocatable_type(&projected), None);
        let _: ProjectedContext<ViewDomain, Member> = projected.domain();
        assert_eq!(View::from_projected(projected).0, 7);
    }
}
