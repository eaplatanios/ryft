use std::ops::Range;

use crate::contexts::Context;
use crate::differentiation::types::DifferentiableType;
use crate::macros::check_count;
use crate::operations::{Zero, ZeroOperation};
use crate::programs::{AtomId, MaybeZero, OperationProvider, ProgramBuilder, ProgramError, Type, Typed, Value};

/// Protocol through which an operation family materializes zeros that need runtime values, such as dynamic dimensions,
/// that cannot be derived from the zero's [`Type`] alone. Those values are captured explicitly as _residuals_.
///
/// # Why this Protocol Exists
///
/// Structural zeros carry only their [`Type`] while they flow through differentiation and cross pullback boundaries.
/// A disconnected input cotangent therefore needs no executable output or saved primal extent. The consumer that
/// owns an extent source materializes it when a concrete value is required: pullbacks and scalar gradients use the
/// primal inputs that the pullback retains, and region boundaries use live cotangents or known dimensions when their
/// signatures require concrete zeros.
///
/// Dynamic array types carry dimension identities and bounds, rather than defining runtime extents. Constructing
/// a zero of such a type can therefore require explicit extent inputs. This trait declares those inputs and obtains
/// them from values in scope. Reference transposition also uses the protocol to retain allocation shapes, including
/// dimensions hidden by a live view. Forward mode output tangents retain their own zero reconstruction data. The
/// associated functions have no receiver because no zero operation exists until the values have been gathered.
///
/// The provider itself need not be an operation. Its emitted family is [`OperationProvider::Operation`], which fixes
/// the operation type of every builder, context, and assembled zero in the protocol. This separates residual semantics
/// from operation representation (i.e., a provider parameterized by the emitted family can share its algorithms across
/// core and backend operations). A transform using its operation family as the provider requires
/// `ResidualZeroProvider<T, Operation = O>` on that family `O`.
///
/// # How to Use It
///
/// The protocol has three steps, executed by the differentiation machinery rather than by implementors:
///
///   1. **Declare:** A consumer that needs a concrete zero calls [`Self::zero_residual_types`] with the zero's type
///      to learn its residual signature (e.g., one first-class dimension per distinct dynamic identity for an array IR
///      type, and nothing for a static type).
///   2. **Capture:** While an extent source is in scope, [`Self::capture_zero_residuals`] stages reads into a program
///      builder and [`Self::capture_zero_residual_values`] obtains the corresponding values in a context. Forward
///      linearization retains these values only for concrete output tangents and reference allocation shapes.
///   3. **Spend:** [`Self::zero_operation_with_residuals`] assembles a zero operation and its inputs from the captured
///      values. Consumers bind it in their context or stage it inside a region whose boundary requires a value.
///
/// The three steps must agree on residual count and order. Every mismatch is a loud typed error (the capture sites
/// validate against the declared types, and the spend site validates the residual count), never a silently wrong-shaped
/// zero.
///
/// [`Self::materialize_zero_from_residual_sources`] performs these steps together from values already available to
/// the consumer. A pullback supplies its retained primal leaf; region transposition may instead supply live sibling
/// cotangents, known inputs, or first-class dimensions. Array IR families can gather each required extent from a
/// different source, including for cotangent representations whose complete type differs from the primal type.
///
/// # Who Implements It
///
/// Homogeneous array families with `From<ZeroOperation<ArrayType>>` and `From<ZeroLikeOperation<ArrayType>>`
/// conversions declare and capture no residuals. They construct a type-only zero when the type needs no runtime extent
/// source; boundary materialization of a symbolic zero instead binds [`ZeroLikeOperation`](crate::ZeroLikeOperation)
/// on the first source with exactly the requested type, so [`Self::requires_zero_source`] reports symbolic types even
/// though they declare no residuals. Unexpected residuals are rejected rather than silently ignored. Eligible
/// [`ArrayIrType`](crate::ArrayIrType) operation families share a second blanket implementation that captures runtime
/// dimensions and assembles zeros with explicit extent inputs. This includes both the core array IR family and its XLA
/// backend counterpart; neither needs its own residual-protocol implementation.
///
/// Other type universes opt in explicitly. An input-free family can use an empty implementation when it already
/// implements `OperationProvider<T, ZeroOperation<T>>`; a family requiring residuals overrides declaration, capture,
/// and assembly together. Every spending path reuses that shared assembly.
///
/// [`LinearCallOperation`](crate::LinearCallOperation) retains residual values needed to transpose a non-trivial linear
/// map by attaching explicit forward/transpose regions to an instruction. This trait retains the values needed to
/// construct zeros, which have no instruction to attach a region to. Both preserve values that would otherwise be out
/// of scope during reverse mode, and both leave residual selection and threading to the differentiation transform
/// rather than storing residuals in primal operation payloads.
pub trait ResidualZeroProvider<T: Type>: OperationProvider<T, ZeroOperation<T>> {
    /// Returns the types of the residual values that a zero of `r#type` needs, in the exact order in which
    /// [`Self::capture_zero_residuals`] captures them and [`Self::zero_operation_with_residuals`] consumes them.
    /// Input-free operation families use the empty default. The array IR family returns one dimension type per
    /// _distinct_ dynamic identity of `r#type`, in first-occurrence order, so repeated axes share one residual.
    #[inline]
    fn zero_residual_types(_type: &T) -> Vec<T> {
        Vec::new()
    }

    /// Returns whether a zero of `r#type` can only be materialized from a value source (i.e., whether
    /// [`Self::materialize_zero_from_residual_sources`] needs a source value for a structural zero of this type rather
    /// than constructing it from the type alone). Consumers use this predicate to decide which values to retain for a
    /// later materialization. The default answers whether the type declares zero residuals. Families that read runtime
    /// quantities from sources without declaring residuals override it.
    #[inline]
    fn requires_zero_source(r#type: &T) -> bool {
        !Self::zero_residual_types(r#type).is_empty()
    }

    /// Returns the unary zero operation that sizes a zero of `r#type` from an exemplar of exactly that type, for a
    /// family that cannot construct the zero from its type alone and has no residual values to read its runtime extents
    /// from (e.g., a homogeneous array family, which has no first-class dimension values). A fused Jacobian-Vector
    /// Product (JVP) uses the primal of an output as the exemplar of its structural zero tangent. The default is for
    /// families with type-only zeros or declared residuals, which need none.
    #[inline]
    fn zero_operation_with_exemplar(r#type: &T) -> Option<Self::Operation> {
        let _ = r#type;
        None
    }

    /// Stages instructions into `builder` that read the residual values declared by [`Self::zero_residual_types`] from
    /// the primal value `source` (e.g., one `dimension_size` read per declared residual), returning the new atoms in
    /// declaration order. Linearization calls this while `source` is still in scope of the program being built. The
    /// returned atoms are then threaded to transposition as ordinary residuals. Input-free operation families
    /// capture nothing.
    #[inline]
    fn capture_zero_residuals<V: Value<Type = T>>(
        _builder: &mut ProgramBuilder<V, Self::Operation>,
        _source: AtomId,
        _type: &T,
    ) -> Result<Vec<AtomId>, ProgramError> {
        Ok(Vec::new())
    }

    /// Captures the residual values declared by [`Self::zero_residual_types`] from the primal value `source`
    /// in a live `context`, returning them in declaration order. This is the value-level counterpart of
    /// [`Self::capture_zero_residuals`] used by reusable derivative callables, whose captured residuals are concrete
    /// values or tracers closed over by the callable rather than atoms of a program under construction. The default
    /// resolves each declared residual independently through [`Self::capture_zero_residual_value`], which lets
    /// operation families implement one identity-directed value-level capture primitive. Input-free families declare
    /// no residuals and therefore return an empty list without consulting `source`.
    fn capture_zero_residual_values<C: Context<Type = T, Operation = Self::Operation>>(
        context: &C,
        source: &C::Value,
        r#type: &T,
    ) -> Result<Vec<C::Value>, ProgramError> {
        Self::zero_residual_types(r#type)
            .into_iter()
            .enumerate()
            .map(|(index, residual_type)| {
                Self::capture_zero_residual_value(context, source, &residual_type)?.ok_or_else(|| {
                    ProgramError::MalformedProgram(format!(
                        "zero residual {index} of type {residual_type} cannot be captured from source of type {}",
                        source.r#type().as_ref(),
                    ))
                })
            })
            .collect()
    }

    /// Captures the single residual value declared at `residual_type` from `source`, or returns [`None`] when `source`
    /// does not carry the runtime quantity that residual names. This is the _identity-directed_ capture step used by
    /// [`Self::materialize_zero_from_residual_sources`], where the dimensions of one zero may have to be assembled from
    /// several unrelated values rather than read off one primal of exactly the zero's own type.
    ///
    /// Implementations must inspect `source`'s [`Type`] before staging anything and return [`None`] without side
    /// effects when it does not carry the named quantity, because the caller tries candidates in order and a
    /// speculative read would leave dead instructions behind. Input-free operation families declare no residuals
    /// and therefore never reach this function, so the default answers [`None`].
    #[inline]
    fn capture_zero_residual_value<C: Context<Type = T, Operation = Self::Operation>>(
        _context: &C,
        _source: &C::Value,
        _residual_type: &T,
    ) -> Result<Option<C::Value>, ProgramError> {
        Ok(None)
    }

    /// Returns the canonical zero operation for `r#type` and expands `residuals` into its input order. The default
    /// represents an input-free zero operation. Families whose zero consumes runtime dimensions override this function
    /// so that value-level binding, residualization, and builder-level staging share one operation assembly.
    #[inline]
    fn zero_operation_with_residuals<R: Clone>(
        r#type: T,
        residuals: &[R],
    ) -> Result<(Self::Operation, Vec<R>), ProgramError> {
        if !residuals.is_empty() {
            return Err(ProgramError::InvalidArgument {
                message: format!("input-free zero expected 0 residuals but got {}", residuals.len()),
            });
        }
        Ok((Self::provide(ZeroOperation::new(r#type), &[])?, Vec::new()))
    }

    /// Returns the value inside `zero`, materializing a structural [`MaybeZero::Zero`] whose [`Type`] cannot construct
    /// it alone by reading the runtime dimensions it names from the values in `sources`. This is the boundary form of
    /// the residual protocol. [`Self::capture_zero_residuals`] and [`Self::capture_zero_residual_values`] capture from
    /// _the_ primal, which every linearization site has in hand. A transform boundary often does not. A transposed
    /// control-flow instruction needs a real instruction input for the cotangent of a dead output, and the primal
    /// that pinned that output's extents is long out of scope. What is in scope is a set of peers (i.e., live sibling
    /// cotangents, known inputs, and first-class dimension inputs), among which the named runtime quantities are
    /// collectively available even when no single peer has the zero's type. This function therefore works _per declared
    /// residual_ rather than per exemplar: it asks each candidate in turn for one named quantity through
    /// [`Self::capture_zero_residual_value`] and assembles the zero from the answers.
    ///
    /// Being identity-directed rather than exemplar-directed is what makes it type-general. A tangent or cotangent type
    /// is derived from its primal's by [`DifferentiableType`], which rewrites element representation, layout, and
    /// sharding while preserving dimensions exactly, so requiring an exemplar of the zero's own type would reject every
    /// widened differential representation (e.g., an `f8e8m0fnu[n]` primal whose tangent is `f32[n]`). Naming the
    /// runtime quantity instead of matching the whole type accepts them all.
    ///
    /// The default keeps the type-only nullary zero for a type that declares no residuals, so a statically shaped
    /// program stages no additional instruction and its zero-producing marker keeps higher-order partial evaluation
    /// structural. Homogeneous array families override this function for symbolic zeros: without first-class dimension
    /// values, they require a source of exactly the requested type and bind
    /// [`ZeroLikeOperation`](crate::ZeroLikeOperation) on it. A declared residual that no candidate supplies, or a
    /// symbolic homogeneous zero with no exact-type source, produces [`ProgramError::UnsupportedOperation`] rather
    /// than a silently wrong-shaped zero.
    ///
    /// # Parameters
    ///
    ///   - `context`: [`Context`] in which the zero and any dimension reads are staged or computed.
    ///   - `zero`: Structural zero or live value to materialize.
    ///   - `sources`: Candidate values in scope at the boundary, searched in order for each declared residual.
    ///     The default consults them only for zero types that declare residuals; homogeneous symbolic zeros search
    ///     for an exact-type source instead.
    fn materialize_zero_from_residual_sources<
        'v,
        C: Context<Type = T, Value: 'v, Operation = Self::Operation> + Zero<C::Value>,
        I: IntoIterator<Item = &'v C::Value>,
    >(
        context: &C,
        zero: MaybeZero<C::Value>,
        sources: I,
    ) -> Result<C::Value, ProgramError> {
        let r#type = match zero {
            MaybeZero::Value(value) => return Ok(value),
            MaybeZero::Zero(r#type) => r#type,
        };
        let residual_types = Self::zero_residual_types(&r#type);
        if residual_types.is_empty() {
            return context.zero(&r#type);
        }
        let sources = sources.into_iter().collect::<Vec<_>>();
        let mut residuals = Vec::with_capacity(residual_types.len());
        for (index, residual_type) in residual_types.iter().enumerate() {
            let mut captured = None;
            for source in &sources {
                if let Some(value) = Self::capture_zero_residual_value(context, source, residual_type)? {
                    captured = Some(value);
                    break;
                }
            }
            let residual = captured.ok_or_else(|| ProgramError::UnsupportedOperation {
                message: format!(
                    "cannot materialize a zero of type {type} because no value in scope supplies the runtime \
                     extent {residual_type} that its residual {index} names",
                ),
            })?;
            if residual.r#type().as_ref() != residual_type {
                return Err(ProgramError::MalformedProgram(format!(
                    "zero residual {} has type {} but expected {}",
                    index,
                    residual.r#type().as_ref(),
                    residual_type,
                )));
            }
            residuals.push(residual);
        }
        let (operation, zero_inputs) = Self::zero_operation_with_residuals(r#type, residuals.as_slice())?;
        let mut outputs = context.bind(operation, Vec::new(), zero_inputs.as_slice())?;
        check_count!("output", outputs, 1, ProgramError);
        Ok(outputs.remove(0))
    }
}

/// Captures the runtime values needed to materialize a zero of `r#type` and validates the operation family's residual
/// protocol. [`ResidualZeroProvider::zero_residual_types`] declares the residual signature, while
/// [`ResidualZeroProvider::capture_zero_residual_values`] performs the operation-family-specific reads from `source`.
/// This helper calls both and verifies that capture returns exactly the declared number and types of values, in the
/// declared order. A disagreement is a malformed provider implementation and is reported as a
/// [`ProgramError::MalformedProgram`] before the residuals can construct a zero with incorrect runtime dimensions.
///
/// For example, suppose `r#type` is `zero[n, n, m]` and `source` is the corresponding primal array. An array IR
/// provider declares one dimension residual per distinct dynamic identity, `[dimension(n), dimension(m)]`, and captures
/// the runtime extents `[n, m]` from the first source axis carrying each identity. This helper validates those two
/// captured values. Later, [`ResidualZeroProvider::zero_operation_with_residuals`] expands them into the per-axis
/// input order `[n, n, m]`. A static zero declares and captures no residuals.
///
/// This function neither chooses which runtime dimensions to retain nor constructs the zero; those responsibilities
/// belong to the operation family. It only enforces the declaration/capture contract for concrete or tracer [`Value`]s.
/// The program-level [`AtomId`] capture path performs the corresponding validation where its atoms are staged.
///
/// # Parameters
///
///   - `context`: Context in which the provider reads residual values from `source`.
///   - `source`: Primal value whose runtime dimensions determine the zero.
///   - `r#type`: Type of the zero that will eventually consume the captured residuals.
///   - `site`: Description of the capture site included in malformed-provider diagnostics.
pub(crate) fn capture_and_validate_zero_residual_values<
    C: Context<Operation: ResidualZeroProvider<C::Type, Operation = C::Operation>>,
>(
    context: &C,
    source: &C::Value,
    r#type: &C::Type,
    site: &str,
) -> Result<Vec<C::Value>, ProgramError> {
    let expected_types = C::Operation::zero_residual_types(r#type);
    let residuals = C::Operation::capture_zero_residual_values(context, source, r#type)?;
    if residuals.len() != expected_types.len() {
        return Err(ProgramError::MalformedProgram(format!(
            "{} captured {} zero residuals but declared {}",
            site,
            residuals.len(),
            expected_types.len(),
        )));
    }
    for (index, (residual, expected_type)) in residuals.iter().zip(expected_types).enumerate() {
        if residual.r#type().as_ref() != &expected_type {
            return Err(ProgramError::MalformedProgram(format!(
                "{} zero residual {} has type {} but expected {}",
                site,
                index,
                residual.r#type().as_ref(),
                expected_type,
            )));
        }
    }
    Ok(residuals)
}

/// Diagnostic name of the differential boundary reconstructed by [`ZeroBoundaryReconstruction`]
/// (i.e., the tangents of the primal output boundary, returned by a _pushforward_ function).
const OUTPUT_TANGENT_BOUNDARY: &str = "output tangent boundary";

/// Reconstruction metadata for one zero leaf omitted from a compact derivative boundary.
/// This is only used as part of [`ZeroBoundaryReconstruction`].
#[derive(Clone)]
pub(crate) struct ZeroBoundaryLeaf<T: Type> {
    /// Position of the omitted zero in the complete public differential boundary.
    index: usize,

    /// Output tangent type of the omitted zero.
    r#type: T,

    /// Range of captured residuals consumed to materialize the omitted zero.
    residual_range: Range<usize>,
}

/// Residual values supplying runtime dimensions used to reconstruct the zero output tangents omitted from the compact
/// tangent program of a [`Pushforward`](crate::Pushforward).
///
/// Let a flattened primal output boundary have leaf types `T₁, …, Tₙ`, and let `D(Tᵢ)` denote the corresponding
/// tangent type. The executable tangent [`Program`](crate::Program) omits the output for `Tᵢ` in two cases. When
/// `D(Tᵢ)` is a _zero space_, it contains exactly one value, `0ᵢ`, and carrying a Single Static Assignment (SSA)
/// output for a value that cannot vary would add IR and ABI overhead without conveying information. When the tangent
/// of output `i` depends on no input tangent (e.g., the output of `stop_gradient` or of a constant), it is a structural
/// zero, and a program output for it would only carry a materialized zero and the residuals that size it. A pushforward
/// must still return a concrete `0ᵢ` for every omitted leaf when it rebuilds its complete public output tangent
/// boundary. Pullbacks do not use this type. They validate and then drop the cotangent seed of an omitted output and
/// return input cotangents whose types are zero differential spaces as structural zeros, which the consumer that owns
/// an extent source
/// materializes.
///
/// Static zeros can be constructed from their types alone. Dynamic zeros cannot. For example, the tangent of a primal
/// `u64[n]` output has type `zero[n]` which records the identity and bounds of `n`, but not its runtime extent. While
/// the primal output is available, linearization therefore captures the runtime values declared by
/// [`ResidualZeroProvider::zero_residual_types`] (e.g., the concrete value of `n`). This type stores the flattened
/// concatenation of those captured values in output-leaf order together with a sparse reconstruction plan for the
/// omitted leaves. [`Self::rebuild`] replays that plan to materialize each omitted `0ᵢ` and interleave it with the
/// live output tangents produced by the compact program.
///
/// These are _boundary reconstruction residuals_, not ordinary executable program residuals. They are retained beside
/// the reusable derivative callable and are consumed only while restoring its public boundary. They never become
/// otherwise-unused inputs of the derivative program. The wrapper retains the boundary size, the position and type of
/// every omitted zero, and the range of residuals that reconstructs it. The tangent mapping and primal boundary are
/// therefore consumed exactly once during capture and cannot be changed later during reconstruction.
pub(crate) struct ZeroBoundaryReconstruction<V: Value> {
    /// Residual values supplying runtime dimensions, flattened in zero leaf order and then in provider declaration order.
    residuals: Vec<V>,

    /// Number of leaves in the complete public differential boundary.
    boundary_size: usize,

    /// Sparse reconstruction plan containing one entry for every omitted boundary leaf, in boundary order.
    zero_leaves: Vec<ZeroBoundaryLeaf<V::Type>>,
}

impl<V: Value<Type: DifferentiableType>> ZeroBoundaryReconstruction<V> {
    /// Captures the runtime dimensions and reconstruction plan for every leaf of one differential boundary that the
    /// compact derivative program omits. For each primal output leaf type `Tᵢ`, the boundary type is its tangent type
    /// `D(Tᵢ)`. A leaf flagged in `tangent_output_slots` remains a live output of the compact derivative program and
    /// needs no entry in the stored plan. For every other leaf, this function captures and validates the runtime values
    /// declared by [`ResidualZeroProvider::zero_residual_types`] from the corresponding primal value, then records the
    /// leaf index, differential type, and captured residual range. Reconstruction therefore never needs the primal
    /// boundary or tangent mapping again.
    ///
    /// # Parameters
    ///
    ///   - `context`: Context in which the operation family reads runtime dimensions from the primal values.
    ///   - `primal_values`: Complete flattened primal boundary values in leaf order.
    ///   - `primal_types`: Complete flattened primal boundary types in the same order as `primal_values`.
    ///   - `tangent_output_slots`: One flag per primal boundary value, set when the compact derivative program has an
    ///     output for that leaf's tangent.
    ///
    /// # Errors
    ///
    /// Returns [`ProgramError::MalformedProgram`] if the primal value, type, and slot counts differ or if an operation
    /// family captures residual values whose count or types disagree with its declaration.
    pub(crate) fn capture<
        't,
        C: Context<Value = V, Type = V::Type, Operation: ResidualZeroProvider<C::Type, Operation = C::Operation>>,
        T: ExactSizeIterator<Item = &'t V::Type>,
    >(
        context: &C,
        primal_values: &[C::Value],
        primal_types: T,
        tangent_output_slots: &[bool],
    ) -> Result<Self, ProgramError>
    where
        V::Type: 't,
    {
        if primal_values.len() != primal_types.len() || primal_values.len() != tangent_output_slots.len() {
            return Err(ProgramError::MalformedProgram(format!(
                "{} has {} primal values, {} primal types, and {} tangent output slot flags",
                OUTPUT_TANGENT_BOUNDARY,
                primal_values.len(),
                primal_types.len(),
                tangent_output_slots.len(),
            )));
        }

        let mut residuals = Vec::new();
        let mut zero_leaves = Vec::new();
        for (index, ((value, primal_type), &has_slot)) in
            primal_values.iter().zip(primal_types).zip(tangent_output_slots).enumerate()
        {
            if !has_slot {
                let differential_type = primal_type.tangent()?;
                let residual_start = residuals.len();
                residuals.extend(capture_and_validate_zero_residual_values(
                    context,
                    value,
                    &differential_type,
                    OUTPUT_TANGENT_BOUNDARY,
                )?);
                zero_leaves.push(ZeroBoundaryLeaf {
                    index,
                    r#type: differential_type,
                    residual_range: residual_start..residuals.len(),
                });
            }
        }

        Ok(Self { residuals, boundary_size: primal_values.len(), zero_leaves })
    }

    /// Returns `true` when this reconstruction omits exactly the leaves that `tangent_output_slots` does not flag
    /// (i.e., when it was captured for a boundary with those tangent output slots).
    pub(crate) fn matches_tangent_output_slots(&self, tangent_output_slots: &[bool]) -> bool {
        tangent_output_slots.len() == self.boundary_size
            && self
                .zero_leaves
                .iter()
                .map(|leaf| leaf.index)
                .eq((0..self.boundary_size).filter(|&index| !tangent_output_slots[index]))
    }

    /// Returns this reconstruction with every retained residual replaced by the result of `map_fn`, so that the
    /// omitted zeros can be rebuilt in another context (e.g., after importing the residuals into a descendant context).
    /// The reconstruction plan is unchanged.
    pub(crate) fn try_map_residuals<W: Value<Type = V::Type>, F: FnMut(V) -> Result<W, ProgramError>>(
        &self,
        map_fn: F,
    ) -> Result<ZeroBoundaryReconstruction<W>, ProgramError> {
        Ok(ZeroBoundaryReconstruction {
            residuals: self.residuals.iter().cloned().map(map_fn).collect::<Result<Vec<_>, _>>()?,
            boundary_size: self.boundary_size,
            zero_leaves: self.zero_leaves.clone(),
        })
    }

    /// Rebuilds the complete output tangent boundary described by this instance, interleaving materialized omitted
    /// zero leaves with the compact tangent program's `live_values`. The boundary size, zero leaf positions, tangent
    /// types, and residual partitions were fixed and validated by [`Self::capture`]. Reconstruction consequently needs
    /// only the context in which to bind each zero and the live values produced by the compact tangent program.
    ///
    /// # Parameters
    ///
    ///   - `context`: Context in which residual-backed zero operations are bound.
    ///   - `live_values`: Output tangents for every boundary leaf that the compact program produces, in boundary order.
    ///
    /// # Errors
    ///
    /// Returns a [`ProgramError`] if a zero cannot be materialized or if `live_values` does not contain exactly one
    /// value for every boundary leaf that the compact program produces.
    pub(crate) fn rebuild<
        C: Context<Value = V, Type = V::Type, Operation: ResidualZeroProvider<C::Type, Operation = C::Operation>>,
        I: IntoIterator<Item = C::Value>,
    >(
        &self,
        context: &C,
        live_values: I,
    ) -> Result<Vec<C::Value>, ProgramError> {
        let mut live_values = live_values.into_iter();
        let mut zero_leaves = self.zero_leaves.iter().peekable();
        let mut values = Vec::with_capacity(self.boundary_size);
        for index in 0..self.boundary_size {
            let value = match zero_leaves.next_if(|leaf| leaf.index == index) {
                Some(zero_leaf) => {
                    let residuals = self.residuals.get(zero_leaf.residual_range.clone()).unwrap();
                    let (operation, zero_inputs) =
                        C::Operation::zero_operation_with_residuals(zero_leaf.r#type.clone(), residuals)?;
                    let mut outputs = context.bind(operation, Vec::new(), zero_inputs.as_slice())?;
                    check_count!("output", outputs, 1, ProgramError);
                    outputs.remove(0)
                }
                None => live_values.next().ok_or_else(|| {
                    ProgramError::MalformedProgram(format!(
                        "{OUTPUT_TANGENT_BOUNDARY} omitted a nonzero differential value",
                    ))
                })?,
            };
            values.push(value);
        }
        if live_values.next().is_some() {
            return Err(ProgramError::MalformedProgram(format!(
                "{OUTPUT_TANGENT_BOUNDARY} produced too many nonzero differential values",
            )));
        }
        Ok(values)
    }
}

#[cfg(test)]
mod tests {
    use indoc::indoc;
    use pretty_assertions::assert_eq;

    use crate::arrays::{
        Array, ArrayIrOperation, ArrayIrType, ArrayIrValue, ArrayOperation, ArrayType, DataType, Dimension,
        DimensionBounds, DimensionType, DimensionVariable, Shape,
    };
    use crate::contexts::{EagerContext, StagingContext};
    use crate::parameters::Placeholder;
    use crate::programs::{AtomId, MaybeZero, ProgramBuilder, ProgramError, Typed};
    use crate::tracing::TracingContext;

    use super::*;

    type TestOperation = ArrayIrOperation<Array>;
    type TestContext = TracingContext<ArrayIrValue<Array>, ArrayIrOperation<Array>>;

    #[test]
    fn test_residual_zero_provider_input_free_defaults() {
        let r#type = ArrayType::scalar(DataType::F64);

        // An input-free operation family (reached through the blanket implementation) declares no residuals, and
        // both capture hooks record nothing: the builder-level hook stages no instructions and the value-level hook
        // returns no values.
        assert_eq!(ArrayOperation::<Array>::zero_residual_types(&r#type), Vec::<ArrayType>::new());
        let mut builder = ProgramBuilder::<Array, ArrayOperation<Array>>::new();
        let source = builder.add_input(r#type.clone());
        assert_eq!(ArrayOperation::<Array>::capture_zero_residuals(&mut builder, source, &r#type), Ok(Vec::new()));
        assert!(builder.instructions().is_empty());
        let context = EagerContext::<Array, ArrayOperation<Array>>::new();
        assert_eq!(
            ArrayOperation::<Array>::capture_zero_residual_values(&context, &Array::scalar(3.0).unwrap(), &r#type),
            Ok(Vec::new()),
        );

        // Spending no residuals assembles the type-only zero, which the transposition path stages normally.
        let (operation, zero_inputs) =
            ArrayOperation::<Array>::zero_operation_with_residuals(r#type.clone(), &[] as &[AtomId]).unwrap();
        let zero = builder.add_instruction(operation, Vec::new(), zero_inputs, None).unwrap()[0];
        let program =
            builder.build::<Vec<Array>, Vec<Array>>(vec![zero], vec![Placeholder], vec![Placeholder]).unwrap();
        assert_eq!(program.interpret(vec![Array::scalar(3.0).unwrap()]), Ok(vec![Array::scalar(0.0).unwrap()]));

        // The fail-loud default rejects unexpected residuals instead of ignoring them, so a mismatched
        // linearize/transpose pairing cannot be silently accepted.
        let mut builder = ProgramBuilder::<Array, ArrayOperation<Array>>::new();
        let residual = builder.add_input(r#type.clone());
        assert_eq!(
            ArrayOperation::<Array>::zero_operation_with_residuals(r#type, &[residual]).map(|_| ()),
            Err(ProgramError::InvalidArgument {
                message: "input-free zero expected 0 residuals but got 1".to_string(),
            }),
        );
        assert!(builder.instructions().is_empty());
    }

    #[test]
    fn test_residual_zero_provider_captures_zero_residual_values() {
        let first = DimensionVariable::new("first", DimensionBounds::positive(Some(8)).unwrap());
        let second = DimensionVariable::new("second", DimensionBounds::positive(Some(8)).unwrap());
        let primal_type = ArrayType::new(
            DataType::F8E8M0FNU,
            Shape::new(vec![
                Dimension::Dynamic(first.clone()),
                Dimension::Dynamic(first.clone()),
                Dimension::Dynamic(second.clone()),
            ]),
        );
        let tangent_type = ArrayIrType::Array(primal_type.tangent().unwrap());
        let context = TestContext::new();
        let primal = context.input(primal_type.into());

        // The default bulk value capture resolves each declared residual through the singular hook. Distinct
        // identities retain first-occurrence order, repeated identities share one residual, and the source may use a
        // different element representation than the zero being constructed.
        let residuals = TestOperation::capture_zero_residual_values(&context, &primal, &tangent_type).unwrap();
        assert_eq!(
            residuals.iter().map(|residual| residual.r#type().into_owned()).collect::<Vec<_>>(),
            vec![
                ArrayIrType::Dimension(DimensionType::from(first)),
                ArrayIrType::Dimension(DimensionType::from(second)),
            ],
        );
        let builder = context.builder().borrow();
        let [first, second] = builder.instructions() else {
            panic!("expected two dimension-size instructions");
        };
        assert!(matches!(first.operation(), ArrayIrOperation::DimensionSize(operation) if operation.axis() == 0));
        assert!(matches!(second.operation(), ArrayIrOperation::DimensionSize(operation) if operation.axis() == 2));
        assert_eq!(residuals[0].atom_id(), Ok(first.outputs()[0]));
        assert_eq!(residuals[1].atom_id(), Ok(second.outputs()[0]));
    }

    #[test]
    fn test_residual_zero_provider_materializes_zero_from_residual_sources() {
        // The boundary form of the residual protocol assembles a zero's runtime extents from the values in scope,
        // one named quantity at a time. This is what makes it type-general where exemplar matching was not: a widened
        // differential representation has no live value of its own type anywhere, and a scan's stacked cotangent has
        // its extents split across a first-class dimension input and a per-iteration peer.
        let length = DimensionVariable::new("length", DimensionBounds::positive(Some(8)).unwrap());
        let k = DimensionVariable::new("k", DimensionBounds::positive(Some(8)).unwrap());
        let context = TestContext::new();

        // A live value is returned unchanged and stages nothing.
        let live = context.input(ArrayType::scalar(DataType::F64).into());
        let materialized =
            TestOperation::materialize_zero_from_residual_sources(&context, MaybeZero::Value(live.clone()), &[])
                .unwrap();
        assert_eq!(materialized.atom_id().unwrap(), live.atom_id().unwrap());
        assert!(context.builder().borrow().instructions().is_empty());

        // An identity-free type declares no residuals and keeps the nullary zero, consulting no source.
        let static_type = ArrayType::new(DataType::F64, Shape::new(vec![Dimension::Static(2)]));
        TestOperation::materialize_zero_from_residual_sources(
            &context,
            MaybeZero::Zero(static_type.clone().into()),
            &[],
        )
        .unwrap();

        // A widened differential representation: the `f32` tangent of an `f8e8m0fnu[k]` primal has no live value of its
        // own type, yet the primal names the extent `k` and therefore supplies it.
        let narrow_type = ArrayType::new(DataType::F8E8M0FNU, Shape::new(vec![Dimension::Dynamic(k.clone())]));
        let narrow_primal = context.input(narrow_type.clone().into());
        let widened_tangent_type = narrow_type.tangent().unwrap();
        assert_eq!(widened_tangent_type.data_type(), DataType::F32);
        let widened = TestOperation::materialize_zero_from_residual_sources(
            &context,
            MaybeZero::Zero(widened_tangent_type.clone().into()),
            std::slice::from_ref(&narrow_primal),
        )
        .unwrap();
        assert_eq!(widened.r#type().as_ref(), &ArrayIrType::Array(widened_tangent_type));

        // The shape of a scan's stacked output: no peer has the `f64[length, k]` type, but the runtime length input is
        // a first-class dimension that is reused directly and a per-iteration peer names `k` on its own axis `0`.
        let stacked_type = ArrayType::new(
            DataType::F64,
            Shape::new(vec![Dimension::Dynamic(length.clone()), Dimension::Dynamic(k.clone())]),
        );
        let runtime_length = context.input(DimensionType::from(length.clone()).into());
        let peer = context.input(ArrayType::new(DataType::F64, Shape::new(vec![Dimension::Dynamic(k)])).into());
        let stacked = TestOperation::materialize_zero_from_residual_sources(
            &context,
            MaybeZero::Zero(stacked_type.clone().into()),
            [&runtime_length, &peer],
        )
        .unwrap();
        assert_eq!(stacked.r#type().as_ref(), &ArrayIrType::Array(stacked_type.clone()));
        let program = context
            .builder()
            .borrow()
            .clone()
            .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(
                vec![stacked.atom_id().unwrap()],
                vec![Placeholder; 4],
                vec![Placeholder],
            )
            .unwrap();
        assert_eq!(
            program.to_string(),
            indoc! {"
                lambda %0:f64[], %2:f8e8m0fnu[k], %5:dimension<length ∈ [1, 8)>, %6:f64[k] .
                let %1:f64[2] = zero [type=f64[2]]
                    %3:dimension<k ∈ [1, 8)> = dimension_size [axis=0] %2
                    %4:f32[k] = zero [type=f32[k]] %3
                    %7:dimension<k ∈ [1, 8)> = dimension_size [axis=0] %6
                    %8:f64[length, k] = zero [type=f64[length, k]] %5 %7
                in (%8)
            "}
            .trim_end(),
        );

        // A named quantity that no candidate carries is a loud diagnostic rather than a wrong-shaped zero.
        let error = TestOperation::materialize_zero_from_residual_sources(
            &context,
            MaybeZero::Zero(stacked_type.into()),
            std::slice::from_ref(&peer),
        )
        .unwrap_err();
        assert_eq!(
            error,
            ProgramError::UnsupportedOperation {
                message: "cannot materialize a zero of type f64[length, k] because no value in scope supplies the \
                          runtime extent dimension<length ∈ [1, 8)> that its residual 0 names"
                    .to_string(),
            },
        );
    }

    #[test]
    fn test_zero_boundary_reconstruction_reconstructs_dynamic_zero() {
        let extent = DimensionVariable::new("extent", DimensionBounds::positive(Some(8)).unwrap());
        let key_type = ArrayType::new(DataType::U64, Shape::new(vec![Dimension::Dynamic(extent)]));
        let accumulator_type = ArrayType::scalar(DataType::F64);
        let context = TracingContext::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
        let key = context.input(key_type.clone().into());
        let accumulator = context.input(accumulator_type.clone().into());
        let primal_values = vec![key, accumulator.clone()];
        let primal_types = vec![key_type.clone().into(), accumulator_type.into()];

        // Capture retains the key's dynamic extent and records that only the accumulator tangent remains live in the
        // compact output boundary. Rebuild must recover the omitted key tangent from that stored plan.
        let reconstruction =
            ZeroBoundaryReconstruction::capture(&context, &primal_values, primal_types.iter(), &[false, true]).unwrap();
        let outputs = reconstruction.rebuild(&context, [accumulator.clone()]).unwrap();
        let key_tangent_type = ArrayIrType::Array(key_type.tangent().unwrap());
        assert_eq!(outputs.len(), 2);
        assert_eq!(outputs[0].r#type().as_ref(), &key_tangent_type);
        assert_eq!(outputs[1].atom_id(), accumulator.atom_id());

        // The captured dimension-size result is the sole input of the dynamic zero constructor, proving that the
        // stored residual range—not a type-only zero—is used during reconstruction.
        let builder = context.builder().borrow();
        assert_eq!(builder.instructions().len(), 2);
        assert!(matches!(builder.instructions()[0].operation(), ArrayIrOperation::DimensionSize(_)));
        assert!(matches!(builder.instructions()[1].operation(), ArrayIrOperation::Zero(_)));
        assert_eq!(builder.instructions()[1].inputs(), builder.instructions()[0].outputs());
    }

    #[test]
    fn test_zero_boundary_reconstruction_rebuild() {
        // The boundary interleaves live leaves (`f64`) with zero-space leaves (`bool` and `i32`).
        let context = TracingContext::<Array, ArrayOperation<Array>>::new();
        let primal_types = vec![
            ArrayType::scalar(DataType::F64),
            ArrayType::scalar(DataType::Boolean),
            ArrayType::scalar(DataType::F64),
            ArrayType::scalar(DataType::I32),
        ];
        let primal_values = primal_types.iter().map(|r#type| context.input(r#type.clone())).collect::<Vec<_>>();
        let reconstruction = ZeroBoundaryReconstruction::capture(
            &context,
            &primal_values,
            primal_types.iter(),
            &[true, false, true, false],
        )
        .unwrap();

        // Live values fill the nonzero-space leaves in order, and each zero-space leaf keeps its boundary index
        // with a freshly materialized zero of its tangent type.
        let live_values =
            [context.input(ArrayType::scalar(DataType::F64)), context.input(ArrayType::scalar(DataType::F64))];
        let leaves = reconstruction.rebuild(&context, live_values.clone()).unwrap();
        assert_eq!(
            leaves.iter().map(|leaf| leaf.r#type().into_owned()).collect::<Vec<_>>(),
            vec![
                ArrayType::scalar(DataType::F64),
                ArrayType::scalar(DataType::Boolean).tangent().unwrap(),
                ArrayType::scalar(DataType::F64),
                ArrayType::scalar(DataType::I32).tangent().unwrap(),
            ],
        );
        assert_eq!(leaves[0].atom_id(), live_values[0].atom_id());
        assert_eq!(leaves[2].atom_id(), live_values[1].atom_id());
        assert_eq!(context.builder().borrow().instructions().len(), 2);
    }

    #[test]
    fn test_zero_boundary_reconstruction_rebuilds_structural_zero() {
        let extent = DimensionVariable::new("extent", DimensionBounds::positive(Some(8)).unwrap());
        let value_type = ArrayType::new(DataType::F64, Shape::new(vec![Dimension::Dynamic(extent)]));
        let context = TracingContext::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
        let stopped = context.input(value_type.clone().into());
        let live = context.input(value_type.clone().into());
        let primal_values = vec![stopped, live.clone()];
        let primal_types = vec![ArrayIrType::from(value_type.clone()), ArrayIrType::from(value_type.clone())];

        // A leaf without a tangent slot is omitted even though its tangent space is not a zero space (e.g., the output
        // of `stop_gradient`). Capture reads its extent from the primal value and rebuild materializes a sized zero.
        let reconstruction =
            ZeroBoundaryReconstruction::capture(&context, &primal_values, primal_types.iter(), &[false, true]).unwrap();
        assert!(reconstruction.matches_tangent_output_slots(&[false, true]));
        assert!(!reconstruction.matches_tangent_output_slots(&[true, true]));
        assert!(!reconstruction.matches_tangent_output_slots(&[false]));
        let outputs = reconstruction.rebuild(&context, [live.clone()]).unwrap();
        assert_eq!(outputs[0].r#type().as_ref(), &ArrayIrType::from(value_type));
        assert_eq!(outputs[1].atom_id(), live.atom_id());
        let builder = context.builder().borrow();
        assert_eq!(builder.instructions().len(), 2);
        assert!(matches!(builder.instructions()[0].operation(), ArrayIrOperation::DimensionSize(_)));
        assert!(matches!(builder.instructions()[1].operation(), ArrayIrOperation::Zero(_)));

        // Mismatched boundary metadata is rejected before anything is captured.
        drop(builder);
        assert_eq!(
            ZeroBoundaryReconstruction::capture(&context, &primal_values, primal_types.iter(), &[true]).map(|_| ()),
            Err(ProgramError::MalformedProgram(
                "output tangent boundary has 2 primal values, 2 primal types, and 1 tangent output slot flags"
                    .to_string(),
            )),
        );
    }

    #[test]
    fn test_zero_boundary_reconstruction_reports_stored_boundary() {
        let context = EagerContext::<Array, ArrayOperation<Array>>::new();
        let primal = Array::scalar(3.0).unwrap();
        let primal_type = ArrayType::scalar(DataType::F64);

        // The reconstruction identifies a missing compact-program result without a caller-supplied diagnostic context.
        let output_tangent = ZeroBoundaryReconstruction::capture(
            &context,
            std::slice::from_ref(&primal),
            std::iter::once(&primal_type),
            &[true],
        )
        .unwrap();
        assert_eq!(
            output_tangent.rebuild(&context, Vec::new()),
            Err(ProgramError::MalformedProgram(
                "output tangent boundary omitted a nonzero differential value".to_string(),
            )),
        );

        // It also identifies an excessive compact-program result.
        assert_eq!(
            output_tangent.rebuild(&context, [Array::scalar(1.0).unwrap(), Array::scalar(2.0).unwrap()]),
            Err(ProgramError::MalformedProgram(
                "output tangent boundary produced too many nonzero differential values".to_string(),
            )),
        );
    }
}
