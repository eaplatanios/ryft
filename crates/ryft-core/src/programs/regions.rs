//! Contains machinery for representing and working with [`Program`] _regions_.
//!
//! A [`Program`] owns one arena of sealed [`Region`]s. Each region has its own [`Atom`] table, [`Instruction`]
//! sequence, and ordered input/output boundary, while [`RegionId`]s identify roots within that arena. Instructions
//! attach nested computations by storing region IDs in [`Operation`]-defined order. Reusing one ID preserves sharing.
//! Equal computations built independently remain distinct regions.
//!
//! [`RegionRef`] borrows a root together with its complete source arena. It supports inspection without cloning and
//! can materialize the reachable region graph as an owned [`Program`] through [`RegionRef::to_program`]. Regions are
//! sealed before attachment to an [`Instruction`]/[`Program`], and so borrowed views remain immutable and recursively
//! derived metadata such as [`EffectClasses`] cannot become stale.
//!
//! [`RegionInterface`] is the type-and-effect summary passed to [`Operation::infer_output_types`]. It deliberately
//! exposes a region boundary without exposing the region body. [`Operation::input_region_provenance`] returns an
//! [`InputRegionProvenance`] describing instruction input correspondence, local creation, or unspecified provenance
//! for a region input. [`OutputRegionProvenance`] identifies both the attached region and its output when an operation
//! output originates there rather than directly from that [`Instruction`].
//!
//! Operation rules receive application-scoped structural access to attached [`Region`]s through [`RegionDriver`]s.
//! Binding applications supply their complete ordered region sequence as [`AttachedRegions`], one concrete type whose
//! variants carry owned programs, borrowed regions of a replayed instruction, shared callees (e.g., a Just-In-Time
//! compiled function), or nothing, so that every context boundary and rule body is compiled once per context rather
//! than once per way of supplying regions. [`EmptyRegionDriver`] supplies the read-side contract, and a transform
//! driver that performs no recursion, for applications with no attached regions (e.g., direct rule invocations).

use std::borrow::Cow;
use std::cell::RefCell;
use std::collections::{HashMap, VecDeque};
use std::convert::Infallible;
use std::fmt::{Debug, Display};
use std::hash::{Hash, Hasher};
use std::ops::Index;
use std::rc::{Rc, Weak};
use std::sync::{Arc, OnceLock};

use serde::Serialize;

use crate::parameters::{Parameter, Placeholder};
use crate::programs::ProgramError;
use crate::programs::atoms::{Atom, AtomId};
use crate::programs::builders::ProgramBuilder;
use crate::programs::effects::{EffectClass, EffectClassOccurrence, EffectClasses, EffectsSummary};
use crate::programs::identities::{TypeIdentityPosition, TypeIdentityRenaming, TypeIdentitySignature};
use crate::programs::instructions::{Instruction, InstructionId};
use crate::programs::operations::Operation;
use crate::programs::programs::Program;
use crate::programs::transforms::{RegionContentIdentity, RegionTransformCache, Transform, TransformArtifact};
use crate::programs::types::{Type, TypeError, Typed};
use crate::programs::values::{LiteralIdentity, Value};

/// Unique identifier for a [`Region`] within a [`Program`]. [`RegionId`]s are stable indexes into a [`Program`]'s
/// region arena. Like [`AtomId`]s, they are meaningful only against the [`Program`] they were derived from.
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct RegionId {
    /// Zero-based index of the corresponding [`Region`] inside the owning [`Program`]'s region arena.
    index: usize,
}

impl RegionId {
    /// Creates a new [`RegionId`] from the provided zero-based region-arena index.
    #[inline]
    pub fn new(index: usize) -> Self {
        Self { index }
    }

    /// Returns the zero-based index of the corresponding [`Region`] inside the owning [`Program`]'s region arena.
    #[inline]
    pub fn index(self) -> usize {
        self.index
    }
}

impl Display for RegionId {
    #[inline]
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(formatter, "^{}", self.index)
    }
}

/// Computation region inside a [`Program`]'s region arena. Every region owns its own [`Atom`] table, [`Instruction`]
/// sequence, and input/output boundary. The public program entry point and every nested computation are [`Region`]s in
/// the same arena. [`Instruction`]s reference them by [`RegionId`], and regions may be shared. Furthermore, regions are
/// _sealed_ meaning that a region referenced by an instruction can never change after that instruction is built.
#[derive(Clone, Debug)]
pub struct Region<V: Typed + Parameter, O> {
    /// [`Atom`]s contained in this [`Region`], in the order in which they will be evaluated.
    pub(crate) atoms: Vec<Atom<V>>,

    /// [`AtomId`]s of the [`Atom`]s that correspond to the inputs of this [`Region`].
    pub(crate) input_ids: Vec<AtomId>,

    /// [`AtomId`]s of the [`Atom`]s that correspond to the outputs of this [`Region`].
    pub(crate) output_ids: Vec<AtomId>,

    /// Ordered sequence of [`Instruction`]s that make up the computational graph of this [`Region`].
    pub(crate) instructions: Vec<Instruction<O>>,

    /// [`RegionTransformCache`] that contains structural transforms already derived from this [`Region`]'s contents
    /// through [`RegionRef::transform`], shared only with copies preserving this region's complete reachable contents.
    pub(crate) transform_cache: RegionTransformCache<V, O>,
}

impl<V: Typed + Parameter, O> Region<V, O> {
    /// Creates a new [`Region`].
    #[inline]
    pub fn new(
        atoms: Vec<Atom<V>>,
        input_ids: Vec<AtomId>,
        output_ids: Vec<AtomId>,
        instructions: Vec<Instruction<O>>,
    ) -> Self {
        Self { atoms, input_ids, output_ids, instructions, transform_cache: RegionTransformCache::new() }
    }

    /// Returns the [`Atom`]s contained in this [`Region`], in the order in which they will be evaluated.
    #[inline]
    pub fn atoms(&self) -> &[Atom<V>] {
        &self.atoms
    }

    /// Returns the [`AtomId`]s of the [`Atom`]s that correspond to the inputs of this [`Region`].
    #[inline]
    pub fn input_ids(&self) -> &[AtomId] {
        &self.input_ids
    }

    /// Returns the [`Type`]s of the inputs of this [`Region`], in boundary order.
    #[inline]
    pub fn input_types(&self) -> Vec<V::Type> {
        self.input_ids.iter().map(|input| self.atoms[input.index()].r#type().into_owned()).collect()
    }

    /// Returns the [`AtomId`]s of the [`Atom`]s that correspond to the outputs of this [`Region`].
    #[inline]
    pub fn output_ids(&self) -> &[AtomId] {
        &self.output_ids
    }

    /// Returns the [`Type`]s of the outputs of this [`Region`], in boundary order.
    #[inline]
    pub fn output_types(&self) -> Vec<V::Type> {
        self.output_ids.iter().map(|output| self.atoms[output.index()].r#type().into_owned()).collect()
    }

    /// Returns the ordered sequence of [`Instruction`]s that make up the computational graph of this [`Region`].
    #[inline]
    pub fn instructions(&self) -> &[Instruction<O>] {
        &self.instructions
    }

    /// Returns a vector that has the same length as this [`Region`]'s [`Atom`] table and contains, for every atom, the
    /// index of the [`Instruction`] that produces it. [`None`] is used for inputs and constants.
    pub(crate) fn instruction_by_output(&self) -> Vec<Option<usize>> {
        let mut instruction_by_output = vec![None; self.atoms.len()];
        for (instruction_index, instruction) in self.instructions.iter().enumerate() {
            for output in instruction.outputs().iter().copied() {
                if let Some(slot) = instruction_by_output.get_mut(output.index()) {
                    *slot = Some(instruction_index);
                }
            }
        }
        instruction_by_output
    }

    /// Returns the [`RegionContentIdentity`] of this [`Region`]'s complete reachable contents, which lets callers key
    /// structures derived from this region without comparing region bodies. Refer to [`RegionContentIdentity`] for
    /// when copies share an identity and when it may be compared.
    #[inline]
    pub fn content_identity(&self) -> RegionContentIdentity<V, O> {
        self.transform_cache.identity()
    }

    /// Returns this [`Region`] after simultaneously renaming [`TypeIdentity`](crate::TypeIdentity)s in its [`Atom`]s,
    /// constants, and [`Operation`]s/[`Instruction`]s.
    pub fn rename_type_identities(
        &self,
        renaming: &TypeIdentityRenaming<<V::Type as Type>::Identity>,
    ) -> Result<Self, ProgramError>
    where
        V: Value,
        O: Operation<Type = V::Type>,
    {
        let atoms = self
            .atoms
            .iter()
            .map(|atom| match atom {
                Atom::Variable(r#type) => Ok(Atom::Variable(r#type.rename_identities(renaming)?)),
                Atom::Constant(value) => Ok(Atom::Constant(value.rename_type_identities(renaming)?)),
            })
            .collect::<Result<Vec<_>, ProgramError>>()?;
        let instructions = self
            .instructions
            .iter()
            .map(|instruction| {
                Ok(Instruction::new(
                    instruction.operation().rename_type_identities(renaming)?,
                    instruction.inputs().to_vec(),
                    instruction.outputs().to_vec(),
                    instruction.regions().to_vec(),
                )
                .with_provenance(instruction.provenance().clone()))
            })
            .collect::<Result<Vec<_>, ProgramError>>()?;
        Ok(Self::new(atoms, self.input_ids.clone(), self.output_ids.clone(), instructions))
    }

    /// Returns the signature from [`Self::type_identities`] without its constant dependencies.
    #[cfg(test)]
    pub(crate) fn type_identity_signature(
        &self,
    ) -> Result<TypeIdentitySignature<<V::Type as Type>::Identity>, TypeError>
    where
        O: Operation<Type = V::Type>,
    {
        self.type_identities().map(|(signature, _)| signature)
    }

    /// Derives this [`Region`]'s closed [`TypeIdentitySignature`] and [`ConstantTypeDependencies`].
    /// [`RegionRef::type_identity_signature`] exposes the retained signature.
    ///
    /// A definition-position constant establishes one immutable internal identity. A result definition whose
    /// [`TypeIdentity`](crate::TypeIdentity) occurs on an instruction input forwards that available identity, while
    /// any other result definition establishes one fresh internal identity. An operation can explicitly share one
    /// identity across result references and repeated intrinsic definitions via [`Operation::defined_type_identities`].
    /// Every result reference must either forward an instruction input identity or refer to an identity established
    /// by this instruction.
    fn type_identities(
        &self,
    ) -> Result<
        (TypeIdentitySignature<<V::Type as Type>::Identity>, ConstantTypeDependencies<<V::Type as Type>::Identity>),
        TypeError,
    >
    where
        O: Operation<Type = V::Type>,
    {
        // Region inputs establish the identities that are available at entry. Preserve first-occurrence order and
        // record each identity once even when several input types refer to the same dynamic quantity. Note that the
        // complete ordered signature is also the dominance environment while walking the region. Every identity
        // appended after `input_count` is established internally, so one vector records availability and retains
        // the final input/internal partition without copying identities into parallel collections. Each mention is
        // also recorded with the position of its identity, so that the inputs that establish an identity can be
        // listed later without visiting the input types again.
        let mut identities = Vec::new();
        let mut input_mentions = Vec::new();
        for input in &self.input_ids {
            let first_mention = input_mentions.len();
            for (_, identity) in self.atoms[input.index()].r#type().identities() {
                let position = identities.iter().position(|candidate| candidate == identity).unwrap_or_else(|| {
                    identities.push(identity.clone());
                    identities.len() - 1
                });

                // An input whose type mentions an identity several times is recorded once for it.
                if !input_mentions[first_mention..].contains(&(position, *input)) {
                    input_mentions.push((position, *input));
                }
            }
        }

        let input_count = identities.len();

        // A definition-position occurrence on a constant establishes one immutable Single Static Assignment (SSA) value
        // just like a definition-position instruction result. Process all such definitions before constant references
        // so the atom-table order does not impose an artificial dominance relationship among constants.
        let mut defining_constants = Vec::new();
        self.atoms.iter().enumerate().try_for_each(|(index, atom)| {
            let Some(value) = atom.as_constant() else {
                return Ok(());
            };

            let r#type = value.r#type();
            r#type.identities().try_for_each(|(position, identity)| {
                if position != TypeIdentityPosition::Definition {
                    return Ok(());
                }

                if identities.contains(identity) {
                    return Err(TypeError::invalid(format!(
                        "constant type defines identity {identity} more than once in this region",
                    )));
                }

                identities.push(identity.clone());
                defining_constants.push(AtomId::new(index));

                Ok(())
            })
        })?;

        // Reference-position constant metadata must refer to an identity supplied by the boundary or defined by a
        // constant. Constants cannot depend on instruction results because all constants exist before execution.
        // Each of these references is recorded as a dependency of the constant on the atoms that establish the
        // identity, because no use of an atom expresses it. The mentions of the inputs are grouped by identity when
        // the first constant refers to an identity of the boundary, which keeps their order within each identity.
        let mut dependencies = ConstantTypeDependencies { references: Vec::new(), identities: Vec::new() };
        let mut dependency_identities = Vec::new();
        let mut input_mentions_are_grouped = false;
        self.atoms.iter().enumerate().try_for_each(|(index, atom)| {
            let Some(value) = atom.as_constant() else {
                return Ok(());
            };

            let constant = AtomId::new(index);
            let r#type = value.r#type();
            r#type.identities().try_for_each(|(position, identity)| {
                if position != TypeIdentityPosition::Reference {
                    return Ok(());
                }

                let Some(position) = identities.iter().position(|candidate| candidate == identity) else {
                    return Err(TypeError::invalid(format!(
                        "constant type references identity {identity} which is not established by a region input",
                    )));
                };

                if position >= input_count && defining_constants[position - input_count] == constant {
                    return Ok(());
                }

                if dependency_identities.is_empty() {
                    dependency_identities.resize(identities.len(), None);
                }

                let dependency_identity = *dependency_identities[position].get_or_insert_with(|| {
                    let providers = if position >= input_count {
                        vec![defining_constants[position - input_count]]
                    } else {
                        if !std::mem::replace(&mut input_mentions_are_grouped, true) {
                            input_mentions.sort_by_key(|(position, _)| *position);
                        }

                        let first = input_mentions.partition_point(|(candidate, _)| *candidate < position);
                        let count = input_mentions[first..].partition_point(|(candidate, _)| *candidate == position);
                        input_mentions[first..first + count].iter().map(|(_, input)| *input).collect()
                    };
                    dependencies.identities.push((identity.clone(), providers));
                    dependencies.identities.len() - 1
                });

                if dependencies.references.last() != Some(&(constant, dependency_identity)) {
                    dependencies.references.push((constant, dependency_identity));
                }

                Ok(())
            })
        })?;

        // The record lives as long as the sealed region, so it keeps no spare capacity.
        dependencies.references.shrink_to_fit();
        dependencies.identities.shrink_to_fit();

        // Instructions are already in evaluation order, so processing them sequentially turns availability into a
        // simple dominance check: inputs may use only identities established by the boundary or an earlier result.
        self.instructions.iter().try_for_each(|instruction| {
            // Collect the identities consumed by this instruction while rejecting any input reference that appears
            // before its definition. Result occurrences matching these identities are forwarders, not new definitions.
            let mut input_identities = Vec::new();
            instruction.inputs().iter().try_for_each(|input| {
                let r#type = self.atoms[input.index()].r#type();
                r#type.identities().try_for_each(|(_, identity)| {
                    if !identities.contains(identity) {
                        return Err(TypeError::invalid(format!(
                            "operation `{}` input type references identity {} before its definition",
                            instruction.operation().name(),
                            identity,
                        )));
                    }
                    if !input_identities.contains(identity) {
                        input_identities.push(identity.clone());
                    }
                    Ok(())
                })
            })?;

            // Explicit declarations establish a single operation-owned identity across all its output occurrences.
            // They also authorize shared intrinsic definition positions, for example aliases exported by one call.
            let declarations = instruction.operation().defined_type_identities();
            for (index, identity) in declarations.iter().enumerate() {
                if declarations[..index].contains(identity) {
                    return Err(TypeError::invalid(format!(
                        "operation `{}` declares type identity {} more than once",
                        instruction.operation().name(),
                        identity,
                    )));
                }

                if !instruction.outputs().iter().any(|output| {
                    self.atoms[output.index()].r#type().identities().any(|(_, candidate)| candidate == identity)
                }) {
                    return Err(TypeError::invalid(format!(
                        "operation `{}` declares type identity {} which does not occur on an output",
                        instruction.operation().name(),
                        identity,
                    )));
                }
            }

            // Process intrinsic and explicitly declared definitions in output-occurrence order. A definition also
            // present on an input forwards that identity. Explicit declarations share one definition; undeclared
            // repeated definition positions retain the duplicate-definition error.
            let mut defined_identities = Vec::new();
            instruction.outputs().iter().try_for_each(|output| {
                let r#type = self.atoms[output.index()].r#type();
                r#type.identities().try_for_each(|(position, identity)| {
                    let declared_definition =
                        position == TypeIdentityPosition::Reference && declarations.contains(identity);
                    if (position != TypeIdentityPosition::Definition && !declared_definition)
                        || input_identities.contains(identity)
                        || (declarations.contains(identity) && defined_identities.contains(identity))
                    {
                        return Ok(());
                    }
                    if identities.contains(identity) || defined_identities.contains(identity) {
                        return Err(TypeError::invalid(format!(
                            "operation `{}` output defines identity {} more than once in this region",
                            instruction.operation().name(),
                            identity,
                        )));
                    }
                    identities.push(identity.clone());
                    defined_identities.push(identity.clone());
                    Ok(())
                })
            })?;

            // Validate reference-position result occurrences after all sibling definitions are known. A reference must
            // either be forwarded from an input or refer to an identity defined by this instruction.
            instruction.outputs().iter().try_for_each(|output| {
                let r#type = self.atoms[output.index()].r#type();
                r#type.identities().try_for_each(|(position, identity)| {
                    if position != TypeIdentityPosition::Reference {
                        return Ok(());
                    }
                    if !input_identities.contains(identity) && !defined_identities.contains(identity) {
                        return Err(TypeError::invalid(format!(
                            "operation `{}` output type references identity {} without consuming or defining it",
                            instruction.operation().name(),
                            identity,
                        )));
                    }
                    Ok(())
                })
            })
        })?;

        // The resulting signature transfers the dominance environment directly (caller-established identities occupy
        // its prefix and identities established within the region occupy its suffix).
        Ok((TypeIdentitySignature::new(identities, input_count), dependencies))
    }

    /// Returns the [`RegionTransformCache`] that contains the structural transforms already derived
    /// from this [`Region`]'s contents through [`RegionRef::transform`].
    #[inline]
    pub(crate) fn transform_cache(&self) -> &RegionTransformCache<V, O> {
        &self.transform_cache
    }

    /// Makes this [`Region`] adopt (i.e., share) the provided [`RegionTransformCache`] instead of its own. Callers
    /// must guarantee that this region has exactly the contents of the region that owns `transform_cache`, including
    /// the contents of every region reachable from it. Attached [`RegionId`]s may be renumbered as long as the
    /// renumbering preserves the complete reachable region graph's topology, for the same reason
    /// [`RegionArena::append`] keeps derived metadata valid: a retained transform depends on the
    /// reachable bodies, not on the identifiers they are filed under.
    #[inline]
    pub(crate) fn adopt_transform_cache(&mut self, transform_cache: RegionTransformCache<V, O>) {
        self.transform_cache = transform_cache;
    }

    /// Detaches this [`Region`] from the cached transforms that were derived from its previous contents, which every
    /// in-place rewrite of a region's contents must do.
    #[inline]
    pub(crate) fn invalidate_transform_cache(&mut self) {
        self.transform_cache = RegionTransformCache::new();
    }

    /// Returns whether simplification emits every atom and instruction in this region in its original position. This
    /// region must already be sealed and have no instruction retained when unused. Simplification keeps the live
    /// instructions in program order and numbers the inputs first, then each constant where it is first used and each
    /// instruction output where it is defined. The rebuild is therefore the identity exactly when the atoms are
    /// already numbered that way and every instruction is live, which this checks without rebuilding anything.
    pub(super) fn simplification_is_identity(&self) -> bool {
        let shape = RegionSimplificationShape::of(self);
        if !shape.atoms_pin_every_instruction
            || !shape.atoms_are_instruction_ordered
            || self.input_ids().iter().enumerate().any(|(index, input)| input.index() != index)
        {
            return false;
        }

        // An atom that is used was either emitted already or is the constant that the rebuild emits next.
        let atoms = self.atoms();
        let mut next_atom = self.input_ids().len();
        let is_emitted_at_use = |atom: AtomId, next_atom: &mut usize| {
            if atom.index() < *next_atom {
                return true;
            }
            let is_next_constant =
                atom.index() == *next_atom && matches!(atoms.get(atom.index()), Some(Atom::Constant(_)));
            *next_atom += usize::from(is_next_constant);
            is_next_constant
        };

        for instruction in self.instructions() {
            if !instruction.inputs().iter().all(|input| is_emitted_at_use(*input, &mut next_atom)) {
                return false;
            }
            for output in instruction.outputs() {
                if output.index() != next_atom {
                    return false;
                }
                next_atom += 1;
            }
        }

        if !self.output_ids().iter().all(|output| is_emitted_at_use(*output, &mut next_atom))
            || next_atom != atoms.len()
        {
            return false;
        }

        // Every atom is defined before its uses at this point, so one backward pass finds a dead instruction.
        let mut used = vec![false; atoms.len()];
        for output in self.output_ids() {
            used[output.index()] = true;
        }

        for instruction in self.instructions().iter().rev() {
            if !instruction.outputs().iter().any(|output| used[output.index()]) {
                return false;
            }
            for input in instruction.inputs() {
                used[input.index()] = true;
            }
        }

        true
    }
}

/// Sealed [`Region`] stored together with metadata derived from its immutable contents and already-sealed descendants.
/// Keeping the metadata in the same arena entry makes it impossible for a published [`RegionArena`] to pair a region
/// with a stale [`EffectsSummary`] or with a [`TypeIdentitySignature`] derived from a different region.
///
/// Arenas share entries through [`Arc`]s and copy them on write. A copied entry keeps all of its metadata, including
/// the lazily cached interface and simplification answer, so a mutation through [`Arc::make_mut`] may change only what
/// that metadata does not depend on: the attached [`RegionId`]s, through [`Self::relocate`], and the transform cache.
/// Any other change to a sealed region must seal a new entry instead using [`RegionArena::push`].
#[derive(Clone)]
struct RegionWithMetadata<V: Typed + Parameter, O> {
    /// Immutable computation [`Region`].
    region: Region<V, O>,

    /// Recursively derived [`EffectsSummary`] of `region`.
    effects: EffectsSummary,

    /// Structurally closed [`TypeIdentitySignature`] of `region`.
    type_identity_signature: TypeIdentitySignature<<V::Type as Type>::Identity>,

    /// Dependencies that the types of the constants of `region` place on its other [`Atom`]s.
    constant_type_dependencies: ConstantTypeDependencies<<V::Type as Type>::Identity>,

    /// Lazily derived boundary interface, shared only between faithful copies of this sealed region. Copies keep it,
    /// so only mutations that preserve the boundary and effects are allowed.
    interface: OnceLock<Arc<RegionInterface<V::Type>>>,

    /// Lazily cached result of [`Self::simplification_is_identity()`]. Caching it in the sealed entry means that it is
    /// computed once per sealed region rather than once per simplification, which matters because callee regions are
    /// shared by many programs and are simplified again in each of them.
    simplification_is_identity: OnceLock<bool>,
}

impl<V: Value, O: Operation<Type = V::Type>> RegionWithMetadata<V, O> {
    /// Creates a new [`RegionWithMetadata`] by _sealing_ the provided `region` after deriving its metadata against
    /// `sealed_regions`, which must contain every region it references. A sealed region that attaches descendants
    /// starts over with no derived transforms because the identifiers it attaches acquire their meaning here.
    #[inline]
    fn new(region: Region<V, O>, sealed_regions: &[Arc<Self>]) -> Result<Self, ProgramError> {
        Self::seal(region, sealed_regions, TransformCachePolicy::Mint)
    }

    /// Creates a new [`RegionWithMetadata`] exactly like [`Self::new`], except that `region` keeps the transforms
    /// already derived from its contents. Refer to [`TransformCachePolicy::Preserve`] for the closure-preservation
    /// precondition every caller must guarantee.
    #[inline]
    fn new_preserving_transform_cache(
        region: Region<V, O>,
        sealed_regions: &[Arc<Self>],
    ) -> Result<Self, ProgramError> {
        Self::seal(region, sealed_regions, TransformCachePolicy::Preserve)
    }

    /// Seals `region` against `sealed_regions` under the provided [`TransformCachePolicy`].
    fn seal(
        mut region: Region<V, O>,
        sealed_regions: &[Arc<Self>],
        transform_cache_policy: TransformCachePolicy,
    ) -> Result<Self, ProgramError> {
        // Sealing is the point at which the region's attached identifiers acquire meaning, so it is also the point at
        // which transforms derived against a different arena's descendants must be dropped. A region that attaches
        // nothing depends only on contents it carries itself and therefore keeps them.
        if transform_cache_policy == TransformCachePolicy::Mint
            && region.instructions.iter().any(|instruction| !instruction.regions().is_empty())
        {
            region.invalidate_transform_cache();
        }

        // Region inputs must be distinct variables. Every variable consumed by an instruction must be an input or an
        // output of an earlier instruction, every instruction output must be a fresh variable, and every variable
        // exposed at the region output boundary must have a provider. Constants need no provider and may be used
        // anywhere.
        let mut input_atoms = vec![false; region.atoms.len()];
        let mut variable_has_provider = vec![false; region.atoms.len()];
        for input_id in region.input_ids.iter().copied() {
            let input = region.atoms.get(input_id.index()).ok_or(ProgramError::UnboundAtomId { id: input_id })?;
            let Atom::Variable(_) = input else {
                return Err(ProgramError::MalformedProgram("region input atom was not a variable".to_string()));
            };
            if input_atoms[input_id.index()] {
                return Err(ProgramError::MalformedProgram(format!(
                    "region input atom {input_id} appears more than once",
                )));
            }
            input_atoms[input_id.index()] = true;
            variable_has_provider[input_id.index()] = true;
        }
        for instruction in region.instructions.iter() {
            for input_id in instruction.inputs.iter().copied() {
                let input = region.atoms.get(input_id.index()).ok_or(ProgramError::UnboundAtomId { id: input_id })?;
                if input.is_variable() && !variable_has_provider[input_id.index()] {
                    return Err(ProgramError::MalformedProgram("variable atom has no owning instruction".to_string()));
                }
            }
            for output_id in instruction.outputs.iter().copied() {
                let output =
                    region.atoms.get(output_id.index()).ok_or(ProgramError::UnboundAtomId { id: output_id })?;
                let Atom::Variable(_) = output else {
                    return Err(ProgramError::MalformedProgram(
                        "instruction output atom was not a variable".to_string(),
                    ));
                };
                if input_atoms[output_id.index()] {
                    return Err(ProgramError::MalformedProgram(format!(
                        "instruction output atom {output_id} is a region input",
                    )));
                }
                if variable_has_provider[output_id.index()] {
                    return Err(ProgramError::MalformedProgram(format!(
                        "instruction output atom {output_id} is produced by more than one instruction",
                    )));
                }
                variable_has_provider[output_id.index()] = true;
            }
        }
        for output_id in region.output_ids.iter().copied() {
            let output = region.atoms.get(output_id.index()).ok_or(ProgramError::UnboundAtomId { id: output_id })?;
            if output.is_variable() && !variable_has_provider[output_id.index()] {
                return Err(ProgramError::MalformedProgram("variable atom has no owning instruction".to_string()));
            }
        }

        // Constants must be storable per the `Value` rendering contract (i.e., deterministic, semantically complete
        // renderings), because program renderings double as structural fingerprints. Sealing is the one boundary that
        // every new region construction path crosses (i.e., program builders and `Program::new`), while faithful
        // imports retain the already checked source metadata. Values with process-local identity, such as mutable
        // reference holders, are therefore rejected for every region, including nested ones.
        for atom in region.atoms.iter() {
            if let Atom::Constant(value) = atom {
                value.validate_as_constant()?;
            }
        }

        // A region may only attach regions that were sealed before it, whose summaries are therefore already known.
        let effects = region.instructions.iter().try_fold(
            EffectsSummary::PURE,
            |effects, instruction| -> Result<_, ProgramError> {
                Ok(effects.union(instruction.effects_summary(|nested_region| {
                    sealed_regions.get(nested_region.index()).map(|nested_region| nested_region.effects).ok_or_else(
                        || {
                            ProgramError::MalformedProgram(format!(
                                "instruction references region {nested_region} which has not been sealed yet",
                            ))
                        },
                    )
                })?))
            },
        )?;
        let (type_identity_signature, constant_type_dependencies) = region.type_identities()?;
        Ok(Self {
            region,
            effects,
            type_identity_signature,
            constant_type_dependencies,
            interface: OnceLock::new(),
            simplification_is_identity: OnceLock::new(),
        })
    }

    /// Relocates this sealed entry in place by changing only attached identifiers, copying it first only when it is
    /// shared and an identifier changes. The mapping must name faithful copies of the same descendants, so all source
    /// metadata and retained transforms remain valid.
    fn relocate(region: &mut Arc<Self>, remapping: impl Fn(RegionId) -> RegionId) {
        let needs_relocation = region
            .region
            .instructions
            .iter()
            .flat_map(|instruction| instruction.regions())
            .any(|attached| remapping(*attached) != *attached);
        if needs_relocation {
            for instruction in &mut Arc::make_mut(region).region.instructions {
                for attached in &mut instruction.regions {
                    *attached = remapping(*attached);
                }
            }
        }
    }

    /// Returns the interface derived from this sealed region's immutable boundaries and recursive effects.
    fn interface(&self) -> &RegionInterface<V::Type> {
        self.interface
            .get_or_init(|| {
                Arc::new(
                    RegionInterface::new(self.region.input_types(), self.region.output_types(), self.effects.classes())
                        .with_deferred_work(self.effects.has_deferred_work()),
                )
            })
            .as_ref()
    }

    /// Returns whether simplifying this region on its own would return it unchanged (i.e., whether every atom and
    /// instruction is live and already in the order that simplification emits). Simplification uses this to keep the
    /// sealed entry, with its metadata and transform cache, instead of rebuilding it, and to return a program unchanged
    /// when the answer holds for all of its regions. The answer is conservatively `false` when the region contains
    /// instructions retained when unused (e.g., effects). It does not cover whether the region's descendants change
    /// or whether a program still reaches it, since those depend on other regions, so callers check them separately.
    /// The answer is computed on first use and then cached.
    fn simplification_is_identity(&self) -> bool {
        *self
            .simplification_is_identity
            .get_or_init(|| !self.effects.is_retained_when_unused() && self.region.simplification_is_identity())
    }
}

impl<V: Typed + Parameter + Debug, O: Debug> Debug for RegionWithMetadata<V, O> {
    #[inline]
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        // Lazy metadata initialization is an implementation detail, so it must not change arena diagnostics.
        formatter
            .debug_struct("RegionWithMetadata")
            .field("region", &self.region)
            .field("effects", &self.effects)
            .field("type_identity_signature", &self.type_identity_signature)
            .field("constant_type_dependencies", &self.constant_type_dependencies)
            .finish()
    }
}

/// Contents shape of a [`Region`], captured before [`Program`] simplification rebuilds it so that the rebuild can be
/// recognized as the identity on that region's contents. This type exists to keep [`Region`] transform caches alive
/// across simplification. Every content-changing region construction must mint a fresh [`RegionTransformCache`],
/// because that cache retains pure functions of the region's contents. Simplification, however, runs on essentially
/// every built [`Program`] (i.e., the standard pipeline is [`ProgramBuilder::build`] followed by
/// [`Program::into_simplified`]), and it usually rebuilds regions _without changing them_. If those identity rebuilds
/// also minted fresh caches, transform caching would be severed at the one pipeline every program flows through,
/// and a callee's retained linearization or transposition could never be shared with any program that imports it.
/// Simplification therefore captures this shape before rebuilding a region and asks [`Self::is_identity_rebuild`]
/// afterward whether the rebuild was the identity. If so, the rebuilt region adopts the source region's cache, and
/// otherwise it keeps its fresh one. Note that the recognition is deliberately conservative. A false negative merely
/// misses a cache share and costs repeated transform work. A false positive would share cached transforms across
/// regions with different contents and produce wrong programs. Every field and check below is therefore chosen
/// so that recognition can only fail toward the safe side.
pub(super) struct RegionSimplificationShape {
    /// Number of [`Atom`]s in the source [`Region`].
    atom_count: usize,

    /// Number of [`Instruction`]s in the source [`Region`].
    instruction_count: usize,

    /// Boolean indicating whether every source [`Instruction`] is pinned to its position by at least one output
    /// [`Atom`]. The only per-instruction evidence [`Self::is_identity_rebuild`] receives is the source-to-rebuilt
    /// [`Atom`] identifier mapping, so an instruction can be proven preserved only _through the atoms it produces_:
    /// an identity mapping over every source atom pins the producing instruction of each atom to its original position.
    /// An instruction with no outputs (i.e., a purely effectful one, such as a print) is invisible to that evidence
    /// (i.e., the mapping cannot show whether it survived or where it ended up) so when this is `false`, identity
    /// recognition is refused outright rather than risking a cache share that no atom can attest to.
    atoms_pin_every_instruction: bool,

    /// Boolean indicating whether the source [`Instruction`]s' first output [`Atom`] identifiers strictly increase
    /// with instruction order. Atom evidence pins each instruction to the atoms it produces, and the rebuild keeps
    /// the instructions in program order and numbers their outputs in that order. Every [`ProgramBuilder`] region
    /// already numbers its atoms that way, because each instruction appends its outputs to the atom table as it is
    /// added. A hand-built region that numbers its atoms against its instruction order is renumbered by the rebuild,
    /// which is not the identity, so when this is `false`, identity recognition is refused without consulting the
    /// mapping.
    atoms_are_instruction_ordered: bool,
}

impl RegionSimplificationShape {
    /// Captures the [`RegionSimplificationShape`] of `region`.
    pub(super) fn of<V: Typed + Parameter, O>(region: &Region<V, O>) -> Self {
        let mut atoms_pin_every_instruction = true;
        let mut atoms_are_instruction_ordered = true;
        let mut previous_first_output = None;
        for instruction in region.instructions() {
            let Some(first_output) = instruction.outputs().first().copied() else {
                atoms_pin_every_instruction = false;
                continue;
            };
            if previous_first_output.is_some_and(|previous| first_output <= previous) {
                atoms_are_instruction_ordered = false;
            }
            previous_first_output = Some(first_output);
        }
        Self {
            atom_count: region.atoms().len(),
            instruction_count: region.instructions().len(),
            atoms_pin_every_instruction,
            atoms_are_instruction_ordered,
        }
    }

    /// Returns whether simplification rebuilt this region with exactly its original contents, which is the precondition
    /// for `rebuilt` to share the source region's transform cache. [`Program`] simplification copies surviving
    /// [`Atom`]s and [`Instruction`]s unchanged and only renumbers atom identifiers, so the rebuild is the identity
    /// exactly when no atom was dropped, none was renumbered, and no instruction was dropped or reordered. Equal atom
    /// and instruction counts together with an identity mapping over every source atom establish all of that, provided
    /// both shape flags hold: (1) an output-free instruction's survival and position are invisible to the mapping
    /// (i.e., [`Self::atoms_pin_every_instruction`]), and (2) atom evidence pins instruction order only when the source
    /// numbers its atoms in instruction order (i.e., [`Self::atoms_are_instruction_ordered`]). The rebuilt region's
    /// instructions may still have their attached [`RegionId`]s renumbered afterward by
    /// [`RegionArena::try_rebuild_regions`], so the recognized identity is an identity _up to region-identifier
    /// renumbering_. That is sound for cache sharing for the same reason [`RegionArena::append`] keeps derived metadata
    /// valid: renumbering preserves the complete reachable region graph's topology and changes no region boundary,
    /// [`Operation`], or [`Atom`].
    ///
    /// # Parameters
    ///
    ///   - `atom_id_mapping`: Source-to-rebuilt [`AtomId`] mapping indexed by source atom position, with one slot
    ///     per source atom.
    ///   - `rebuilt`: [`Region`] that simplification rebuilt from this shape's source region.
    pub(super) fn is_identity_rebuild<V: Typed + Parameter, O>(
        &self,
        atom_id_mapping: &[Option<AtomId>],
        rebuilt: &Region<V, O>,
    ) -> bool {
        self.atoms_pin_every_instruction
            && self.atoms_are_instruction_ordered
            && rebuilt.instructions().len() == self.instruction_count
            && atom_id_mapping.len() == self.atom_count
            && rebuilt.atoms().len() == self.atom_count
            && atom_id_mapping.iter().enumerate().all(|(index, mapped)| *mapped == Some(AtomId::new(index)))
    }
}

/// Represents whether a [`Region`] sealing path should keep the transforms already derived from a [`Region`]'s
/// contents. Refer to the _Rewrites And Re-Sealing_ section of [`RegionTransformCache`] for why sealing is where
/// this choice must be made.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum TransformCachePolicy {
    /// Mint a fresh [`RegionTransformCache`] for a region that attaches at least one descendant, because the sealing
    /// arena is not known to file the same descendant bodies under the identifiers the region attaches.
    Mint,

    /// Keep the region's existing [`RegionTransformCache`]. The caller must guarantee that the sealing arena preserves
    /// the region's complete reachable closure, up to a topology-preserving renumbering of attached identifiers.
    Preserve,
}

/// Append-only arena of sealed [`Region`]s and their immutable derived metadata. [`RegionId`]s are stable indexes
/// into this arena. A region may reference only entries that precede it, allowing construction to validate and derive
/// recursive metadata like [`EffectClasses`] and [`TypeIdentitySignature`]s in one ascending pass. Built [`Program`]s
/// retain this arena without exposing mutable access to either regions or metadata. Note that clones share the sealed
/// entries. Rebasing a region or detaching its transform cache makes a private copy of that entry, preserving the
/// contents and cache identities visible through other arenas.
#[derive(Clone, Debug)]
pub struct RegionArena<V: Typed + Parameter, O> {
    /// Shared sealed [`Region`]s and their derived metadata, in [`RegionId`] order. Mutations use copy-on-write.
    regions: Vec<Arc<RegionWithMetadata<V, O>>>,

    /// Shared callee [`Program`]s whose entry regions this arena holds as plain interned roots.
    callees: RegionArenaCallees<V, O>,
}

impl<V: Value, O: Operation<Type = V::Type>> RegionArena<V, O> {
    /// Creates an empty [`RegionArena`].
    #[inline]
    pub fn new() -> Self {
        Self::default()
    }

    /// Creates a new [`RegionArena`] by sealing the provided `regions` in order.
    #[inline]
    pub fn from_regions(regions: Vec<Region<V, O>>) -> Result<Self, ProgramError> {
        regions.into_iter().try_fold(Self::new(), |mut arena, region| {
            arena.push(region)?;
            Ok(arena)
        })
    }

    /// Creates a new [`RegionArena`] exactly like [`Self::from_regions`], except that every sealed region keeps the
    /// transforms already derived from its contents. Refer to [`Region::adopt_transform_cache`] for the
    /// closure-preservation precondition every caller must guarantee, which a faithful whole-arena rebuild satisfies
    /// because it re-seals every source region in its original order.
    #[inline]
    pub(crate) fn from_regions_preserving_transform_caches(regions: Vec<Region<V, O>>) -> Result<Self, ProgramError> {
        regions.into_iter().try_fold(Self::new(), |mut arena, region| {
            arena.push_preserving_transform_cache(region)?;
            Ok(arena)
        })
    }

    /// Returns the number of sealed [`Region`]s in this [`RegionArena`].
    #[inline]
    pub fn len(&self) -> usize {
        self.regions.len()
    }

    /// Returns whether this [`RegionArena`] contains no [`Region`]s.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.regions.is_empty()
    }

    /// Returns the [`Region`] identified by `id` in this [`RegionArena`], or [`None`] when it is out of range.
    #[inline]
    pub fn get(&self, id: RegionId) -> Option<&Region<V, O>> {
        self.regions.get(id.index()).map(|region| &region.region)
    }

    /// Returns an [`Iterator`] over the sealed [`Region`]s in this [`RegionArena`] in [`RegionId`] order.
    #[inline]
    pub fn iter(&self) -> RegionArenaIterator<'_, V, O> {
        self.into_iter()
    }

    /// Returns the recursively derived [`EffectsSummary`] of the [`Region`] with the provided [`RegionId`] in this
    /// [`RegionArena`]. The returned summary accounts for the region's instructions and their attached computation
    /// regions, while excluding dormant rule regions.
    #[inline]
    pub fn effects(&self, id: RegionId) -> Option<EffectsSummary> {
        self.regions.get(id.index()).map(|region| region.effects)
    }

    /// Returns the [`TypeIdentitySignature`] of the [`Region`] with the provided [`RegionId`] in this [`RegionArena`].
    #[inline]
    pub fn type_identity_signature(&self, id: RegionId) -> Option<&TypeIdentitySignature<<V::Type as Type>::Identity>> {
        self.regions.get(id.index()).map(|region| &region.type_identity_signature)
    }

    /// Returns the [`ConstantTypeDependencies`] of the [`Region`] with the provided [`RegionId`].
    #[inline]
    pub(crate) fn constant_type_dependencies(
        &self,
        id: RegionId,
    ) -> Option<&ConstantTypeDependencies<<V::Type as Type>::Identity>> {
        self.regions.get(id.index()).map(|region| &region.constant_type_dependencies)
    }

    /// Returns the lazily derived and cached [`RegionInterface`] of the [`Region`] with the provided [`RegionId`] in
    /// this [`RegionArena`].
    #[inline]
    pub(super) fn interface(&self, id: RegionId) -> Option<&RegionInterface<V::Type>> {
        self.regions.get(id.index()).map(|region| region.interface())
    }

    /// Returns whether simplification preserves a sealed pure body exactly, without considering
    /// whether its descendants change or whether other arena entries become unreachable.
    #[inline]
    pub(super) fn simplification_is_identity(&self, id: RegionId) -> Option<bool> {
        self.regions.get(id.index()).map(|region| region.simplification_is_identity())
    }

    /// Returns the [`RegionTransformCache`] of the [`Region`] with the provided [`RegionId`] in this [`RegionArena`].
    #[inline]
    pub(crate) fn transform_cache(&self, id: RegionId) -> Option<&RegionTransformCache<V, O>> {
        self.get(id).map(Region::transform_cache)
    }

    /// Detaches every [`Region`] whose [`RegionTransformCache`] is pointer-identical to `source` by minting a fresh
    /// empty cache for it, while preserving every unrelated cache (in particular, the caches of descendants, whose
    /// retained transforms remain reusable inside the published artifact). It iterates every region, including the
    /// entry region, so no copy of the source can smuggle the storing cell into a published artifact.
    ///
    /// This is the publish-time sanitization step of [`RegionRef::transform`]. Cache cells ride region copies by strong
    /// [`Arc`], and copy paths such as [`RegionRef::to_program`] deliberately adopt the source's cell to preserve
    /// sharing. A derived program that legitimately contains a copy of its source region therefore carries the very
    /// cell the artifact is about to be stored in, and publishing it unsanitized would close a strong reference cycle
    /// (i.e., `cache -> artifact -> program -> region copy -> cache`) that leaks both once every public handle drops.
    /// Detaching only the pointer-identical cells removes exactly the one self-edge a contract-abiding derivation can
    /// create. Refer to the ownership-cycle discussion in the documentation of
    /// [`transforms`](crate::programs::transforms) for why that is sufficient.
    ///
    /// This function is private to this crate deliberately as it is sound only as part of the sanitize-then-publish
    /// sequence, and external transforms must never manipulate cache provenance directly.
    #[inline]
    pub(crate) fn detach_transform_cache(&mut self, source: &RegionTransformCache<V, O>) {
        for region in &mut self.regions {
            if region.region.transform_cache.ptr_eq(source) {
                Arc::make_mut(region).region.invalidate_transform_cache();
            }
        }
    }

    /// Consumes this arena and returns its [`Region`]s in [`RegionId`] order.
    #[inline]
    pub fn into_regions(self) -> Vec<Region<V, O>> {
        self.regions.into_iter().map(|region| Arc::unwrap_or_clone(region).region).collect()
    }

    /// Seals and appends the provided [`Region`] to this [`RegionArena`], returning its stable identifier. A region
    /// that attaches descendants starts over with no cached derived transforms, because sealing is where the
    /// identifiers it attaches acquire their meaning.
    #[inline]
    pub fn push(&mut self, region: Region<V, O>) -> Result<RegionId, ProgramError> {
        let id = RegionId::new(self.regions.len());
        self.regions.push(Arc::new(RegionWithMetadata::new(region, self.regions.as_slice())?));
        Ok(id)
    }

    /// Appends every sealed [`Region`] in `other` to this [`RegionArena`], rebasing its internal [`RegionId`]
    /// references by this arena's original length, and returns that offset. The derived metadata remains valid because
    /// rebasing preserves the complete source graph's topology and does not change any region boundary, [`Operation`],
    /// [`EffectClass`], or [`TypeIdentity`](crate::TypeIdentity).
    pub fn append(&mut self, mut other: Self) -> usize {
        let offset = self.regions.len();
        for region in &mut other.regions {
            RegionWithMetadata::relocate(region, |attached| RegionId::new(attached.index() + offset));
        }
        self.regions.append(&mut other.regions);
        self.callees.entries.extend(
            other
                .callees
                .entries
                .into_iter()
                .map(|(region, callee)| (RegionId::new(region.index() + offset), callee)),
        );
        offset
    }

    /// Removes and returns the last [`Region`] in this [`RegionArena`].
    pub fn pop(&mut self) -> Option<Region<V, O>> {
        let region = self.regions.pop()?;
        let removed_id = RegionId::new(self.regions.len());
        self.callees.entries.retain(|(id, _)| *id != removed_id);
        Some(Arc::unwrap_or_clone(region).region)
    }

    /// Appends a faithful relocation of the sealed `source`, retaining its already validated recursive metadata.
    /// Every attached source identifier must have a destination in `remapping` naming a faithful copy of the same
    /// descendant. Source contents remain shared when their attached identifiers already name those destinations.
    /// Renumbering changes no region boundary, operation, effect, or type identity, as for [`Self::append`].
    pub(super) fn push_relocated_region(
        &mut self,
        source: RegionRef<'_, V, O>,
        remapping: &HashMap<RegionId, RegionId>,
    ) -> RegionId {
        let mut region = source.arena.regions[source.id.index()].clone();
        RegionWithMetadata::relocate(&mut region, |attached| remapping[&attached]);
        let id = RegionId::new(self.regions.len());
        self.regions.push(region);
        id
    }

    /// Returns every interned callee root of this arena together with the shared callee [`Program`] whose entry region
    /// it is, in recording order.
    pub(super) fn callee_entries(&self) -> impl '_ + Iterator<Item = (RegionId, &Arc<Program<V, O, Vec<V>, Vec<V>>>)> {
        self.callees.entries.iter().map(|(id, callee)| (*id, callee))
    }

    /// Returns the shared callee [`Program`] whose entry region is the root `id` of this arena, if `id` is an interned
    /// callee root. Refer to the documentation of [`RegionArenaCallees`] for more information.
    pub(super) fn callee(&self, id: RegionId) -> Option<&Arc<Program<V, O, Vec<V>, Vec<V>>>> {
        self.callees.entries.iter().find_map(|(region, callee)| (*region == id).then_some(callee))
    }

    /// Returns `true` if this arena holds any interned callee root.
    pub(super) fn has_callees(&self) -> bool {
        !self.callees.entries.is_empty()
    }

    /// Records that the root `id` of this arena is the entry region of the shared `callee`.
    pub(super) fn record_callee(&mut self, id: RegionId, callee: Arc<Program<V, O, Vec<V>, Vec<V>>>) {
        self.callees.entries.push((id, callee));
    }

    /// Rebuilds selected region bodies, retaining sealed metadata when a body's identity proof and every attached
    /// descendant permit it. The callback must return a body with a fresh transform cache, as constructed by
    /// [`Region::new`], and may return the separate source cache only for an exact body identity rebuild. That handle
    /// is the only permission to reuse a source cache; it is adopted only when every descendant is also preserved.
    /// Reachability and compaction run after every body is decided, so unreferenced rebuilt regions are dropped before
    /// sealing. The returned preservation mask and identifier mapping support faithful callee-record retention.
    pub(super) fn try_rebuild_regions<
        F: FnMut(RegionId, Region<V, O>) -> Result<(Region<V, O>, Option<RegionTransformCache<V, O>>), ProgramError>,
    >(
        self,
        identity_bodies: &[bool],
        entry: RegionId,
        mut rebuild_fn: F,
    ) -> Result<(Self, RegionId, Vec<bool>, Vec<Option<RegionId>>), ProgramError> {
        /// A retained sealed entry or a changed body awaiting reachability and compaction before sealing.
        enum Rebuild<V: Typed + Parameter, O> {
            /// Original metadata whose complete attached closure remains unchanged.
            Sealed(Arc<RegionWithMetadata<V, O>>),

            /// Simplified body whose metadata must be derived after its live descendants have been selected.
            Unsealed(Region<V, O>),
        }

        let mut bodies = Vec::with_capacity(self.regions.len());
        let mut preserved = Vec::with_capacity(self.regions.len());
        for (index, source) in self.regions.into_iter().enumerate() {
            let descendants_preserved = |region: &Region<V, O>| {
                region
                    .instructions()
                    .iter()
                    .flat_map(|instruction| instruction.regions())
                    .all(|attached| preserved.get(attached.index()).copied().unwrap_or(false))
            };
            if identity_bodies[index] && descendants_preserved(&source.region) {
                bodies.push(Rebuild::Sealed(source));
                preserved.push(true);
                continue;
            }

            let source = match Arc::try_unwrap(source) {
                Ok(source) => source.region,
                Err(source) => source.region.clone(),
            };
            let (mut region, source_cache) = rebuild_fn(RegionId::new(index), source)?;

            // Transforms of a region consume its attached descendants too, so a body whose descendant changed no
            // longer has the contents that its retained transforms were derived from.
            let keep_cache = source_cache.is_some() && descendants_preserved(&region);
            if keep_cache {
                region.adopt_transform_cache(source_cache.unwrap());
            }

            bodies.push(Rebuild::Unsealed(region));
            preserved.push(keep_cache);
        }

        let reachable = reachable_region_mask(bodies.len(), [entry], |id| match &bodies[id.index()] {
            Rebuild::Sealed(region) => &region.region,
            Rebuild::Unsealed(region) => region,
        });
        let mut remapping = vec![None; bodies.len()];
        let mut kept = 0;
        for (index, reachable) in reachable.into_iter().enumerate() {
            if reachable {
                remapping[index] = Some(RegionId::new(kept));
                kept += 1;
            }
        }

        let mut arena = Self::new();
        for (index, body) in bodies.into_iter().enumerate() {
            if remapping[index].is_none() {
                continue;
            }
            match body {
                Rebuild::Sealed(mut region) => {
                    RegionWithMetadata::relocate(&mut region, |attached| remapping[attached.index()].unwrap());
                    arena.regions.push(region);
                }
                Rebuild::Unsealed(mut region) => {
                    for instruction in &mut region.instructions {
                        for attached in &mut instruction.regions {
                            *attached = remapping[attached.index()].unwrap();
                        }
                    }
                    arena.push_preserving_transform_cache(region)?;
                }
            }
        }
        Ok((arena, remapping[entry.index()].unwrap(), preserved, remapping))
    }

    /// Seals and appends the provided [`Region`] exactly like [`Self::push`], except that it keeps the transforms
    /// already derived from its contents. Refer to [`Region::adopt_transform_cache`] for the closure-preservation
    /// precondition every caller must guarantee.
    fn push_preserving_transform_cache(&mut self, region: Region<V, O>) -> Result<RegionId, ProgramError> {
        let id = RegionId::new(self.regions.len());
        self.regions
            .push(Arc::new(RegionWithMetadata::new_preserving_transform_cache(region, self.regions.as_slice())?));
        Ok(id)
    }
}

impl<V: Typed + Parameter, O> Default for RegionArena<V, O> {
    #[inline]
    fn default() -> Self {
        Self { regions: Vec::new(), callees: RegionArenaCallees::default() }
    }
}

impl<V: Value, O: Operation<Type = V::Type>> Index<usize> for RegionArena<V, O> {
    type Output = Region<V, O>;

    #[inline]
    fn index(&self, index: usize) -> &Self::Output {
        &self.regions[index].region
    }
}

impl<'r, V: Typed + Parameter, O> IntoIterator for &'r RegionArena<V, O> {
    type Item = &'r Region<V, O>;
    type IntoIter = RegionArenaIterator<'r, V, O>;

    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        RegionArenaIterator { regions: self.regions.iter() }
    }
}

/// Shared callee [`Program`]s whose entry regions a [`RegionArena`] holds as plain interned roots (and which were
/// interned using [`ProgramBuilder::intern_callee`]), keyed by the root's [`RegionId`]. Importing such a root into
/// another builder interns the same callee there instead of copying it, so the callee stays shared when a program
/// that interns it is replayed or imported (e.g., when a transform replays a cached rule program that calls a named
/// composite). Each entry holds its callee alive, so the provenance can never refer to a later allocation. Renamed or
/// rebuilt arenas (e.g., pruned or converted programs) do not inherit these entries, so their roots are copied, while
/// programs materialized from a region through a builder record the callees that they import again. Simplification and
/// entry-boundary filtering are the exception, because they keep the entries of the roots whose complete reachable
/// contents they carry over unchanged.
#[derive(Clone)]
struct RegionArenaCallees<V: Typed + Parameter, O> {
    /// Interned roots and the callee [`Program`]s whose entry regions they are.
    entries: Vec<(RegionId, Arc<Program<V, O, Vec<V>, Vec<V>>>)>,
}

impl<V: Typed + Parameter, O> Default for RegionArenaCallees<V, O> {
    #[inline]
    fn default() -> Self {
        Self { entries: Vec::new() }
    }
}

impl<V: Typed + Parameter, O> Debug for RegionArenaCallees<V, O> {
    #[inline]
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.debug_list().entries(self.entries.iter().map(|(region, _)| region)).finish()
    }
}

/// Borrowing [`Iterator`] over the [`Region`]s in a [`RegionArena`], in [`RegionId`] order.
pub struct RegionArenaIterator<'r, V: Typed + Parameter, O> {
    /// [`Iterator`] over the [`RegionArena`]'s sealed [`Region`] entries.
    regions: std::slice::Iter<'r, Arc<RegionWithMetadata<V, O>>>,
}

impl<'r, V: Typed + Parameter, O> Iterator for RegionArenaIterator<'r, V, O> {
    type Item = &'r Region<V, O>;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        self.regions.next().map(|region| &region.region)
    }
}

impl<V: Typed + Parameter, O> ExactSizeIterator for RegionArenaIterator<'_, V, O> {
    #[inline]
    fn len(&self) -> usize {
        self.regions.len()
    }
}

/// Borrowed view of a [`Region`]. [`RegionRef`] provides [`Program`]-like access to a rooted, nested computation
/// without cloning the owning [`Program`]'s region arena. The intended usage is to store [`RegionId`]s in long-lived
/// Intermediate Representation (IR) objects and recreate [`RegionRef`]s only while inspecting, replaying, importing,
/// or lowering a source arena. Calling [`RegionRef::to_program`] crosses the explicit ownership boundary as it clones
/// the selected region's complete reachable region closure into a detached [`Program`].
#[derive(Debug)]
pub struct RegionRef<'r, V: Value, O: Operation<Type = V::Type>> {
    /// [`RegionArena`] containing the referenced [`Region`] and its reachable descendants.
    arena: &'r RegionArena<V, O>,

    /// Identifier of the rooted [`Region`] within `arena`.
    id: RegionId,
}

impl<'r, V: Value, O: Operation<Type = V::Type>> RegionRef<'r, V, O> {
    /// Creates a new [`RegionRef`] for the [`Region`] with the provided [`RegionId`] in the provided [`RegionArena`].
    #[inline]
    pub fn new(arena: &'r RegionArena<V, O>, id: RegionId) -> Result<Self, ProgramError> {
        arena
            .get(id)
            .map(|_| Self { arena, id })
            .ok_or_else(|| ProgramError::MalformedProgram(format!("region {id} is out of range")))
    }

    /// Returns this [`RegionRef`] with its root changed to [`RegionId`] in the same source [`RegionArena`].
    #[inline]
    pub fn with_id(mut self, id: RegionId) -> Result<Self, ProgramError> {
        if self.arena.get(id).is_none() {
            return Err(ProgramError::MalformedProgram(format!("region {id} is out of range")));
        }
        self.id = id;
        Ok(self)
    }

    /// Returns the [`RegionId`] identifying this rooted [`Region`] in its source arena.
    #[inline]
    pub fn id(self) -> RegionId {
        self.id
    }

    /// Returns the borrowed source arena that contains this [`RegionRef`]'s root and descendants.
    #[inline]
    pub fn arena(self) -> &'r RegionArena<V, O> {
        self.arena
    }

    /// Returns the shared callee [`Program`] recorded for this root by [`ProgramBuilder::intern_callee`], if any.
    /// Operation and transform rules can clone the returned [`Arc`] and supply it through [`AttachedRegions::Callees`]
    /// to preserve sharing without materializing the root through [`Self::to_program`]. The returned program represents
    /// the same rooted computation with the same input and output type identities. Cloning its [`Arc`] keeps it alive
    /// independently of this region's arena.
    ///
    /// Returns [`None`] when no shared callee is recorded. Availability depends on construction history and
    /// preservation through transforms, so callers must support this case (e.g., by materializing the root with
    /// [`Self::to_program`]). The recorded allocation identity does not establish semantic equivalence with other
    /// programs or eligibility for backend replacement.
    #[inline]
    pub fn interned_callee(self) -> Option<&'r Arc<Program<V, O, Vec<V>, Vec<V>>>> {
        self.arena.callee(self.id())
    }

    /// Returns the rooted [`Region`].
    #[inline]
    pub fn region(self) -> &'r Region<V, O> {
        &self.arena[self.id.index()]
    }

    /// Returns the [`Atom`]s contained in the rooted [`Region`].
    #[inline]
    pub fn atoms(self) -> &'r [Atom<V>] {
        self.region().atoms()
    }

    /// Returns the input [`AtomId`]s of the rooted [`Region`].
    #[inline]
    pub fn input_ids(self) -> &'r [AtomId] {
        self.region().input_ids()
    }

    /// Returns the input types of the rooted [`Region`], in boundary order.
    #[inline]
    pub fn input_types(self) -> Vec<V::Type> {
        self.region().input_types()
    }

    /// Returns the output [`AtomId`]s of the rooted [`Region`].
    #[inline]
    pub fn output_ids(self) -> &'r [AtomId] {
        self.region().output_ids()
    }

    /// Returns the output types of the rooted [`Region`], in boundary order.
    #[inline]
    pub fn output_types(self) -> Vec<V::Type> {
        self.region().output_types()
    }

    /// Returns the ordered [`Instruction`]s contained in the rooted [`Region`].
    #[inline]
    pub fn instructions(self) -> &'r [Instruction<O>] {
        self.region().instructions()
    }

    /// Returns the [`EffectsSummary`] of the [`Instruction`] at `instruction_index`, combining its operation's
    /// intrinsic summary with the recursively derived summaries of attached computation regions. Dormant rule
    /// regions are excluded according to their declared [`RegionRole`], except for the deferred work that a
    /// [`DeferredRule`](RegionRole::DeferredRule) region with observable effects places on the instruction. Because
    /// the union retains the observable-when-unused property of either side, the summary of an instruction whose
    /// intrinsic declaration is discardable (e.g., allocation-only) still retains it when any nested computation
    /// has an observable consequence.
    pub fn instruction_effects(self, instruction_index: usize) -> Result<EffectsSummary, ProgramError> {
        let instruction = self.instructions().get(instruction_index).ok_or_else(|| {
            ProgramError::MalformedProgram(format!(
                "instruction index {instruction_index} is out of range for region {}",
                self.id,
            ))
        })?;
        instruction.effects_summary(|attached| {
            self.arena
                .effects(attached)
                .ok_or_else(|| ProgramError::MalformedProgram(format!("region {attached} is out of range")))
        })
    }

    /// Returns the [`RegionInterface`] of the rooted [`Region`], which is derived once and cached with the sealed
    /// region.
    #[inline]
    pub fn interface(self) -> &'r RegionInterface<V::Type> {
        self.arena.interface(self.id).unwrap()
    }

    /// Returns the owned [`RegionKey`] of this [`Region`] and every region reachable from it through attached regions,
    /// including dormant rule regions. Refer to the documentation of [`RegionKey`] for information on what the key
    /// captures.
    pub fn key(self) -> RegionKey<V, O> {
        // Regions are numbered when they are first attached and visited in that same order,
        // so each region's position in `regions` equals the number that its attachments refer to.
        let mut positions = HashMap::from([(self.id, 0usize)]);
        let mut pending = VecDeque::from([self.id]);
        let mut regions = Vec::new();
        while let Some(region_id) = pending.pop_front() {
            let region = &self.arena[region_id.index()];
            let instructions = region
                .instructions()
                .iter()
                .map(|instruction| {
                    let attached = instruction
                        .regions()
                        .iter()
                        .map(|attached| {
                            let next_position = positions.len();
                            *positions.entry(*attached).or_insert_with(|| {
                                pending.push_back(*attached);
                                next_position
                            })
                        })
                        .collect::<Vec<_>>();
                    (
                        instruction.operation().clone(),
                        instruction.inputs().to_vec(),
                        instruction.outputs().to_vec(),
                        attached,
                    )
                })
                .collect();
            regions.push(RegionKeyNode {
                atoms: region.atoms().to_vec(),
                input_ids: region.input_ids().to_vec(),
                output_ids: region.output_ids().to_vec(),
                instructions,
            });
        }
        RegionKey { regions }
    }

    /// Returns the recursively derived [`EffectsSummary`] of the rooted [`Region`]. The resulting summary accounts
    /// for the region's instructions and their attached computation regions, while excluding dormant rule regions.
    #[inline]
    pub fn effects(self) -> EffectsSummary {
        self.arena.effects(self.id).unwrap()
    }

    /// Returns the [`RegionId`] of every [`Region`] in this [`Region`]'s complete attached region closure, in
    /// root-inclusive first-encounter structural order: this region first, then the regions attached by its
    /// instructions in instruction and attachment order, each followed recursively by its own closure before the next
    /// attachment is visited (i.e., a pre-order depth-first traversal). Region attachments form a Directed Acyclic
    /// Graph (DAG), so a region reachable through several paths appears once, at its first encounter, and no path is
    /// expanded twice.
    ///
    /// Two closures that yield the same sequence assign the same identifiers to the same structural positions,
    /// which lets an artifact that records concrete region, instruction, and value identifiers (e.g., a
    /// [`ReferenceAnalysis`](crate::ReferenceAnalysis)) be keyed by this sequence in a retained transform cache. The
    /// sequence alone does not guarantee that a cache hit names the same bodies, since two arenas may file different
    /// bodies under the same identifiers. The guarantee comes from the sealing rule of the region transform cache where
    /// re-sealing a region that attaches any descendant mints a fresh cache, and only closure-preserving imports, which
    /// carry every attached body over up to a topology-preserving renumbering, keep the cache. Within one cache, equal
    /// sequences therefore denote the same closure contents.
    pub fn region_ids_in_closure(self) -> Vec<RegionId> {
        // Attachments are pushed in reverse so that the last-in-first-out worklist pops them in instruction and
        // attachment order, which makes the emitted sequence the pre-order first-encounter sequence described above.
        let mut visited = vec![false; self.arena.len()];
        let mut order = Vec::new();
        let mut pending = vec![self.id];
        while let Some(region_id) = pending.pop() {
            let Some(visited) = visited.get_mut(region_id.index()) else {
                continue;
            };
            if std::mem::replace(visited, true) {
                continue;
            }
            order.push(region_id);
            let region = RegionRef::new(self.arena, region_id).unwrap();
            let attached = region.instructions().iter().flat_map(|instruction| instruction.regions().iter().copied());
            let attached = attached.collect::<Vec<_>>();
            pending.extend(attached.into_iter().rev());
        }
        order
    }

    /// Returns every [`Instruction`] in this [`Region`]'s complete attached region closure, paired with its source
    /// [`InstructionId`]. Every attached region is traversed regardless of [`RegionRole`], so dormant transformation
    /// rules are included, and shared descendants are visited once. Instructions of one region are yielded in program
    /// order, but the relative order of distinct regions is an unspecified traversal order.
    pub fn instructions_in_closure(self) -> impl Iterator<Item = (InstructionId, &'r Instruction<O>)> {
        // Region attachments form a Directed Acyclic Graph (DAG) in which one shared region can be reachable through
        // many paths, so this is an iterative worklist with an arena-indexed visited set rather than a recursion that
        // would revisit shared regions once per path. `current` holds the region being walked and its next instruction
        // index so that the iterator can resume mid-region across calls. An attachment that names no arena region is
        // skipped rather than resolved, which keeps this traversal usable from validation entry points that must
        // survive a malformed arena. Sealing rejects such attachments, so a well-formed arena never reaches that
        // branch.
        let mut visited = vec![false; self.arena.len()];
        let mut pending = vec![self.id];
        let mut current = None;
        std::iter::from_fn(move || {
            loop {
                if let Some((region_id, instruction_index)) = current.as_mut() {
                    let region = RegionRef::new(self.arena, *region_id).unwrap();
                    if let Some(instruction) = region.instructions().get(*instruction_index) {
                        let id = InstructionId::new(*region_id, *instruction_index);
                        *instruction_index += 1;
                        pending.extend(instruction.regions().iter().copied());
                        return Some((id, instruction));
                    }
                    current = None;
                }
                let region_id = pending.pop()?;
                let Some(visited) = visited.get_mut(region_id.index()) else {
                    continue;
                };
                if std::mem::replace(visited, true) {
                    continue;
                }
                current = Some((region_id, 0));
            }
        })
    }

    /// Returns the operations in this region's complete attached region closure that intrinsically carry the provided
    /// [`EffectClass`]. Each occurrence retains its source [`InstructionId`], and shared descendants are visited once.
    /// Attached region effects are inspected through their own operations rather than attributed to the enclosing
    /// carrier.
    #[inline]
    pub fn effect_occurrences_in_closure(
        self,
        effect_class: EffectClass,
    ) -> impl Iterator<Item = EffectClassOccurrence<'r, O>> {
        self.instructions_in_closure()
            .filter(move |(_, instruction)| instruction.operation().effects().classes().contains(effect_class))
            .map(|(id, instruction)| EffectClassOccurrence::new(id, instruction.operation()))
    }

    /// Returns `true` if any instruction in this [`Region`]'s complete attached region closure (dormant rule regions
    /// included) carries the provided [`EffectClass`]. [`RegionRef::effects`] deliberately excludes dormant rule
    /// regions because merely attaching a rule does not execute it, but transforms that may activate those rules later
    /// (most importantly, differentiation, which replays custom-derivative rule regions) must also account for effects
    /// hidden inside them at any nesting depth, and consult this closure-wide scan instead.
    #[inline]
    pub fn contains_effect_in_closure(self, effect_class: EffectClass) -> bool {
        self.any_region_in_closure(|region| region.effects().classes().contains(effect_class))
    }

    /// Returns whether any [`Atom`] in this [`Region`]'s complete attached region closure is accepted by `predicate`.
    /// Every attached region is traversed regardless of [`RegionRole`], making this function suitable for artifact-wide
    /// validation that must include dormant transformation rules. Shared descendants are visited once.
    #[inline]
    pub fn contains_atom_in_closure<F: FnMut(&Atom<V>) -> bool>(self, mut predicate: F) -> bool {
        self.any_region_in_closure(|region| region.atoms().iter().any(&mut predicate))
    }

    /// Returns whether any [`Atom`] in this [`Region`]'s complete attached region closure has a type accepted by
    /// `predicate`. Refer to the documentation of [`contains_atom_in_closure`](Self::contains_atom_in_closure) for
    /// information on the traversal contract.
    #[inline]
    pub fn contains_atom_type_in_closure<F: FnMut(&V::Type) -> bool>(self, mut predicate: F) -> bool {
        self.contains_atom_in_closure(|atom| predicate(atom.r#type().as_ref()))
    }

    /// Returns whether this [`Region`]'s complete attached region closure contains a reference-typed [`Atom`] or an
    /// [`Operation`] whose effects declare at least one [`ReferenceEffect`](crate::ReferenceEffect). Every attached
    /// region is traversed regardless of [`RegionRole`], and shared descendants are visited once.
    #[inline]
    pub fn contains_references_in_closure(self) -> bool {
        self.contains_atom_type_in_closure(Type::is_reference)
            || self
                .instructions_in_closure()
                .any(|(_, instruction)| instruction.operation().effects().has_reference_effects())
    }

    /// Returns whether any [`Instruction`] in this [`Region`]'s attached region closure accesses a reference (i.e.,
    /// whether its [`Operation`] declares at least one [`ReferenceEffect::Access`](crate::ReferenceEffect::Access)).
    /// Pure allocations, aliases, reference-typed boundaries, and reference-typed constants are not accesses, and
    /// so a closure that only mints or forwards references will result in `false` even though
    /// [`Self::contains_references_in_closure`] will return `true` for it. Every attached region
    /// is traversed regardless of [`RegionRole`], and shared descendants are visited once.
    #[inline]
    pub fn contains_reference_accesses_in_closure(self) -> bool {
        self.instructions_in_closure()
            .any(|(_, instruction)| instruction.operation().effects().has_reference_accesses())
    }

    /// Returns whether any [`Instruction`] in this [`Region`]'s complete attached region closure applies an
    /// [`Operation`] that defers part of its reference discharge to programs that it traces later (refer to
    /// [`Operation::defers_reference_discharge`]). Such a closure must be discharged even when
    /// [`Self::contains_references_in_closure`] returns `false`. Every attached region is
    /// traversed regardless of [`RegionRole`], and shared descendants are visited once.
    #[inline]
    pub fn defers_reference_discharge_in_closure(self) -> bool {
        self.instructions_in_closure()
            .any(|(_, instruction)| instruction.operation().defers_reference_discharge())
    }

    /// Returns whether this [`Region`] or any region in its complete attached region closure has effects observable
    /// even when its outputs are unused. This includes reference accesses and explicitly declared effect classes;
    /// reference allocations and aliases alone do not make the result `true`.
    ///
    /// Unlike [`effects`](Self::effects), this query includes dormant rule regions regardless of [`RegionRole`].
    /// A positive result therefore does not imply that executing this region itself performs those effects: an
    /// attached rule may only execute when invoked by a transform. Shared descendants are visited at most once,
    /// and an attachment that cannot be resolved conservatively produces `true`.
    #[inline]
    pub fn has_observable_effects_in_closure(self) -> bool {
        self.any_region_in_closure(|region| region.effects().has_observable_effects_when_unused())
    }

    /// Returns whether `predicate` holds for this [`Region`] or any region in its complete attached region closure.
    /// Traversal includes every attached region regardless of [`RegionRole`], including dormant transformation rules.
    /// The predicate is applied at most once to each region, and traversal stops at the first match. Traversal order
    /// is unspecified. If an attachment cannot be resolved, this function conservatively returns `true`.
    ///
    /// # Parameters
    ///
    ///   - `predicate`: Condition to check on each visited region. Returning `true` ends the traversal immediately.
    pub fn any_region_in_closure<F: FnMut(Self) -> bool>(self, mut predicate: F) -> bool {
        // Attachments form a Directed Acyclic Graph (DAG) in which one shared region can be reachable through many
        // paths, so this is an iterative worklist with an arena-indexed visited set: a naive recursion would revisit
        // shared regions once per path (exponentially in the worst case) and could overflow the stack on deeply
        // nested closures. Include attachments of every role so predicates can inspect dormant rules as well as
        // executable computations.
        let mut visited = vec![false; self.arena.len()];
        let mut pending = vec![self.id];
        while let Some(id) = pending.pop() {
            let Some(visited) = visited.get_mut(id.index()) else {
                // An unbound attachment cannot be inspected, so answer conservatively.
                return true;
            };

            if std::mem::replace(visited, true) {
                continue;
            }

            let Ok(region) = RegionRef::new(self.arena, id) else {
                // An unbound attachment cannot be inspected, so answer conservatively.
                return true;
            };

            if predicate(region) {
                return true;
            }

            for instruction in region.instructions() {
                pending.extend(instruction.regions().iter().copied());
            }
        }

        false
    }

    /// Returns this [`Region`]'s retained closed [`TypeIdentitySignature`].
    #[inline]
    pub fn type_identity_signature(self) -> &'r TypeIdentitySignature<<V::Type as Type>::Identity> {
        self.arena.type_identity_signature(self.id).unwrap()
    }

    /// Returns the [`ConstantTypeDependencies`] of this [`Region`].
    #[inline]
    pub(crate) fn constant_type_dependencies(self) -> &'r ConstantTypeDependencies<<V::Type as Type>::Identity> {
        self.arena.constant_type_dependencies(self.id).unwrap()
    }

    /// Returns the [`RegionContentIdentity`] of the sealed [`Region`] this view points at, which is the same handle
    /// that [`Region::content_identity`] returns. Refer to [`RegionContentIdentity`] for its contract.
    #[inline]
    pub fn content_identity(self) -> RegionContentIdentity<V, O> {
        self.arena.get(self.id).unwrap().content_identity()
    }

    /// Returns the [`RegionTransformCache`] that contains the structural transforms already derived from this
    /// [`Region`]'s contents. The cache is shared with every content-preserving copy of the sealed region this view
    /// points at, enabling all [`Transform`] markers to reuse their independently retained artifacts through
    /// [`RegionRef::transform`].
    #[inline]
    pub(crate) fn transform_cache(self) -> &'r RegionTransformCache<V, O> {
        self.arena.transform_cache(self.id).unwrap()
    }

    /// Returns this [`RegionRef`] and its executable [`RegionRole::Computation`] descendants, visiting shared regions
    /// once and excluding dormant rule regions at every region attachment. Instruction order within a region is
    /// unchanged, while the relative order of distinct regions is unspecified.
    pub fn computation_regions(self) -> impl Iterator<Item = Self> {
        let mut visited = vec![false; self.arena.len()];
        let mut pending = vec![self.id];
        std::iter::from_fn(move || {
            while let Some(id) = pending.pop() {
                if std::mem::replace(&mut visited[id.index()], true) {
                    continue;
                }
                let region = Self::new(self.arena, id).unwrap();
                for instruction in region.instructions() {
                    pending.extend(instruction.regions().iter().copied().enumerate().filter_map(|(index, id)| {
                        (instruction.operation().region_role(index) == Some(RegionRole::Computation)).then_some(id)
                    }));
                }
                return Some(region);
            }
            None
        })
    }

    /// Materializes this borrowed [`Region`] and its complete reachable region closure as a [`Program`]. Descendant
    /// sharing is preserved within the resulting [`Program`], meaning that if several [`Instruction`]s in the reachable
    /// closure point at the same source [`RegionId`], the resulting program contains one copied descendant and all
    /// copied instructions point at that one destination region. The selected root becomes the resulting program entry
    /// region with placeholder input/output structures matching its input/output boundary. This operation takes time
    /// and space proportional to the size of the complete reachable region graph.
    pub fn to_program(self) -> Program<V, O, Vec<V>, Vec<V>> {
        // Importing copies only the reachable closure, appends its root last, and preserves the source's already
        // validated atoms and boundaries. The imported root can therefore become the public entry directly, so the
        // `unwrap` is safe.
        let mut builder = ProgramBuilder::<V, O>::new();
        let entry = builder.import_region(self);
        for (callee, region) in builder.callees {
            builder.regions.record_callee(region, callee);
        }
        Program::from_sealed_regions(
            vec![Placeholder; self.input_ids().len()],
            vec![Placeholder; self.output_ids().len()],
            builder.regions,
            entry,
        )
        .unwrap()
    }

    /// Returns this [`Region`] and its complete reachable region closure as a shared [`Program`], for supplying through
    /// [`AttachedRegions::Callees`] when an operation or transform rule binds this region again unchanged. This is the
    /// shared callee recorded for this root when there is one (i.e., [`Self::interned_callee`]), and otherwise a copy
    /// of this region (via [`Self::to_program`]) that the transform cache of this region retains, so that every call
    /// of this function on one region returns the same [`Arc`]. Instructions that bind the result therefore share one
    /// region, and a backend that deduplicates callees by allocation identity sees one callee, where binding the result
    /// of [`Self::to_program`] would give each instruction a copy of its own.
    ///
    /// The first call for a region without a recorded shared callee takes time and space proportional to the size
    /// of its reachable region graph, and later calls only look the copy up. The retained copy lives as long as the
    /// regions that share the transform cache of this region. As for [`Self::interned_callee`], the allocation identity
    /// of the result does not establish semantic equivalence with other programs.
    pub fn to_shared_program(self) -> Arc<Program<V, O, Vec<V>, Vec<V>>> {
        /// [`Transform`] marker under which a region retains the shared copy of itself.
        struct SharedProgram;

        impl<V: Value, O: Operation<Type = V::Type>> Transform<Region<V, O>> for SharedProgram {
            type Arguments = ();
            type Artifact = TransformArtifact<V, O, ()>;

            const DEFAULT_CACHE_CAPACITY: usize = 1;
        }

        if let Some(program) = self.interned_callee() {
            return program.clone();
        }

        let Ok(artifact) = self.transform::<SharedProgram, _, Infallible>((), |region, _| {
            Ok(TransformArtifact::new(vec![Arc::new(region.to_program())], ()))
        });

        artifact.programs()[0].clone()
    }
}

impl<'r, V: Value, O: Operation<Type = V::Type>> Copy for RegionRef<'r, V, O> {}

impl<'r, V: Value, O: Operation<Type = V::Type>> Clone for RegionRef<'r, V, O> {
    #[inline]
    fn clone(&self) -> Self {
        *self
    }
}

/// Semantic role of a slot for a [`Region`] in an [`Operation`].
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum RegionRole {
    /// The [`Region`] may execute as part of ordinary interpretation, such as a control-flow bodies, callees, or primal
    /// computations. Its recursively derived [`EffectClasses`] are consequently observable effects of the owning
    /// operation.
    Computation,

    /// The [`Region`] represents a dormant transformation rule, such as a custom derivative rule. It is consumed
    /// by a transform rather than ordinary interpretation and so its [`EffectClasses`] do not belong to the owning
    /// computation.
    Rule,

    /// The [`Region`] represents a dormant transformation rule that a later transform of the owning operation executes
    /// (e.g., the attached rule of a [`CompositeTransposeOperation`](crate::CompositeTransposeOperation), which
    /// transposition replays). Like a [`Rule`](Self::Rule) region, it does not execute during ordinary
    /// interpretation, so its [`EffectClasses`] do not belong to the owning computation. Unlike a [`Rule`](Self::Rule)
    /// region though, a region that is retained when unused (i.e., one with deferred work, or with effects that are
    /// observable even when nothing uses its results) makes the owning operation carry
    /// [deferred work](crate::Effects#deferred-work), so that transforms retain the operation (e.g., dead code
    /// elimination keeps it even when its outputs are unused) until the transform that executes the region replaces it.
    /// Other effects of the region (e.g., an allocation) place no obligation on the operation.
    DeferredRule,
}

/// Represents a slot for a [`Region`] in an [`Operation`].
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct RegionSlot {
    /// Stable [`Region`] name used in diagnostics, rendering, and analysis reports.
    pub name: &'static str,

    /// Semantic [`RegionRole`] of the attached [`Region`].
    pub role: RegionRole,
}

impl RegionSlot {
    /// Creates a [`RegionSlot`] for a [`Region`] that may execute during ordinary interpretation.
    pub const fn computation(name: &'static str) -> Self {
        Self { name, role: RegionRole::Computation }
    }

    /// Creates a [`RegionSlot`] for a [`Region`] that represents a dormant transformation rule.
    pub const fn rule(name: &'static str) -> Self {
        Self { name, role: RegionRole::Rule }
    }

    /// Creates a [`RegionSlot`] for a [`Region`] that represents a dormant transformation rule that a later transform
    /// of the owning operation executes. Refer to [`RegionRole::DeferredRule`] for more information.
    pub const fn deferred_rule(name: &'static str) -> Self {
        Self { name, role: RegionRole::DeferredRule }
    }
}

/// Read-only boundary summary of a sealed [`Region`], as seen by [`Operation`] type inference. A [`RegionInterface`]
/// preserves the exact [`Region::input_ids`] and [`Region::output_ids`] order and carries the region's recursively
/// derived [`EffectClasses`] and deferred work obligation, so that region-carrying operations can validate and consume
/// the boundary contracts of their attached regions (e.g., a condition operation checking that its branches agree, or
/// a while operation rejecting an effectful body or deferred work when its predicate is batched) without ever seeing
/// the region contents. [`ProgramBuilder`]s obtain interfaces only from immutable sealed regions in their own arenas.
/// Those regions may cache their derived interfaces, and faithful relocations retain them because they preserve every
/// boundary type and recursive effect. Rebuilding a region seals fresh metadata, so callers cannot inject stale
/// interfaces into an [`Instruction`]. Constructing a [`RegionInterface`] directly remains allowed: passing a synthetic
/// interface to [`Operation::infer_output_types`] performs pure hypothetical inference and cannot create a [`Program`].
#[derive(Clone, Debug, PartialEq)]
pub struct RegionInterface<T: Type> {
    /// [`Type`]s derived from the [`Region`]'s input [`Atom`]s, in [`Region::input_ids`] order.
    input_types: Vec<T>,

    /// [`Type`]s derived from the [`Region`]'s output [`Atom`]s, in [`Region::output_ids`] order.
    output_types: Vec<T>,

    /// [`EffectClasses`] of the [`Region`], derived recursively from its [`Instruction`]s and their attached regions.
    effects: EffectClasses,

    /// Whether the [`Region`] carries deferred work, derived like [`Self::effects`].
    /// Refer to [`EffectsSummary::has_deferred_work`] for more information.
    has_deferred_work: bool,
}

impl<T: Type> RegionInterface<T> {
    /// Creates a new [`RegionInterface`] that carries no deferred work.
    /// Refer to [`Self::with_deferred_work`] for how to set it.
    #[inline]
    pub fn new(input_types: Vec<T>, output_types: Vec<T>, effects: EffectClasses) -> Self {
        Self { input_types, output_types, effects, has_deferred_work: false }
    }

    /// Returns this [`RegionInterface`] with the provided deferred work obligation. Refer to the documentation
    /// of [`Self::has_deferred_work`] for information on the semantics of this field.
    #[inline]
    pub fn with_deferred_work(mut self, has_deferred_work: bool) -> Self {
        self.has_deferred_work = has_deferred_work;
        self
    }

    /// Returns the [`Type`]s of the [`Region`]'s inputs, in [`Region::input_ids`] order.
    #[inline]
    pub fn input_types(&self) -> &[T] {
        &self.input_types
    }

    /// Returns the [`Type`]s of the [`Region`]'s outputs, in [`Region::output_ids`] order.
    #[inline]
    pub fn output_types(&self) -> &[T] {
        &self.output_types
    }

    /// Returns the [`EffectClasses`] of the [`Region`], derived recursively from its [`Instruction`]s
    /// and their attached regions.
    #[inline]
    pub fn effects(&self) -> EffectClasses {
        self.effects
    }

    /// Returns whether the [`Region`] carries deferred work, derived recursively from its [`Instruction`]s and their
    /// attached computation regions. Refer to [`EffectsSummary::has_deferred_work`] for more information.
    #[inline]
    pub fn has_deferred_work(&self) -> bool {
        self.has_deferred_work
    }

    /// Returns `interfaces` as one slice, in order (e.g., for [`Operation::infer_output_types`]). An empty list and a
    /// single interface are borrowed, while several interfaces are cloned into an owned list, because a slice stores
    /// its elements contiguously.
    pub(crate) fn collect<'r, I: IntoIterator<Item = &'r Self>>(interfaces: I) -> Cow<'r, [Self]> {
        let mut interfaces = interfaces.into_iter();
        let Some(first) = interfaces.next() else {
            return Cow::Borrowed(&[]);
        };
        let Some(second) = interfaces.next() else {
            return Cow::Borrowed(std::slice::from_ref(first));
        };
        Cow::Owned([first, second].into_iter().chain(interfaces).cloned().collect())
    }
}

/// Owned cache key that identifies a [`Region`], together with every [`Region`] reachable from it through attached
/// regions, by its contents. Keys are produced by [`RegionRef::key`], and two keys are equal exactly when their regions
/// have equal [`Atom`]s (i.e., variable types, and constant values compared through [`LiteralIdentity`]), equal input
/// and output [`AtomId`]s, and equal [`Instruction`]s (i.e., operations, input and output [`AtomId`]s, and attached
/// regions), recursively, with the same sharing of attached regions.
///
/// Region identifiers are replaced by the breadth-first order in which regions are first attached, so the key is
/// independent of where the regions live in their source [`RegionArena`]. [`AtomId`]s are kept as they are, so regions
/// that are equal up to a renumbering of their atoms compare unequal. Instruction [`Provenance`](crate::Provenance)s
/// are excluded because they are diagnostic-only and do not affect type inference, effects, interpretation, or
/// transformation legality. This makes the key faithful for caches of artifacts derived from region semantics
/// (e.g., compiled programs), as long as operations and constant values have faithful identities.
#[derive(Clone, Debug)]
pub struct RegionKey<V: Typed, O> {
    /// Nodes of the reachable regions, in breadth-first first-attachment order starting with the root.
    regions: Vec<RegionKeyNode<V, O>>,
}

impl<V: Typed<Type: Eq> + LiteralIdentity, O: Eq> PartialEq for RegionKey<V, O> {
    fn eq(&self, other: &Self) -> bool {
        self.regions.len() == other.regions.len()
            && self.regions.iter().zip(other.regions.iter()).all(|(left, right)| {
                left.atoms.len() == right.atoms.len()
                    && left.atoms.iter().zip(right.atoms.iter()).all(|atoms| match atoms {
                        (Atom::Constant(left), Atom::Constant(right)) => left.literal_eq(right),
                        (Atom::Variable(left), Atom::Variable(right)) => left == right,
                        _ => false,
                    })
                    && left.input_ids == right.input_ids
                    && left.output_ids == right.output_ids
                    && left.instructions == right.instructions
            })
    }
}

impl<V: Typed<Type: Eq> + LiteralIdentity, O: Eq> Eq for RegionKey<V, O> {}

impl<V: Typed<Type: Eq + Hash> + LiteralIdentity, O: Eq + Hash> Hash for RegionKey<V, O> {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.regions.len().hash(state);
        for region in &self.regions {
            region.atoms.len().hash(state);
            for atom in &region.atoms {
                std::mem::discriminant(atom).hash(state);
                match atom {
                    Atom::Constant(value) => value.literal_hash(state),
                    Atom::Variable(r#type) => r#type.hash(state),
                }
            }
            region.input_ids.hash(state);
            region.output_ids.hash(state);
            region.instructions.hash(state);
        }
    }
}

/// Contents of one [`Region`] inside a [`RegionKey`].
#[derive(Clone, Debug)]
struct RegionKeyNode<V: Typed, O> {
    /// [`Atom`]s of the [`Region`].
    atoms: Vec<Atom<V>>,

    /// Input [`AtomId`]s of the [`Region`].
    input_ids: Vec<AtomId>,

    /// Output [`AtomId`]s of the [`Region`].
    output_ids: Vec<AtomId>,

    /// Instructions of the [`Region`], as their operations, input and output [`AtomId`]s, and the positions of their
    /// attached regions in [`RegionKey::regions`].
    instructions: Vec<(O, Vec<AtomId>, Vec<AtomId>, Vec<usize>)>,
}

/// [`RegionDriver`]s provide structural access to the nested [`Region`]s of [`Operation`] applications.
/// A driver is application-scoped: during program replay it describes exactly one [`Instruction`], while a direct
/// [`Context::bind`](crate::Context::bind) invocation supplies the equivalent scope without requiring an existing
/// instruction. Transform-specific drivers extend this trait with the recursive work they can perform on those regions,
/// while this shared capability keeps region lookup independent of batching, differentiation, partial evaluation, or
/// transposition. Drivers **must not** combine regions from multiple operation applications.
pub trait RegionDriver<V: Value, O: Operation<Type = V::Type>> {
    /// Returns an [`Iterator`] over borrowed views of every [`Region`] attached to the current operation application,
    /// in operation-defined order. Constructing and advancing this iterator cannot fail because the [`RegionDriver`]
    /// represents an already-validated application scope.
    fn regions<'r>(&'r self) -> impl Iterator<Item = RegionRef<'r, V, O>>
    where
        V: 'r,
        O: 'r;

    /// Returns the number of [`Region`]s attached to the current operation application.
    #[inline]
    fn region_count(&self) -> usize {
        self.regions().count()
    }

    /// Returns the [`RegionInterface`]s of every [`Region`] attached to the current operation application, in
    /// operation-defined order (e.g., for [`Operation::validate_region_interfaces`]). Interfaces are cached on their
    /// immutable sealed regions. An empty application or one attached region borrows its interface slice; several
    /// attached regions return an owned list cloned from their cached interfaces.
    #[inline]
    fn region_interfaces<'r>(&'r self) -> Cow<'r, [RegionInterface<V::Type>]>
    where
        V: 'r,
        O: 'r,
    {
        RegionInterface::collect(self.regions().map(RegionRef::interface))
    }

    /// Returns an owned [`Program`] representing each attached [`Region`], in order. Rules that forward their regions
    /// to [`PartialEvaluationContext::fold_or_residualize`](crate::PartialEvaluationContext::fold_or_residualize) or
    /// [`Context::bind`](crate::Context::bind) call this instead of mapping [`regions`](Self::regions) themselves so
    /// that the collection is compiled once per driver rather than once per calling operation type.
    #[inline]
    fn region_programs(&self) -> Vec<Program<V, O, Vec<V>, Vec<V>>> {
        self.regions().map(RegionRef::to_program).collect()
    }

    /// Returns a borrowed view of the [`Region`] at `index`, or an error when the current operation application has no
    /// region at that index.
    #[inline]
    fn region(&self, index: usize) -> Result<RegionRef<'_, V, O>, ProgramError> {
        self.regions()
            .nth(index)
            .ok_or_else(|| ProgramError::MalformedProgram(format!("region index {index} is out of range")))
    }
}

/// Zero-region [`RegionDriver`] scoped to one operation application outside a staged [`Instruction`]. Normal program
/// and context replay always provide their concrete application driver, including for [`Operation`] applications with
/// no attached [`Region`]s, which is what this driver is intended for. Any attempted nested-region request will result
/// in a [`ProgramError`].
#[derive(Copy, Clone, Debug, Default)]
pub struct EmptyRegionDriver;

impl<V: Value, O: Operation<Type = V::Type>> RegionDriver<V, O> for EmptyRegionDriver {
    #[inline]
    fn regions<'r>(&'r self) -> impl Iterator<Item = RegionRef<'r, V, O>>
    where
        V: 'r,
        O: 'r,
    {
        std::iter::empty()
    }
}

/// Borrowed [`Region`]s attached to one replayed [`Instruction`], supplied to an [`Operation`] application as
/// [`AttachedRegions::Replay`]. The roots remain in their source region arena and are exposed in instruction order
/// through the [`RegionDriver`] implementation of [`AttachedRegions`]. When a staging context imports them, `mappings`
/// preserves their source identities across every instruction in the surrounding replay. Construction validates that
/// every root belongs to `source`'s arena, which lets [`RegionDriver::regions`] remain non-fallible without trusting
/// callers to preserve that relationship.
///
/// Custom transforms can create one driver per instruction and attach it (as [`AttachedRegions::Replay`]) to their
/// region-aware operation rules. Share one [`RegionReplayMappings`] across those drivers so instructions referencing
/// the same source region reuse its destination import. Create fresh mappings for each source-arena replay, including
/// recursive replays. The driver exposes and imports attached regions; it does not transform their bodies. Contexts
/// that consume attached regions structurally (i.e., staging and differentiation contexts) own their specialization.
///
/// For example, the following imports attached regions incrementally into one builder while preserving sharing across
/// instructions. A transform can supply its established [`TypeIdentityRenaming`] when replay has replaced identities
/// referenced inside those regions, such as a symbolic dimension `m` becoming `m_replayed`.
///
/// ```
/// # use std::cell::RefCell;
/// # use std::rc::Rc;
/// # use ryft_core::{
/// #     AttachedRegions, Operation, ProgramBuilder, ProgramError, RegionId, RegionRef, RegionReplayMappings,
/// #     ReplayRegionDriver, Type, TypeIdentityRenaming, Value,
/// # };
/// fn import_attached_regions<V: Value, O: Operation<Type = V::Type>>(
///     source: RegionRef<'_, V, O>,
///     builder: &Rc<RefCell<ProgramBuilder<V, O>>>,
///     renaming: &TypeIdentityRenaming<<V::Type as Type>::Identity>,
/// ) -> Result<Vec<Vec<RegionId>>, ProgramError> {
///     let mappings = RegionReplayMappings::new();
///     source.instructions().iter().map(|instruction| {
///         let roots = instruction.regions();
///         let driver = ReplayRegionDriver::new(source, roots, &mappings)?.with_type_identity_renaming(renaming)?;
///
///         // Retain each region's declared input types after applying the replay's type-identity renaming.
///         AttachedRegions::from(driver).import_into(builder, &vec![None; roots.len()])
///     }).collect()
/// }
/// ```
pub struct ReplayRegionDriver<'r, V: Value, O: Operation<Type = V::Type>> {
    /// Borrowed [`Region`] view used to access every root's shared source arena.
    source: RegionRef<'r, V, O>,

    /// Source [`RegionId`]s attached to the replayed instruction, in application order.
    roots: &'r [RegionId],

    /// Source-to-destination [`Region`] mappings shared by every [`Instruction`] driver in the surrounding replay.
    /// A [`Program`] is replayed one [`Instruction`] at a time, and so each instruction receives a distinct
    /// [`ReplayRegionDriver`]. Region identity, however, belongs to the complete source region arena. Two instructions
    /// can attach to the same source region, and two attached roots can share a descendant:
    ///
    /// ```text
    /// source instruction A ──┐
    ///                        ├──▶ region 3 ──▶ region 1
    /// source instruction B ──┘
    /// ```
    ///
    /// Importing each instruction with a fresh source-to-destination map would copy region 3 and region 1 once for A
    /// and again for B. The resulting program might contain equivalent region bodies, but it would no longer preserve
    /// the source graph's sharing. Keeping one [`RegionReplayMappings`] value for the complete source replay lets the
    /// second import reuse the destination identifiers established by the first:
    ///
    /// ```text
    /// source region 1 ──▶ destination region 0
    /// source region 3 ──▶ destination region 1
    /// ```
    ///
    /// The replay may feed different instructions to different destination [`ProgramBuilder`]s as composed contexts
    /// decide whether and where to stage them. Because a [`RegionId`] is meaningful only within its owning arena, each
    /// destination builder needs an independent source-to-destination map. [`RegionReplayMappings`] therefore stores
    /// one [`DestinationRegionMapping`] per live destination [`ProgramBuilder`]. The same source region might map to
    /// region 1 in one builder and region 7 in another without either mapping affecting the other.
    ///
    /// One [`RegionReplayMappings`] value must be scoped to exactly one source-arena replay. Its per-destination state
    /// is shared across that replay's instruction drivers, but must not be reused for a different source arena.
    mappings: &'r RegionReplayMappings<V, O>,

    /// Shared [`RenamedRegionSource`] entry containing both the replay [`TypeIdentityRenaming`] and its renamed backing
    /// [`RegionArena`]. For example, after replay defines `m_replayed` for a source dimension `m`, an attached region's
    /// stored `Array[2, m]` types must become `Array[2, m_replayed]`. Both [`region_at`](Self::region_at) and
    /// [`import_into`](Self::import_into) use this entry's arena, so inspection and import see the same identities.
    /// The [`TypeIdentityRenaming`] also distinguishes destination imports whose formal input types agree but whose
    /// bodies reference different replayed dimensions. Formal-input instantiation remains a separate import step.
    ///
    /// [`RegionReplayMappings`] owns the cache across instructions. This driver owns only an [`Rc`] to its selected
    /// entry. Two instruction drivers using the same [`TypeIdentityRenaming`] share both the key and the renamed arena
    /// rather than cloning either. The entry keeps borrowed region views valid throughout this driver's lifetime.
    /// This is [`None`] when no identities change or there are no attached roots. Those drivers borrow the original
    /// source directly. Renaming preserves source region identifiers and shared descendants without modifying the
    /// source or specializing region bodies; staging owns specialization.
    renamed_source: Option<Rc<RenamedRegionSource<V, O>>>,
}

impl<'r, V: Value, O: Operation<Type = V::Type>> ReplayRegionDriver<'r, V, O> {
    /// Creates a driver for the attached roots of one instruction. Returns an error if any root is absent from
    /// `source`'s arena. Region identifiers are arena-local; callers must obtain `roots` from that same arena.
    ///
    /// # Parameters
    ///
    ///   - `source`: Borrowed [`Region`] providing the source [`RegionArena`]. Attached roots need not be descendants
    ///     of this region.
    ///   - `roots`: Attached [`RegionId`]s in [`Instruction`] order.
    ///   - `mappings`: Shared import state for this source-arena replay. Reuse it across instruction drivers, but
    ///     never across different source arenas or independent replays.
    #[inline]
    pub fn new(
        source: RegionRef<'r, V, O>,
        roots: &'r [RegionId],
        mappings: &'r RegionReplayMappings<V, O>,
    ) -> Result<Self, ProgramError> {
        for root in roots {
            source.with_id(*root)?;
        }
        Ok(Self { source, roots, mappings, renamed_source: None })
    }

    /// Applies the provided already-established replay identities to attached region metadata before either eager
    /// recursion or staging imports inspect it. The unchanged path keeps the source arena borrowed and preserves
    /// its sharing.
    ///
    /// For example, if replay replaces a dimension `m` with `m_replayed`, this makes an attached region's stored
    /// `Array[2, m]` types refer to `m_replayed` too. The same renamed source is used for both inspection and import,
    /// without modifying the original arena. Formal-input instantiation during import remains a separate step.
    /// Renaming errors from the source region types or operations are propagated to the caller.
    ///
    /// # Parameters
    ///
    ///   - `renaming`: Complete [`TypeIdentityRenaming`] already established by the enclosing replay, expressed
    ///     relative to the original source [`RegionArena`]. Apply it when constructing the instruction's driver, before
    ///     passing it to a transform rule. Drivers using the same renaming share the cached renamed source arena.
    pub fn with_type_identity_renaming(
        mut self,
        renaming: &TypeIdentityRenaming<<V::Type as Type>::Identity>,
    ) -> Result<Self, ProgramError> {
        if !renaming.is_identity() && !self.roots.is_empty() {
            let mut sources = self.mappings.renamed_sources.borrow_mut();
            let source = if let Some(source) = sources.iter().find(|source| &source.identity_renaming == renaming) {
                source.clone()
            } else {
                let arena = RegionArena::from_regions(
                    self.source
                        .arena()
                        .regions
                        .iter()
                        .map(|region| region.region.rename_type_identities(renaming))
                        .collect::<Result<Vec<_>, _>>()?,
                )?;
                let source = Rc::new(RenamedRegionSource { identity_renaming: renaming.clone(), arena });
                sources.push(source.clone());
                source
            };
            self.renamed_source = Some(source);
        }
        Ok(self)
    }

    /// Returns the number of attached [`Region`]s.
    #[inline]
    fn region_count(&self) -> usize {
        self.roots.len()
    }

    /// Returns the attached [`Region`] at `index`, which must be in range (see [`RegionDriver::regions`]).
    #[inline]
    fn region_at(&self, index: usize) -> RegionRef<'_, V, O> {
        let root = self.roots[index];
        match &self.renamed_source {
            Some(source) => RegionRef::new(&source.arena, root).unwrap(),
            None => self.source.with_id(root).unwrap(),
        }
    }

    /// Imports the attached [`Region`]s into `builder` through the replay's shared mappings (the body of
    /// [`AttachedRegions::import_into`] for [`AttachedRegions::Replay`], which has already validated the counts).
    fn import_into(
        self,
        builder: &Rc<RefCell<ProgramBuilder<V, O>>>,
        input_types: &[Option<Vec<V::Type>>],
    ) -> Result<Vec<RegionId>, ProgramError> {
        // Region IDs belong to one destination arena. Reuse only this builder's import caches, and remove entries
        // for builders that have been dropped. Weak references let the caches recognize a builder without keeping
        // it alive or preventing trace finalization from taking ownership of it.
        let builder_identity = Rc::downgrade(builder);
        let mut destinations = self.mappings.destinations.borrow_mut();
        destinations.retain(|mapping| mapping.builder.strong_count() > 0);
        let destination_index = destinations
            .iter()
            .position(|mapping| Weak::ptr_eq(&mapping.builder, &builder_identity))
            .unwrap_or_else(|| {
                destinations.push(DestinationRegionMapping {
                    builder: builder_identity,
                    region_mappings: Vec::new(),
                    instantiated_region_mappings: Vec::new(),
                });
                destinations.len() - 1
            });
        let destination = &mut destinations[destination_index];
        let mut builder = builder.borrow_mut();

        // An empty renaming is the identity substitution. Looking up any type identity returns that identity itself.
        // Use it as the ordinary cache key when no renamed source exists. Otherwise, use the type-identity renaming
        // already applied to the cached source arena, for example `m -> m_replayed` from an earlier instruction. The
        // local identity value also gives the borrowed fallback key a lifetime covering every root import.
        let identity_renaming = TypeIdentityRenaming::new();
        let replay_renaming =
            self.renamed_source.as_ref().map_or(&identity_renaming, |source| &source.identity_renaming);
        self.roots
            .iter()
            .zip(input_types)
            .map(|(root, input_types)| {
                // This view already includes the enclosing replay type-identity renaming. Formal input instantiation
                // below is a second, independent substitution applied to this view, not to the original source.
                let region = match &self.renamed_source {
                    Some(source) => RegionRef::new(&source.arena, *root)?,
                    None => self.source.with_id(*root)?,
                };

                // A root that interns a shared callee is interned again through the builder's own instantiation cache,
                // which every replay of the root reuses instead of deriving its formal input renaming again. Renamed
                // source views hold no interned callees, so only replays without a substitution reach this path.
                if let Some(callee) = region.arena().callee(*root) {
                    let callee = callee.clone();
                    return builder.intern_callee(&callee, input_types.as_deref());
                }

                // No requested input signature and no replay substitution. Import directly through the shared
                // region ID map. It records descendants too, so two attached roots can reuse one imported child.
                if input_types.is_none() && replay_renaming.is_identity() {
                    return Ok(
                        builder.import_region_with_remapping(region, destination.region_mapping(replay_renaming))
                    );
                }

                // A missing requested signature means "use this source view's declared inputs", which may already
                // contain replayed identities. Root, input signature, and replay type-identity renaming all belong
                // in the cache key as equal scalar inputs alone cannot distinguish bodies referring to different
                // dimensions.
                let declared_input_types = region.input_types();
                let input_types = input_types.as_ref().unwrap_or(&declared_input_types);
                if let Some(mapping) = destination.instantiated_region_mappings.iter().find(|mapping| {
                    &mapping.source_region == root
                        && mapping.input_types == *input_types
                        && &mapping.identity_renaming == replay_renaming
                }) {
                    return Ok(mapping.destination_region);
                }

                // Derive the additional substitution required by the requested formal inputs, such as `n -> k` when
                // a region declared over `Array[n]` is called with `Array[k]`. This validates the complete input
                // signature before importing the corresponding body.
                let input_renaming = V::Type::derive_identity_renaming(region.input_types().as_slice(), input_types)?;
                let imported = if input_renaming.is_identity() {
                    // No additional substitution is needed. Descendants can share the map for this replay
                    // type-identity renaming, including entries created by the direct-import path above.
                    builder.import_region_with_remapping(region, destination.region_mapping(replay_renaming))
                } else {
                    // This root's requested inputs require a distinct instantiation of its reachable closure.
                    // Do not put its IDs in the whole-arena map as another root may instantiate the same source
                    // descendant with different formal identities. Cache this completed root by its full key below.
                    builder.import_program(region.to_program().rename_type_identities(&input_renaming)?)
                };

                destination.instantiated_region_mappings.push(InstantiatedRegionMapping {
                    source_region: *root,
                    input_types: input_types.clone(),
                    destination_region: imported,
                    identity_renaming: replay_renaming.clone(),
                });
                Ok(imported)
            })
            .collect()
    }
}

/// Attached [`Region`]s supplied to one [`Context::bind`](crate::Context::bind) [`Operation`] application, in
/// operation-defined order. This is the one concrete region type that every context boundary accepts and that the
/// recursive transform drivers borrow; the variants differ only in how the regions are imported into a staging
/// context's destination [`ProgramBuilder`] (moved from owned programs, interned as shared callees by [`Arc`] identity,
/// or borrowed from a replayed program while preserving source-region sharing and type-identity renaming), while their
/// read side through [`RegionDriver`] is the same. Carrying the import strategy as data rather than as a type parameter
/// keeps every bind boundary, staging body, and transform rule compiled once per context rather than per driver type.
///
/// In terms of ergonomics, call sites just pass what they have. Specifically, owned [`Vec`]s and fixed-size arrays
/// of [`Program`]s and [`ReplayRegionDriver`]s convert through [`From`] implementations, while shared callees are
/// attached directly as [`AttachedRegions::Callees`].
pub enum AttachedRegions<'r, V: Value, O: Operation<Type = V::Type>> {
    /// No attached regions.
    Empty,

    /// Owned [`Program`]s, moved into the destination builder when imported.
    Owned(Vec<Program<V, O, Vec<V>, Vec<V>>>),

    /// Shared callee [`Program`]s (e.g., Just-In-Time compiled functions), interned by [`Arc`] identity when imported
    /// into a [`StagingContext`](crate::StagingContext), preserving sharing between repeated references to the same
    /// program.
    Callees(&'r [Arc<Program<V, O, Vec<V>, Vec<V>>>]),

    /// Borrowed [`Region`]s of one replayed [`Instruction`], imported through the replay's shared source-to-destination
    /// mappings (see [`ReplayRegionDriver`]).
    Replay(ReplayRegionDriver<'r, V, O>),
}

impl<V: Value, O: Operation<Type = V::Type>> AttachedRegions<'_, V, O> {
    /// Returns the attached [`Region`] at `index`, which must be in range.
    #[inline]
    fn region_at(&self, index: usize) -> RegionRef<'_, V, O> {
        match self {
            Self::Empty => unreachable!("empty attached regions have no region {index}"),
            Self::Owned(programs) => programs[index].entry_region_ref(),
            Self::Callees(callees) => callees[index].entry_region_ref(),
            Self::Replay(driver) => driver.region_at(index),
        }
    }

    /// Imports these attached [`Region`]s into the provided [`ProgramBuilder`] in application order and returns their
    /// [`RegionId`]s in the same order. Each type in `input_types` corresponds to the corresponding attached [`Region`]
    /// at that same index and [`None`] preserves its declared input [`TypeIdentity`](crate::TypeIdentity)s, while
    /// [`Some`] instantiates their nominal identities from the supplied input types. Importing is _structural_. It
    /// renames stored type metadata without re-inferring instruction outputs or replaying bodies. The staging context
    /// specializes bodies when input bounds or shapes become more precise, and reconciles signatures that depend on
    /// other attached regions before recording the operation.
    pub fn import_into(
        self,
        builder: &Rc<RefCell<ProgramBuilder<V, O>>>,
        input_types: &[Option<Vec<V::Type>>],
    ) -> Result<Vec<RegionId>, ProgramError> {
        let region_count = self.region_count();
        if region_count != input_types.len() {
            return Err(ProgramError::MalformedProgram(format!(
                "region type-identity instantiation count {} does not match attached region count {}",
                input_types.len(),
                region_count,
            )));
        }
        let programs = match self {
            Self::Empty => return Ok(Vec::new()),
            Self::Owned(programs) => programs,
            Self::Callees(callees) => {
                let mut builder = builder.borrow_mut();
                return callees
                    .iter()
                    .zip(input_types)
                    .map(|(callee, input_types)| builder.intern_callee(callee, input_types.as_deref()))
                    .collect();
            }
            Self::Replay(driver) => return driver.import_into(builder, input_types),
        };
        let mut builder = builder.borrow_mut();
        programs
            .into_iter()
            .zip(input_types)
            .map(|(program, input_types)| {
                Ok(builder.import_program(match input_types {
                    Some(input_types) => program.with_instantiated_type_identities(input_types)?.into_owned(),
                    None => program,
                }))
            })
            .collect()
    }
}

impl<V: Value, O: Operation<Type = V::Type>> RegionDriver<V, O> for AttachedRegions<'_, V, O> {
    #[inline]
    fn regions<'r>(&'r self) -> impl Iterator<Item = RegionRef<'r, V, O>>
    where
        V: 'r,
        O: 'r,
    {
        AttachedRegionsIterator { regions: self, index: 0, count: self.region_count() }
    }

    #[inline]
    fn region_count(&self) -> usize {
        match self {
            Self::Empty => 0,
            Self::Owned(programs) => programs.len(),
            Self::Callees(callees) => callees.len(),
            Self::Replay(driver) => driver.region_count(),
        }
    }

    #[inline]
    fn region(&self, index: usize) -> Result<RegionRef<'_, V, O>, ProgramError> {
        if index < self.region_count() {
            Ok(self.region_at(index))
        } else {
            Err(ProgramError::MalformedProgram(format!("region index {index} is out of range")))
        }
    }
}

impl<V: Value, O: Operation<Type = V::Type>> From<Vec<Program<V, O, Vec<V>, Vec<V>>>> for AttachedRegions<'_, V, O> {
    #[inline]
    fn from(programs: Vec<Program<V, O, Vec<V>, Vec<V>>>) -> Self {
        Self::Owned(programs)
    }
}

impl<V: Value, O: Operation<Type = V::Type>, const N: usize> From<[Program<V, O, Vec<V>, Vec<V>>; N]>
    for AttachedRegions<'_, V, O>
{
    #[inline]
    fn from(programs: [Program<V, O, Vec<V>, Vec<V>>; N]) -> Self {
        Self::Owned(Vec::from(programs))
    }
}

impl<'r, V: Value, O: Operation<Type = V::Type>> From<ReplayRegionDriver<'r, V, O>> for AttachedRegions<'r, V, O> {
    #[inline]
    fn from(driver: ReplayRegionDriver<'r, V, O>) -> Self {
        Self::Replay(driver)
    }
}

/// [`Iterator`] over the [`RegionRef`]s of [`AttachedRegions`] in application order (see [`RegionDriver::regions`]).
/// It is used instead of a closure-based adaptor so that the iterator chains of every consumer instantiate the same
/// few items, like the slice iterators of the owned-program drivers they replaced.
struct AttachedRegionsIterator<'s, 'r, V: Value, O: Operation<Type = V::Type>> {
    /// Attached regions being iterated.
    regions: &'s AttachedRegions<'r, V, O>,

    /// Index of the next region to yield.
    index: usize,

    /// Number of attached regions.
    count: usize,
}

impl<'s, V: Value, O: Operation<Type = V::Type>> Iterator for AttachedRegionsIterator<'s, '_, V, O> {
    type Item = RegionRef<'s, V, O>;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        if self.index < self.count {
            let region = self.regions.region_at(self.index);
            self.index += 1;
            Some(region)
        } else {
            None
        }
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        let remaining = self.count - self.index;
        (remaining, Some(remaining))
    }
}

impl<V: Value, O: Operation<Type = V::Type>> ExactSizeIterator for AttachedRegionsIterator<'_, '_, V, O> {}

/// Replay-scoped collection of source-to-destination [`RegionId`] mappings. One instance of this type is shared
/// by all [`ReplayRegionDriver`]s created while replaying one source [`Region`] arena. It maintains a separate
/// mapping for every live destination [`ProgramBuilder`] so repeated roots and shared descendants retain their identity
/// across [`Instruction`] applications without mixing the unrelated identifier spaces of different builders. It also
/// caches renamed source [`RegionArena`]s independently of those destinations (source entries avoid repeating the
/// renaming work, while destination maps preserve sharing during import). Both caches belong to exactly one
/// source-arena replay and are discarded when that replay finishes.
///
/// Create this state outside the instruction loop and lend it to each driver, as shown in [`ReplayRegionDriver`].
/// Never reuse it with another source arena. Source [`RegionId`]s and renamed-source entries are interpreted relative
/// to the original arena, whose identity is not part of the cache key. Multiple destination builders are supported
/// within the same replay; their import mappings are kept separate automatically.
pub struct RegionReplayMappings<V: Value, O: Operation<Type = V::Type>> {
    /// Per-destination [`DestinationRegionMapping`]s accumulated during a replay.
    destinations: RefCell<Vec<DestinationRegionMapping<V, O>>>,

    /// Renamed source [`RegionArena`]s cached by their complete [`TypeIdentityRenaming`] for this source replay.
    /// Each entry owns its [`TypeIdentityRenaming`] and the [`RegionArena`] produced by applying it. Instruction
    /// drivers clone only an [`Rc`] to that entry, so repeated uses do not reconstruct the whole arena or duplicate
    /// its renaming key. This cache avoids repeated construction; destination region sharing is maintained separately
    /// by [`destinations`](Self::destinations). It is independent of destination builders because renaming the source
    /// does not import it anywhere.
    renamed_sources: RefCell<Vec<Rc<RenamedRegionSource<V, O>>>>,
}

impl<V: Value, O: Operation<Type = V::Type>> RegionReplayMappings<V, O> {
    /// Creates an empty import state for one source-arena replay. Share it across that replay's instruction drivers
    /// and create a separate instance for each independent or recursive replay.
    #[inline]
    pub fn new() -> Self {
        Self::default()
    }
}

impl<V: Value, O: Operation<Type = V::Type>> Default for RegionReplayMappings<V, O> {
    #[inline]
    fn default() -> Self {
        Self { destinations: RefCell::new(Vec::new()), renamed_sources: RefCell::new(Vec::new()) }
    }
}

/// Source-to-destination [`RegionId`] mapping for one live destination [`ProgramBuilder`] participating in a
/// [`Region`] replay. [`RegionReplayMappings`] owns one of these values per destination because [`RegionId`]s are local
/// to their owning arenas.
///
/// Type identity renaming and region mapping describe different substitutions. A [`TypeIdentityRenaming`] changes
/// identities inside types and operation payloads, such as `m` becoming `m_replayed`. A region map records where a
/// region was imported, such as source region 3 becoming destination region 7. Each [`TypeIdentityRenaming`] therefore
/// selects its own region map. Requested formal input types add another key dimension for instantiated root imports.
struct DestinationRegionMapping<V: Value, O: Operation<Type = V::Type>> {
    /// Weak identity of the destination [`ProgramBuilder`]. Weak ownership prevents replay bookkeeping from keeping
    /// a completed builder alive or interfering with trace finalization through `Rc::try_unwrap`.
    builder: Weak<RefCell<ProgramBuilder<V, O>>>,

    /// Source-to-destination [`RegionId`] mappings, each keyed by the replay's [`TypeIdentityRenaming`].
    ///
    /// Every map records all imported descendants as well as roots. If two source roots share region 3, importing
    /// the second root under the same [`TypeIdentityRenaming`] reuses the first import of region 3. A different
    /// [`TypeIdentityRenaming`] needs a separate map because region 3's body may now reference a different replayed
    /// dimension. The [`TypeIdentityRenaming`] is an ordinary key here; unchanged imports need no separate cache
    /// or behavior.
    ///
    /// These maps apply when requested formal input types require no further identity substitution.
    /// Imports that instantiate formal identities are cached by root and input signature in
    /// [`instantiated_region_mappings`](Self::instantiated_region_mappings).
    region_mappings: Vec<(TypeIdentityRenaming<<V::Type as Type>::Identity>, HashMap<RegionId, RegionId>)>,

    /// Imported region roots keyed by source root, requested input types, and replay [`TypeIdentityRenaming`].
    ///
    /// Unlike [`region_mappings`](Self::region_mappings), this cache distinguishes two uses of the same root with
    /// different formal input identities. Its values identify completed root imports, not the descendant maps used
    /// while importing them. Entries whose formal instantiation is the identity can reuse `region_mappings` to import
    /// their descendants.
    instantiated_region_mappings: Vec<InstantiatedRegionMapping<V::Type>>,
}

impl<V: Value, O: Operation<Type = V::Type>> DestinationRegionMapping<V, O> {
    /// Returns the descendant-preserving import map for `identity_renaming`, creating it on first use.
    fn region_mapping(
        &mut self,
        identity_renaming: &TypeIdentityRenaming<<V::Type as Type>::Identity>,
    ) -> &mut HashMap<RegionId, RegionId> {
        let index =
            self.region_mappings
                .iter()
                .position(|(existing, _)| existing == identity_renaming)
                .unwrap_or_else(|| {
                    self.region_mappings.push((identity_renaming.clone(), HashMap::new()));
                    self.region_mappings.len() - 1
                });
        &mut self.region_mappings[index].1
    }
}

/// Cached import of one source [`Region`] instantiated for a particular input type signature. A source region can
/// be imported into the same destination [`ProgramBuilder`] under multiple [`TypeIdentity`](crate::TypeIdentity)
/// renamings, so the source [`RegionId`] alone cannot identify the resulting destination region. This mapping retains
/// the complete instantiation key and the corresponding imported root so repeated applications with the same live
/// input [`TypeIdentity`](crate::TypeIdentity)s can preserve region sharing.
struct InstantiatedRegionMapping<T: Type> {
    /// Root of the [`Region`] in the replay's source [`RegionArena`].
    source_region: RegionId,

    /// Complete actual input [`Type`] signature used to instantiate [`source_region`](Self::source_region).
    /// Exact types are required for cache reuse because the imported region retains these live
    /// [`TypeIdentity`](crate::TypeIdentity)s and attached [`Instruction`]s do not store a separate
    /// per-invocation renaming.
    input_types: Vec<T>,

    /// Root of the instantiated [`Region`] in the destination [`ProgramBuilder`]'s [`RegionArena`].
    destination_region: RegionId,

    /// Replay [`TypeIdentityRenaming`] applied to the source before deriving its formal-input instantiation.
    /// This is part of the root-cache key, alongside [`source_region`](Self::source_region) and
    /// [`input_types`](Self::input_types). For example, a region with unchanged scalar inputs may contain an array
    /// constructor referencing `m`. Replaying `m` as `m_first` versus `m_second` requires different imported bodies
    /// despite identical input signatures. The [`TypeIdentityRenaming`]-keyed descendant maps in
    /// [`DestinationRegionMapping::region_mappings`] cannot replace this root/signature key.
    identity_renaming: TypeIdentityRenaming<T::Identity>,
}

/// Describes how an [`Operation`] supplies an attached [`Region`] input. The region and its input are selected by
/// [`Operation::input_region_provenance`]. Input indices in [`InputRegionProvenance::Input`] refer to the attaching
/// instruction's inputs. This describes semantic data flow, independently of diagnostic
/// [`Provenance`](crate::Provenance).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum InputRegionProvenance {
    /// No provenance is declared. This does not imply local creation and is invalid for an executed reference input.
    #[default]
    None,

    /// The region input corresponds to an instruction input. Ordinary values may be sliced or evolve across iterations
    /// while references forward the complete caller handle and construct any views inside the region.
    Input {
        /// Position of the supplying input in the attaching instruction.
        index: usize,
    },

    /// The operation creates the input for the region invocation without forwarding a caller input. Ordinary values
    /// carry no reference ownership. A reference receives a distinct operation-owned root borrowed by the region;
    /// it cannot be consumed or escape through a reference output. The operation owns initialization and publication
    /// as ordinary outputs. This declaration alone grants no initialization or memory-access permission.
    Local,
}

/// Identifies one attached [`Region`] output that may produce an [`Operation`] output. Provenance is relative to an
/// [`Operation`] application: [`region_index`](Self::region_index) selects an entry from [`Instruction::regions`],
/// and [`output_index`](Self::output_index) selects an output of that attached region. Refer to
/// [`Operation::output_region_provenance`] for how operations provide this kind of provenance information. Despite
/// the related name, this is unrelated to the non-semantic diagnostic [`Provenance`](crate::Provenance) recorded on
/// instructions; this type instead describes real data flow that transforms rely on.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct OutputRegionProvenance {
    /// Index of the attached [`Region`] in the [`Operation`]-defined region order.
    pub region_index: usize,

    /// Index of the output in the attached [`Region`]'s output boundary.
    pub output_index: usize,
}

/// Liveness of the [`Region`]s attached to one [`Instruction`], which [`Program::into_pruned`]
/// provides to [`Operation::prune_boundary`].
pub trait RegionLiveness {
    /// Returns whether each input of the attached [`Region`] at `region_index` is live when only the outputs of that
    /// region that `used_outputs` marks are used. Inputs that the region needs for work that is retained even when
    /// unused (e.g., observable effects) are always live, and the liveness accounts for the pruning of the
    /// region-carrying instructions nested in the region. Answers are memoized, so repeated queries (e.g.,
    /// while a `scan` operation computes the fixed point of its carries) are cheap.
    fn used_region_inputs(&mut self, region_index: usize, used_outputs: &[bool]) -> Result<Vec<bool>, ProgramError>;
}

/// Producer and execution semantics of the regions attached to one [`Operation`], layered on top of its boundary
/// provenance. [`Operation::input_region_provenance`] and [`Operation::output_region_provenance`] declare only which
/// instruction inputs correspond to region inputs and which region outputs may supply instruction outputs, which is
/// what reference analyses, builders, and boundary pruning need. A region data flow declaration additionally states
/// which values produce each boundary value and which region outputs executing the operation demands. The two layers
/// can differ: the provenance of a `while` loop correctly maps each body input to the corresponding instruction input,
/// but the body also receives the outputs of its previous iteration, and so its data flow is [`Custom`](Self::Custom).
/// Kernel calls declare operation-local region inputs and composite calls declare exact provenance. Both declare
/// [`Atomic`](Self::Atomic) data flow because residual planning treats the whole call as one producer.
///
/// No declaration implies equal runtime values or reference identity; reference contracts remain separate. Pass
/// the declaration returned by [`Operation::region_data_flow`] to queries with that same operation and its actual
/// application boundary. Note that combining a declaration with another operation does not preserve its semantic
/// contract.
#[derive(Copy, Clone)]
pub enum RegionDataFlow<'o> {
    /// Declares nothing beyond the boundary provenance. Analyses must not infer single-invocation semantics,
    /// the absence of producers, or permission to replay the operation, and so the query functions report
    /// [`Unknown`](RegionDataFlowSources::Unknown) sources and demand every output of every computation region.
    Opaque,

    /// Declares that the boundary provenance of the operation is exactly its data flow: each computation
    /// region executes once per application, its inputs are produced by the instruction inputs that
    /// [`Operation::input_region_provenance`] names, and each instruction output is produced by the
    /// region outputs that [`Operation::output_region_provenance`] names, without feedback or bypasses.
    Provenance,

    /// Declares that the operation is one producer of its outputs, like an operation without regions. Computation
    /// regions that return values execute once per application as [`Provenance`](Self::Provenance) declares. A region
    /// that returns no values may run repeatedly when each invocation receives only operation-local values and
    /// immutable instruction inputs. For example, each grid point of a kernel launch writes through local block
    /// references. No region output feeds the next invocation or directly produces a result of the launch.
    ///
    /// Every output has [`Unknown`](RegionDataFlowSources::Unknown) sources, so analyses never look through the
    /// operation to the producers inside its regions. Unlike [`Opaque`](Self::Opaque) declarations, this grants
    /// permission to replay the whole operation, which recomputes its outputs, whenever
    /// its effects allow replay. Region inputs and execution demands are those of [`Provenance`](Self::Provenance)
    /// declarations. Composite calls declare this data flow, which matches how JAX's residual policies treat
    /// `custom_jvp_call` and `custom_vjp_call`, whose outputs a policy classifies by the call itself and which
    /// are replayed whole when the policy does not save them, whatever work the call contains.
    Atomic,

    /// Borrows the operation's own [`RegionDataFlowRule`] for recurrences, bypasses, or regions that execute without
    /// producing any output of the operation (e.g., the condition of a `while` loop).
    ///
    /// Note that rules are trait objects rather than a generic parameter because a generic rule type would require an
    /// associated rule type on every `Operation` implementation (associated type defaults are unstable), a generated
    /// rule enum for every derived operation enum whose variants carry different rules, and a type parameter on every
    /// consumer of this declaration. Rules are queried once per instruction during analyses, so dynamic dispatch costs
    /// nothing measurable.
    Custom(&'o dyn RegionDataFlowRule),
}

impl RegionDataFlow<'_> {
    /// Returns the validated producer sources of one input of an attached computation region. For
    /// [`Provenance`](Self::Provenance) and [`Atomic`](Self::Atomic) declarations, the sources come
    /// from [`Operation::input_region_provenance`], and an input without declared provenance has
    /// [`Unknown`](RegionDataFlowSources::Unknown) sources, like every input of an [`Opaque`](Self::Opaque)
    /// declaration.
    ///
    /// # Parameters
    ///
    ///   - `operation`: Operation whose region roles and provenance declarations supply the contract.
    ///   - `region_index`: Attached computation-region position.
    ///   - `input_index`: Position in that region's input boundary.
    ///   - `boundary`: Actual instruction and attached-region boundary counts.
    ///
    /// # Errors
    ///
    /// Returns [`ProgramError::MalformedProgram`] for invalid positions, roles, or declarations, and the errors of
    /// custom rules.
    pub fn input_sources<O: Operation>(
        self,
        operation: &O,
        region_index: usize,
        input_index: usize,
        boundary: RegionDataFlowBoundary<'_>,
    ) -> Result<RegionDataFlowSources, ProgramError> {
        Self::validate_boundary(operation, boundary)?;
        let region = Self::validate_region(operation, region_index, boundary)?;
        if input_index >= region.input_count {
            return Err(ProgramError::MalformedProgram(format!(
                "operation `{}` declares input {} of region {} with {} inputs",
                operation.name(),
                input_index,
                region_index,
                region.input_count,
            )));
        }
        let sources = match self {
            Self::Opaque => RegionDataFlowSources::Unknown,
            Self::Provenance | Self::Atomic => match operation.input_region_provenance(region_index, input_index) {
                InputRegionProvenance::None => RegionDataFlowSources::Unknown,
                InputRegionProvenance::Local => RegionDataFlowSources::Known(Vec::new()),
                InputRegionProvenance::Input { index } => {
                    RegionDataFlowSources::Known(vec![RegionDataFlowSource::InstructionInput(index)])
                }
            },
            Self::Custom(rule) => rule.input_sources(region_index, input_index, boundary)?,
        };
        Self::validate_sources(operation, &sources, boundary)?;
        Ok(sources)
    }

    /// Returns the validated producer sources of one instruction output. For [`Provenance`](Self::Provenance)
    /// declarations, the sources come from [`Operation::output_region_provenance`], and an output without declared
    /// provenance has [`Unknown`](RegionDataFlowSources::Unknown) sources, because the operation itself produces it.
    /// Every output of an [`Opaque`](Self::Opaque) or [`Atomic`](Self::Atomic) declaration also has unknown sources.
    /// Only a custom rule can declare that an output has no producers, by returning an empty source list.
    ///
    /// # Parameters
    ///
    ///   - `operation`: Operation whose region roles and provenance declarations supply the contract.
    ///   - `output_index`: Position in the instruction's output boundary.
    ///   - `boundary`: Actual instruction and attached-region boundary counts.
    ///
    /// # Errors
    ///
    /// Returns [`ProgramError::MalformedProgram`] for invalid positions, roles, or declarations, and the errors of
    /// custom rules.
    pub fn output_sources<O: Operation>(
        self,
        operation: &O,
        output_index: usize,
        boundary: RegionDataFlowBoundary<'_>,
    ) -> Result<RegionDataFlowSources, ProgramError> {
        Self::validate_boundary(operation, boundary)?;
        if output_index >= boundary.output_count {
            return Err(ProgramError::MalformedProgram(format!(
                "operation `{}` declares output {} with {} outputs",
                operation.name(),
                output_index,
                boundary.output_count,
            )));
        }
        let sources = match self {
            Self::Opaque | Self::Atomic => RegionDataFlowSources::Unknown,
            Self::Provenance => {
                let origins = operation.output_region_provenance(output_index);
                if origins.is_empty() {
                    RegionDataFlowSources::Unknown
                } else {
                    RegionDataFlowSources::Known(origins.into_iter().map(RegionDataFlowSource::RegionOutput).collect())
                }
            }
            Self::Custom(rule) => rule.output_sources(output_index, boundary)?,
        };
        Self::validate_sources(operation, &sources, boundary)?;
        Ok(sources)
    }

    /// Returns the validated demanded outputs of each attached region, as described by
    /// [`RegionDataFlowRule::execution_demands`]. For [`Provenance`](Self::Provenance) declarations, each used
    /// instruction output demands the region outputs that its [`Operation::output_region_provenance`] names, every
    /// computation region executes the work that it retains for its effects, and rule regions never execute. When
    /// a used output has no declared provenance, every output of every computation region is demanded.
    /// [`Atomic`](Self::Atomic) declarations demand what [`Provenance`](Self::Provenance) declarations demand,
    /// because their regions execute in the same way. Every output of every computation region is also demanded
    /// for [`Opaque`](Self::Opaque) declarations, used outputs or not, because their regions may execute for their
    /// effects. Both cases over-approximate the executed work rather than describing it precisely.
    ///
    /// # Parameters
    ///
    ///   - `operation`: Operation whose region roles and provenance declarations supply the contract.
    ///   - `used_outputs`: Used instruction outputs, marked in output order. No output may be marked for an
    ///     instruction that is retained only for its effects.
    ///   - `boundary`: Actual instruction and attached-region boundary counts.
    ///   - `regions`: Liveness of the attached regions, which custom rules use to extend the demanded outputs to
    ///     everything that the operation's own semantics need.
    ///
    /// # Errors
    ///
    /// Returns [`ProgramError::MalformedProgram`] for invalid boundaries, roles, or demanded outputs, and the errors of
    /// custom rules and region liveness queries.
    pub fn execution_demands<O: Operation>(
        self,
        operation: &O,
        used_outputs: &[bool],
        boundary: RegionDataFlowBoundary<'_>,
        regions: &mut dyn RegionLiveness,
    ) -> Result<Vec<Option<Vec<bool>>>, ProgramError> {
        Self::validate_boundary(operation, boundary)?;
        if used_outputs.len() != boundary.output_count {
            return Err(ProgramError::MalformedProgram(format!(
                "operation `{}` receives used outputs for {} positions but has {} outputs",
                operation.name(),
                used_outputs.len(),
                boundary.output_count,
            )));
        }

        let demand = match self {
            Self::Opaque | Self::Provenance | Self::Atomic => {
                let mut demand = boundary
                    .regions
                    .iter()
                    .enumerate()
                    .map(|(region_index, region)| {
                        (operation.region_role(region_index) == Some(RegionRole::Computation))
                            .then(|| vec![false; region.output_count])
                    })
                    .collect::<Vec<_>>();

                // Opaque declarations demand everything, even for instructions retained only for their effects.
                let mut unknown = matches!(self, Self::Opaque);
                for (output_index, used) in used_outputs.iter().enumerate() {
                    if !used {
                        continue;
                    }

                    // Atomic outputs hide their sources only from producer queries, while their regions execute like
                    // those of provenance declarations.
                    let declaration = if matches!(self, Self::Atomic) { Self::Provenance } else { self };
                    match declaration.output_sources(operation, output_index, boundary)? {
                        RegionDataFlowSources::Unknown => unknown = true,
                        RegionDataFlowSources::Known(sources) => {
                            for source in sources {
                                if let RegionDataFlowSource::RegionOutput(origin) = source {
                                    // Validated sources only name computation regions, which always have demand.
                                    demand[origin.region_index].as_mut().unwrap()[origin.output_index] = true;
                                }
                            }
                        }
                    }
                }

                if unknown {
                    for demanded_outputs in demand.iter_mut().flatten() {
                        demanded_outputs.fill(true);
                    }
                }

                demand
            }
            Self::Custom(rule) => {
                let mut regions = ValidatedDataFlowLiveness { operation, boundary, regions };
                rule.execution_demands(used_outputs, boundary, &mut regions)?
            }
        };

        if demand.len() != boundary.regions.len() {
            return Err(ProgramError::MalformedProgram(format!(
                "operation `{}` declares demanded outputs for {} regions but has {} regions",
                operation.name(),
                demand.len(),
                boundary.regions.len(),
            )));
        }

        for (region_index, demanded_outputs) in demand.iter().enumerate() {
            if let Some(demanded_outputs) = demanded_outputs {
                let region = Self::validate_region(operation, region_index, boundary)?;
                if demanded_outputs.len() != region.output_count {
                    return Err(ProgramError::MalformedProgram(format!(
                        "operation `{}` declares demanded outputs for {} positions of region {} with {} outputs",
                        operation.name(),
                        demanded_outputs.len(),
                        region_index,
                        region.output_count,
                    )));
                }
            }
        }

        Ok(demand)
    }

    /// Validates that the instruction has one boundary for every declared region slot.
    fn validate_boundary<O: Operation>(
        operation: &O,
        boundary: RegionDataFlowBoundary<'_>,
    ) -> Result<(), ProgramError> {
        if boundary.regions.len() != operation.region_slots().len() {
            return Err(ProgramError::MalformedProgram(format!(
                "operation `{}` has {} attached region boundaries but declares {} regions",
                operation.name(),
                boundary.regions.len(),
                operation.region_slots().len(),
            )));
        }
        Ok(())
    }

    /// Returns the validated [`RegionDataFlowRegionBoundary`] of an attached computation region.
    fn validate_region<O: Operation>(
        operation: &O,
        region_index: usize,
        boundary: RegionDataFlowBoundary<'_>,
    ) -> Result<RegionDataFlowRegionBoundary, ProgramError> {
        let region = boundary.regions.get(region_index).ok_or_else(|| {
            ProgramError::MalformedProgram(format!(
                "operation `{}` declares region {} but has {} attached regions",
                operation.name(),
                region_index,
                boundary.regions.len(),
            ))
        })?;
        if operation.region_role(region_index) != Some(RegionRole::Computation) {
            return Err(ProgramError::MalformedProgram(format!(
                "operation `{}` declares data flow through non-computation region {}",
                operation.name(),
                region_index,
            )));
        }
        Ok(*region)
    }

    /// Validates every declared source before a consumer indexes instruction or region boundaries.
    fn validate_sources<O: Operation>(
        operation: &O,
        sources: &RegionDataFlowSources,
        boundary: RegionDataFlowBoundary<'_>,
    ) -> Result<(), ProgramError> {
        let RegionDataFlowSources::Known(sources) = sources else {
            return Ok(());
        };
        for source in sources {
            match *source {
                RegionDataFlowSource::InstructionInput(index) if index >= boundary.input_count => {
                    return Err(ProgramError::MalformedProgram(format!(
                        "operation `{}` declares instruction input {} but has {} inputs",
                        operation.name(),
                        index,
                        boundary.input_count,
                    )));
                }
                RegionDataFlowSource::InstructionInput(_) => {}
                RegionDataFlowSource::RegionInput { region_index, input_index } => {
                    let region = Self::validate_region(operation, region_index, boundary)?;
                    if input_index >= region.input_count {
                        return Err(ProgramError::MalformedProgram(format!(
                            "operation `{}` declares input {} of region {} with {} inputs",
                            operation.name(),
                            input_index,
                            region_index,
                            region.input_count,
                        )));
                    }
                }
                RegionDataFlowSource::RegionOutput(origin) => {
                    let region = Self::validate_region(operation, origin.region_index, boundary)?;
                    if origin.output_index >= region.output_count {
                        return Err(ProgramError::MalformedProgram(format!(
                            "operation `{}` declares output {} of region {} with {} outputs",
                            operation.name(),
                            origin.output_index,
                            origin.region_index,
                            region.output_count,
                        )));
                    }
                }
            }
        }
        Ok(())
    }
}

impl Debug for RegionDataFlow<'_> {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Opaque => formatter.write_str("Opaque"),
            Self::Provenance => formatter.write_str("Provenance"),
            Self::Atomic => formatter.write_str("Atomic"),
            Self::Custom(_) => {
                // Custom rules are trait objects without a `Debug` bound, so only their variant is shown.
                formatter.debug_tuple("Custom").finish_non_exhaustive()
            }
        }
    }
}

/// Input and output counts of one attached region, in its declared boundary order.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct RegionDataFlowRegionBoundary {
    /// Number of region inputs.
    pub input_count: usize,

    /// Number of region outputs.
    pub output_count: usize,
}

/// Counts for one operation application supplied to context-independent [`RegionDataFlowRule`]s. Callers derive
/// these counts from the actual instruction and its attached regions, without pruning or changing their order.
#[derive(Copy, Clone, Debug)]
pub struct RegionDataFlowBoundary<'o> {
    /// Number of instruction inputs.
    pub input_count: usize,

    /// Number of instruction outputs.
    pub output_count: usize,

    /// Region boundary counts, in the operation's declared region-slot order.
    pub regions: &'o [RegionDataFlowRegionBoundary],
}

/// One possible producer source relative to an operation application. These edges describe producer ancestry,
/// including sliced inputs and values from other iterations, rather than runtime equality or reference aliasing.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum RegionDataFlowSource {
    /// An input of the attaching instruction.
    InstructionInput(usize),

    /// An attached region input whose initial and feedback sources the rule describes separately.
    RegionInput {
        /// Position of the attached computation region.
        region_index: usize,

        /// Position in that region's input boundary.
        input_index: usize,
    },

    /// An output of an attached computation region.
    RegionOutput(OutputRegionProvenance),
}

/// Possible producer sources of an instruction output or attached region input.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RegionDataFlowSources {
    /// No complete declaration is available. Analyses keep the region-carrying operation itself as a possible producer.
    Unknown,

    /// Ordered alternative sources. An empty list declares an input that the operation creates or a known empty set
    /// of producers. It is distinct from an undeclared source and from an empty [`Operation::output_region_provenance`]
    /// list.
    Known(Vec<RegionDataFlowSource>),
}

/// Context-independent producer and execution semantics owned by an operation payload. Rules contain no residual
/// policy, storage, or emission decisions. Analyses query rules through the functions of [`RegionDataFlow`], which
/// validate boundary positions, computation roles, and the demanded outputs that rules return before an analysis
/// traverses the returned edges. Rules must return deterministic declarations for the same operation metadata and
/// boundary, independently of residual policy or storage decisions. Custom rules must validate their own
/// operation-specific boundary layout before indexing it, while [`RegionDataFlow`] validates generic positions,
/// computation roles, and the demanded outputs that rules return.
pub trait RegionDataFlowRule {
    /// Returns initial and feedback producer sources of one attached computation-region input. Initial sources may
    /// be instruction inputs; feedback may name inputs or outputs in any attached computation region.
    ///
    /// # Parameters
    ///
    ///   - `region_index`: Attached computation-region position.
    ///   - `input_index`: Position in that region's input boundary.
    ///   - `boundary`: Actual instruction and attached-region boundary counts.
    ///
    /// # Errors
    ///
    /// Returns an error for a boundary incompatible with the operation's semantic layout.
    fn input_sources(
        &self,
        region_index: usize,
        input_index: usize,
        boundary: RegionDataFlowBoundary<'_>,
    ) -> Result<RegionDataFlowSources, ProgramError>;

    /// Returns possible producer sources of an instruction output. Include initial or bypass sources when they can
    /// supply the output; retain declared alternative order. Known empty sources must be stated explicitly.
    ///
    /// # Parameters
    ///
    ///   - `output_index`: Position in the instruction's output boundary.
    ///   - `boundary`: Actual instruction and attached-region boundary counts.
    ///
    /// # Errors
    ///
    /// Returns an error for a boundary incompatible with the operation's semantic layout.
    fn output_sources(
        &self,
        output_index: usize,
        boundary: RegionDataFlowBoundary<'_>,
    ) -> Result<RegionDataFlowSources, ProgramError>;

    /// Returns the demanded outputs of each attached region, in region order, when only the instruction outputs that
    /// `used_outputs` marks are used. `None` means that the region does not execute, and `Some(demanded_outputs)` means
    /// that it computes the outputs that `demanded_outputs` marks, together with the work that it retains for its
    /// effects, even when no output is marked. Use `regions` to extend the demanded outputs to everything that the
    /// operation's own semantics need (e.g., the carries that later iterations of a loop read). Rule regions must
    /// remain `None`, and so must a region that the operation statically bypasses, including its effects.
    ///
    /// # Parameters
    ///
    ///   - `used_outputs`: Used instruction outputs, marked in output order. No output may be marked
    ///     for an instruction that is retained only for its effects.
    ///   - `boundary`: Actual instruction and attached-region boundary counts.
    ///   - `regions`: Region-local liveness, including work retained for effects and nested boundary pruning.
    ///
    /// # Errors
    ///
    /// Returns errors from boundary validation or region liveness.
    fn execution_demands(
        &self,
        used_outputs: &[bool],
        boundary: RegionDataFlowBoundary<'_>,
        regions: &mut dyn RegionLiveness,
    ) -> Result<Vec<Option<Vec<bool>>>, ProgramError>;
}

/// [`RegionLiveness`] that validates the queries of a custom [`RegionDataFlowRule`] and the answers that it receives,
/// so that the rule can index them without further checks.
struct ValidatedDataFlowLiveness<'a, 'o, O: Operation> {
    /// Operation declaring region roles and semantic data flow.
    operation: &'o O,

    /// Actual instruction and region boundary counts.
    boundary: RegionDataFlowBoundary<'o>,

    /// Liveness of the attached regions, which answers the validated queries.
    regions: &'a mut dyn RegionLiveness,
}

impl<O: Operation> RegionLiveness for ValidatedDataFlowLiveness<'_, '_, O> {
    fn used_region_inputs(&mut self, region_index: usize, used_outputs: &[bool]) -> Result<Vec<bool>, ProgramError> {
        let region = RegionDataFlow::validate_region(self.operation, region_index, self.boundary)?;
        if used_outputs.len() != region.output_count {
            return Err(ProgramError::MalformedProgram(format!(
                "operation `{}` queries liveness with used outputs for {} positions of region {} with {} outputs",
                self.operation.name(),
                used_outputs.len(),
                region_index,
                region.output_count,
            )));
        }
        let used_inputs = self.regions.used_region_inputs(region_index, used_outputs)?;
        if used_inputs.len() != region.input_count {
            return Err(ProgramError::MalformedProgram(format!(
                "operation `{}` receives liveness for {} inputs of region {} with {} inputs",
                self.operation.name(),
                used_inputs.len(),
                region_index,
                region.input_count,
            )));
        }
        Ok(used_inputs)
    }
}

/// One cached source view for a complete replay [`TypeIdentityRenaming`]. The replay cache and its instruction drivers
/// share this immutable entry through [`Rc`]. Renaming the whole [`RegionArena`] preserves its local [`RegionId`]s and
/// shared descendants. These are source identifiers, not destination imports; the same entry can therefore supply views
/// to drivers importing into different builders.
struct RenamedRegionSource<V: Value, O: Operation<Type = V::Type>> {
    /// [`TypeIdentityRenaming`] already applied to every region's types and operation payloads
    /// in [`arena`](Self::arena).
    identity_renaming: TypeIdentityRenaming<<V::Type as Type>::Identity>,

    /// Owned source [`RegionArena`] backing the renamed region views. Source [`RegionId`]s retain their positions.
    arena: RegionArena<V, O>,
}

/// Dependencies that the types of the constants of a sealed [`Region`] place on its other [`Atom`]s. The type of a
/// constant can refer to a [`TypeIdentity`](crate::TypeIdentity) that another constant defines or that inputs of the
/// region establish (e.g., a captured array whose extent is a captured dimension). Nothing reads the value of such an
/// atom for the constant, so following the uses of atoms alone drops it, and a region that is rebuilt without it is
/// rejected when it is sealed. This is the only record of those dependencies. Whatever decides which atoms of a
/// region survive (i.e., simplification, boundary pruning, replay, filtering, and residual placement) applies it
/// with [`Self::mark_live`] once the atoms that are used are known.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct ConstantTypeDependencies<I> {
    /// Each constant whose type refers to an identity, paired with the position of that identity in `identities`.
    /// The pairs are ordered by constant.
    references: Vec<(AtomId, usize)>,

    /// Identities to which the types of constants refer, each with the atoms that establish it, any one of which
    /// satisfies the dependency. Those atoms are the one constant whose type defines the identity, or the inputs
    /// of the region whose types mention it, in input order.
    identities: Vec<(I, Vec<AtomId>)>,
}

impl<I> ConstantTypeDependencies<I> {
    /// Returns whether no constant of the region has a type that refers to an identity.
    pub(crate) fn is_empty(&self) -> bool {
        self.references.is_empty()
    }

    /// Returns the atoms that establish the identities to which the types of constants refer.
    pub(crate) fn providers(&self) -> impl Iterator<Item = AtomId> {
        self.identities.iter().flat_map(|(_, providers)| providers.iter().copied())
    }

    /// Marks the atoms that live constants need for their types and returns the newly marked atoms in atom order.
    /// `live` holds one flag per [`Atom`] of the sealed [`Region`] that owns these dependencies. A live atom that
    /// establishes an identity satisfies its dependency. Otherwise, `establish` receives that identity and the atoms
    /// of the region that establish it, and returns the atom to mark, if any. A rebuild within the boundary of the
    /// region marks the first of those atoms. A rebuild into another boundary marks nothing for an identity that the
    /// inputs of that boundary establish, because an identity has one definition. Each identity is offered at most
    /// once, and a worklist follows the dependencies of newly marked constants regardless of atom order.
    pub(crate) fn mark_live<'d>(
        &'d self,
        live: &mut [bool],
        mut establish: impl FnMut(&'d I, &'d [AtomId]) -> Option<AtomId>,
    ) -> Vec<AtomId> {
        let mut marked = Vec::new();
        if self.is_empty() {
            return marked;
        }

        let mut satisfied = vec![false; self.identities.len()];
        let mut pending = Vec::new();
        let mut satisfy = |identity: usize, live: &mut [bool], pending: &mut Vec<AtomId>| {
            if std::mem::replace(&mut satisfied[identity], true) {
                return;
            }

            let (identity, providers) = &self.identities[identity];
            if !providers.iter().any(|provider| live[provider.index()])
                && let Some(atom) = establish(identity, providers.as_slice())
            {
                live[atom.index()] = true;
                marked.push(atom);
                pending.push(atom);
            }
        };

        for (constant, identity) in &self.references {
            if live[constant.index()] {
                satisfy(*identity, live, &mut pending);
            }
        }

        while let Some(constant) = pending.pop() {
            let first = self.references.partition_point(|(candidate, _)| candidate.index() < constant.index());
            for (_, identity) in self.references[first..].iter().take_while(|(candidate, _)| *candidate == constant) {
                satisfy(*identity, live, &mut pending);
            }
        }

        marked.sort_unstable_by_key(|atom| atom.index());
        marked
    }
}

/// Returns a boolean mask over `region_count` [`Region`]s that represent which regions are reachable when walking
/// attached region edges from `seeds` with `region_fn` resolving each visited [`RegionId`]. Attachments form a Directed
/// Acyclic Graph (DAG) in which one shared region can be reachable through many paths, so this is an iterative worklist
/// with an index-based visited mask that expands each region's edges exactly once. Seeds are themselves part of the
/// returned mask, and a seed or attached ID outside `region_count` panics on the mask index, so callers must pass IDs
/// already validated against the owning arena.
pub(crate) fn reachable_region_mask<'r, V: Typed + Parameter + 'r, O: 'r>(
    region_count: usize,
    seeds: impl IntoIterator<Item = RegionId>,
    region_fn: impl Fn(RegionId) -> &'r Region<V, O>,
) -> Vec<bool> {
    let mut reachable = vec![false; region_count];
    let mut pending = seeds.into_iter().collect::<Vec<_>>();
    while let Some(current) = pending.pop() {
        if std::mem::replace(&mut reachable[current.index()], true) {
            continue;
        }
        for instruction in region_fn(current).instructions() {
            pending.extend(instruction.regions().iter().copied());
        }
    }
    reachable
}

#[cfg(test)]
pub(crate) mod tests {
    use std::borrow::Cow;
    use std::fmt::Display;
    use std::sync::Arc;

    use indoc::indoc;
    use pretty_assertions::assert_eq;

    use ryft_macros::{Operation, Parameter};

    use crate::arrays::{
        Array, ArrayIrOperation, ArrayIrValue, ArrayType, DataType, Dimension, DimensionBounds, DimensionVariable,
        Shape,
    };
    use crate::contexts::EagerContext;
    use crate::macros::impl_guardless_operation;
    use crate::operations::{ReferenceNewOperation, ReferenceReadOperation};
    use crate::parameters::{Parameter, Placeholder};
    use crate::programs::ProgramError;
    use crate::programs::builders::ProgramBuilder;
    use crate::programs::effects::EffectClass;
    use crate::programs::identities::TypeIdentity;
    use crate::programs::programs::Program;
    use crate::programs::references::ReferenceType;
    use crate::programs::types::TypedProgram;
    use crate::programs::values::ValueDirectDispatch;
    use crate::tests::{TestRegionOperation, hash_of};

    use super::*;

    type TestProgram = Program<Array, TestRegionOperation, Vec<Array>, Vec<Array>>;

    /// Provenance-only wrapper around the canonical region fixture for ordinary data flow tests.
    #[derive(Clone, Debug)]
    struct DataFlowOperation {
        /// Canonical fixture supplying region slots and the operation name.
        operation: TestRegionOperation,

        /// Input correspondence in attached-region order.
        inputs: Vec<Vec<InputRegionProvenance>>,

        /// Alternative output origins in instruction-output order.
        outputs: Vec<Vec<OutputRegionProvenance>>,
    }

    impl DataFlowOperation {
        /// Creates two computation slots and one dormant rule with deliberately non-positional input correspondence.
        fn new() -> Self {
            Self {
                operation: TestRegionOperation::WithRegions(
                    const {
                        &[RegionSlot::computation("first"), RegionSlot::computation("second"), RegionSlot::rule("rule")]
                    },
                ),
                inputs: vec![
                    vec![
                        InputRegionProvenance::Input { index: 2 },
                        InputRegionProvenance::Local,
                        InputRegionProvenance::None,
                    ],
                    vec![InputRegionProvenance::Input { index: 0 }],
                    Vec::new(),
                ],
                outputs: vec![
                    vec![
                        OutputRegionProvenance { region_index: 1, output_index: 0 },
                        OutputRegionProvenance { region_index: 0, output_index: 1 },
                    ],
                    Vec::new(),
                ],
            }
        }
    }

    impl Operation for DataFlowOperation {
        type Type = ArrayType;

        fn name(&self) -> &'static str {
            self.operation.name()
        }

        fn region_slots(&self) -> &'static [RegionSlot] {
            self.operation.region_slots()
        }

        fn infer_output_types(
            &self,
            input_types: &[ArrayType],
            region_interfaces: &[RegionInterface<ArrayType>],
        ) -> Result<Vec<ArrayType>, TypeError> {
            self.operation.infer_output_types(input_types, region_interfaces)
        }

        fn input_region_provenance(&self, region_index: usize, input_index: usize) -> InputRegionProvenance {
            self.inputs[region_index][input_index]
        }

        fn output_region_provenance(&self, output_index: usize) -> Vec<OutputRegionProvenance> {
            self.outputs[output_index].clone()
        }
    }

    /// Custom rule returning explicit declarations, optionally querying liveness to exercise its validated boundary.
    #[derive(Default)]
    struct DataFlowRuleFixture {
        /// Possible sources shared by the fixture's input and output queries.
        sources: Option<RegionDataFlowSources>,

        /// Declared execution demand in attached-region order.
        demands: Vec<Option<Vec<bool>>>,

        /// Optional region-local liveness query issued before returning execution demand.
        query: Option<(usize, Vec<bool>)>,
    }

    impl RegionDataFlowRule for DataFlowRuleFixture {
        fn input_sources(
            &self,
            _region_index: usize,
            _input_index: usize,
            _boundary: RegionDataFlowBoundary<'_>,
        ) -> Result<RegionDataFlowSources, ProgramError> {
            Ok(self.sources.clone().unwrap_or(RegionDataFlowSources::Unknown))
        }

        fn output_sources(
            &self,
            _output_index: usize,
            _boundary: RegionDataFlowBoundary<'_>,
        ) -> Result<RegionDataFlowSources, ProgramError> {
            Ok(self.sources.clone().unwrap_or(RegionDataFlowSources::Unknown))
        }

        fn execution_demands(
            &self,
            _used_outputs: &[bool],
            _boundary: RegionDataFlowBoundary<'_>,
            regions: &mut dyn RegionLiveness,
        ) -> Result<Vec<Option<Vec<bool>>>, ProgramError> {
            if let Some((region_index, used_outputs)) = &self.query {
                regions.used_region_inputs(*region_index, used_outputs)?;
            }
            Ok(self.demands.clone())
        }
    }

    /// Records actual liveness callbacks and returns configurable live inputs or an analysis error.
    #[derive(Default)]
    struct DataFlowLivenessFixture {
        /// Returned region input liveness.
        inputs: Vec<bool>,

        /// Region positions and used outputs queried by custom rules.
        queries: Vec<(usize, Vec<bool>)>,

        /// Optional region-analysis error propagated through the contract.
        error: Option<ProgramError>,
    }

    impl RegionLiveness for DataFlowLivenessFixture {
        fn used_region_inputs(
            &mut self,
            region_index: usize,
            used_outputs: &[bool],
        ) -> Result<Vec<bool>, ProgramError> {
            self.queries.push((region_index, used_outputs.to_vec()));
            match &self.error {
                Some(error) => Err(error.clone()),
                None => Ok(self.inputs.clone()),
            }
        }
    }

    /// Nominal identity used by the structural closure prototype.
    #[derive(Clone, Debug, Parameter)]
    pub(crate) struct StructuralIdentity {
        /// Diagnostic name.
        name: &'static str,

        /// Nominal identity token.
        token: Arc<()>,
    }

    impl StructuralIdentity {
        /// Creates a structural test identity.
        pub(crate) fn new(name: &'static str) -> Self {
            Self { name, token: Arc::new(()) }
        }
    }

    impl Display for StructuralIdentity {
        fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            formatter.write_str(self.name)
        }
    }

    impl PartialEq for StructuralIdentity {
        fn eq(&self, other: &Self) -> bool {
            Arc::ptr_eq(&self.token, &other.token)
        }
    }

    impl Eq for StructuralIdentity {}

    impl TypeIdentity for StructuralIdentity {
        fn fresh(&self) -> Self {
            Self::new(self.name)
        }
    }

    /// Test type that exposes definition and reference occurrences independently.
    #[derive(Clone, Debug, PartialEq, Eq, Parameter)]
    pub(crate) struct StructuralType {
        /// Identity definitions in positional order.
        pub(crate) definitions: Vec<StructuralIdentity>,

        /// Identity references in positional order.
        pub(crate) references: Vec<StructuralIdentity>,
    }

    impl StructuralType {
        /// Creates a type containing the provided identity occurrences.
        fn new(definitions: Vec<StructuralIdentity>, references: Vec<StructuralIdentity>) -> Self {
            Self { definitions, references }
        }

        /// Creates a type that defines one identity.
        pub(crate) fn definition(identity: StructuralIdentity) -> Self {
            Self::new(vec![identity], Vec::new())
        }

        /// Creates a type that references one identity.
        pub(crate) fn reference(identity: StructuralIdentity) -> Self {
            Self::new(Vec::new(), vec![identity])
        }
    }

    impl Display for StructuralType {
        fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            write!(
                formatter,
                "definitions={:?}, references={:?}",
                self.definitions.iter().map(ToString::to_string).collect::<Vec<_>>(),
                self.references.iter().map(ToString::to_string).collect::<Vec<_>>(),
            )
        }
    }

    impl Type for StructuralType {
        type Identity = StructuralIdentity;
        type Refinements = ();

        fn identities(&self) -> impl Iterator<Item = (TypeIdentityPosition, &Self::Identity)> {
            self.definitions
                .iter()
                .map(|identity| (TypeIdentityPosition::Definition, identity))
                .chain(self.references.iter().map(|identity| (TypeIdentityPosition::Reference, identity)))
        }

        fn derive_identity_renaming<
            'o,
            D: IntoIterator<Item = &'o Self, IntoIter: ExactSizeIterator>,
            A: IntoIterator<Item = &'o Self, IntoIter: ExactSizeIterator>,
        >(
            declared: D,
            actual: A,
        ) -> Result<TypeIdentityRenaming<Self::Identity>, TypeError>
        where
            Self: 'o,
        {
            let mut renaming = TypeIdentityRenaming::new();
            for (declared, actual) in crate::programs::types::type_signature_pairs(declared, actual)? {
                if declared.definitions.len() != actual.definitions.len()
                    || declared.references.len() != actual.references.len()
                {
                    return Err(TypeError::invalid("structural identity occurrence counts differ"));
                }
                for ((_, declared), (_, actual)) in declared.identities().zip(actual.identities()) {
                    renaming.insert(declared.clone(), actual.clone())?;
                }
            }
            Ok(renaming)
        }

        fn rename_identities(&self, renaming: &TypeIdentityRenaming<Self::Identity>) -> Result<Self, TypeError> {
            Ok(Self {
                definitions: self.definitions.iter().map(|identity| renaming.rename(identity)).collect(),
                references: self.references.iter().map(|identity| renaming.rename(identity)).collect(),
            })
        }

        fn is_convertible_to(&self, other: &Self) -> bool {
            self == other
        }

        fn is_refined_by(&self, other: &Self) -> bool {
            self == other
        }

        fn is_scalar(&self) -> bool {
            false
        }

        fn is_complex(&self) -> bool {
            false
        }
    }

    impl Typed for StructuralType {
        type Type = Self;

        fn r#type(&self) -> Cow<'_, Self::Type> {
            Cow::Borrowed(self)
        }
    }

    impl Value for StructuralType {
        type Dispatch = ValueDirectDispatch;
        type Domain = EagerContext<Self>;

        fn domain(&self) -> Self::Domain {
            EagerContext::new()
        }

        fn rename_type_identities(
            &self,
            renaming: &TypeIdentityRenaming<<Self::Type as Type>::Identity>,
        ) -> Result<Self, TypeError> {
            self.rename_identities(renaming)
        }
    }

    /// Minimal operation used by manually assembled structural closure fixtures.
    #[derive(Clone)]
    pub(crate) struct StructuralOperation;

    impl Operation for StructuralOperation {
        type Type = StructuralType;

        fn name(&self) -> &'static str {
            "structural"
        }

        fn infer_output_types(
            &self,
            input_types: &[StructuralType],
            _region_interfaces: &[RegionInterface<StructuralType>],
        ) -> Result<Vec<StructuralType>, TypeError> {
            Ok(input_types.to_vec())
        }
    }

    /// Non-array constructor whose declared output identities are established jointly by its own contract.
    #[derive(Clone)]
    pub(crate) struct SupplementalIdentityOperation {
        /// Supplemental definitions, kept separate so malformed declarations can be tested.
        pub(crate) definitions: Vec<StructuralIdentity>,

        /// Complete declared output types.
        pub(crate) outputs: Vec<StructuralType>,
    }

    impl Operation for SupplementalIdentityOperation {
        type Type = StructuralType;

        fn name(&self) -> &'static str {
            "supplemental_identity"
        }

        fn defined_type_identities(&self) -> Cow<'_, [StructuralIdentity]> {
            Cow::Borrowed(&self.definitions)
        }

        fn infer_output_types(
            &self,
            _input_types: &[StructuralType],
            _region_interfaces: &[RegionInterface<StructuralType>],
        ) -> Result<Vec<StructuralType>, TypeError> {
            Ok(self.outputs.clone())
        }

        fn rename_type_identities(
            &self,
            renaming: &TypeIdentityRenaming<StructuralIdentity>,
        ) -> Result<Self, TypeError> {
            Ok(Self {
                definitions: self.definitions.iter().map(|identity| renaming.rename(identity)).collect(),
                outputs: self
                    .outputs
                    .iter()
                    .map(|r#type| r#type.rename_identities(renaming))
                    .collect::<Result<_, _>>()?,
            })
        }
    }

    impl_guardless_operation!(SupplementalIdentityOperation);

    /// Derived family that forwards the supplemental identity declaration of its non-array payload.
    #[derive(Clone, Operation)]
    #[ryft(type(StructuralType), constant(StructuralType))]
    enum SupplementalIdentityFamily {
        Constructor(SupplementalIdentityOperation),
    }

    /// Builds a one-instruction region for supplemental definition contract tests.
    fn supplemental_identity_region(
        inputs: Vec<StructuralType>,
        definitions: Vec<StructuralIdentity>,
        outputs: Vec<StructuralType>,
        consumed: Vec<usize>,
    ) -> Region<StructuralType, SupplementalIdentityOperation> {
        let input_count = inputs.len();
        let output_ids = (input_count..input_count + outputs.len()).map(AtomId::new).collect::<Vec<_>>();
        let atoms = inputs.into_iter().chain(outputs.iter().cloned()).map(Atom::Variable).collect();
        Region::new(
            atoms,
            (0..input_count).map(AtomId::new).collect(),
            output_ids.clone(),
            vec![Instruction::new(
                SupplementalIdentityOperation { definitions, outputs },
                consumed.into_iter().map(AtomId::new).collect(),
                output_ids,
                Vec::new(),
            )],
        )
    }

    /// Builds one structurally valid-enough region arena for direct closure testing.
    fn structural_region(
        input_types: Vec<StructuralType>,
        loose_types: Vec<StructuralType>,
        applications: Vec<(Vec<usize>, Vec<StructuralType>)>,
    ) -> Region<StructuralType, StructuralOperation> {
        let input_count = input_types.len();
        let mut atoms = input_types.into_iter().chain(loose_types).map(Atom::Variable).collect::<Vec<_>>();
        let input_ids = (0..input_count).map(AtomId::new).collect();
        let mut instructions = Vec::with_capacity(applications.len());
        let mut output_ids = Vec::new();
        for (inputs, output_types) in applications {
            output_ids = output_types
                .into_iter()
                .map(|r#type| {
                    let output = AtomId::new(atoms.len());
                    atoms.push(Atom::Variable(r#type));
                    output
                })
                .collect();
            instructions.push(Instruction::new(
                StructuralOperation,
                inputs.into_iter().map(AtomId::new).collect(),
                output_ids.clone(),
                Vec::new(),
            ));
        }
        Region::new(atoms, input_ids, output_ids, instructions)
    }

    /// Test fixture containing two distinct root regions that share one descendant.
    struct SharedDescendantFixture {
        /// Program that owns the fixture's region graph.
        program: TestProgram,

        /// First root region in the shared-descendant graph.
        first_root: RegionId,

        /// Second root region in the shared-descendant graph.
        second_root: RegionId,
    }

    /// Builds an identity program with one input and one output of `r#type`.
    fn identity_program(r#type: ArrayType) -> TestProgram {
        let mut builder = ProgramBuilder::new();
        let input = builder.add_input(r#type);
        builder.build(vec![input], vec![Placeholder], vec![Placeholder]).unwrap()
    }

    /// Builds a program whose two instructions attach the same nested identity region.
    fn program_with_reused_region() -> TestProgram {
        let mut builder = ProgramBuilder::new();
        let region = builder.import_program(identity_program(ArrayType::scalar(DataType::F64)));
        let input = builder.add_input(ArrayType::scalar(DataType::F64));
        let first = builder
            .add_instruction(
                TestRegionOperation::WithRegions(const { &[RegionSlot::computation("body")] }),
                vec![region],
                vec![input],
                None,
            )
            .unwrap()[0];
        let second = builder
            .add_instruction(
                TestRegionOperation::WithRegions(const { &[RegionSlot::computation("body")] }),
                vec![region],
                vec![first],
                None,
            )
            .unwrap()[0];
        builder.build(vec![second], vec![Placeholder], vec![Placeholder]).unwrap()
    }

    /// Builds a program whose two distinct root regions share one identity-region descendant.
    fn program_with_shared_descendant() -> SharedDescendantFixture {
        let mut root_builder = ProgramBuilder::new();
        let descendant = root_builder.import_program(identity_program(ArrayType::scalar(DataType::F64)));
        let input = root_builder.add_input(ArrayType::scalar(DataType::F64));
        let output = root_builder
            .add_instruction(
                TestRegionOperation::WithRegions(const { &[RegionSlot::computation("nested")] }),
                vec![descendant],
                vec![input],
                None,
            )
            .unwrap()[0];
        let root_program: TestProgram = root_builder.build(vec![output], vec![Placeholder], vec![Placeholder]).unwrap();
        let mut root_region = root_program.entry_region().clone();

        let mut builder = ProgramBuilder::new();
        let shared_descendant = builder.import_program(identity_program(ArrayType::scalar(DataType::F64)));
        root_region.instructions[0].regions[0] = shared_descendant;
        let first_root = RegionId::new(builder.regions.len());
        builder.regions.push(root_region.clone()).unwrap();
        let second_root = RegionId::new(builder.regions.len());
        builder.regions.push(root_region).unwrap();

        let input = builder.add_input(ArrayType::scalar(DataType::F64));
        let output = builder
            .add_instruction(
                TestRegionOperation::WithRegions(
                    const { &[RegionSlot::computation("first"), RegionSlot::computation("second")] },
                ),
                vec![first_root, second_root],
                vec![input],
                None,
            )
            .unwrap()[0];
        let program = builder.build(vec![output], vec![Placeholder], vec![Placeholder]).unwrap();
        SharedDescendantFixture { program, first_root, second_root }
    }

    /// Diamond-shaped closure: `root` attaches `first` and `second`, both of which attach the same `shared` region.
    /// Returns the arena together with `[shared, first, second, root]`.
    fn diamond_closure_arena() -> (RegionArena<Array, TestRegionOperation>, [RegionId; 4]) {
        let shared = RegionId::new(0);
        let first = RegionId::new(1);
        let second = RegionId::new(2);
        let root = RegionId::new(3);
        let shared_slot = const { &[RegionSlot::computation("shared")] };
        let regions = vec![
            Region::<Array, TestRegionOperation>::new(
                Vec::new(),
                Vec::new(),
                Vec::new(),
                vec![
                    Instruction::new(
                        TestRegionOperation::Effectful(EffectClass::OrderedIo),
                        Vec::new(),
                        Vec::new(),
                        Vec::new(),
                    ),
                    Instruction::new(
                        TestRegionOperation::Effectful(EffectClass::OrderedState),
                        Vec::new(),
                        Vec::new(),
                        Vec::new(),
                    ),
                ],
            ),
            Region::new(
                Vec::new(),
                Vec::new(),
                Vec::new(),
                vec![Instruction::new(
                    TestRegionOperation::WithRegions(shared_slot),
                    Vec::new(),
                    Vec::new(),
                    vec![shared],
                )],
            ),
            Region::new(
                Vec::new(),
                Vec::new(),
                Vec::new(),
                vec![Instruction::new(
                    TestRegionOperation::WithRegions(shared_slot),
                    Vec::new(),
                    Vec::new(),
                    vec![shared],
                )],
            ),
            Region::new(
                Vec::new(),
                Vec::new(),
                Vec::new(),
                vec![Instruction::new(
                    TestRegionOperation::WithRegions(
                        const { &[RegionSlot::computation("first"), RegionSlot::rule("second")] },
                    ),
                    Vec::new(),
                    Vec::new(),
                    vec![first, second],
                )],
            ),
        ];
        let arena = RegionArena::from_regions(regions).unwrap();
        (arena, [shared, first, second, root])
    }

    #[test]
    fn test_region_type_identity_signature_supplemental_definitions() {
        let first = StructuralIdentity::new("first");
        let second = StructuralIdentity::new("second");
        let ordinary = StructuralIdentity::new("ordinary");
        let outputs = vec![
            StructuralType::reference(first.clone()),
            StructuralType::definition(ordinary.clone()),
            StructuralType::new(Vec::new(), vec![second.clone(), first.clone()]),
        ];

        // Declarations authorize definitions; positional output order determines the published signature.
        let region =
            supplemental_identity_region(Vec::new(), vec![second.clone(), first.clone()], outputs.clone(), Vec::new());
        let signature = region.type_identity_signature().unwrap();
        assert_eq!(signature.input_identities(), &[]);
        assert_eq!(signature.internal_identities(), &[first.clone(), ordinary, second.clone()]);
        let forwarded = supplemental_identity_region(
            vec![StructuralType::reference(first.clone())],
            vec![first.clone()],
            vec![StructuralType::reference(first.clone())],
            vec![0],
        );
        let signature = forwarded.type_identity_signature().unwrap();
        assert_eq!(signature.input_identities(), std::slice::from_ref(&first));
        assert_eq!(signature.internal_identities(), &[]);

        let operation = SupplementalIdentityOperation { definitions: vec![first.clone(), second.clone()], outputs };
        let boxed = Box::new(operation.clone());
        assert_eq!(boxed.defined_type_identities().as_ref(), &[first.clone(), second.clone()]);
        let family = SupplementalIdentityFamily::Constructor(operation);
        assert_eq!(family.defined_type_identities().as_ref(), &[first, second]);
    }

    #[test]
    fn test_region_type_identity_signature_declared_shared_definitions() {
        let identity = StructuralIdentity::new("shared");
        let region = supplemental_identity_region(
            Vec::new(),
            vec![identity.clone()],
            vec![
                StructuralType::definition(identity.clone()),
                StructuralType::definition(identity.clone()),
                StructuralType::reference(identity.clone()),
            ],
            Vec::new(),
        );
        let signature = region.type_identity_signature().unwrap();
        assert_eq!(signature.input_identities(), &[]);
        assert_eq!(signature.internal_identities(), std::slice::from_ref(&identity));

        // One instruction may own several occurrences, but a separate instruction cannot acquire that owner
        // without consuming it. Declaring the name again must not bypass freshness or dominance.
        let count = region.atoms().len();
        let repeated = Region::new(
            [region.atoms(), region.atoms()].concat(),
            Vec::new(),
            (0..2 * count).map(AtomId::new).collect(),
            vec![
                region.instructions()[0].clone(),
                Instruction::new(
                    region.instructions()[0].operation().clone(),
                    Vec::new(),
                    (count..2 * count).map(AtomId::new).collect(),
                    Vec::new(),
                ),
            ],
        );
        assert_eq!(
            repeated.type_identity_signature(),
            Err(TypeError::invalid(
                "operation `supplemental_identity` output defines identity shared more than once in this region",
            )),
        );
        let forwarded = supplemental_identity_region(
            vec![StructuralType::definition(identity.clone())],
            vec![identity.clone()],
            vec![StructuralType::definition(identity.clone()), StructuralType::definition(identity.clone())],
            vec![0],
        );
        let signature = forwarded.type_identity_signature().unwrap();
        assert_eq!(signature.input_identities(), &[identity]);
        assert_eq!(signature.internal_identities(), &[]);
    }

    #[test]
    fn test_region_type_identity_signature_rejects_invalid_supplemental_definitions() {
        let identity = StructuralIdentity::new("identity");
        let reference = StructuralType::reference(identity.clone());
        for (definitions, outputs, expected) in [
            (
                Vec::new(),
                vec![reference.clone()],
                "operation `supplemental_identity` output type references identity identity \
                 without consuming or defining it",
            ),
            (
                vec![identity.clone(), identity.clone()],
                vec![reference.clone()],
                "operation `supplemental_identity` declares type identity identity more than once",
            ),
            (
                vec![identity.clone()],
                Vec::new(),
                "operation `supplemental_identity` declares type identity identity which does not occur on an output",
            ),
        ] {
            let region = supplemental_identity_region(Vec::new(), definitions, outputs, Vec::new());
            assert_eq!(region.type_identity_signature(), Err(TypeError::invalid(expected)));
        }
        let unconsumed = supplemental_identity_region(
            vec![reference.clone()],
            vec![identity.clone()],
            vec![reference.clone()],
            Vec::new(),
        );
        assert_eq!(
            unconsumed.type_identity_signature(),
            Err(TypeError::invalid(
                "operation `supplemental_identity` output defines identity identity more than once in this region",
            )),
        );
        let mut use_before_definition =
            supplemental_identity_region(Vec::new(), vec![identity], vec![reference], Vec::new());
        use_before_definition.instructions[0].inputs.push(AtomId::new(0));
        assert_eq!(
            use_before_definition.type_identity_signature(),
            Err(TypeError::invalid(
                "operation `supplemental_identity` input type references identity identity before its definition",
            )),
        );
    }

    #[test]
    fn test_region_type_identity_signature_supplemental_definitions_are_freshened_on_splice() {
        let identity = StructuralIdentity::new("local");
        let operation = SupplementalIdentityOperation {
            definitions: vec![identity.clone()],
            outputs: vec![StructuralType::reference(identity.clone())],
        };
        let mut source = ProgramBuilder::<StructuralType, SupplementalIdentityOperation>::new();
        let outputs = source.add_instruction(operation, Vec::new(), Vec::new(), None).unwrap().to_vec();
        let source = source
            .build::<Vec<StructuralType>, Vec<StructuralType>>(outputs, Vec::new(), vec![Placeholder])
            .unwrap();
        let mut destination = ProgramBuilder::new();
        let mut outputs = destination.splice_program(&source, &[]).unwrap();
        outputs.extend(destination.splice_program(&source, &[]).unwrap());
        let program = destination
            .build::<Vec<StructuralType>, Vec<StructuralType>>(outputs, Vec::new(), vec![Placeholder; 2])
            .unwrap();
        let identities = program.type_identity_signature().internal_identities();
        assert_eq!(identities.len(), 2);
        assert_ne!(identities[0], identities[1]);
        assert_ne!(&identities[0], &identity);
        assert_ne!(&identities[1], &identity);
        for (instruction, identity) in program.instructions().iter().zip(identities) {
            assert_eq!(instruction.operation().defined_type_identities().as_ref(), std::slice::from_ref(identity));
        }
    }

    #[test]
    fn test_region_type_identity_signature_classifies_forwarded_and_fresh_definitions() {
        let boundary = StructuralIdentity::new("boundary");
        let fresh = StructuralIdentity::new("fresh");

        // Repeated definition-position readers forward an identity because each result consumes that identity.
        let repeated_readers = structural_region(
            vec![StructuralType::reference(boundary.clone())],
            Vec::new(),
            vec![
                (vec![0], vec![StructuralType::definition(boundary.clone())]),
                (vec![1], vec![StructuralType::definition(boundary.clone())]),
            ],
        );
        let signature = repeated_readers.type_identity_signature().unwrap();
        assert_eq!(signature.input_identities(), std::slice::from_ref(&boundary));
        assert_eq!(signature.internal_identities(), &[]);

        // A result definition absent from the inputs establishes one fresh internal identity.
        let arithmetic = structural_region(
            vec![StructuralType::reference(boundary.clone())],
            Vec::new(),
            vec![(vec![0], vec![StructuralType::definition(fresh.clone())])],
        );
        let signature = arithmetic.type_identity_signature().unwrap();
        assert_eq!(signature.input_identities(), &[boundary]);
        assert_eq!(signature.internal_identities(), &[fresh]);

        // A constant value is also a Single Static Assignment (SSA) definition and may therefore establish
        // its own fresh identity.
        let constant_identity = StructuralIdentity::new("constant");
        let constant: Region<StructuralType, StructuralOperation> = Region::new(
            vec![Atom::Constant(StructuralType::definition(constant_identity.clone()))],
            Vec::new(),
            vec![AtomId::new(0)],
            Vec::new(),
        );
        let signature = constant.type_identity_signature().unwrap();
        assert_eq!(signature.input_identities(), &[]);
        assert_eq!(signature.internal_identities(), std::slice::from_ref(&constant_identity));

        // Constant references may precede their definition in the atom table because constants have no execution
        // order and are all available before the first instruction.
        let constant_reference: Region<StructuralType, StructuralOperation> = Region::new(
            vec![
                Atom::Constant(StructuralType::reference(constant_identity.clone())),
                Atom::Constant(StructuralType::definition(constant_identity.clone())),
            ],
            Vec::new(),
            vec![AtomId::new(0)],
            Vec::new(),
        );
        let signature = constant_reference.type_identity_signature().unwrap();
        assert_eq!(signature.input_identities(), &[]);
        assert_eq!(signature.internal_identities(), &[constant_identity]);
    }

    #[test]
    fn test_region_type_identity_signature_supports_shared_instruction_outputs() {
        let boundary = StructuralIdentity::new("boundary");
        let fresh = StructuralIdentity::new("fresh");
        let region = structural_region(
            vec![StructuralType::reference(boundary)],
            Vec::new(),
            vec![(vec![0], vec![StructuralType::definition(fresh.clone()), StructuralType::reference(fresh.clone())])],
        );
        let signature = region.type_identity_signature().unwrap();
        assert_eq!(signature.internal_identities(), &[fresh]);
    }

    #[test]
    fn test_region_type_identity_signature_rejects_invalid_dominance_and_ownership() {
        let boundary = StructuralIdentity::new("boundary");
        let fresh = StructuralIdentity::new("fresh");

        let duplicate_definition = structural_region(
            vec![StructuralType::reference(boundary.clone())],
            Vec::new(),
            vec![(vec![0], vec![StructuralType::definition(fresh.clone()), StructuralType::definition(fresh.clone())])],
        );
        assert!(matches!(
            duplicate_definition.type_identity_signature(),
            Err(TypeError::Invalid { message })
                if message == "operation `structural` output defines identity fresh more than once in this region",
        ));

        let reference_before_definition = structural_region(
            vec![StructuralType::reference(boundary.clone())],
            vec![StructuralType::reference(fresh.clone())],
            vec![(vec![1], Vec::new())],
        );
        assert!(matches!(
            reference_before_definition.type_identity_signature(),
            Err(TypeError::Invalid { message })
                if message == "operation `structural` input type references identity fresh before its definition",
        ));

        let unrelated_reference = structural_region(
            vec![StructuralType::reference(boundary.clone())],
            Vec::new(),
            vec![(Vec::new(), vec![StructuralType::reference(boundary.clone())])],
        );
        assert!(matches!(
            unrelated_reference.type_identity_signature(),
            Err(TypeError::Invalid { message })
                if message
                    == "operation `structural` output type references identity boundary without consuming or \
                        defining it",
        ));

        let fresh_reference = structural_region(
            vec![StructuralType::reference(boundary.clone())],
            Vec::new(),
            vec![(Vec::new(), vec![StructuralType::reference(fresh.clone())])],
        );

        assert!(matches!(
            fresh_reference.type_identity_signature(),
            Err(TypeError::Invalid { message })
                if message
                    == "operation `structural` output type references identity fresh without consuming or defining it",
        ));

        let duplicate_constant_definition: Region<StructuralType, StructuralOperation> = Region::new(
            vec![
                Atom::Constant(StructuralType::definition(fresh.clone())),
                Atom::Constant(StructuralType::definition(fresh.clone())),
            ],
            Vec::new(),
            Vec::new(),
            Vec::new(),
        );
        assert!(matches!(
            duplicate_constant_definition.type_identity_signature(),
            Err(TypeError::Invalid { message })
                if message == "constant type defines identity fresh more than once in this region",
        ));

        let constant_reference: Region<StructuralType, StructuralOperation> = Region::new(
            vec![Atom::Variable(StructuralType::reference(boundary)), Atom::Constant(StructuralType::reference(fresh))],
            vec![AtomId::new(0)],
            Vec::new(),
            Vec::new(),
        );
        assert!(matches!(
            constant_reference.type_identity_signature(),
            Err(TypeError::Invalid { message })
                if message == "constant type references identity fresh which is not established by a region input",
        ));
    }

    #[test]
    fn test_region_simplification_shape_is_identity_rebuild_refuses_output_free_instructions() {
        // An instruction with no outputs produces no atom, so the source-to-rebuilt atom mapping cannot attest to its
        // survival or its position. Even the strongest possible evidence (i.e., the region rebuilt as itself under an
        // identity mapping) must therefore be refused.
        let scalar = ArrayType::scalar(DataType::F64);
        let region: Region<Array, TestRegionOperation> = Region::new(
            vec![Atom::Variable(scalar.clone()), Atom::Variable(scalar)],
            vec![AtomId::new(0)],
            vec![AtomId::new(1)],
            vec![
                Instruction::new(
                    TestRegionOperation::Add,
                    vec![AtomId::new(0), AtomId::new(0)],
                    vec![AtomId::new(1)],
                    Vec::new(),
                ),
                Instruction::new(
                    TestRegionOperation::Effectful(EffectClass::OrderedIo),
                    vec![AtomId::new(0)],
                    Vec::new(),
                    Vec::new(),
                ),
            ],
        );
        let identity_mapping = (0..region.atoms().len()).map(|index| Some(AtomId::new(index))).collect::<Vec<_>>();
        let shape = RegionSimplificationShape::of(&region);
        assert!(!shape.atoms_pin_every_instruction);
        assert!(!shape.is_identity_rebuild(&identity_mapping, &region));
    }

    #[test]
    fn test_region_arena_rejects_unsealed_region_reference() {
        let input = AtomId::new(0);
        let output = AtomId::new(1);
        let region: Region<Array, TestRegionOperation> = Region::new(
            vec![Atom::Variable(ArrayType::scalar(DataType::F64)), Atom::Variable(ArrayType::scalar(DataType::F64))],
            vec![input],
            vec![output],
            vec![Instruction::new(
                TestRegionOperation::WithRegions(const { &[RegionSlot::computation("body")] }),
                vec![input],
                vec![output],
                vec![RegionId::new(0)],
            )],
        );
        assert!(matches!(
            RegionArena::from_regions(vec![region]),
            Err(ProgramError::MalformedProgram(message))
                if message == "instruction references region ^0 which has not been sealed yet",
        ));
    }

    #[test]
    fn test_region_arena_constant_type_dependencies() {
        // The constants refer, in this order, to an identity that the first two inputs establish, to one that
        // another constant defines, and to one that only the first input establishes. An input that mentions an
        // identity more than once is listed once, and the last constant refers to nothing.
        let first = StructuralIdentity::new("first");
        let second = StructuralIdentity::new("second");
        let internal = StructuralIdentity::new("internal");
        let region: Region<StructuralType, StructuralOperation> = Region::new(
            vec![
                Atom::Variable(StructuralType::new(Vec::new(), vec![second.clone(), first.clone()])),
                Atom::Variable(StructuralType::new(Vec::new(), vec![first.clone(), first.clone()])),
                Atom::Variable(StructuralType::new(Vec::new(), Vec::new())),
                Atom::Constant(StructuralType::reference(first.clone())),
                Atom::Constant(StructuralType::reference(internal.clone())),
                Atom::Constant(StructuralType::definition(internal.clone())),
                Atom::Constant(StructuralType::reference(second.clone())),
                Atom::Constant(StructuralType::definition(StructuralIdentity::new("unrelated"))),
            ],
            vec![AtomId::new(0), AtomId::new(1), AtomId::new(2)],
            vec![AtomId::new(3), AtomId::new(4), AtomId::new(6)],
            Vec::new(),
        );
        let arena = RegionArena::from_regions(vec![region]).unwrap();
        let dependencies = arena.constant_type_dependencies(RegionId::new(0)).unwrap();
        assert_eq!(
            dependencies,
            &ConstantTypeDependencies {
                references: vec![(AtomId::new(3), 0), (AtomId::new(4), 1), (AtomId::new(6), 2)],
                identities: vec![
                    (first, vec![AtomId::new(0), AtomId::new(1)]),
                    (internal, vec![AtomId::new(5)]),
                    (second, vec![AtomId::new(0)]),
                ],
            },
        );
        assert!(!dependencies.is_empty());
        assert_eq!(
            dependencies.providers().collect::<Vec<_>>(),
            vec![AtomId::new(0), AtomId::new(1), AtomId::new(5), AtomId::new(0)],
        );

        // The record is kept with the sealed region, so it holds no spare capacity.
        assert_eq!(dependencies.references.capacity(), 3);
        assert_eq!(dependencies.identities.capacity(), 3);
        assert_eq!(
            dependencies.identities.iter().map(|(_, providers)| providers.capacity()).collect::<Vec<_>>(),
            vec![2, 1, 1],
        );
        assert!(arena.constant_type_dependencies(RegionId::new(1)).is_none());
    }

    #[test]
    fn test_constant_type_dependencies_mark_live() {
        let first = StructuralIdentity::new("first");
        let second = StructuralIdentity::new("second");
        let dependencies = ConstantTypeDependencies {
            references: vec![(AtomId::new(2), 0), (AtomId::new(3), 1)],
            identities: vec![
                (first.clone(), vec![AtomId::new(0), AtomId::new(1)]),
                (second.clone(), vec![AtomId::new(4)]),
            ],
        };

        // Only the dependencies of live constants are marked, and the first atom that establishes an identity is
        // marked when none of them is live.
        let mut live = vec![false, false, false, true, false];
        assert_eq!(
            dependencies.mark_live(live.as_mut_slice(), |_, providers| Some(providers[0])),
            vec![AtomId::new(4)]
        );
        assert_eq!(live, vec![false, false, false, true, true]);
        let mut live = vec![false, false, true, false, false];
        assert_eq!(
            dependencies.mark_live(live.as_mut_slice(), |_, providers| Some(providers[0])),
            vec![AtomId::new(0)]
        );
        assert_eq!(live, vec![true, false, true, false, false]);

        // An atom that already establishes the identity satisfies the dependency, whichever one it is.
        let mut live = vec![false, true, true, false, false];
        assert_eq!(dependencies.mark_live(live.as_mut_slice(), |_, providers| Some(providers[0])), Vec::new());
        assert_eq!(live, vec![false, true, true, false, false]);

        // The caller decides what is marked for an identity that no live atom establishes. It is asked once for
        // each such identity, and nothing is marked when it returns nothing.
        let mut offered = Vec::new();
        let mut live = vec![false, false, true, true, false];
        let marked = dependencies.mark_live(live.as_mut_slice(), |identity, providers| {
            offered.push((identity.clone(), providers.to_vec()));
            (providers.len() == 1).then_some(providers[0])
        });
        assert_eq!(marked, vec![AtomId::new(4)]);
        assert_eq!(live, vec![false, false, true, true, true]);
        assert_eq!(
            offered,
            vec![(first.clone(), vec![AtomId::new(0), AtomId::new(1)]), (second.clone(), vec![AtomId::new(4)])],
        );

        // A constant that is marked can have dependencies of its own, whatever the order of the atoms.
        for references in
            [vec![(AtomId::new(0), 0), (AtomId::new(1), 1)], vec![(AtomId::new(1), 1), (AtomId::new(2), 0)]]
        {
            let ascending = references[0].0 == AtomId::new(0);
            let providers = if ascending { [AtomId::new(1), AtomId::new(2)] } else { [AtomId::new(1), AtomId::new(0)] };
            let dependencies = ConstantTypeDependencies {
                references,
                identities: vec![(first.clone(), vec![providers[0]]), (second.clone(), vec![providers[1]])],
            };
            let mut live = if ascending { vec![true, false, false] } else { vec![false, false, true] };
            assert_eq!(
                dependencies.mark_live(live.as_mut_slice(), |_, providers| Some(providers[0])),
                if ascending { vec![AtomId::new(1), AtomId::new(2)] } else { vec![AtomId::new(0), AtomId::new(1)] },
            );
            assert_eq!(live, vec![true, true, true]);
        }

        let dependencies =
            ConstantTypeDependencies::<StructuralIdentity> { references: Vec::new(), identities: Vec::new() };
        assert!(dependencies.is_empty());
        assert_eq!(dependencies.mark_live(&mut [], |_, providers| Some(providers[0])), Vec::new());
    }

    #[test]
    fn test_region_arena_retains_derived_metadata() {
        let mut body_builder = ProgramBuilder::<Array, TestRegionOperation>::new();
        let body_input = body_builder.add_input(ArrayType::scalar(DataType::F64));
        let body_output = body_builder
            .add_instruction(TestRegionOperation::Effectful(EffectClass::OrderedIo), Vec::new(), vec![body_input], None)
            .unwrap()[0];
        let body = body_builder
            .build::<Vec<Array>, Vec<Array>>(vec![body_output], vec![Placeholder], vec![Placeholder])
            .unwrap();

        let mut builder = ProgramBuilder::<Array, TestRegionOperation>::new();
        let body = builder.import_program(body);
        let input = builder.add_input(ArrayType::scalar(DataType::F64));
        let output = builder
            .add_instruction(
                TestRegionOperation::WithRegions(const { &[RegionSlot::computation("body")] }),
                vec![body],
                vec![input],
                None,
            )
            .unwrap()[0];
        let program =
            builder.build::<Vec<Array>, Vec<Array>>(vec![output], vec![Placeholder], vec![Placeholder]).unwrap();

        let arena = program.regions();
        assert_eq!(arena.len(), 2);
        assert_eq!(arena.iter().count(), 2);
        assert_eq!(arena[body.index()].input_types(), vec![ArrayType::scalar(DataType::F64)]);
        assert_eq!(
            program.region_ref(body).unwrap().effects().classes(),
            EffectClasses::single(EffectClass::OrderedIo)
        );
        assert_eq!(program.entry_region_ref().effects().classes(), EffectClasses::single(EffectClass::OrderedIo));
        assert!(std::ptr::eq(
            program.entry_region_ref().type_identity_signature(),
            program.entry_region_ref().type_identity_signature(),
        ));
    }

    #[test]
    fn test_region_arena_clone_preserves_source_on_cache_detachment() {
        let program = program_with_reused_region();
        let source_cache = program.entry_region().transform_cache().clone();
        let leaf_cache = program.regions()[0].transform_cache().clone();
        let mut copied = program.clone();
        copied.regions.detach_transform_cache(&source_cache);
        assert_eq!(program.to_string(), copied.to_string());
        assert!(program.entry_region().transform_cache().ptr_eq(&source_cache));
        assert!(!copied.entry_region().transform_cache().ptr_eq(&source_cache));
        assert!(copied.regions()[0].transform_cache().ptr_eq(&leaf_cache));
        assert_eq!(program.effects(), copied.effects());
        assert_eq!(program.type_identity_signature(), copied.type_identity_signature());
    }

    #[test]
    fn test_region_arena_push_relocated_region() {
        let (source, [shared, first, second, root]) = diamond_closure_arena();
        let mut destination = RegionArena::new();
        let mut remapping = HashMap::new();
        for source_id in [shared, first, second, root] {
            let imported = destination.push_relocated_region(RegionRef::new(&source, source_id).unwrap(), &remapping);
            remapping.insert(source_id, imported);
        }
        assert_eq!(destination.effects(root), source.effects(root));
        assert_eq!(destination.type_identity_signature(root), source.type_identity_signature(root));

        let mut relocated = RegionArena::new();
        relocated.push(Region::new(Vec::new(), Vec::new(), Vec::new(), Vec::new())).unwrap();
        let mut remapping = HashMap::new();
        for source_id in [shared, first, second, root] {
            let imported = relocated.push_relocated_region(RegionRef::new(&source, source_id).unwrap(), &remapping);
            remapping.insert(source_id, imported);
            assert_eq!(imported, RegionId::new(source_id.index() + 1));
        }
        assert_eq!(relocated[2].instructions()[0].regions(), &[RegionId::new(1)]);
        assert_eq!(relocated[3].instructions()[0].regions(), &[RegionId::new(1)]);
        assert_eq!(relocated[4].instructions()[0].regions(), &[RegionId::new(2), RegionId::new(3)]);
        assert_eq!(relocated.effects(RegionId::new(4)), source.effects(root));
        assert_eq!(relocated.type_identity_signature(RegionId::new(4)), source.type_identity_signature(root));
        assert!(relocated[4].transform_cache().ptr_eq(source[root.index()].transform_cache()));
        assert_eq!(source[root.index()].instructions()[0].regions(), &[first, second]);
    }

    #[test]
    fn test_region_arena_try_rebuild_regions() {
        let program = program_with_reused_region();
        let mut source = RegionArena::new();
        source.push(Region::new(Vec::new(), Vec::new(), Vec::new(), Vec::new())).unwrap();
        source.append(program.regions().clone());
        let original = source.clone();
        let source_cache = original[2].transform_cache().clone();
        let (rebuilt, entry, preserved, remapping) = source
            .try_rebuild_regions(&[false, true, false], RegionId::new(2), |id, region| {
                if id == RegionId::new(0) {
                    // This changed body is deliberately malformed. It is orphaned, so compaction must remove it
                    // before sealing, as in the original rebuild-then-compact simplification pipeline.
                    return Ok((
                        Region::new(
                            vec![Atom::Variable(ArrayType::scalar(DataType::F64))],
                            Vec::new(),
                            vec![AtomId::new(0)],
                            Vec::new(),
                        ),
                        None,
                    ));
                }
                assert_eq!(id, RegionId::new(2));
                let Region { atoms, input_ids, output_ids, instructions, transform_cache } = region;
                Ok((Region::new(atoms, input_ids, output_ids, instructions), Some(transform_cache)))
            })
            .unwrap();
        assert_eq!(preserved, vec![false, true, true]);
        assert_eq!(remapping, vec![None, Some(RegionId::new(0)), Some(RegionId::new(1))]);
        assert_eq!(entry, RegionId::new(1));
        assert_eq!(rebuilt.len(), 2);
        assert_eq!(rebuilt[1].instructions()[0].regions(), &[RegionId::new(0)]);
        assert_eq!(original[2].instructions()[0].regions(), &[RegionId::new(1)]);
        assert!(rebuilt[1].transform_cache().ptr_eq(&source_cache));
        assert_eq!(RegionRef::new(&rebuilt, entry).unwrap().to_program().to_string(), program.to_string());
    }

    #[test]
    fn test_region_arena_simplification_is_identity() {
        let program = program_with_reused_region();
        let arena = program.regions();
        let entry = program.entry();
        assert!(arena.regions[entry.index()].simplification_is_identity.get().is_none());
        let debug_before = format!("{arena:?}");
        assert_eq!(arena.simplification_is_identity(entry), Some(true));
        assert_eq!(arena.regions[entry.index()].simplification_is_identity.get(), Some(&true));
        assert_eq!(format!("{arena:?}"), debug_before);
        assert_eq!(arena.simplification_is_identity(RegionId::new(arena.len())), None);

        let mut relocated = RegionArena::new();
        relocated.push(Region::new(Vec::new(), Vec::new(), Vec::new(), Vec::new())).unwrap();
        let offset = relocated.append(arena.clone());
        let entry = RegionId::new(entry.index() + offset);
        assert_eq!(relocated.regions[entry.index()].simplification_is_identity.get(), Some(&true));
        assert_eq!(relocated.simplification_is_identity(entry), Some(true));
        assert_eq!(relocated[entry.index()].instructions()[0].regions(), &[RegionId::new(1)]);

        let mut builder = ProgramBuilder::<Array, TestRegionOperation>::new();
        let input = builder.add_input(ArrayType::scalar(DataType::F64));
        let output = builder.add_instruction(TestRegionOperation::Deferred, Vec::new(), vec![input], None).unwrap()[0];
        let deferred =
            builder.build::<Vec<Array>, Vec<Array>>(vec![output], vec![Placeholder], vec![Placeholder]).unwrap();
        assert_eq!(
            deferred.to_string(),
            indoc! {"
                lambda %0:f64[] .
                let %1:f64[] = deferred %0
                in (%1)
            "}
            .trim_end(),
        );
        assert!(deferred.entry_region().simplification_is_identity());
        assert_eq!(deferred.regions().simplification_is_identity(deferred.entry()), Some(false));
        assert_eq!(deferred.regions().regions[deferred.entry().index()].simplification_is_identity.get(), Some(&false));
    }

    #[test]
    fn test_region_arena_simplification_is_identity_resets_for_rebuilds() {
        let program = program_with_reused_region();
        let entry = program.entry();
        assert_eq!(program.regions().simplification_is_identity(entry), Some(true));

        let mut changed_atoms = program.regions().clone().into_regions();
        changed_atoms[entry.index()].atoms.push(Atom::Constant(Array::scalar(3.0f64).unwrap()));
        let changed_atoms = RegionArena::from_regions(changed_atoms).unwrap();
        assert!(changed_atoms.regions[entry.index()].simplification_is_identity.get().is_none());
        assert_eq!(changed_atoms.simplification_is_identity(entry), Some(false));

        let mut changed_boundary = program.regions().clone().into_regions();
        changed_boundary[entry.index()].output_ids.clear();
        let changed_boundary = RegionArena::from_regions(changed_boundary).unwrap();
        assert!(changed_boundary.regions[entry.index()].simplification_is_identity.get().is_none());
        assert_eq!(changed_boundary.simplification_is_identity(entry), Some(false));
        assert_eq!(program.regions().simplification_is_identity(entry), Some(true));
    }

    #[test]
    fn test_region_arena_interface() {
        let program = program_with_reused_region();
        let entry = program.entry();
        let arena = program.regions();
        assert!(arena.regions[entry.index()].interface.get().is_none());
        let debug_before = format!("{arena:?}");
        let first = arena.interface(entry).unwrap();
        assert_eq!(format!("{arena:?}"), debug_before);
        assert_eq!(first.input_types(), &[ArrayType::scalar(DataType::F64)]);
        assert_eq!(first.output_types(), &[ArrayType::scalar(DataType::F64)]);
        assert_eq!(first.effects(), program.effects().classes());
        assert!(!first.has_deferred_work());
        assert_eq!(arena.interface(RegionId::new(arena.len())), None);

        let mut relocated = RegionArena::new();
        relocated.push(Region::new(Vec::new(), Vec::new(), Vec::new(), Vec::new())).unwrap();
        let offset = relocated.append(arena.clone());
        let relocated_entry = RegionId::new(entry.index() + offset);
        assert_eq!(relocated.interface(relocated_entry), Some(first));
        assert_eq!(relocated[relocated_entry.index()].instructions()[0].regions(), &[RegionId::new(1)]);
        assert_eq!(arena[entry.index()].instructions()[0].regions(), &[RegionId::new(0)]);
    }

    #[test]
    fn test_region_arena_interface_rebuilds_fresh_boundaries() {
        let source = identity_program(ArrayType::scalar(DataType::F64));
        let source_interface = source.regions().interface(source.entry()).unwrap();
        let mut changed_type = source.entry_region().clone();
        changed_type.atoms[0] = Atom::Variable(ArrayType::scalar(DataType::F32));
        let typed = RegionArena::from_regions(vec![changed_type]).unwrap();
        assert!(typed.regions[0].interface.get().is_none());
        let typed_interface = typed.interface(RegionId::new(0)).unwrap();
        assert_eq!(typed_interface.input_types(), &[ArrayType::scalar(DataType::F32)]);
        assert_eq!(typed_interface.output_types(), &[ArrayType::scalar(DataType::F32)]);

        let mut changed_boundary = source.entry_region().clone();
        changed_boundary.output_ids.clear();
        let projected = RegionArena::from_regions(vec![changed_boundary]).unwrap();
        assert!(projected.regions[0].interface.get().is_none());
        let projected_interface = projected.interface(RegionId::new(0)).unwrap();
        assert_eq!(projected_interface.input_types(), source_interface.input_types());
        assert_eq!(projected_interface.output_types(), &[]);
        assert_eq!(source_interface.output_types(), &[ArrayType::scalar(DataType::F64)]);
    }

    #[test]
    fn test_region_arena_effects() {
        let (arena, [_, _, _, root]) = diamond_closure_arena();
        let summary = arena.effects(root).unwrap();
        let expected_classes =
            EffectClasses::single(EffectClass::OrderedIo).union(EffectClasses::single(EffectClass::OrderedState));
        assert_eq!(summary.classes(), expected_classes);
        assert!(summary.has_observable_effects_when_unused());
        assert_eq!(arena.effects(RegionId::new(arena.len())), None);
    }

    #[test]
    fn test_region_arena_sealing_retains_transform_caches_only_for_identity_rebuilds() {
        let program = program_with_reused_region();
        let leaf_artifact = program.region_ref(RegionId::new(0)).unwrap().retained_identity_transform();
        let root_artifact = program.entry_region_ref().retained_identity_transform();
        let root = program.entry_region().clone();
        let leaf = program.regions().get(RegionId::new(0)).unwrap().clone();

        // Sealing a region that attaches nothing keeps its retained artifacts, because its transforms depend only on
        // contents it carries itself. That is what preserves sharing for the leaf callees that are shared in practice.
        let mut arena = RegionArena::new();
        let leaf_id = arena.push(leaf.clone()).unwrap();
        let artifact = RegionRef::new(&arena, leaf_id).unwrap().retained_identity_transform();
        assert!(Arc::ptr_eq(&artifact, &leaf_artifact));

        // Sealing a region that attaches a descendant starts with no retained artifacts, because the sealing arena is
        // what decides which body each attached identifier names, and a different body means different transforms.
        let root_id = arena.push(root.clone()).unwrap();
        let artifact = RegionRef::new(&arena, root_id).unwrap().retained_identity_transform();
        assert!(!Arc::ptr_eq(&artifact, &root_artifact));

        // The preserving path is the opt-out for re-sealing that provably keeps the region's reachable closure, which
        // is how closure-copying imports and faithful whole-arena rebuilds keep their retained transforms.
        let mut arena = RegionArena::new();
        arena.push_preserving_transform_cache(leaf).unwrap();
        let root_id = arena.push_preserving_transform_cache(root.clone()).unwrap();
        let artifact = RegionRef::new(&arena, root_id).unwrap().retained_identity_transform();
        assert!(Arc::ptr_eq(&artifact, &root_artifact));
    }

    #[test]
    fn test_region_ref() {
        let program = program_with_reused_region();
        let region = program.entry_region_ref();
        assert_eq!(region.id(), program.entry());
        assert_eq!(region.arena().len(), program.regions().len());
        assert_eq!(region.atoms().len(), program.atoms().len());
        assert_eq!(region.input_ids(), program.input_ids());
        assert_eq!(region.input_types(), vec![ArrayType::scalar(DataType::F64)]);
        assert_eq!(region.output_ids(), program.output_ids());
        assert_eq!(region.output_types(), vec![ArrayType::scalar(DataType::F64)]);
        assert_eq!(region.instructions().len(), 2);
        let interface = region.interface();
        assert_eq!(interface.input_types(), &[ArrayType::scalar(DataType::F64)]);
        assert_eq!(interface.output_types(), &[ArrayType::scalar(DataType::F64)]);
        assert_eq!(interface.effects(), EffectClasses::NONE);

        // Closure-wide atom queries inspect the root and its reused descendant, accept both atoms and their types,
        // and return false when no matching type or reference occurs anywhere in that closure.
        assert!(region.contains_atom_in_closure(|atom| atom.r#type().as_ref() == &ArrayType::scalar(DataType::F64)));
        assert!(!region.contains_atom_in_closure(|atom| atom.r#type().as_ref() == &ArrayType::scalar(DataType::F32)));
        assert!(region.contains_atom_type_in_closure(|r#type| r#type == &ArrayType::scalar(DataType::F64)));
        assert!(!region.contains_atom_type_in_closure(|r#type| r#type == &ArrayType::scalar(DataType::F32)));
        assert!(!region.contains_references_in_closure());

        // The reference-specific query recognizes reference types independently of whether the region contains
        // a reference operation, which also covers reference-typed boundaries and constants.
        let reference_region = Region::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new(
            vec![Atom::Variable(ReferenceType::new(ArrayType::scalar(DataType::F64)).into())],
            vec![AtomId::new(0)],
            vec![AtomId::new(0)],
            Vec::new(),
        );
        let reference_arena = RegionArena::from_regions(vec![reference_region]).unwrap();
        let reference_region = RegionRef::new(&reference_arena, RegionId::new(0)).unwrap();
        assert!(reference_region.contains_references_in_closure());

        // The access-specific query ignores reference-typed boundaries and pure allocations and answers true only
        // once an instruction accesses a reference.
        assert!(!region.contains_reference_accesses_in_closure());
        assert!(!reference_region.contains_reference_accesses_in_closure());
        let lifecycle = |read: bool| {
            let mut builder = ProgramBuilder::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
            let input = builder.add_input(ArrayType::scalar(DataType::F64).into());
            let mut output =
                builder.add_instruction(ReferenceNewOperation::new(), Vec::new(), vec![input], None).unwrap()[0];
            if read {
                output =
                    builder.add_instruction(ReferenceReadOperation::new(), Vec::new(), vec![output], None).unwrap()[0];
            }
            builder
                .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(
                    vec![output],
                    vec![Placeholder],
                    vec![Placeholder],
                )
                .unwrap()
        };
        assert!(lifecycle(false).entry_region_ref().contains_references_in_closure());
        assert!(!lifecycle(false).entry_region_ref().contains_reference_accesses_in_closure());
        assert!(lifecycle(true).entry_region_ref().contains_reference_accesses_in_closure());
    }

    #[test]
    fn test_region_ref_rejects_out_of_range_id() {
        let program = identity_program(ArrayType::scalar(DataType::F64));
        assert!(matches!(
            RegionRef::new(program.regions(), RegionId::new(42)),
            Err(ProgramError::MalformedProgram(message)) if message == "region ^42 is out of range",
        ));
    }

    #[test]
    fn test_region_ref_with_id() {
        let program = program_with_reused_region();
        let entry = program.entry_region_ref();
        let nested_id = entry.instructions()[0].regions()[0];
        let nested = entry.with_id(nested_id).unwrap();
        assert_eq!(nested.id(), nested_id);
        assert!(std::ptr::eq(nested.arena(), entry.arena()));
        assert_eq!(nested.input_types(), vec![ArrayType::scalar(DataType::F64)]);
        assert_eq!(nested.output_types(), vec![ArrayType::scalar(DataType::F64)]);
        assert!(matches!(
            entry.with_id(RegionId::new(42)),
            Err(ProgramError::MalformedProgram(message)) if message == "region ^42 is out of range",
        ));
    }

    #[test]
    fn test_region_ref_instruction_effects() {
        // The summary includes effects from recursively reachable computation regions, excludes dormant rule regions,
        // and preserves the public observability information used to decide whether unused work may be discarded.
        let (arena, [_, _, _, root]) = diamond_closure_arena();
        let summary = RegionRef::new(&arena, root).unwrap().instruction_effects(0).unwrap();
        let expected_classes =
            EffectClasses::single(EffectClass::OrderedIo).union(EffectClasses::single(EffectClass::OrderedState));
        assert_eq!(summary.classes(), expected_classes);
        assert!(summary.has_observable_effects_when_unused());

        let effectful = RegionId::new(0);
        let dormant = RegionId::new(1);
        let arena = RegionArena::from_regions(vec![
            Region::<Array, TestRegionOperation>::new(
                Vec::new(),
                Vec::new(),
                Vec::new(),
                vec![Instruction::new(
                    TestRegionOperation::Effectful(EffectClass::OrderedIo),
                    Vec::new(),
                    Vec::new(),
                    Vec::new(),
                )],
            ),
            Region::new(
                Vec::new(),
                Vec::new(),
                Vec::new(),
                vec![Instruction::new(
                    TestRegionOperation::WithRegions(const { &[RegionSlot::rule("rule")] }),
                    Vec::new(),
                    Vec::new(),
                    vec![effectful],
                )],
            ),
        ])
        .unwrap();
        let summary = RegionRef::new(&arena, dormant).unwrap().instruction_effects(0).unwrap();
        assert_eq!(summary.classes(), EffectClasses::NONE);
        assert!(!summary.has_observable_effects_when_unused());

        let program = program_with_reused_region();
        let summary = program.entry_region_ref().instruction_effects(0).unwrap();
        assert_eq!(summary.classes(), EffectClasses::NONE);
        assert!(!summary.has_observable_effects_when_unused());

        let error = ProgramError::MalformedProgram(format!(
            "instruction index 2 is out of range for region {}",
            program.entry(),
        ));
        assert_eq!(program.entry_region_ref().instruction_effects(2), Err(error));

        // Deferred work propagates through computation regions like effect classes, without adding a class,
        // while a dormant rule region (i.e., a registered but unselected derivative) contributes nothing.
        let deferred = RegionId::new(0);
        let computation = RegionId::new(1);
        let rule = RegionId::new(2);
        let with_region = |slots: &'static [RegionSlot]| {
            Region::new(
                Vec::new(),
                Vec::new(),
                Vec::new(),
                vec![Instruction::new(TestRegionOperation::WithRegions(slots), Vec::new(), Vec::new(), vec![deferred])],
            )
        };
        let arena = RegionArena::from_regions(vec![
            Region::<Array, TestRegionOperation>::new(
                Vec::new(),
                Vec::new(),
                Vec::new(),
                vec![Instruction::new(TestRegionOperation::Deferred, Vec::new(), Vec::new(), Vec::new())],
            ),
            with_region(const { &[RegionSlot::computation("body")] }),
            with_region(const { &[RegionSlot::rule("rule")] }),
        ])
        .unwrap();
        let summary = RegionRef::new(&arena, computation).unwrap().instruction_effects(0).unwrap();
        assert_eq!(summary.classes(), EffectClasses::NONE);
        assert!(summary.has_deferred_work());
        assert!(summary.is_retained_when_unused());
        let summary = RegionRef::new(&arena, rule).unwrap().instruction_effects(0).unwrap();
        assert!(!summary.has_deferred_work());
        assert!(!summary.is_retained_when_unused());
    }

    #[test]
    fn test_region_ref_key() {
        // Independently constructed arenas with equal contents have equal keys, so keys compare regions by their
        // contents rather than by their identity.
        let (arena, [_, first, _, root]) = diamond_closure_arena();
        let (other_arena, [_, _, _, other_root]) = diamond_closure_arena();
        let key = RegionRef::new(&arena, root).unwrap().key();
        let other_key = RegionRef::new(&other_arena, other_root).unwrap().key();
        assert_eq!(key, other_key);
        assert_eq!(hash_of(&key), hash_of(&other_key));
        assert_eq!(key.regions.len(), 4);
        assert_eq!(key.regions[0].instructions[0].3, vec![1, 2]);
        assert_eq!(key.regions[1].instructions[0].3, vec![3]);
        assert_eq!(key.regions[2].instructions[0].3, vec![3]);
        assert_ne!(key, RegionRef::new(&arena, first).unwrap().key());

        // Keys distinguish shared attached regions from distinct regions with equal contents.
        let shared_slot = const { &[RegionSlot::computation("shared")] };
        let effectful = || {
            Region::<Array, TestRegionOperation>::new(
                Vec::new(),
                Vec::new(),
                Vec::new(),
                vec![Instruction::new(
                    TestRegionOperation::Effectful(EffectClass::OrderedIo),
                    Vec::new(),
                    Vec::new(),
                    Vec::new(),
                )],
            )
        };
        let calling = |callee: usize| {
            Region::<Array, TestRegionOperation>::new(
                Vec::new(),
                Vec::new(),
                Vec::new(),
                vec![
                    Instruction::new(
                        TestRegionOperation::WithRegions(shared_slot),
                        Vec::new(),
                        Vec::new(),
                        vec![RegionId::new(0)],
                    ),
                    Instruction::new(
                        TestRegionOperation::WithRegions(shared_slot),
                        Vec::new(),
                        Vec::new(),
                        vec![RegionId::new(callee)],
                    ),
                ],
            )
        };
        let shared_arena = RegionArena::from_regions(vec![effectful(), calling(0)]).unwrap();
        let distinct_arena = RegionArena::from_regions(vec![effectful(), effectful(), calling(1)]).unwrap();
        let shared_key = RegionRef::new(&shared_arena, RegionId::new(1)).unwrap().key();
        let distinct_key = RegionRef::new(&distinct_arena, RegionId::new(2)).unwrap().key();
        assert_ne!(shared_key, distinct_key);

        // Constants compare through their literal identity, so `-0.0` and `0.0` constants have different keys.
        let constant = |value: f32| {
            Region::<Array, TestRegionOperation>::new(
                vec![Atom::Constant(Array::scalar(value).unwrap())],
                Vec::new(),
                vec![AtomId::new(0)],
                Vec::new(),
            )
        };
        let positive_arena = RegionArena::from_regions(vec![constant(0.0)]).unwrap();
        let negative_arena = RegionArena::from_regions(vec![constant(-0.0)]).unwrap();
        let positive_key = RegionRef::new(&positive_arena, RegionId::new(0)).unwrap().key();
        let negative_key = RegionRef::new(&negative_arena, RegionId::new(0)).unwrap().key();
        assert_eq!(positive_key, positive_key.clone());
        assert_ne!(positive_key, negative_key);
    }

    #[test]
    fn test_region_ref_region_ids_in_closure() {
        // Pre-order first-encounter order: the root, then its first attachment and that attachment's closure, then the
        // second attachment, whose shared descendant was already encountered and is not repeated.
        let (arena, [shared, first, second, root]) = diamond_closure_arena();
        assert_eq!(RegionRef::new(&arena, root).unwrap().region_ids_in_closure(), vec![root, first, shared, second]);
        assert_eq!(RegionRef::new(&arena, first).unwrap().region_ids_in_closure(), vec![first, shared]);
        assert_eq!(RegionRef::new(&arena, shared).unwrap().region_ids_in_closure(), vec![shared]);
    }

    #[test]
    fn test_region_ref_instructions_in_closure() {
        let (arena, [shared, first, second, root]) = diamond_closure_arena();
        let shared_slot = const { &[RegionSlot::computation("shared")] };
        let mut instructions = RegionRef::new(&arena, root)
            .unwrap()
            .instructions_in_closure()
            .map(|(id, instruction)| (id, instruction.operation().clone()))
            .collect::<Vec<_>>();
        instructions.sort_by_key(|(id, _)| *id);
        assert_eq!(
            instructions,
            vec![
                (InstructionId::new(shared, 0), TestRegionOperation::Effectful(EffectClass::OrderedIo)),
                (InstructionId::new(shared, 1), TestRegionOperation::Effectful(EffectClass::OrderedState)),
                (InstructionId::new(first, 0), TestRegionOperation::WithRegions(shared_slot)),
                (InstructionId::new(second, 0), TestRegionOperation::WithRegions(shared_slot)),
                (
                    InstructionId::new(root, 0),
                    TestRegionOperation::WithRegions(
                        const { &[RegionSlot::computation("first"), RegionSlot::rule("second")] },
                    ),
                ),
            ],
        );
    }

    #[test]
    fn test_region_ref_contains_effect_in_closure_descends_rule_regions_across_shared_and_deep_closures() {
        // The leaf carries an effectful instruction, and every level above attaches the previous level _twice_ through
        // two dormant rule slots. Sealed effects therefore stay pure at every level (rule regions are excluded from
        // the fold), shared attachments form a diamond at each step, and a per-path recursion would take `2^DEPTH`
        // visits, so this also pins the iterative, visited-tracking traversal.
        let mut regions = vec![Region::<Array, TestRegionOperation>::new(
            Vec::new(),
            Vec::new(),
            Vec::new(),
            vec![
                Instruction::new(
                    TestRegionOperation::Effectful(EffectClass::OrderedIo),
                    Vec::new(),
                    Vec::new(),
                    Vec::new(),
                ),
                Instruction::new(
                    TestRegionOperation::Effectful(EffectClass::OrderedIo),
                    Vec::new(),
                    Vec::new(),
                    Vec::new(),
                ),
            ],
        )];
        const DEPTH: usize = 64;
        for level in 0..DEPTH {
            let previous = RegionId::new(level);
            regions.push(Region::new(
                Vec::new(),
                Vec::new(),
                Vec::new(),
                vec![Instruction::new(
                    TestRegionOperation::WithRegions(
                        const { &[RegionSlot::rule("first"), RegionSlot::rule("second")] },
                    ),
                    Vec::new(),
                    Vec::new(),
                    vec![previous, previous],
                )],
            ));
        }
        let arena = RegionArena::from_regions(regions).unwrap();
        let top = RegionRef::new(&arena, RegionId::new(DEPTH)).unwrap();
        assert!(top.effects().classes().is_empty());
        assert!(top.contains_effect_in_closure(EffectClass::OrderedIo));
        assert!(!top.contains_effect_in_closure(EffectClass::OrderedState));
        let occurrences = top.effect_occurrences_in_closure(EffectClass::OrderedIo).collect::<Vec<_>>();
        assert_eq!(occurrences.len(), 2);
        assert_eq!(occurrences[0].instruction(), InstructionId::new(RegionId::new(0), 0));
        assert_eq!(occurrences[1].instruction(), InstructionId::new(RegionId::new(0), 1));
        assert!(matches!(occurrences[0].operation(), TestRegionOperation::Effectful(EffectClass::OrderedIo)));
        assert!(matches!(occurrences[1].operation(), TestRegionOperation::Effectful(EffectClass::OrderedIo)));
        assert_eq!(top.effect_occurrences_in_closure(EffectClass::OrderedState).count(), 0);
    }

    #[test]
    fn test_region_ref_has_observable_effects_in_closure() {
        let pure = identity_program(ArrayType::scalar(DataType::F64));
        assert!(!pure.entry_region_ref().has_observable_effects_in_closure());

        // A dormant rule's effects are absent from execution summaries but remain visible to the closure query.
        let arena = RegionArena::from_regions(vec![
            Region::<Array, TestRegionOperation>::new(
                Vec::new(),
                Vec::new(),
                Vec::new(),
                vec![Instruction::new(
                    TestRegionOperation::Effectful(EffectClass::OrderedIo),
                    Vec::new(),
                    Vec::new(),
                    Vec::new(),
                )],
            ),
            Region::new(
                Vec::new(),
                Vec::new(),
                Vec::new(),
                vec![Instruction::new(
                    TestRegionOperation::WithRegions(const { &[RegionSlot::rule("backward")] }),
                    Vec::new(),
                    Vec::new(),
                    vec![RegionId::new(0)],
                )],
            ),
        ])
        .unwrap();
        let leaf = RegionRef::new(&arena, RegionId::new(0)).unwrap();
        let root = RegionRef::new(&arena, RegionId::new(1)).unwrap();
        assert!(leaf.has_observable_effects_in_closure());
        assert!(!root.effects().has_observable_effects_when_unused());
        assert!(root.has_observable_effects_in_closure());

        // Allocation alone is discardable, whereas accessing the allocated reference is observable when unused.
        let mut builder = ProgramBuilder::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
        let input = builder.add_input(ArrayType::scalar(DataType::F64).into());
        let reference =
            builder.add_instruction(ReferenceNewOperation::new(), Vec::new(), vec![input], None).unwrap()[0];
        let allocation = builder
            .clone()
            .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(
                vec![reference],
                vec![Placeholder],
                vec![Placeholder],
            )
            .unwrap();
        assert!(!allocation.entry_region_ref().has_observable_effects_in_closure());
        let output =
            builder.add_instruction(ReferenceReadOperation::new(), Vec::new(), vec![reference], None).unwrap()[0];
        let access = builder
            .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(
                vec![output],
                vec![Placeholder],
                vec![Placeholder],
            )
            .unwrap();
        assert!(access.entry_region_ref().has_observable_effects_in_closure());
    }

    #[test]
    fn test_region_ref_content_identity() {
        // Content-preserving copies share the identity of the region they copy.
        let program = program_with_reused_region();
        let identity = program.entry_region_ref().content_identity();
        assert_eq!(identity, program.entry_region().content_identity());
        assert_eq!(identity, program.clone().entry_region_ref().content_identity());
        assert_eq!(identity, program.entry_region_ref().to_program().entry_region_ref().content_identity());
        assert_eq!(hash_of(&identity), hash_of(&program.clone().entry_region_ref().content_identity()));
        let leaf = program.region_ref(RegionId::new(0)).unwrap().content_identity();
        assert_ne!(identity, leaf);

        // Constructions with different contents, and sealings that cannot prove that the reachable contents are
        // preserved, mint new identities.
        let other = identity_program(ArrayType::scalar(DataType::F32));
        assert_ne!(identity, other.entry_region_ref().content_identity());
        let mut arena = RegionArena::new();
        arena.push(program.regions().get(RegionId::new(0)).unwrap().clone()).unwrap();
        let root_id = arena.push(program.entry_region().clone()).unwrap();
        assert_ne!(identity, RegionRef::new(&arena, root_id).unwrap().content_identity());

        // The identity is conservative: independently constructed programs with equal contents compare unequal.
        let first = identity_program(ArrayType::scalar(DataType::F64));
        let second = identity_program(ArrayType::scalar(DataType::F64));
        assert_eq!(first.to_string(), second.to_string());
        assert_ne!(first.entry_region_ref().content_identity(), second.entry_region_ref().content_identity());

        // A handle that outlives its program keeps comparing equal only to handles of that same region.
        let first_identity = first.entry_region_ref().content_identity();
        let copied_identity = first.clone().entry_region_ref().content_identity();
        drop(first);
        let later = identity_program(ArrayType::scalar(DataType::F64));
        assert_eq!(first_identity, copied_identity);
        assert_ne!(first_identity, later.entry_region_ref().content_identity());
    }

    #[test]
    fn test_region_ref_computation_regions() {
        let mut builder = ProgramBuilder::<Array, TestRegionOperation>::new();
        let input = builder.add_input(ArrayType::scalar(DataType::F32));
        let output = builder
            .add_instruction(TestRegionOperation::Effectful(EffectClass::OrderedState), Vec::new(), vec![input], None)
            .unwrap()[0];
        let rule = builder.build::<Vec<Array>, Vec<Array>>(vec![output], vec![Placeholder], vec![Placeholder]).unwrap();
        let mut builder = ProgramBuilder::<Array, TestRegionOperation>::new();
        let rule = builder.import_region(rule.entry_region_ref());
        let input = builder.add_input(ArrayType::scalar(DataType::F32));
        let output = builder
            .add_instruction(
                TestRegionOperation::WithRegions(const { &[RegionSlot::rule("rule")] }),
                vec![rule],
                vec![input],
                None,
            )
            .unwrap()[0];
        let body = builder.build::<Vec<Array>, Vec<Array>>(vec![output], vec![Placeholder], vec![Placeholder]).unwrap();
        let mut builder = ProgramBuilder::<Array, TestRegionOperation>::new();
        let body = builder.import_region(body.entry_region_ref());
        let input = builder.add_input(ArrayType::scalar(DataType::F32));
        let output = builder
            .add_instruction(
                TestRegionOperation::WithRegions(const { &[RegionSlot::computation("body")] }),
                vec![body],
                vec![input],
                None,
            )
            .unwrap()[0];
        let program =
            builder.build::<Vec<Array>, Vec<Array>>(vec![output], vec![Placeholder], vec![Placeholder]).unwrap();
        assert_eq!(
            program.entry_region_ref().computation_regions().map(|region| region.id()).collect::<Vec<_>>(),
            vec![program.entry(), body],
        );
        assert!(!program.effects().has_explicit_ordered_state());

        let (arena, [leaf, left, _, root]) = diamond_closure_arena();
        let mut regions = RegionRef::new(&arena, root)
            .unwrap()
            .computation_regions()
            .map(|region| region.id())
            .collect::<Vec<_>>();
        regions.sort();
        assert_eq!(regions, vec![leaf, left, root]);
    }

    #[test]
    fn test_region_ref_to_program() {
        let program = program_with_reused_region();
        let source_artifact = program.entry_region_ref().retained_identity_transform();
        let materialized = program.entry_region_ref().to_program();
        assert_eq!(materialized.to_string(), program.to_string());
        assert_eq!(materialized.effects(), program.effects());
        assert_eq!(materialized.type_identity_signature(), program.type_identity_signature());
        assert!(Arc::ptr_eq(&source_artifact, &materialized.entry_region_ref().retained_identity_transform()));
        assert_eq!(materialized.regions().len(), 2);
        assert_eq!(materialized.instructions()[0].regions(), materialized.instructions()[1].regions());
        assert_eq!(materialized.input_types(), vec![ArrayType::scalar(DataType::F64)]);
        assert_eq!(materialized.output_types(), vec![ArrayType::scalar(DataType::F64)]);
    }

    #[test]
    fn test_region_ref_to_shared_program() {
        // A region that was not interned from a shared program retains one copy of itself, so every request returns
        // the same program, also through a clone of the owning program, while an independently built program with
        // identical contents retains a copy of its own.
        let identity_program = || {
            let mut builder = ProgramBuilder::<Array, TestRegionOperation>::new();
            let input = builder.add_input(ArrayType::scalar(DataType::F64));
            builder.build::<Vec<Array>, Vec<Array>>(vec![input], vec![Placeholder], vec![Placeholder]).unwrap()
        };
        let program = identity_program();
        let shared = program.entry_region_ref().to_shared_program();
        assert!(Arc::ptr_eq(&shared, &program.entry_region_ref().to_shared_program()));
        assert!(Arc::ptr_eq(&shared, &program.clone().entry_region_ref().to_shared_program()));
        assert!(!Arc::ptr_eq(&shared, &identity_program().entry_region_ref().to_shared_program()));
        assert_eq!(shared.to_string(), program.to_string());

        // A region that was interned from a shared program returns that program.
        let callee = Arc::new(identity_program());
        let mut builder = ProgramBuilder::<Array, TestRegionOperation>::new();
        let input = builder.add_input(ArrayType::scalar(DataType::F64));
        let region = builder.intern_callee(&callee, None).unwrap();
        let outputs = builder.add_instruction(TestRegionOperation::Call, vec![region], vec![input], None).unwrap();
        let outputs = outputs.to_vec();
        let caller = builder.build::<Vec<Array>, Vec<Array>>(outputs, vec![Placeholder], vec![Placeholder]).unwrap();
        let region = caller.instructions()[0].regions()[0];
        assert!(Arc::ptr_eq(&caller.region_ref(region).unwrap().to_shared_program(), &callee));
    }

    #[test]
    fn test_region_slot_deferred_rule() {
        assert_eq!(
            RegionSlot::deferred_rule("backward"),
            RegionSlot { name: "backward", role: RegionRole::DeferredRule },
        );
    }

    #[test]
    fn test_region_interface() {
        let scalar = ArrayType::scalar(DataType::F64);
        let interface = RegionInterface::new(
            vec![scalar.clone()],
            vec![scalar.clone()],
            EffectClasses::single(EffectClass::OrderedIo),
        );
        assert_eq!(interface.input_types(), std::slice::from_ref(&scalar));
        assert_eq!(interface.output_types(), std::slice::from_ref(&scalar));
        assert_eq!(interface.effects(), EffectClasses::single(EffectClass::OrderedIo));
        assert!(!interface.has_deferred_work());
        assert!(interface.clone().with_deferred_work(true).has_deferred_work());
        assert_ne!(interface.clone().with_deferred_work(true), interface);

        // Interfaces derived from sealed regions carry the region's deferred-work obligation,
        // which type inference receives alongside its effect classes.
        let mut builder = ProgramBuilder::<Array, TestRegionOperation>::new();
        let input = builder.add_input(scalar.clone());
        let output = builder.add_instruction(TestRegionOperation::Deferred, Vec::new(), vec![input], None).unwrap()[0];
        let program =
            builder.build::<Vec<Array>, Vec<Array>>(vec![output], vec![Placeholder], vec![Placeholder]).unwrap();
        let interface = program.entry_region_ref().interface();
        assert_eq!(interface.effects(), EffectClasses::NONE);
        assert!(interface.has_deferred_work());
    }

    #[test]
    fn test_region_interface_preserves_auto_traits() {
        fn assert_send<T: Send>() {}
        fn assert_sync<T: Sync>() {}

        // These generic bodies prove each independent public bound, including Send types that are not Sync.
        fn assert_interface_send<T: Type + Send>() {
            assert_send::<RegionInterface<T>>();
        }
        fn assert_interface_sync<T: Type + Sync>() {
            assert_sync::<RegionInterface<T>>();
        }
        fn assert_arena_send_sync<
            V: Value + Send + Sync + Typed<Type: Send + Sync + Type<Identity: Send + Sync>>,
            O: Operation<Type = V::Type> + Send + Sync,
        >() {
            assert_send::<RegionArena<V, O>>();
            assert_sync::<RegionArena<V, O>>();
        }

        assert_interface_send::<DataType>();
        assert_interface_sync::<DataType>();
        assert_arena_send_sync::<Array, TestRegionOperation>();
    }

    #[test]
    fn test_region_driver_region_interfaces() {
        let empty = AttachedRegions::<Array, TestRegionOperation>::Empty;
        assert!(matches!(empty.region_interfaces(), Cow::Borrowed([])));

        let scalar = ArrayType::scalar(DataType::F32);
        let mut builder = ProgramBuilder::<Array, TestRegionOperation>::new();
        let input = builder.add_input(scalar.clone());
        let effect = builder
            .add_instruction(TestRegionOperation::Effectful(EffectClass::OrderedIo), Vec::new(), vec![input], None)
            .unwrap()[0];
        let output = builder.add_instruction(TestRegionOperation::Deferred, Vec::new(), vec![effect], None).unwrap()[0];
        let program = Arc::new(
            builder.build::<Vec<Array>, Vec<Array>>(vec![output], vec![Placeholder], vec![Placeholder]).unwrap(),
        );
        assert_eq!(
            program.to_string(),
            indoc! {"
                lambda %0:f32[] .
                let %1:f32[] = effectful %0
                    %2:f32[] = deferred %1
                in (%2)"},
        );
        let expected =
            RegionInterface::new(vec![scalar.clone()], vec![scalar], EffectClasses::single(EffectClass::OrderedIo))
                .with_deferred_work(true);
        let callees = [Arc::clone(&program)];
        let shared = AttachedRegions::Callees(&callees);
        let shared_interfaces = shared.region_interfaces();
        assert!(matches!(shared_interfaces, Cow::Borrowed(_)));
        assert_eq!(shared_interfaces.as_ref(), std::slice::from_ref(&expected));

        let owned = AttachedRegions::Owned(vec![program.entry_region_ref().to_program()]);
        let owned_interfaces = owned.region_interfaces();
        assert!(matches!(owned_interfaces, Cow::Borrowed(_)));
        assert_eq!(owned_interfaces.as_ref(), std::slice::from_ref(&expected));

        let roots = [program.entry()];
        let mappings = RegionReplayMappings::new();
        let replay =
            AttachedRegions::from(ReplayRegionDriver::new(program.entry_region_ref(), &roots, &mappings).unwrap());
        let replay_interfaces = replay.region_interfaces();
        assert!(matches!(replay_interfaces, Cow::Borrowed(_)));
        assert_eq!(replay_interfaces.as_ref(), std::slice::from_ref(&expected));

        let other = Arc::new(identity_program(ArrayType::scalar(DataType::F64)));
        let callees = [Arc::clone(&program), Arc::clone(&other)];
        let multiple = AttachedRegions::Callees(&callees);
        let multiple_interfaces = multiple.region_interfaces();
        assert!(matches!(multiple_interfaces, Cow::Owned(_)));
        assert_eq!(multiple_interfaces.as_ref(), &[expected, other.entry_region_ref().interface().clone()]);
        assert!(other.regions().regions[other.entry().index()].interface.get().is_some());
    }

    #[test]
    fn test_attached_regions_for_callees() {
        let callee = Arc::new(identity_program(ArrayType::scalar(DataType::F64)));
        let callees = [Arc::clone(&callee), callee];
        let regions = AttachedRegions::Callees(&callees);
        assert_eq!(
            regions.regions().map(|region| region.input_types()[0].clone()).collect::<Vec<_>>(),
            vec![ArrayType::scalar(DataType::F64), ArrayType::scalar(DataType::F64)],
        );
        let builder = Rc::new(RefCell::new(ProgramBuilder::new()));
        assert_eq!(regions.import_into(&builder, &[None, None]), Ok(vec![RegionId::new(0), RegionId::new(0)]));
        assert_eq!(builder.borrow().regions.len(), 1);
    }

    #[test]
    fn test_replay_region_driver() {
        let SharedDescendantFixture { program, first_root, second_root } = program_with_shared_descendant();
        let mappings = RegionReplayMappings::new();
        let roots = [second_root, first_root, second_root];
        let driver = ReplayRegionDriver::new(program.entry_region_ref(), &roots, &mappings).unwrap();
        let regions = AttachedRegions::from(driver);
        assert_eq!(regions.regions().map(RegionRef::id).collect::<Vec<_>>(), roots);
    }

    #[test]
    fn test_replay_region_driver_rejects_out_of_range_root() {
        let program = identity_program(ArrayType::scalar(DataType::F64));
        let mappings = RegionReplayMappings::new();
        let roots = [RegionId::new(42)];
        assert!(matches!(
            ReplayRegionDriver::new(program.entry_region_ref(), &roots, &mappings),
            Err(ProgramError::MalformedProgram(message)) if message == "region ^42 is out of range",
        ));
    }

    #[test]
    fn test_replay_region_driver_import_preserves_duplicate_roots() {
        let SharedDescendantFixture { program, first_root, .. } = program_with_shared_descendant();
        let mappings = RegionReplayMappings::new();
        let roots = [first_root, first_root];
        let driver = ReplayRegionDriver::new(program.entry_region_ref(), &roots, &mappings).unwrap();
        let destination = Rc::new(RefCell::new(ProgramBuilder::new()));
        assert_eq!(
            AttachedRegions::from(driver).import_into(&destination, &[None, None]),
            Ok(vec![RegionId::new(1), RegionId::new(1)]),
        );
        assert_eq!(destination.borrow().regions.len(), 2);
    }

    #[test]
    fn test_replay_region_driver_instantiation_cache_preserves_live_type_identities() {
        let bounds = DimensionBounds::non_negative(Some(16)).unwrap();
        let array_type =
            |variable: DimensionVariable| ArrayType::new(DataType::F32, Shape::new(vec![Dimension::Dynamic(variable)]));
        let formal = DimensionVariable::new("formal", bounds);
        let mut source_builder = ProgramBuilder::<Array, TestRegionOperation>::new();
        let input = source_builder.add_input(array_type(formal.clone()));
        let source = source_builder
            .build::<Vec<Array>, Vec<Array>>(vec![input], vec![Placeholder], vec![Placeholder])
            .unwrap();
        let roots = [source.entry()];
        let mappings = RegionReplayMappings::new();
        let destination = Rc::new(RefCell::new(ProgramBuilder::new()));

        let first_input_types = vec![array_type(DimensionVariable::new("first", bounds))];
        let first_driver = ReplayRegionDriver::new(source.entry_region_ref(), &roots, &mappings).unwrap();
        let first = AttachedRegions::from(first_driver)
            .import_into(&destination, &[Some(first_input_types.clone())])
            .unwrap()[0];

        let second_input_types = vec![array_type(DimensionVariable::new("second", bounds))];
        let second_driver = ReplayRegionDriver::new(source.entry_region_ref(), &roots, &mappings).unwrap();
        let second = AttachedRegions::from(second_driver)
            .import_into(&destination, &[Some(second_input_types.clone())])
            .unwrap()[0];
        let repeated_driver = ReplayRegionDriver::new(source.entry_region_ref(), &roots, &mappings).unwrap();
        let repeated = AttachedRegions::from(repeated_driver)
            .import_into(&destination, &[Some(second_input_types.clone())])
            .unwrap()[0];

        assert_ne!(first, second);
        assert_eq!(second, repeated);
        let destination = destination.borrow();
        assert_eq!(destination.region_ref(first).unwrap().input_types(), first_input_types);
        assert_eq!(destination.region_ref(second).unwrap().input_types(), second_input_types);
        drop(destination);

        let mut renaming = TypeIdentityRenaming::new();
        let replayed = DimensionVariable::new("replayed", bounds);
        renaming.insert(formal, replayed.clone()).unwrap();
        let renamed_destination = Rc::new(RefCell::new(ProgramBuilder::new()));
        let driver = ReplayRegionDriver::new(source.entry_region_ref(), &roots, &mappings)
            .unwrap()
            .with_type_identity_renaming(&renaming)
            .unwrap();
        let regions = AttachedRegions::from(driver);
        assert_eq!(regions.region(0).unwrap().input_types(), vec![array_type(replayed.clone())]);
        let imported = regions.import_into(&renamed_destination, &[None]).unwrap()[0];
        assert_eq!(
            renamed_destination.borrow().region_ref(imported).unwrap().input_types(),
            vec![array_type(replayed)]
        );
    }

    #[test]
    fn test_replay_region_driver_import_preserves_shared_descendants() {
        let SharedDescendantFixture { program, first_root, second_root } = program_with_shared_descendant();
        let mappings = RegionReplayMappings::new();
        let roots = [first_root, second_root];

        // Explicit unchanged input signatures and the omitted-signature fast path must share the same map,
        // regardless of which form creates the destination entries first.
        let declared = roots
            .iter()
            .map(|root| Some(program.entry_region_ref().with_id(*root).unwrap().input_types()))
            .collect::<Vec<_>>();
        for explicit_first in [false, true] {
            let destination = Rc::new(RefCell::new(ProgramBuilder::new()));
            for explicit in [explicit_first, !explicit_first] {
                let driver = ReplayRegionDriver::new(program.entry_region_ref(), &roots, &mappings).unwrap();
                let inputs = if explicit { declared.as_slice() } else { &[None, None] };
                assert_eq!(
                    AttachedRegions::from(driver).import_into(&destination, inputs),
                    Ok(vec![RegionId::new(1), RegionId::new(2)])
                );
                assert_eq!(destination.borrow().regions.len(), 3);
            }
        }
        let driver = ReplayRegionDriver::new(program.entry_region_ref(), &roots, &mappings).unwrap();
        let destination = Rc::new(RefCell::new(ProgramBuilder::new()));
        assert_eq!(
            AttachedRegions::from(driver).import_into(&destination, &[None, None]),
            Ok(vec![RegionId::new(1), RegionId::new(2)]),
        );
        let destination = destination.borrow();
        assert_eq!(destination.regions.len(), 3);
        assert_eq!(destination.region_ref(RegionId::new(1)).unwrap().instructions()[0].regions(), &[RegionId::new(0)]);
        assert_eq!(destination.region_ref(RegionId::new(2)).unwrap().instructions()[0].regions(), &[RegionId::new(0)]);

        // A replay type-identity renaming must preserve the same arena sharing even when the identities being renamed
        // belong to an earlier instruction and do not occur in these particular nested regions.
        let mut renaming = TypeIdentityRenaming::new();
        let bounds = DimensionBounds::non_negative(Some(8)).unwrap();
        renaming
            .insert(DimensionVariable::new("source", bounds), DimensionVariable::new("replayed", bounds))
            .unwrap();
        let renamed_destination = Rc::new(RefCell::new(ProgramBuilder::new()));
        let driver = ReplayRegionDriver::new(program.entry_region_ref(), &roots, &mappings)
            .unwrap()
            .with_type_identity_renaming(&renaming)
            .unwrap();
        let shared_source = driver.renamed_source.clone().unwrap();
        assert_eq!(
            AttachedRegions::from(driver).import_into(&renamed_destination, &[None, None]),
            Ok(vec![RegionId::new(1), RegionId::new(2)])
        );
        let repeated = ReplayRegionDriver::new(program.entry_region_ref(), &roots, &mappings)
            .unwrap()
            .with_type_identity_renaming(&renaming)
            .unwrap();
        assert!(Rc::ptr_eq(&shared_source, repeated.renamed_source.as_ref().unwrap()));
        assert_eq!(mappings.renamed_sources.borrow().len(), 1);
        assert_eq!(
            AttachedRegions::from(repeated).import_into(&renamed_destination, &[None, None]),
            Ok(vec![RegionId::new(1), RegionId::new(2)])
        );
        {
            let renamed_destination = renamed_destination.borrow();
            assert_eq!(renamed_destination.regions.len(), 3);
            assert_eq!(
                renamed_destination.region_ref(RegionId::new(1)).unwrap().instructions()[0].regions(),
                &[RegionId::new(0)]
            );
            assert_eq!(
                renamed_destination.region_ref(RegionId::new(2)).unwrap().instructions()[0].regions(),
                &[RegionId::new(0)]
            );
        }

        // Equal roots and formal input types do not justify reuse under a different replay type-identity renaming.
        // This fixture's bodies do not mention the changed identity, which also checks that cache keys are not
        // accidentally inferred from only the visible input signature.
        let mut other_renaming = TypeIdentityRenaming::new();
        other_renaming
            .insert(renaming.replacements()[0].0.clone(), DimensionVariable::new("other_replayed", bounds))
            .unwrap();
        for _ in 0..2 {
            let driver = ReplayRegionDriver::new(program.entry_region_ref(), &roots, &mappings)
                .unwrap()
                .with_type_identity_renaming(&other_renaming)
                .unwrap();
            assert!(!Rc::ptr_eq(&shared_source, driver.renamed_source.as_ref().unwrap()));
            assert_eq!(
                AttachedRegions::from(driver).import_into(&renamed_destination, &declared),
                Ok(vec![RegionId::new(4), RegionId::new(5)])
            );
            assert_eq!(renamed_destination.borrow().regions.len(), 6);
        }
        assert_eq!(mappings.renamed_sources.borrow().len(), 2);
    }

    #[test]
    fn test_replay_region_driver_import_preserves_sharing_across_applications() {
        let SharedDescendantFixture { program, first_root, second_root } = program_with_shared_descendant();
        let mappings = RegionReplayMappings::new();
        let destination = Rc::new(RefCell::new(ProgramBuilder::new()));
        let first_roots = [first_root];
        let first_driver = ReplayRegionDriver::new(program.entry_region_ref(), &first_roots, &mappings).unwrap();
        assert_eq!(AttachedRegions::from(first_driver).import_into(&destination, &[None]), Ok(vec![RegionId::new(1)]));
        let second_roots = [second_root];
        let second_driver = ReplayRegionDriver::new(program.entry_region_ref(), &second_roots, &mappings).unwrap();
        assert_eq!(AttachedRegions::from(second_driver).import_into(&destination, &[None]), Ok(vec![RegionId::new(2)]));
        let repeated_driver = ReplayRegionDriver::new(program.entry_region_ref(), &first_roots, &mappings).unwrap();
        assert_eq!(
            AttachedRegions::from(repeated_driver).import_into(&destination, &[None]),
            Ok(vec![RegionId::new(1)])
        );
        let destination = destination.borrow();
        assert_eq!(destination.regions.len(), 3);
        assert_eq!(destination.region_ref(RegionId::new(1)).unwrap().instructions()[0].regions(), &[RegionId::new(0)]);
        assert_eq!(destination.region_ref(RegionId::new(2)).unwrap().instructions()[0].regions(), &[RegionId::new(0)]);
    }

    #[test]
    fn test_replay_region_driver_import_uses_destination_specific_mappings() {
        let SharedDescendantFixture { program, first_root, .. } = program_with_shared_descendant();
        let mappings = RegionReplayMappings::new();
        let first_destination = Rc::new(RefCell::new(ProgramBuilder::new()));
        let second_destination = Rc::new(RefCell::new(ProgramBuilder::new()));
        second_destination.borrow_mut().import_program(identity_program(ArrayType::scalar(DataType::F32)));
        let roots = [first_root];
        let first_driver = ReplayRegionDriver::new(program.entry_region_ref(), &roots, &mappings).unwrap();
        assert_eq!(
            AttachedRegions::from(first_driver).import_into(&first_destination, &[None]),
            Ok(vec![RegionId::new(1)])
        );
        let second_driver = ReplayRegionDriver::new(program.entry_region_ref(), &roots, &mappings).unwrap();
        assert_eq!(
            AttachedRegions::from(second_driver).import_into(&second_destination, &[None]),
            Ok(vec![RegionId::new(2)])
        );
        assert_eq!(first_destination.borrow().regions.len(), 2);
        assert_eq!(second_destination.borrow().regions.len(), 3);
    }

    #[test]
    fn test_attached_regions_for_owned_collections() {
        let empty_builder = Rc::new(RefCell::new(ProgramBuilder::new()));
        let empty_driver: [TestProgram; 0] = [];
        assert_eq!(AttachedRegions::from(empty_driver).import_into(&empty_builder, &[]), Ok(Vec::new()));
        assert!(empty_builder.borrow().regions.is_empty());
        let array_regions = AttachedRegions::from([
            identity_program(ArrayType::scalar(DataType::F32)),
            identity_program(ArrayType::scalar(DataType::F64)),
        ]);
        assert_eq!(
            array_regions.regions().map(|region| region.input_types()[0].clone()).collect::<Vec<_>>(),
            vec![ArrayType::scalar(DataType::F32), ArrayType::scalar(DataType::F64)],
        );
        let array_builder = Rc::new(RefCell::new(ProgramBuilder::new()));
        assert_eq!(
            array_regions.import_into(&array_builder, &[None, None]),
            Ok(vec![RegionId::new(0), RegionId::new(1)]),
        );
        assert_eq!(array_builder.borrow().regions.len(), 2);

        let vector_regions = AttachedRegions::from(vec![
            identity_program(ArrayType::scalar(DataType::F64)),
            identity_program(ArrayType::scalar(DataType::F32)),
        ]);
        assert_eq!(
            vector_regions.regions().map(|region| region.input_types()[0].clone()).collect::<Vec<_>>(),
            vec![ArrayType::scalar(DataType::F64), ArrayType::scalar(DataType::F32)],
        );
        let vector_builder = Rc::new(RefCell::new(ProgramBuilder::new()));
        assert_eq!(
            vector_regions.import_into(&vector_builder, &[None, None]),
            Ok(vec![RegionId::new(0), RegionId::new(1)]),
        );
        assert_eq!(vector_builder.borrow().regions.len(), 2);
    }

    #[test]
    fn test_region_replay_mappings_do_not_retain_destinations() {
        let SharedDescendantFixture { program, first_root, .. } = program_with_shared_descendant();
        let mappings = RegionReplayMappings::new();
        let roots = [first_root];
        let destination = Rc::new(RefCell::new(ProgramBuilder::new()));
        let weak_destination = Rc::downgrade(&destination);
        let driver = ReplayRegionDriver::new(program.entry_region_ref(), &roots, &mappings).unwrap();
        assert_eq!(AttachedRegions::from(driver).import_into(&destination, &[None]), Ok(vec![RegionId::new(1)]));
        assert_eq!(Rc::strong_count(&destination), 1);
        assert_eq!(mappings.destinations.borrow().len(), 1);
        drop(destination);
        assert!(weak_destination.upgrade().is_none());
        let replacement = Rc::new(RefCell::new(ProgramBuilder::new()));
        let replacement_driver = ReplayRegionDriver::new(program.entry_region_ref(), &roots, &mappings).unwrap();
        assert_eq!(
            AttachedRegions::from(replacement_driver).import_into(&replacement, &[None]),
            Ok(vec![RegionId::new(1)])
        );
        assert_eq!(mappings.destinations.borrow().len(), 1);
    }

    #[test]
    fn test_input_region_provenance() {
        let input = InputRegionProvenance::Input { index: 2 };
        let local = InputRegionProvenance::Local;
        assert_eq!(InputRegionProvenance::default(), InputRegionProvenance::None);
        assert_ne!(input, local);
        assert_ne!(input, InputRegionProvenance::Input { index: 3 });
        assert_ne!(local, InputRegionProvenance::None);
        assert_eq!(format!("{input:?}"), "Input { index: 2 }");
        assert_eq!(format!("{local:?}"), "Local");
        assert_eq!(format!("{:?}", InputRegionProvenance::None), "None");
        let entries = std::collections::HashMap::from([(input, 1), (local, 2), (InputRegionProvenance::None, 3)]);
        assert_eq!(entries.len(), 3);
        assert_eq!(entries[&input], 1);
        assert_eq!(entries[&local], 2);
        assert_eq!(entries[&InputRegionProvenance::None], 3);
    }

    #[test]
    fn test_region_data_flow_input_sources() {
        let operation = DataFlowOperation::new();
        let boundaries = [
            RegionDataFlowRegionBoundary { input_count: 3, output_count: 2 },
            RegionDataFlowRegionBoundary { input_count: 1, output_count: 1 },
            RegionDataFlowRegionBoundary { input_count: 0, output_count: 0 },
        ];
        let boundary = RegionDataFlowBoundary { input_count: 3, output_count: 2, regions: &boundaries };
        assert!(matches!(operation.region_data_flow(), RegionDataFlow::Opaque));
        assert_eq!(
            RegionDataFlow::Provenance.input_sources(&operation, 0, 0, boundary),
            Ok(RegionDataFlowSources::Known(vec![RegionDataFlowSource::InstructionInput(2)])),
        );
        assert_eq!(
            RegionDataFlow::Provenance.input_sources(&operation, 0, 1, boundary),
            Ok(RegionDataFlowSources::Known(Vec::new())),
        );
        assert_eq!(
            RegionDataFlow::Provenance.input_sources(&operation, 0, 2, boundary),
            Ok(RegionDataFlowSources::Unknown),
        );
        assert_eq!(
            RegionDataFlow::Provenance.input_sources(&operation, 1, 0, boundary),
            Ok(RegionDataFlowSources::Known(vec![RegionDataFlowSource::InstructionInput(0)])),
        );
        // Opaque declarations ignore the declared provenance, while atomic declarations keep it.
        assert_eq!(
            RegionDataFlow::Opaque.input_sources(&operation, 0, 0, boundary),
            Ok(RegionDataFlowSources::Unknown),
        );
        assert_eq!(
            RegionDataFlow::Atomic.input_sources(&operation, 0, 0, boundary),
            Ok(RegionDataFlowSources::Known(vec![RegionDataFlowSource::InstructionInput(2)])),
        );

        // Non-contiguous, cross-region feedback preserves declared source order alongside the initial binding.
        let sources = RegionDataFlowSources::Known(vec![
            RegionDataFlowSource::RegionOutput(OutputRegionProvenance { region_index: 1, output_index: 0 }),
            RegionDataFlowSource::InstructionInput(2),
            RegionDataFlowSource::RegionInput { region_index: 0, input_index: 1 },
        ]);
        let rule = DataFlowRuleFixture { sources: Some(sources.clone()), ..Default::default() };
        assert_eq!(RegionDataFlow::Custom(&rule).input_sources(&operation, 0, 2, boundary), Ok(sources));
    }

    #[test]
    fn test_region_data_flow_input_sources_invalid_positions() {
        let operation = DataFlowOperation::new();
        let boundaries = [
            RegionDataFlowRegionBoundary { input_count: 3, output_count: 2 },
            RegionDataFlowRegionBoundary { input_count: 1, output_count: 1 },
            RegionDataFlowRegionBoundary { input_count: 0, output_count: 0 },
        ];
        let boundary = RegionDataFlowBoundary { input_count: 3, output_count: 2, regions: &boundaries };
        let rule = DataFlowRuleFixture::default();
        for data_flow in
            [RegionDataFlow::Opaque, RegionDataFlow::Provenance, RegionDataFlow::Atomic, RegionDataFlow::Custom(&rule)]
        {
            for (region_index, input_index, message) in [
                (3, 0, "operation `with_regions` declares region 3 but has 3 attached regions"),
                (2, 0, "operation `with_regions` declares data flow through non-computation region 2"),
                (0, 3, "operation `with_regions` declares input 3 of region 0 with 3 inputs"),
            ] {
                assert_eq!(
                    data_flow.input_sources(&operation, region_index, input_index, boundary),
                    Err(ProgramError::MalformedProgram(message.to_owned())),
                );
            }
            assert_eq!(
                data_flow.input_sources(
                    &operation,
                    0,
                    0,
                    RegionDataFlowBoundary { regions: &boundaries[..2], ..boundary },
                ),
                Err(ProgramError::MalformedProgram(
                    "operation `with_regions` has 2 attached region boundaries but declares 3 regions".to_owned(),
                )),
            );
        }
        let mut invalid = operation.clone();
        invalid.inputs[0][0] = InputRegionProvenance::Input { index: 3 };
        assert_eq!(
            RegionDataFlow::Provenance.input_sources(&invalid, 0, 0, boundary),
            Err(ProgramError::MalformedProgram(
                "operation `with_regions` declares instruction input 3 but has 3 inputs".to_owned(),
            )),
        );
    }

    #[test]
    fn test_region_data_flow_output_sources() {
        let operation = DataFlowOperation::new();
        let boundaries = [
            RegionDataFlowRegionBoundary { input_count: 3, output_count: 2 },
            RegionDataFlowRegionBoundary { input_count: 1, output_count: 1 },
            RegionDataFlowRegionBoundary { input_count: 0, output_count: 0 },
        ];
        let boundary = RegionDataFlowBoundary { input_count: 3, output_count: 2, regions: &boundaries };
        assert_eq!(
            RegionDataFlow::Provenance.output_sources(&operation, 0, boundary),
            Ok(RegionDataFlowSources::Known(vec![
                RegionDataFlowSource::RegionOutput(OutputRegionProvenance { region_index: 1, output_index: 0 }),
                RegionDataFlowSource::RegionOutput(OutputRegionProvenance { region_index: 0, output_index: 1 }),
            ])),
        );
        assert_eq!(
            RegionDataFlow::Provenance.output_sources(&operation, 1, boundary),
            Ok(RegionDataFlowSources::Unknown),
        );
        assert_eq!(RegionDataFlow::Opaque.output_sources(&operation, 0, boundary), Ok(RegionDataFlowSources::Unknown));
        // Atomic declarations keep the operation itself as the producer of each output, despite declared provenance.
        assert_eq!(RegionDataFlow::Atomic.output_sources(&operation, 0, boundary), Ok(RegionDataFlowSources::Unknown));
        let empty =
            DataFlowRuleFixture { sources: Some(RegionDataFlowSources::Known(Vec::new())), ..Default::default() };
        assert_eq!(
            RegionDataFlow::Custom(&empty).output_sources(&operation, 1, boundary),
            Ok(RegionDataFlowSources::Known(Vec::new())),
        );
        let unknown = DataFlowRuleFixture::default();
        assert_eq!(
            RegionDataFlow::Custom(&unknown).output_sources(&operation, 1, boundary),
            Ok(RegionDataFlowSources::Unknown),
        );
    }

    #[test]
    fn test_region_data_flow_output_sources_invalid_positions() {
        let operation = DataFlowOperation::new();
        let boundaries = [
            RegionDataFlowRegionBoundary { input_count: 3, output_count: 2 },
            RegionDataFlowRegionBoundary { input_count: 1, output_count: 1 },
            RegionDataFlowRegionBoundary { input_count: 0, output_count: 0 },
        ];
        let boundary = RegionDataFlowBoundary { input_count: 3, output_count: 2, regions: &boundaries };
        let rule = DataFlowRuleFixture::default();
        for data_flow in
            [RegionDataFlow::Opaque, RegionDataFlow::Provenance, RegionDataFlow::Atomic, RegionDataFlow::Custom(&rule)]
        {
            assert_eq!(
                data_flow.output_sources(&operation, 2, boundary),
                Err(ProgramError::MalformedProgram(
                    "operation `with_regions` declares output 2 with 2 outputs".to_owned(),
                )),
            );
            assert_eq!(
                data_flow.output_sources(
                    &operation,
                    0,
                    RegionDataFlowBoundary { regions: &boundaries[..2], ..boundary },
                ),
                Err(ProgramError::MalformedProgram(
                    "operation `with_regions` has 2 attached region boundaries but declares 3 regions".to_owned(),
                )),
            );
        }
        for (origin, message) in [
            (
                OutputRegionProvenance { region_index: 3, output_index: 0 },
                "operation `with_regions` declares region 3 but has 3 attached regions",
            ),
            (
                OutputRegionProvenance { region_index: 2, output_index: 0 },
                "operation `with_regions` declares data flow through non-computation region 2",
            ),
            (
                OutputRegionProvenance { region_index: 0, output_index: 2 },
                "operation `with_regions` declares output 2 of region 0 with 2 outputs",
            ),
        ] {
            let mut invalid = operation.clone();
            invalid.outputs[0] = vec![origin];
            assert_eq!(
                RegionDataFlow::Provenance.output_sources(&invalid, 0, boundary),
                Err(ProgramError::MalformedProgram(message.to_owned())),
            );
        }
    }

    #[test]
    fn test_region_data_flow_custom_sources_invalid_positions() {
        let operation = DataFlowOperation::new();
        let boundaries = [
            RegionDataFlowRegionBoundary { input_count: 3, output_count: 2 },
            RegionDataFlowRegionBoundary { input_count: 1, output_count: 1 },
            RegionDataFlowRegionBoundary { input_count: 0, output_count: 0 },
        ];
        let boundary = RegionDataFlowBoundary { input_count: 3, output_count: 2, regions: &boundaries };
        for (source, message) in [
            (
                RegionDataFlowSource::InstructionInput(3),
                "operation `with_regions` declares instruction input 3 but has 3 inputs",
            ),
            (
                RegionDataFlowSource::RegionInput { region_index: 0, input_index: 3 },
                "operation `with_regions` declares input 3 of region 0 with 3 inputs",
            ),
            (
                RegionDataFlowSource::RegionInput { region_index: 2, input_index: 0 },
                "operation `with_regions` declares data flow through non-computation region 2",
            ),
            (
                RegionDataFlowSource::RegionInput { region_index: 3, input_index: 0 },
                "operation `with_regions` declares region 3 but has 3 attached regions",
            ),
            (
                RegionDataFlowSource::RegionOutput(OutputRegionProvenance { region_index: 1, output_index: 1 }),
                "operation `with_regions` declares output 1 of region 1 with 1 outputs",
            ),
            (
                RegionDataFlowSource::RegionOutput(OutputRegionProvenance { region_index: 2, output_index: 0 }),
                "operation `with_regions` declares data flow through non-computation region 2",
            ),
            (
                RegionDataFlowSource::RegionOutput(OutputRegionProvenance { region_index: 3, output_index: 0 }),
                "operation `with_regions` declares region 3 but has 3 attached regions",
            ),
        ] {
            let rule =
                DataFlowRuleFixture { sources: Some(RegionDataFlowSources::Known(vec![source])), ..Default::default() };
            let error = Err(ProgramError::MalformedProgram(message.to_owned()));
            assert_eq!(RegionDataFlow::Custom(&rule).input_sources(&operation, 0, 0, boundary), error);
            assert_eq!(RegionDataFlow::Custom(&rule).output_sources(&operation, 0, boundary), error);
        }
    }

    #[test]
    fn test_region_data_flow_execution_demands() {
        let operation = DataFlowOperation::new();
        let boundaries = [
            RegionDataFlowRegionBoundary { input_count: 3, output_count: 2 },
            RegionDataFlowRegionBoundary { input_count: 1, output_count: 1 },
            RegionDataFlowRegionBoundary { input_count: 0, output_count: 0 },
        ];
        let boundary = RegionDataFlowBoundary { input_count: 3, output_count: 2, regions: &boundaries };
        let mut liveness = DataFlowLivenessFixture::default();
        assert_eq!(
            RegionDataFlow::Provenance.execution_demands(&operation, &[true, false], boundary, &mut liveness),
            Ok(vec![Some(vec![false, true]), Some(vec![true]), None]),
        );
        // A used output without declared provenance demands every computation-region output, while derivative rules
        // stay dormant.
        assert_eq!(
            RegionDataFlow::Provenance.execution_demands(&operation, &[false, true], boundary, &mut liveness),
            Ok(vec![Some(vec![true, true]), Some(vec![true]), None]),
        );
        // No used outputs still execute effect-retained work and never activate a dormant rule.
        assert_eq!(
            RegionDataFlow::Provenance.execution_demands(&operation, &[false, false], boundary, &mut liveness),
            Ok(vec![Some(vec![false, false]), Some(vec![false]), None]),
        );
        // Atomic declarations demand what provenance declarations demand.
        for used_outputs in [[true, false], [false, true], [false, false]] {
            assert_eq!(
                RegionDataFlow::Atomic.execution_demands(&operation, &used_outputs, boundary, &mut liveness),
                RegionDataFlow::Provenance.execution_demands(&operation, &used_outputs, boundary, &mut liveness),
            );
        }
        // Opaque declarations demand every computation-region output, even without used outputs.
        for used_outputs in [[true, false], [false, false]] {
            assert_eq!(
                RegionDataFlow::Opaque.execution_demands(&operation, &used_outputs, boundary, &mut liveness),
                Ok(vec![Some(vec![true, true]), Some(vec![true]), None]),
            );
        }
        assert_eq!(liveness.queries, Vec::<(usize, Vec<bool>)>::new());

        let demands = vec![None, Some(vec![true]), None];
        let rule = DataFlowRuleFixture { demands: demands.clone(), query: Some((1, vec![true])), ..Default::default() };
        liveness.inputs = vec![true];
        assert_eq!(
            RegionDataFlow::Custom(&rule).execution_demands(&operation, &[true, false], boundary, &mut liveness),
            Ok(demands),
        );
        assert_eq!(liveness.queries, vec![(1, vec![true])]);
    }

    #[test]
    fn test_region_data_flow_execution_demands_empty_region_boundary() {
        let operation = DataFlowOperation::new();
        let boundaries = [
            RegionDataFlowRegionBoundary { input_count: 3, output_count: 0 },
            RegionDataFlowRegionBoundary { input_count: 1, output_count: 0 },
            RegionDataFlowRegionBoundary { input_count: 0, output_count: 0 },
        ];
        let boundary = RegionDataFlowBoundary { input_count: 3, output_count: 2, regions: &boundaries };
        assert_eq!(
            RegionDataFlow::Provenance.execution_demands(
                &operation,
                &[false, false],
                boundary,
                &mut DataFlowLivenessFixture::default(),
            ),
            Ok(vec![Some(Vec::new()), Some(Vec::new()), None]),
        );
    }

    #[test]
    fn test_region_data_flow_execution_demands_invalid_demanded_outputs() {
        let operation = DataFlowOperation::new();
        let boundaries = [
            RegionDataFlowRegionBoundary { input_count: 3, output_count: 2 },
            RegionDataFlowRegionBoundary { input_count: 1, output_count: 1 },
            RegionDataFlowRegionBoundary { input_count: 0, output_count: 0 },
        ];
        let boundary = RegionDataFlowBoundary { input_count: 3, output_count: 2, regions: &boundaries };
        let empty = DataFlowRuleFixture::default();
        for data_flow in
            [RegionDataFlow::Opaque, RegionDataFlow::Provenance, RegionDataFlow::Atomic, RegionDataFlow::Custom(&empty)]
        {
            assert_eq!(
                data_flow.execution_demands(&operation, &[true], boundary, &mut DataFlowLivenessFixture::default()),
                Err(ProgramError::MalformedProgram(
                    "operation `with_regions` receives used outputs for 1 positions but has 2 outputs".to_owned(),
                )),
            );
            assert_eq!(
                data_flow.execution_demands(
                    &operation,
                    &[true, false],
                    RegionDataFlowBoundary { regions: &boundaries[..2], ..boundary },
                    &mut DataFlowLivenessFixture::default(),
                ),
                Err(ProgramError::MalformedProgram(
                    "operation `with_regions` has 2 attached region boundaries but declares 3 regions".to_owned(),
                )),
            );
        }
        for (demands, message) in [
            (Vec::new(), "operation `with_regions` declares demanded outputs for 0 regions but has 3 regions"),
            (
                vec![Some(vec![true]), None, None],
                "operation `with_regions` declares demanded outputs for 1 positions of region 0 with 2 outputs",
            ),
            (
                vec![None, None, Some(Vec::new())],
                "operation `with_regions` declares data flow through non-computation region 2",
            ),
        ] {
            let rule = DataFlowRuleFixture { demands, ..Default::default() };
            assert_eq!(
                RegionDataFlow::Custom(&rule).execution_demands(
                    &operation,
                    &[true, false],
                    boundary,
                    &mut DataFlowLivenessFixture::default(),
                ),
                Err(ProgramError::MalformedProgram(message.to_owned())),
            );
        }
    }

    #[test]
    fn test_region_data_flow_execution_demands_invalid_liveness_queries() {
        let operation = DataFlowOperation::new();
        let boundaries = [
            RegionDataFlowRegionBoundary { input_count: 3, output_count: 2 },
            RegionDataFlowRegionBoundary { input_count: 1, output_count: 1 },
            RegionDataFlowRegionBoundary { input_count: 0, output_count: 0 },
        ];
        let boundary = RegionDataFlowBoundary { input_count: 3, output_count: 2, regions: &boundaries };
        for (region_index, mask, message) in [
            (3, Vec::new(), "operation `with_regions` declares region 3 but has 3 attached regions"),
            (2, Vec::new(), "operation `with_regions` declares data flow through non-computation region 2"),
            (
                0,
                vec![true],
                "operation `with_regions` queries liveness with used outputs for 1 positions of region 0 \
                 with 2 outputs",
            ),
        ] {
            let rule = DataFlowRuleFixture { query: Some((region_index, mask)), ..Default::default() };
            let mut liveness = DataFlowLivenessFixture::default();
            assert_eq!(
                RegionDataFlow::Custom(&rule).execution_demands(&operation, &[true, false], boundary, &mut liveness),
                Err(ProgramError::MalformedProgram(message.to_owned())),
            );
            assert!(liveness.queries.is_empty());
        }
    }

    #[test]
    fn test_region_data_flow_execution_demands_invalid_liveness_response() {
        let operation = DataFlowOperation::new();
        let boundaries = [
            RegionDataFlowRegionBoundary { input_count: 3, output_count: 2 },
            RegionDataFlowRegionBoundary { input_count: 1, output_count: 1 },
            RegionDataFlowRegionBoundary { input_count: 0, output_count: 0 },
        ];
        let boundary = RegionDataFlowBoundary { input_count: 3, output_count: 2, regions: &boundaries };
        let rule = DataFlowRuleFixture { query: Some((0, vec![true, false])), ..Default::default() };
        let mut liveness = DataFlowLivenessFixture { inputs: vec![true], ..Default::default() };
        assert_eq!(
            RegionDataFlow::Custom(&rule).execution_demands(&operation, &[true, false], boundary, &mut liveness),
            Err(ProgramError::MalformedProgram(
                "operation `with_regions` receives liveness for 1 inputs of region 0 with 3 inputs".to_owned(),
            )),
        );
        assert_eq!(liveness.queries, vec![(0, vec![true, false])]);
        let error = ProgramError::MalformedProgram("region liveness failed".to_owned());
        liveness.error = Some(error.clone());
        assert_eq!(
            RegionDataFlow::Custom(&rule).execution_demands(&operation, &[true, false], boundary, &mut liveness),
            Err(error),
        );
    }

    #[test]
    fn test_region_data_flow_debug() {
        assert_eq!(format!("{:?}", RegionDataFlow::Opaque), "Opaque");
        assert_eq!(format!("{:?}", RegionDataFlow::Provenance), "Provenance");
        assert_eq!(format!("{:?}", RegionDataFlow::Atomic), "Atomic");
        assert_eq!(format!("{:?}", RegionDataFlow::Custom(&DataFlowRuleFixture::default())), "Custom(..)");
    }

    #[test]
    fn test_reachable_region_mask() {
        // Regions 1 and 2 both attach the shared region 0, so region 3 reaches it through two distinct paths, while
        // region 4 is attached by nothing and stays outside every closure rooted below it.
        let attaching = |attached: Vec<RegionId>| {
            Region::<Array, TestRegionOperation>::new(
                Vec::new(),
                Vec::new(),
                Vec::new(),
                vec![Instruction::new(
                    TestRegionOperation::WithRegions(
                        const { &[RegionSlot::computation("first"), RegionSlot::computation("second")] },
                    ),
                    Vec::new(),
                    Vec::new(),
                    attached,
                )],
            )
        };
        let regions = [
            Region::<Array, TestRegionOperation>::new(Vec::new(), Vec::new(), Vec::new(), Vec::new()),
            attaching(vec![RegionId::new(0)]),
            attaching(vec![RegionId::new(0)]),
            attaching(vec![RegionId::new(1), RegionId::new(2)]),
            attaching(vec![RegionId::new(0)]),
        ];
        let resolve = |id: RegionId| &regions[id.index()];

        // The diamond root reaches every region below it exactly once and leaves the unreachable sibling out.
        assert_eq!(
            reachable_region_mask(regions.len(), [RegionId::new(3)], resolve),
            vec![true, true, true, true, false],
        );

        // Seeds are part of the mask even when they attach nothing, and each seed contributes its own closure.
        assert_eq!(
            reachable_region_mask(regions.len(), [RegionId::new(0)], resolve),
            vec![true, false, false, false, false],
        );
        assert_eq!(
            reachable_region_mask(regions.len(), [RegionId::new(1), RegionId::new(4)], resolve),
            vec![true, true, false, false, true],
        );
        assert_eq!(reachable_region_mask(regions.len(), [], resolve), vec![false; 5]);
    }
}
