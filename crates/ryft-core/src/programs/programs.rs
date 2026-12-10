use std::borrow::Cow;
use std::collections::HashMap;
use std::fmt::{Debug, Display};
use std::marker::PhantomData;
use std::rc::Rc;
use std::sync::Arc;

use crate::contexts::Domain;
use crate::macros::check_count;
use crate::parameters::{Parameter, ParameterError, Parameterized, ParameterizedFamily, Placeholder};
use crate::programs::ProgramError;
use crate::programs::atoms::{Atom, AtomId};
use crate::programs::effects::EffectsSummary;
use crate::programs::identities::{TypeIdentityRenaming, TypeIdentitySignature};
use crate::programs::instructions::{Instruction, InstructionId};
use crate::programs::operations::{Operation, OperationBoundaryPruning};
use crate::programs::regions::{
    InputRegionProvenance, Region, RegionArena, RegionDataFlowRegionBoundary, RegionId, RegionInterface,
    RegionLiveness, RegionRef, RegionSimplificationShape, reachable_region_mask,
};
use crate::programs::types::{Type, Typed, TypedProgram, type_identities_needing_runtime_checks};
use crate::programs::values::{Value, ValueId, ValueProjection};

/// Mode selecting what a [`Program`] rendering includes. The semantic rendering is the canonical structural fingerprint
/// and must never change because of diagnostic annotations, so effect and provenance annotations are explicitly
/// requested through separate rendering modes.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum ProgramRenderingMode {
    /// Renders only the canonical semantic program text. This is what [`Display`] produces for [`Program`]s and what
    /// structural equivalence fingerprints compare.
    Semantic,

    /// Renders non-empty instruction effect classes as a comment-style ` ; effects=[...]` suffix. Includes effects
    /// from attached computation regions, excluding dormant rule regions, as in [`Program::instruction_effects`].
    /// Each suffix follows the complete instruction, including any nested bodies.
    WithEffects,

    /// Renders the semantic program text with a non-semantic, comment-style ` ; provenance=...` suffix appended to
    /// every instruction whose [`Provenance`](crate::Provenance) is not unknown. The suffix is inserted immediately
    /// before each instruction statement's final newline (i.e., after the final closing bracket for instructions whose
    /// rendering spans multiple lines) and never inside nested bodies.
    WithProvenance,

    /// Renders both effect and provenance annotations, in that order, using the same suffixes and omission rules as
    /// [`WithEffects`](Self::WithEffects) and [`WithProvenance`](Self::WithProvenance).
    WithEffectsAndProvenance,
}

/// [`Program`] that is produced by tracing and which can be interpreted or compiled and executed by a backend.
/// A program owns a flat arena of [`Region`]s. One region implements its public entry point, and every other region
/// is a nested computation referenced by one or more [`Instruction`]s (e.g., the branches of a condition, or the
/// shared program of a just-in-time compiled function call). Each region is a flat sequence of [`Instruction`]s over
/// its own [`Atom`] table, and the entry region's flat boundary is paired with [`Parameterized`] input and output
/// types. This is the primary intermediate representation (IR) used by the Ryft tracing and transformation system
/// (e.g., to support things like automatic differentiation and just-in-time compilation).
///
/// # Program Lifecycle
///
/// ```text
/// ┌────────────────────────────────────────┐     ┌───────────────────────────────────────────┐
/// │ Typed Inputs and Stored Constants      │     │ Sealed Nested Region Closures             │
/// └────────────────────┬───────────────────┘     └─────────────────────┬─────────────────────┘
///                      └──────────────────────┬────────────────────────┘
///                                             ▼
///                         ┌─────────────────────────────────────────┐
///                         │ Mutable `ProgramBuilder`                │
///                         └───────────────────┬─────────────────────┘
///                                             │ add atoms and checked instructions
///                                             ▼
///                         ┌─────────────────────────────────────────┐
///                         │ Validate Structured Boundaries          │
///                         └───────────────────┬─────────────────────┘
///                                             │ `build`
///                                             ▼
///                         ┌─────────────────────────────────────────┐
///                         │ Immutable `Program` (One Region Arena)  │
///                         └───────────────────┬─────────────────────┘
/// ┌────────────────────────────────────────┐  │  ┌───────────────────────────────────────────┐
/// │ Interpret through an Active Context    │◀─┼─▶│ Batch, Differentiate, Partially Evaluate  ├─┐
/// └────────────────────────────────────────┘  │  └───────────────────────────────────────────┘ │
///                                             │                                                │
/// ┌────────────────────────────────────────┐  │  ┌───────────────────────────────────────────┐ │
/// │ Inspect Effects, Liveness, Statistics  │◀─┼─▶│ Simplify or Filter                        │ │
/// └────────────────────────────────────────┘  │  └─────────────────────┬─────────────────────┘ │
///                                             │                        ▼                       │
/// ┌────────────────────────────────────────┐  │  ┌───────────────────────────────────────────┐ │
/// │ Lower and Compile through a Backend    │◀─┘  │ New Validated Program                     │◀┘
/// └────────────────────────────────────────┘     └───────────────────────────────────────────┘
/// ```
///
/// Construction through [`ProgramBuilder`](crate::ProgramBuilder) is the only mutable phase. Every consumer starts
/// from a program whose region graph and structured boundaries have already been validated.
#[derive(Debug)]
pub struct Program<V: Typed + Parameter, O, Input: Parameterized<V>, Output: Parameterized<V>> {
    /// [`Parameter`] structure that can be used to map flat lists of inputs to structured `Input` values.
    pub(crate) input_structure: Input::ParameterStructure,

    /// [`Parameter`] structure that can be used to map flat lists of outputs to structured `Output` values.
    pub(crate) output_structure: Output::ParameterStructure,

    /// Validated [`Region`] arena containing the public entry computation and every nested computation.
    pub(crate) regions: RegionArena<V, O>,

    /// [`RegionId`] of the [`Region`] implementing this [`Program`]'s public entry point.
    pub(crate) entry: RegionId,

    /// [`PhantomData`] marker that ties this [`Program`] to its structured `Input` and `Output` types
    /// without making it own either value family.
    pub(crate) marker: PhantomData<(Input, Output)>,
}

impl<V: Value, O: Operation<Type = V::Type>, Input: Parameterized<V>, Output: Parameterized<V>>
    Program<V, O, Input, Output>
{
    /// Creates a new [`Program`] containing the provided [`Region`]s after validating them and their structural
    /// ordering. Note that sealing regions into a fresh arena gives their attached [`RegionId`]s new meaning, so a
    /// region that attaches descendants starts over with no derived transforms retained against its previous arena.
    #[inline]
    pub fn new(
        input_structure: Input::ParameterStructure,
        output_structure: Output::ParameterStructure,
        regions: Vec<Region<V, O>>,
        entry: RegionId,
    ) -> Result<Self, ProgramError> {
        // Seal regions in arena order first. Sealing validates atom and attached-region references while deriving the
        // immutable recursive metadata used by effect analysis and type-identity instantiation. Because a region may
        // reference only previously sealed regions, this also establishes the arena's descendant-before-parent order.
        Self::from_sealed_regions(input_structure, output_structure, RegionArena::from_regions(regions)?, entry)
    }

    /// Creates a new [`Program`] exactly like [`Self::new`], except that every sealed region keeps the cached
    /// transforms that have already been derived from its contents. Callers must be faithful whole-arena rebuilds.
    /// Refer to [`Region::adopt_transform_cache`] for information on the precondition.
    #[inline]
    pub(crate) fn new_preserving_transform_caches(
        input_structure: Input::ParameterStructure,
        output_structure: Output::ParameterStructure,
        regions: Vec<Region<V, O>>,
        entry: RegionId,
    ) -> Result<Self, ProgramError> {
        Self::from_sealed_regions(
            input_structure,
            output_structure,
            RegionArena::from_regions_preserving_transform_caches(regions)?,
            entry,
        )
    }

    /// Validates the provided already-sealed [`RegionArena`] and its `entry` [`RegionId`] against the provided
    /// parameter structures and constructs a new [`Program`]. This is the shared tail of every [`Program`]
    /// construction path.
    pub(super) fn from_sealed_regions(
        input_structure: Input::ParameterStructure,
        output_structure: Output::ParameterStructure,
        regions: RegionArena<V, O>,
        entry: RegionId,
    ) -> Result<Self, ProgramError> {
        // The entry identifier is supplied separately from the arena, so validate it before using the entry boundary
        // to establish the structured program signature.
        let Some(entry_region) = regions.get(entry) else {
            return Err(ProgramError::MalformedProgram(format!("entry region {entry} is out of range")));
        };

        // The parameter structures describe the public structured signature, while the entry region stores its flat
        // atom boundary. Their leaf counts must agree so flattening inputs and reconstructing outputs are total.
        check_count!("input", entry_region.input_ids(), input_structure.parameter_count(), ProgramError);
        check_count!("output", entry_region.output_ids(), output_structure.parameter_count(), ProgramError);

        // A complete program arena is rooted at its final sealed region. Every attached descendant must precede its
        // parent, and the entry has no enclosing parent. Keeping the entry final lets imports and transforms append or
        // remove complete rooted region closures without maintaining a separate arbitrary-root ordering.
        if entry.index() + 1 != regions.len() {
            return Err(ProgramError::MalformedProgram(format!(
                "entry region {entry} must be the final region in the arena",
            )));
        }

        // Walk the attached region graph from the entry region. The mask both records the final closure and prevents
        // traversing one shared descendant twice.
        let reachable = reachable_region_mask(regions.len(), [entry], |id| &regions[id.index()]);

        // Reject sealed but orphaned regions. Requiring the arena to equal the entry's complete reachable closure
        // prevents dead nested programs from being retained or unexpectedly copied by whole-program transforms and
        // imports.
        if let Some(unreachable) = reachable.iter().position(|is_reachable| !is_reachable) {
            return Err(ProgramError::MalformedProgram(format!(
                "region {} is not reachable from the program entry region",
                RegionId::new(unreachable),
            )));
        }

        Ok(Self { input_structure, output_structure, regions, entry, marker: PhantomData })
    }

    /// Returns this [`Program`], which a rebuild of a source arena produced, with the interned callee roots `callees`
    /// of that source arena recorded again wherever the rebuild kept the complete reachable contents of the root, so
    /// that importing this program still interns those callees instead of copying them (refer to
    /// [`ProgramBuilder::intern_callee`](crate::ProgramBuilder::intern_callee)). Simplification and entry-boundary
    /// filtering use this, so that the regions of a shared callee called from several programs stay one region once
    /// those programs are imported into one builder.
    ///
    /// # Parameters
    ///
    ///   - `callees`: Interned callee roots of the source arena, keyed by their source [`RegionId`]s.
    ///   - `preserved`: Whether the rebuild kept the complete reachable contents of each source region, in source
    ///     [`RegionId`] order.
    ///   - `region_ids`: [`RegionId`] of each source region in this program, or [`None`] for the source regions that
    ///     the rebuild dropped, in source [`RegionId`] order.
    fn with_preserved_callees(
        mut self,
        callees: Vec<(RegionId, Arc<Program<V, O, Vec<V>, Vec<V>>>)>,
        preserved: &[bool],
        region_ids: &[Option<RegionId>],
    ) -> Self {
        for (id, callee) in callees {
            if preserved.get(id.index()).copied().unwrap_or(false)
                && let Some(Some(region)) = region_ids.get(id.index())
            {
                self.regions.record_callee(*region, callee);
            }
        }
        self
    }

    /// Returns the [`Atom`]s contained in this [`Program`]'s entry [`Region`],
    /// in the order in which they will be evaluated.
    #[inline]
    pub fn atoms(&self) -> &[Atom<V>] {
        self.entry_region_ref().atoms()
    }

    /// Returns the [`AtomId`]s of the [`Atom`]s that correspond to the inputs (i.e., arguments) of this [`Program`].
    #[inline]
    pub fn input_ids(&self) -> &[AtomId] {
        self.entry_region_ref().input_ids()
    }

    /// Returns the [`Atom`]s that correspond to the inputs of this [`Program`].
    #[inline]
    pub fn inputs(&self) -> impl Iterator<Item = &Atom<V>> {
        let entry = self.entry_region();
        entry.input_ids.iter().map(|input_id| &entry.atoms[input_id.index()])
    }

    /// Returns the structured `Input` of this [`Program`] parameterized by the corresponding [`Atom`]s.
    #[inline]
    pub fn input(&self) -> Result<Input::To<Atom<V>>, ParameterError>
    where
        Input::Family: ParameterizedFamily<Atom<V>>,
    {
        Input::To::<Atom<V>>::from_parameters(self.input_structure.clone(), self.inputs().cloned())
    }

    /// Returns the structured `Input` of this [`Program`] parameterized by the types of its inputs.
    #[inline]
    pub fn input_type(&self) -> Result<Input::To<V::Type>, ParameterError>
    where
        V::Type: Parameter,
        Input::Family: ParameterizedFamily<V::Type>,
    {
        Input::To::<V::Type>::from_parameters(self.input_structure.clone(), self.entry_region().input_types())
    }

    /// Returns the [`AtomId`]s of the [`Atom`]s that correspond to the outputs (i.e., return values)
    /// of this [`Program`].
    #[inline]
    pub fn output_ids(&self) -> &[AtomId] {
        self.entry_region_ref().output_ids()
    }

    /// Returns the [`Atom`]s that correspond to the outputs of this [`Program`].
    #[inline]
    pub fn outputs(&self) -> impl Iterator<Item = &Atom<V>> {
        let entry = self.entry_region();
        entry.output_ids.iter().map(|output_id| &entry.atoms[output_id.index()])
    }

    /// Returns the structured `Output` of this [`Program`] parameterized by the corresponding [`Atom`]s.
    #[inline]
    pub fn output(&self) -> Result<Output::To<Atom<V>>, ParameterError>
    where
        Output::Family: ParameterizedFamily<Atom<V>>,
    {
        Output::To::<Atom<V>>::from_parameters(self.output_structure.clone(), self.outputs().cloned())
    }

    /// Returns the structured `Output` of this [`Program`] parameterized by the types of its outputs.
    #[inline]
    pub fn output_type(&self) -> Result<Output::To<V::Type>, ParameterError>
    where
        V::Type: Parameter,
        Output::Family: ParameterizedFamily<V::Type>,
    {
        Output::To::<V::Type>::from_parameters(self.output_structure.clone(), self.entry_region().output_types())
    }

    /// Returns the ordered sequence of [`Instruction`]s that make up the computational graph of this [`Program`]'s
    /// entry [`Region`].
    #[inline]
    pub fn instructions(&self) -> &[Instruction<O>] {
        self.entry_region_ref().instructions()
    }

    /// Returns the [`Parameter`] structure that can be used to map flat lists of inputs to structured `Input` values.
    #[inline]
    pub fn input_structure(&self) -> &Input::ParameterStructure {
        &self.input_structure
    }

    /// Returns the [`Parameter`] structure that can be used to map flat lists of outputs to structured `Output` values.
    #[inline]
    pub fn output_structure(&self) -> &Output::ParameterStructure {
        &self.output_structure
    }

    /// Returns this [`Program`]'s validated [`RegionArena`].
    #[inline]
    pub fn regions(&self) -> &RegionArena<V, O> {
        &self.regions
    }

    /// Returns the [`Region`] that corresponds to the provided [`RegionId`].
    #[inline]
    pub fn region(&self, id: RegionId) -> Result<&Region<V, O>, ProgramError> {
        self.regions
            .get(id)
            .ok_or_else(|| ProgramError::MalformedProgram(format!("region {id} is out of range")))
    }

    /// Returns a borrowed view of the [`Region`] that corresponds to the provided [`RegionId`].
    #[inline]
    pub fn region_ref(&self, id: RegionId) -> Result<RegionRef<'_, V, O>, ProgramError> {
        RegionRef::new(&self.regions, id)
    }

    /// Returns the [`RegionId`] of the [`Region`] implementing this [`Program`]'s public entry point.
    #[inline]
    pub fn entry(&self) -> RegionId {
        self.entry
    }

    /// Returns the entry [`Region`] of this [`Program`].
    #[inline]
    pub fn entry_region(&self) -> &Region<V, O> {
        &self.regions[self.entry.index()]
    }

    /// Returns a borrowed view of this [`Program`]'s entry [`Region`].
    #[inline]
    pub fn entry_region_ref(&self) -> RegionRef<'_, V, O> {
        RegionRef::new(&self.regions, self.entry).unwrap()
    }

    /// Returns the operation-inference [`RegionInterface`] of this [`Program`]'s entry [`Region`].
    #[inline]
    pub fn interface(&self) -> &RegionInterface<V::Type> {
        self.entry_region_ref().interface()
    }

    /// Returns the [`InstructionId`] of the instruction producing the provided value, or [`None`] when the value is
    /// a region input or constant. Returns an error when the locator does not resolve against this [`Program`].
    pub fn producer(&self, value: ValueId) -> Result<Option<InstructionId>, ProgramError> {
        let region = self.region(value.region())?;
        if region.atoms.get(value.atom().index()).is_none() {
            return Err(ProgramError::UnboundAtomId { id: value.atom() });
        }
        Ok(region.instructions.iter().enumerate().find_map(|(index, instruction)| {
            instruction.outputs.contains(&value.atom()).then_some(InstructionId::new(value.region(), index))
        }))
    }

    /// Returns the [`Instruction`] at the provided [`InstructionId`].
    pub fn instruction(&self, id: InstructionId) -> Result<&Instruction<O>, ProgramError> {
        let region = self.region(id.region())?;
        region.instructions.get(id.index()).ok_or_else(|| {
            ProgramError::MalformedProgram(format!(
                "instruction index {} is out of range for region {}",
                id.index(),
                id.region(),
            ))
        })
    }

    /// Returns a vector that has the same length as the number of [`Atom`]s in this [`Program`] and for every atom, it
    /// contains the index of the [`Instruction`] that produces it. Note that input and constant atoms are not produced
    /// by an instruction and so the vector contains [`None`] for those atoms.
    #[inline]
    pub fn instruction_by_output(&self) -> Vec<Option<usize>> {
        self.entry_region().instruction_by_output()
    }

    /// Returns the number of instruction input occurrences of each [`Atom`] in this [`Program`]'s entry [`Region`],
    /// indexed by [`AtomId`]. The vector has one entry per atom, in [`Self::atoms`] order. Each input position counts
    /// separately, so an instruction that uses the same atom twice contributes two uses. All instructions in the entry
    /// region are counted, including unused ones. Program outputs and instruction inputs in attached regions do not
    /// contribute to these counts.
    pub(crate) fn atom_use_counts(&self) -> Vec<usize> {
        let mut use_counts = vec![0usize; self.atoms().len()];
        self.instructions()
            .iter()
            .flat_map(|instruction| instruction.inputs())
            .for_each(|input| use_counts[input.index()] += 1);
        use_counts
    }

    /// Computes transitive liveness for the [`Atom`]s and [`Instruction`]s of this [`Program`] with respect to the
    /// [`Program`]'s outputs (i.e., it determines whether each atom or instruction contributes to at least one of the
    /// [`Program`]s outputs).
    ///
    /// Note that liveness here is computed in a conservative fashion where, when any output of an instruction is live,
    /// every input to that instruction is considered live as well. Refer to [`Self::live_sets_with`] if you want to
    /// compute liveness in a more fine-grained fashion.
    #[inline]
    pub fn live_sets(&self) -> ProgramLiveSets {
        self.live_sets_for_atoms(self.output_ids()).unwrap()
    }

    /// Computes transitive liveness for the [`Atom`]s and [`Instruction`]s of this [`Program`] with respect to the
    /// [`Program`]'s outputs (i.e., it determines whether each atom or instruction contributes to at least one of the
    /// [`Program`]s outputs), using a caller-provided operation-specific output-to-input liveness propagation function
    /// (i.e., `propagate_liveness`).
    ///
    /// This is to [`Self::live_sets`] what [`Self::live_sets_for_atoms_with`] is to [`Self::live_sets_for_atoms`].
    /// It computes liveness over the [`Program`]'s outputs like [`Self::live_sets`], but lets callers refine how each
    /// instruction propagates liveness from its outputs to its inputs like [`Self::live_sets_for_atoms_with`]. Refer
    /// to [`Self::live_sets_for_atoms_with`] for information on the `propagate_liveness` contract. Unlike
    /// [`Self::live_sets`], this function is fallible because `propagate_liveness` may fail.
    #[inline]
    pub fn live_sets_with<
        F: FnMut(&Program<V, O, Input, Output>, &Instruction<O>, &[bool], &mut Vec<bool>) -> Result<(), ProgramError>,
    >(
        &self,
        propagate_liveness: F,
    ) -> Result<ProgramLiveSets, ProgramError> {
        self.live_sets_for_atoms_with(self.output_ids(), propagate_liveness)
    }

    /// Computes transitive liveness for the [`Atom`]s and [`Instruction`]s of this [`Program`] with respect to the
    /// provided atom IDs (i.e., it determines whether each atom or instruction contributes to computing at least one
    /// of the atoms that correspond to the provided IDs).
    ///
    /// Note that liveness here is computed in a conservative fashion where, when any output of an instruction is live,
    /// every input to that instruction is considered live as well. Refer to [`Self::live_sets_for_atoms_with`] if you
    /// want to compute liveness in a more fine-grained fashion.
    #[inline]
    pub fn live_sets_for_atoms(&self, atom_ids: &[AtomId]) -> Result<ProgramLiveSets, ProgramError> {
        self.live_sets_for_atoms_with(atom_ids, |_, instruction, output_liveness, input_liveness| {
            let has_live_output = output_liveness.iter().copied().any(|is_live| is_live);
            input_liveness.resize(instruction.inputs().len(), has_live_output);
            Ok(())
        })
    }

    /// Computes transitive liveness for the [`Atom`]s and [`Instruction`]s of this [`Program`] with respect to the
    /// provided atom IDs (i.e., it determines whether each atom or instruction contributes to computing at least one
    /// of the atoms that correspond to the provided IDs), using a caller-provided operation-specific output-to-input
    /// liveness propagation function (i.e., `propagate_liveness`).
    ///
    /// The `propagate_liveness` function receives the source program, each live instruction, a boolean liveness flag
    /// per instruction output, and a cleared input liveness buffer. It must push to that buffer exactly one boolean
    /// value per instruction input. Conservative callers can mark all inputs live whenever any output is live, while
    /// primitive-aware callers can avoid marking inputs that are not needed for the selected outputs.
    pub fn live_sets_for_atoms_with<
        F: FnMut(&Program<V, O, Input, Output>, &Instruction<O>, &[bool], &mut Vec<bool>) -> Result<(), ProgramError>,
    >(
        &self,
        output_ids: &[AtomId],
        mut propagate_liveness: F,
    ) -> Result<ProgramLiveSets, ProgramError> {
        let entry = self.entry_region();
        let mut live_sets = ProgramLiveSets::new(vec![false; entry.atoms.len()], vec![false; entry.instructions.len()]);
        for output in output_ids.iter().copied() {
            let Some(slot) = live_sets.atoms.get_mut(output.index()) else {
                return Err(ProgramError::UnboundAtomId { id: output });
            };
            *slot = true;
        }
        let max_input_count =
            self.instructions().iter().map(|instruction| instruction.inputs().len()).max().unwrap_or(0);
        let max_output_count =
            self.instructions().iter().map(|instruction| instruction.outputs().len()).max().unwrap_or(0);
        let mut input_liveness = Vec::with_capacity(max_input_count);
        let mut output_liveness = Vec::with_capacity(max_output_count);
        for (instruction_index, instruction) in entry.instructions.iter().enumerate().rev() {
            output_liveness.clear();
            let mut has_live_output = false;
            for output in instruction.outputs.iter().copied() {
                let is_live =
                    live_sets.atoms.get(output.index()).copied().ok_or(ProgramError::UnboundAtomId { id: output })?;
                has_live_output |= is_live;
                output_liveness.push(is_live);
            }
            if !has_live_output {
                continue;
            }

            live_sets.instructions[instruction_index] = true;
            input_liveness.clear();
            propagate_liveness(self, instruction, output_liveness.as_slice(), &mut input_liveness)?;
            check_count!("input", input_liveness, instruction.inputs.len(), ProgramError);
            for (input, is_live) in instruction.inputs.iter().copied().zip(input_liveness.iter().copied()) {
                if is_live {
                    let Some(slot) = live_sets.atoms.get_mut(input.index()) else {
                        return Err(ProgramError::UnboundAtomId { id: input });
                    };
                    *slot = true;
                }
            }
        }

        Ok(live_sets)
    }

    /// Returns, for every output of this [`Program`], whether it may depend on any of the inputs at the positions
    /// listed in `inputs`. This is the forward counterpart of [`Self::live_sets`]: it propagates dependence from the
    /// selected inputs through the instructions of the entry region in program order.
    ///
    /// The analysis is conservative. It never reports an output as independent when it may depend on a selected input,
    /// but it may report a dependence that does not exist. Every output of an [`Instruction`] counts as dependent on
    /// all of its inputs, including instructions with nested regions, whose region contents are not inspected. Values
    /// can also flow through writes into and reads from references, which data flow alone does not track, so every
    /// value of a program whose entry region holds a reference counts as dependent. The one exception is an output
    /// that its [`Operation`] reports as [zero-valued](Operation::is_zero). That output is zero-valued regardless
    /// of every input, and so it never depends on one, even in a program with references.
    ///
    /// For example, forward mode differentiation rules use this function on a derived program, whose tangent inputs
    /// and outputs follow its primal ones, to find the tangent outputs that depend on no live tangent input and are
    /// therefore structural zeros.
    ///
    /// # Errors
    ///
    /// Returns [`ProgramError::InvalidArgument`] when a position in `inputs` is out of range.
    pub fn output_dependence(&self, inputs: &[usize]) -> Result<Vec<bool>, ProgramError> {
        let input_count = self.input_count();
        if let Some(index) = inputs.iter().find(|&&index| index >= input_count) {
            return Err(ProgramError::InvalidArgument {
                message: format!("input index {index} is out of range for a program with {input_count} inputs"),
            });
        }
        let has_references = self.atoms().iter().any(|atom| atom.r#type().is_reference());
        let mut dependent = vec![has_references; self.atoms().len()];
        for &index in inputs {
            dependent[self.input_ids()[index].index()] = true;
        }
        for instruction in self.instructions() {
            let depends = has_references || instruction.inputs().iter().any(|input| dependent[input.index()]);
            for (index, output) in instruction.outputs().iter().enumerate() {
                dependent[output.index()] = depends && !instruction.operation().is_zero(index);
            }
        }
        Ok(self.output_ids().iter().map(|output| dependent[output.index()]).collect())
    }

    /// Returns the [`EffectsSummary`] of this [`Program`]'s entry region. The summary combines the effect classes and
    /// unused-result observability of the entry region's instructions and all attached computation regions. Attached
    /// [`RegionRole::Rule`](crate::RegionRole::Rule) regions are excluded because they are dormant during ordinary
    /// interpretation. Use [`EffectsSummary::classes`] when only the aggregate [`EffectClasses`](crate::EffectClasses)
    /// are needed. The per-[`Instruction`] counterpart to this function is [`Self::instruction_effects`].
    #[inline]
    pub fn effects(&self) -> EffectsSummary {
        self.entry_region_ref().effects()
    }

    /// Returns the [`EffectsSummary`] of the [`Instruction`] at the provided [`InstructionId`]. The summary combines
    /// the instruction's intrinsic [`Operation::effects`] declaration with the recursively derived summaries of
    /// attached [`RegionRole::Computation`](crate::RegionRole::Computation) regions. Consulting only the operation's
    /// intrinsic effects would be unsound for control-flow and call operations, while unconditionally including
    /// transform-only rule regions would incorrectly make the ordinary computation effectful.
    #[inline]
    pub fn instruction_effects(&self, id: InstructionId) -> Result<EffectsSummary, ProgramError> {
        self.region_ref(id.region())?.instruction_effects(id.index())
    }

    /// Returns this [`Program`]'s entry point's closed [`TypeIdentitySignature`].
    #[inline]
    pub fn type_identity_signature(&self) -> &TypeIdentitySignature<<V::Type as Type>::Identity> {
        self.regions.type_identity_signature(self.entry).unwrap()
    }

    /// Returns this [`Program`] with `renaming` applied to every [`Region`] [`Atom`], constant, and [`Operation`]
    /// payload inside this [`Program`].
    #[inline]
    pub fn rename_type_identities(
        &self,
        renaming: &TypeIdentityRenaming<<V::Type as Type>::Identity>,
    ) -> Result<Self, ProgramError> {
        Self::new(
            self.input_structure.clone(),
            self.output_structure.clone(),
            self.regions
                .iter()
                .map(|region| region.rename_type_identities(renaming))
                .collect::<Result<Vec<_>, _>>()?,
            self.entry,
        )
    }

    /// Returns this [`Program`] with its formal [`TypeIdentity`](crate::TypeIdentity)s instantiated for `input_types`.
    /// This function validates `input_types` against the declared program input types and derives the simultaneous
    /// [`TypeIdentityRenaming`] implied by that complete boundary. It applies a nonempty renaming throughout the
    /// program, rebuilding and structurally reclosing the complete [`RegionArena`]. Static refinements are validated
    /// but do not specialize the returned program's types. When no renaming is required, the result borrows this
    /// program.
    pub fn with_instantiated_type_identities(&self, input_types: &[V::Type]) -> Result<Cow<'_, Self>, ProgramError> {
        let renaming = V::Type::derive_identity_renaming(self.input_types().as_ref(), input_types)?;
        if renaming.is_identity() {
            return Ok(Cow::Borrowed(self));
        }
        Ok(Cow::Owned(self.rename_type_identities(&renaming)?))
    }

    /// Rebuilds this [`Program`] with each [`Operation`] mapped using the provided `map_fn`. The atom table,
    /// input/output atom identifiers, and parameter structures are preserved exactly. This is useful for transforms
    /// that keep the same value graph but need to change operation payloads. For example, a reusable residualized
    /// linear program may contain operations whose scale/dot factors are residual references rather than executable
    /// values. Before interpreting that program, the mapping closure can receive each linear operation, call the
    /// operation's factor-mapping hook, and replace each residual reference with the concrete residual value captured
    /// by the corresponding linearization run.
    pub fn map_operations<P: Operation<Type = V::Type>, F: FnMut(&O) -> Result<P, ProgramError>>(
        &self,
        mut map_fn: F,
    ) -> Result<Program<V, P, Input, Output>, ProgramError> {
        Program::new(
            self.input_structure.clone(),
            self.output_structure.clone(),
            self.regions
                .iter()
                .map(|region| {
                    Ok(Region::new(
                        region.atoms.clone(),
                        region.input_ids.clone(),
                        region.output_ids.clone(),
                        region
                            .instructions
                            .iter()
                            .map(|instruction| {
                                Ok(Instruction::new(
                                    map_fn(instruction.operation())?,
                                    instruction.inputs().to_vec(),
                                    instruction.outputs().to_vec(),
                                    instruction.regions().to_vec(),
                                )
                                .with_provenance(instruction.provenance().clone()))
                            })
                            .collect::<Result<Vec<_>, ProgramError>>()?,
                    ))
                })
                .collect::<Result<Vec<_>, ProgramError>>()?,
            self.entry,
        )
    }

    /// Returns a cloned view of this [`Program`] whose public input and output types are flat vectors. The atom table,
    /// input atom identifiers, output atom identifiers, and instruction sequence are preserved exactly. Only the
    /// `Input` and `Output` type parameters change to `Vec<V>`, with placeholder structures sized to the flat input and
    /// output arities. This is the canonical shape for standalone nested computations supplied positionally through the
    /// region driver passed to [`Context::bind`](crate::Context::bind), including both owned [`Region`]s and shared
    /// callees, without needing to preserve the caller's original [`Parameterized`] type.
    pub fn to_flat_program(&self) -> Program<V, O, Vec<V>, Vec<V>>
    where
        O: Clone,
    {
        Program {
            input_structure: vec![Placeholder; self.input_count()],
            output_structure: vec![Placeholder; self.output_count()],
            regions: self.regions.clone(),
            entry: self.entry,
            marker: PhantomData,
        }
    }

    /// Converts this [`Program`] into one whose public input and output types are flat vectors. This is the consuming
    /// counterpart of [`Program::to_flat_program`]. It preserves the atom table, input atom identifiers, output atom
    /// identifiers, and instruction sequence without cloning them, and only replaces the structured input and output
    /// metadata with [`Placeholder`] vector structures sized to the flat arities.
    pub fn into_flat_program(self) -> Program<V, O, Vec<V>, Vec<V>> {
        let input_structure = vec![Placeholder; self.input_count()];
        let output_structure = vec![Placeholder; self.output_count()];
        Program { input_structure, output_structure, regions: self.regions, entry: self.entry, marker: PhantomData }
    }

    /// Replaces this [`Program`]'s structured boundary metadata after validating that the new structures
    /// are compatible with this program's number of input and output values.
    #[inline]
    pub fn restructured<NewInput: Parameterized<V>, NewOutput: Parameterized<V>>(
        self,
        input_structure: NewInput::ParameterStructure,
        output_structure: NewOutput::ParameterStructure,
    ) -> Result<Program<V, O, NewInput, NewOutput>, ProgramError> {
        check_count!("input", self.input_ids(), input_structure.parameter_count(), ProgramError);
        check_count!("output", self.output_ids(), output_structure.parameter_count(), ProgramError);
        Ok(Program { input_structure, output_structure, regions: self.regions, entry: self.entry, marker: PhantomData })
    }

    /// Consumes this [`Program`] over projected values and operations and embeds it in its unprojected value and
    /// operation families. The conversion changes only the stored value, type, and operation representations. It
    /// preserves every [`AtomId`], [`RegionId`], instruction edge, attached-region edge, shared region, and public
    /// parameter structure. Constants are lifted through [`ValueProjection::from_projected`], variable types through
    /// `From<V::Type>`, and operations through `From<O>`. The mapped region arena is then rebuilt through
    /// [`Program::new`], which revalidates structural closure and derives effects and type-identity metadata
    /// from the converted graph exactly once.
    ///
    /// This is the canonical bridge for unprojecting an already-built member program into its containing program
    /// family. It does not interpret or replay any instruction and therefore cannot lose Single Static Assignment
    /// (SSA) identity or reconstruct dependencies outside the source graph.
    pub fn into_unprojected<UnprojectedValue, UnprojectedOperation>(
        self,
    ) -> Result<
        Program<UnprojectedValue, UnprojectedOperation, Input::To<UnprojectedValue>, Output::To<UnprojectedValue>>,
        ProgramError,
    >
    where
        UnprojectedValue: Value + ValueProjection<V::Type, Projected = V>,
        UnprojectedValue::Type: From<V::Type>,
        UnprojectedOperation: Operation<Type = UnprojectedValue::Type> + From<O>,
        Input::Family: ParameterizedFamily<UnprojectedValue>,
        Output::Family: ParameterizedFamily<UnprojectedValue>,
    {
        let Program { input_structure, output_structure, regions, entry, .. } = self;
        let regions = regions
            .into_regions()
            .into_iter()
            .map(|region| {
                Region::new(
                    region
                        .atoms
                        .into_iter()
                        .map(|atom| match atom {
                            Atom::Constant(value) => {
                                Atom::Constant(<UnprojectedValue as ValueProjection<V::Type>>::from_projected(value))
                            }
                            Atom::Variable(r#type) => Atom::Variable(r#type.into()),
                        })
                        .collect(),
                    region.input_ids,
                    region.output_ids,
                    region
                        .instructions
                        .into_iter()
                        .map(|instruction| {
                            let (operation, inputs, outputs, regions, provenance) = instruction.into_parts();
                            Instruction::new(operation.into(), inputs, outputs, regions).with_provenance(provenance)
                        })
                        .collect(),
                )
            })
            .collect();
        Program::new(input_structure, output_structure, regions, entry)
    }

    /// Consumes this [`Program`] and returns a simplified version with dead constants and [`Instruction`]s that do not
    /// contribute to the [`Program`]'s output removed. [`Instruction`]s with an observable consequence when unused
    /// (e.g., explicit assertion, I/O, or opaque state effects, or reference accesses, whether intrinsic or in an
    /// attached computation region) are kept alive together with the instructions producing their inputs even when no
    /// program output consumes their results, so that simplification never eliminates an observable
    /// [`EffectClass`](crate::EffectClass). [`Instruction`]s that carry deferred work (refer to the
    /// [Deferred Work](crate::Effects#deferred-work) section of the [`Effects`](crate::Effects) documentation for more
    /// information) are kept alive the same way, including in ordinary primal-only programs, so that simplification
    /// never discharges a selected transformation obligation. A reference allocation that nothing accesses has no such
    /// consequence and is removed like pure work when none of its outputs is used, together with its dead alias
    /// family.
    ///
    /// The [`Instruction`]s that remain keep their program order, as in [`Self::into_pruned`], so simplification never
    /// moves an instruction across another one. The validity of an instruction can depend on its position even when
    /// it has no observable consequence of its own (e.g., one that takes a reference must precede the instruction that
    /// consumes the allocation of that reference, whether or not it declares an access, and an allocation starts a
    /// lifetime where it stands). The [`Atom`]s are numbered in that order, with the inputs first, then each constant
    /// where it is first used and each instruction output where it is defined. Simplifying a program that is already
    /// numbered that way and has no dead work changes nothing.
    ///
    /// A constant that nothing uses is removed, unless its type defines a [`TypeIdentity`](crate::TypeIdentity) that
    /// the type of a constant that remains refers to (e.g., a captured dimension that is the extent of a captured
    /// array). Such constants are kept after the other [`Atom`]s of their region, in their existing order. Refer to
    /// [`ConstantTypeDependencies::mark_live`](super::regions::ConstantTypeDependencies::mark_live) for more
    /// information.
    ///
    /// Live [`Atom`]s, [`Instruction`]s, and parameter structures move into the returned [`Program`], and regions that
    /// simplification leaves unchanged keep their sealed contents. Clone this [`Program`] first to keep the original.
    /// Clones share their sealed regions, so only the regions that simplification changes are copied.
    pub fn into_simplified(self) -> Result<Self, ProgramError> {
        let expected_input_count = self.input_structure.parameter_count();
        check_count!("input", self.input_ids(), expected_input_count, ProgramError);

        let expected_output_count = self.output_structure.parameter_count();
        check_count!("output", self.output_ids(), expected_output_count, ProgramError);

        if self.simplification_is_identity() {
            return Ok(self);
        }

        let identity_bodies = (0..self.regions.len())
            .map(|index| self.regions.simplification_is_identity(RegionId::new(index)).unwrap())
            .collect::<Vec<_>>();

        // Simplify every region independently, moving its live atoms and instructions into the rebuilt region. A
        // region's inputs and outputs are its boundary contract and always survive, so per-region dead-code elimination
        // only removes internal dead work. Retained instructions keep their attached-region references, and regions
        // that lose their last reference are dropped afterward by compaction, which also rewrites the surviving
        // references.
        let mut live_instructions = self
            .regions
            .iter()
            .enumerate()
            .map(|(region_index, region)| {
                if identity_bodies[region_index] {
                    return (Vec::new(), Vec::new());
                }

                // Walk backward from the region outputs and the inputs of instructions retained when unused.
                let region_id = RegionId::new(region_index);
                let instruction_by_output = region.instruction_by_output();
                let mut needed_atoms = vec![false; region.atoms().len()];
                let mut live_instructions = vec![false; region.instructions().len()];
                let mut pending_atoms = region.output_ids().to_vec();
                for (instruction_index, instruction) in region.instructions().iter().enumerate() {
                    let instruction_id = InstructionId::new(region_id, instruction_index);
                    if self.instruction_effects(instruction_id).unwrap().is_retained_when_unused() {
                        live_instructions[instruction_index] = true;
                        pending_atoms.extend_from_slice(instruction.inputs());
                    }
                }

                while let Some(atom) = pending_atoms.pop() {
                    needed_atoms[atom.index()] = true;
                    let Some(instruction_index) = instruction_by_output.get(atom.index()).copied().flatten() else {
                        continue;
                    };
                    if !std::mem::replace(&mut live_instructions[instruction_index], true) {
                        pending_atoms.extend_from_slice(region.instructions()[instruction_index].inputs());
                    }
                }

                // Constants that the constants that remain need only for their types are moved after the others,
                // in atom order, so that simplifying the result again numbers them in the same way. The inputs of
                // the region all remain, so they satisfy whatever depends on them.
                for input in region.input_ids() {
                    needed_atoms[input.index()] = true;
                }

                let dependencies = self.regions.constant_type_dependencies(region_id).unwrap();
                let identity_constants =
                    dependencies.mark_live(needed_atoms.as_mut_slice(), |_, providers| Some(providers[0]));
                let live_instructions = live_instructions
                    .into_iter()
                    .enumerate()
                    .filter_map(|(instruction_index, live)| live.then_some(instruction_index))
                    .collect();

                (live_instructions, identity_constants)
            })
            .collect::<Vec<_>>();
        let callees = self.regions.callee_entries().map(|(id, callee)| (id, callee.clone())).collect::<Vec<_>>();

        let Self { regions, input_structure, output_structure, entry, .. } = self;
        let (regions, entry, preserved, region_ids) =
            regions.try_rebuild_regions(&identity_bodies, entry, |region_id, region| {
                // Simplification leaves the contents of this region unchanged, so it is rebuilt only because one of
                // its descendants changed. It keeps its atoms and instructions exactly as they are, and only the
                // metadata that depends on its descendants is derived again.
                if identity_bodies[region_id.index()] {
                    let Region { atoms, input_ids, output_ids, instructions, .. } = region;
                    return Ok((Region::new(atoms, input_ids, output_ids, instructions), None));
                }

                let (live_instructions, identity_constants) = std::mem::take(&mut live_instructions[region_id.index()]);
                let shape = RegionSimplificationShape::of(&region);
                let Region { atoms, input_ids, output_ids, instructions, transform_cache } = region;
                let mut atoms = atoms.into_iter().map(Some).collect::<Vec<_>>();
                let mut instructions = instructions.into_iter().map(Some).collect::<Vec<_>>();
                let mut new_atoms = Vec::with_capacity(atoms.len());
                let mut new_input_ids = Vec::with_capacity(input_ids.len());
                let mut new_instructions = Vec::with_capacity(instructions.len());
                let mut atom_id_mapping = vec![None; atoms.len()];
                for input_id in input_ids {
                    let input = atoms
                        .get_mut(input_id.index())
                        .ok_or(ProgramError::UnboundAtomId { id: input_id })?
                        .take()
                        .ok_or_else(|| {
                            ProgramError::MalformedProgram("program input atom was already moved".to_string())
                        })?;
                    let Atom::Variable(input_type) = input else {
                        return Err(ProgramError::MalformedProgram(
                            "program input atom was not a variable".to_string(),
                        ));
                    };
                    let new_input = AtomId::new(new_atoms.len());
                    new_atoms.push(Atom::Variable(input_type));
                    new_input_ids.push(new_input);
                    atom_id_mapping[input_id.index()] = Some(new_input);
                }

                // Move the live instructions in program order, so that simplification removes instructions and never
                // reorders the ones that it keeps. The validity of an instruction can depend on its position (e.g., one
                // that takes a reference must precede the instruction that consumes the allocation of that reference,
                // whether or not it declares an access). Each constant is moved where it is first used.
                for instruction_index in live_instructions {
                    move_instruction_to_program(
                        &mut atom_id_mapping,
                        instruction_index,
                        atoms.as_mut_slice(),
                        instructions.as_mut_slice(),
                        &mut new_atoms,
                        &mut new_instructions,
                    )?;
                }

                let output_ids = output_ids
                    .into_iter()
                    .map(|output| {
                        move_operand_to_program(&mut atom_id_mapping, output, atoms.as_mut_slice(), &mut new_atoms)
                    })
                    .collect::<Result<Vec<_>, _>>()?;

                for constant in identity_constants {
                    move_operand_to_program(&mut atom_id_mapping, constant, atoms.as_mut_slice(), &mut new_atoms)?;
                }

                let rebuilt = Region::new(new_atoms, new_input_ids, output_ids, new_instructions);
                let source_cache = shape.is_identity_rebuild(&atom_id_mapping, &rebuilt).then_some(transform_cache);
                Ok((rebuilt, source_cache))
            })?;

        let program = Self::from_sealed_regions(input_structure, output_structure, regions, entry)?;
        Ok(program.with_preserved_callees(callees, &preserved, &region_ids))
    }

    /// Consumes this [`Program`] and returns it with the unused boundaries of its region-carrying [`Instruction`]s
    /// pruned, which extends dead code elimination into the regions of those instructions like JAX's
    /// [`dce_jaxpr`](https://github.com/jax-ml/jax/blob/main/jax/_src/interpreters/partial_eval.py).
    ///
    /// Starting from the entry region, whose boundary is the signature of the program and is kept, the pass determines
    /// in reverse program order which values each region uses and asks each region-carrying instruction to prune its
    /// boundary given its used outputs (i.e., [`Operation::prune_boundary`]). The instruction inputs and outputs that
    /// the resulting [`OperationBoundaryPruning`] drops are removed, and the instruction attaches pruned copies of its
    /// regions, which the pass prunes in turn. Regions are never pruned in place, because other instructions may attach
    /// them with different uses, but instructions whose regions and kept boundaries agree share one pruned copy.
    ///
    /// Instructions that nothing uses are removed as in [`Self::into_simplified`], including in the pruned regions,
    /// while instructions with effects that remain observable when unused or that carry deferred work are kept. So are
    /// the region inputs and constants that the types of the remaining constants depend on. When no instruction prunes
    /// its boundary, this returns the program unchanged, retaining its transform caches. Otherwise, the rebuilt regions
    /// start over with no derived transforms.
    ///
    /// Pruning is separate from [`Self::into_simplified`] because it changes the interfaces of region-carrying
    /// instructions and unshares their regions, which most transforms rely on staying as traced (e.g., a shared callee
    /// that is linearized once for every program that calls it). Consumers opt in where unused work matters, such as
    /// the placement of residuals by [`with_residual_policy`](crate::PartitionedProgram::with_residual_policy).
    ///
    /// # Errors
    ///
    /// Returns [`ProgramError::MalformedProgram`] when a [`OperationBoundaryPruning`] has the wrong shape, drops a
    /// used output or a live region input, or produces an instruction whose inferred output types differ from its kept
    /// output types.
    pub fn into_pruned(self) -> Result<Self, ProgramError>
    where
        O: Clone,
    {
        let entry = self.entry_region_ref();
        let kept_inputs = vec![true; entry.input_ids().len()];
        let kept_outputs = vec![true; entry.output_ids().len()];
        let mut pruner = BoundaryPruner::new(&self.regions);
        if !pruner.has_boundary_pruning(self.entry)? {
            return Ok(self);
        }
        let entry = pruner.emit_pruned_region(self.entry, &kept_inputs, &kept_outputs)?;
        let BoundaryPruner { regions, pruned_instructions, .. } = pruner;
        if pruned_instructions.is_empty() {
            return Ok(self);
        }
        let program = Self::new(self.input_structure.clone(), self.output_structure.clone(), regions, entry)?;

        // Sealing validates the atoms and attached regions of the rebuilt instructions but not their types,
        // so every pruned instruction is validated against the types of its kept outputs here.
        for id in pruned_instructions {
            let region = program.region_ref(id.region())?;
            let instruction = &region.instructions()[id.index()];
            let atom_type = |atom: &AtomId| region.atoms()[atom.index()].r#type().into_owned();
            let input_types = instruction.inputs().iter().map(atom_type).collect::<Vec<_>>();
            let output_types = instruction.outputs().iter().map(atom_type).collect::<Vec<_>>();
            let region_interfaces = instruction
                .regions()
                .iter()
                .map(|region| Ok(program.region_ref(*region)?.interface().clone()))
                .collect::<Result<Vec<_>, ProgramError>>()?;
            if instruction.operation().infer_output_types(&input_types, &region_interfaces)? != output_types {
                return Err(ProgramError::MalformedProgram(format!(
                    "pruning the boundary of operation `{}` changes the types of its kept outputs",
                    instruction.operation().name(),
                )));
            }
        }

        Ok(program)
    }

    /// Consumes this [`Program`] and rebuilds it as a flat subprogram over a chosen input/output boundary. The rebuilt
    /// program keeps only the [`Instruction`]s reachable from `outputs`, from the provided `keep_alive` atoms, or from
    /// observable effects or deferred work (refer to [`Self::into_simplified`]), in their program order, and lifts
    /// embedded constants directly into the result. Entries of `inputs` that are not reachable from any requested
    /// output, keep-alive atom, or retained instruction are dropped. The returned index vector lists, in order, the
    /// positions of `inputs` that remain live and become the public inputs of the rebuilt program, so that callers can
    /// map rebuilt inputs back to the original boundary.
    ///
    /// The types of the retained constants are the one exception. Such a type can refer to a
    /// [`TypeIdentity`](crate::TypeIdentity) that another constant defines or that inputs of this program establish,
    /// and the rebuilt program must establish it too. A retained input whose type mentions the identity does that.
    /// So does the constant that defines it, which is retained when no retained input mentions the identity. When
    /// neither applies, one of the entries of `inputs` that are inputs of this program and establish the identity is
    /// kept. An entry that is the only one to establish some such identity is kept first, and each identity that is
    /// still not established then takes the first entry of `inputs` that establishes it. The choice does not depend on
    /// the order of the constants, and it is not always the smallest possible set of inputs. An entry of `inputs` that
    /// an [`Instruction`] produces is never kept for its type alone, because keeping it can change which constants and
    /// instructions remain. List it in `keep_alive` to have it establish the identities that its type mentions.
    ///
    /// Each [`Atom::Variable`] reachable from an output or keep-alive atom must either appear in `inputs` or be
    /// produced by an [`Instruction`] of this program. Reaching any other source variable (e.g., an original program
    /// input that was not selected) is reported as a [`ProgramError::MalformedProgram`]. So is a retained constant
    /// whose type refers to a [`TypeIdentity`](crate::TypeIdentity) that nothing establishes under the rules above.
    /// When several such identities are missing, the error names the first one in the original input signature. Every
    /// entry of `inputs` must be an [`Atom::Variable`] and must appear at most once. [`Atom::Constant`]s are rebuilt
    /// automatically and need not be listed.
    ///
    /// An entry of `inputs` that an [`Instruction`] of this program produces cuts the program there. The rebuilt
    /// program takes that atom as an input, and the instruction is removed when nothing else retains it. The selection
    /// is rejected with a [`ProgramError::MalformedProgram`] when something uses the selected atom and its instruction
    /// remains (i.e., it has observable effects or deferred work, or another of its outputs is needed), because the
    /// atom would then have two definitions. For the same reason, sealing rejects a rebuilt program in which a selected
    /// input establishes a [`TypeIdentity`](crate::TypeIdentity) that a retained instruction or constant also defines.
    ///
    /// This is the graph-projection primitive used by transforms that carve a subgraph out of an already-traced program
    /// over a known input boundary, such as separating a primal residual computation from a transposed cotangent
    /// application during shard-map transpose factorization. Live [`Atom`]s and [`Instruction`]s move into the returned
    /// program, and the nested regions of retained instructions keep their sealed contents. Clone this [`Program`]
    /// first to keep the original. Clones share their sealed regions, so only the entry region is copied.
    ///
    /// # Parameters
    ///
    ///   - `inputs`: [`AtomId`]s of the atoms eligible to become the rebuilt program's public inputs, in input order.
    ///   - `outputs`: [`AtomId`]s of the atoms to expose as the rebuilt program's outputs, in output order.
    ///   - `keep_alive`: [`AtomId`]s of atoms that must survive even if they are unreachable from `outputs`.
    pub fn into_filtered(
        self,
        inputs: &[AtomId],
        outputs: &[AtomId],
        keep_alive: &[AtomId],
    ) -> Result<(Program<V, O, Vec<V>, Vec<V>>, Vec<usize>), ProgramError> {
        let ProgramLivenessAnalysis { input_liveness, mut live_instruction_indices, identity_constants } =
            self.analyze_liveness(inputs, outputs, keep_alive)?;
        let entry = self.entry;
        let callees = self.regions.callee_entries().map(|(id, callee)| (id, callee.clone())).collect::<Vec<_>>();
        let mut identity_bodies = vec![true; self.regions.len()];
        identity_bodies[entry.index()] = false;
        let mut live_input_indices = Vec::new();
        let (regions, entry, preserved, region_ids) =
            self.regions.try_rebuild_regions(&identity_bodies, entry, |region_id, region| {
                debug_assert_eq!(region_id, entry);
                let live_instruction_indices = std::mem::take(&mut live_instruction_indices);
                let Region { atoms, instructions, .. } = region;
                let mut atoms = atoms.into_iter().map(Some).collect::<Vec<_>>();
                let mut instructions = instructions.into_iter().map(Some).collect::<Vec<_>>();
                let mut new_atoms = Vec::with_capacity(atoms.len());
                let mut new_instructions = Vec::with_capacity(instructions.len());
                let mut new_input_ids = Vec::new();
                let mut atom_id_mapping = vec![None; atoms.len()];

                for (position, id) in inputs.iter().copied().enumerate() {
                    if !input_liveness[position] {
                        continue;
                    }
                    let input =
                        atoms.get_mut(id.index()).ok_or(ProgramError::UnboundAtomId { id })?.take().ok_or_else(
                            || ProgramError::MalformedProgram(format!("filter input atom {id} was already moved")),
                        )?;
                    let Atom::Variable(input_type) = input else {
                        return Err(ProgramError::MalformedProgram(format!(
                            "filter input atom {id} is not a variable"
                        )));
                    };
                    let new_input = AtomId::new(new_atoms.len());
                    new_atoms.push(Atom::Variable(input_type));
                    new_input_ids.push(new_input);
                    atom_id_mapping[id.index()] = Some(new_input);
                    live_input_indices.push(position);
                }

                // Move the live instructions in program order, as `Self::into_simplified` does. That moves every
                // producer that the atoms to keep alive and the outputs need, so the moves below only add constants.
                for instruction_index in live_instruction_indices {
                    move_instruction_to_program(
                        &mut atom_id_mapping,
                        instruction_index,
                        atoms.as_mut_slice(),
                        instructions.as_mut_slice(),
                        &mut new_atoms,
                        &mut new_instructions,
                    )?;
                }

                for root in keep_alive.iter().copied() {
                    move_operand_to_program(&mut atom_id_mapping, root, atoms.as_mut_slice(), &mut new_atoms)?;
                }

                let output_ids = outputs
                    .iter()
                    .copied()
                    .map(|id| move_operand_to_program(&mut atom_id_mapping, id, atoms.as_mut_slice(), &mut new_atoms))
                    .collect::<Result<Vec<_>, _>>()?;

                for constant in identity_constants.iter().copied() {
                    move_operand_to_program(&mut atom_id_mapping, constant, atoms.as_mut_slice(), &mut new_atoms)?;
                }

                Ok((Region::new(new_atoms, new_input_ids, output_ids, new_instructions), None))
            })?;
        let program = Program::<V, O, Vec<V>, Vec<V>>::from_sealed_regions(
            vec![Placeholder; live_input_indices.len()],
            vec![Placeholder; outputs.len()],
            regions,
            entry,
        )?;
        Ok((program.with_preserved_callees(callees, &preserved, &region_ids), live_input_indices))
    }

    /// Returns the flat subprogram of this [`Program`] whose inputs and outputs are selected by the positions in
    /// `input_order` and `output_order`, in those orders. Input positions must be unique; output positions may repeat.
    /// Every selected input is kept, even when unused by the selected outputs, so callers can preserve invariant state
    /// slots. Unselected inputs may be omitted only when the retained computation does not need them.
    ///
    /// This is [`Self::into_filtered`] over public boundary positions rather than [`AtomId`]s. Instructions that no
    /// selected output needs are removed unless they have observable effects or deferred work. Refer to
    /// [`Self::into_filtered`] for the graph-projection contract.
    ///
    /// # Parameters
    ///
    ///   - `input_order`: Positions in the original input boundary to retain, in the resulting input order.
    ///   - `output_order`: Positions in the original output boundary to expose, in the resulting output order.
    ///
    /// # Errors
    ///
    /// Returns [`ProgramError::InvalidArgument`] when a position is out of range, or [`ProgramError::MalformedProgram`]
    /// when an input position is repeated or a selected output or retained instruction needs an omitted input.
    pub fn with_boundary(
        self,
        input_order: &[usize],
        output_order: &[usize],
    ) -> Result<Program<V, O, Vec<V>, Vec<V>>, ProgramError> {
        for (role, order, count) in
            [("input", input_order, self.input_count()), ("output", output_order, self.output_count())]
        {
            if let Some(index) = order.iter().find(|&&index| index >= count) {
                return Err(ProgramError::InvalidArgument {
                    message: format!("{role} index {index} is out of range for a program with {count} {role}s"),
                });
            }
        }
        let inputs = input_order.iter().map(|&index| self.input_ids()[index]).collect::<Vec<_>>();
        let outputs = output_order.iter().map(|&index| self.output_ids()[index]).collect::<Vec<_>>();
        Ok(self.into_filtered(&inputs, &outputs, &inputs)?.0)
    }

    /// Returns the flat subprogram of this [`Program`] that keeps every input and exposes the output positions in
    /// `outputs`, in that order. This is [`Self::with_boundary`] with the complete input boundary, for example when
    /// restricting a derived program to its live tangent outputs. Inputs remain even when the selected outputs do not
    /// use them; instructions that contribute to no selected output are removed unless they have observable effects or
    /// deferred work. Selecting every output in order returns this program unchanged as a flat program, retaining its
    /// entry-region transform caches.
    ///
    /// # Errors
    ///
    /// Returns [`ProgramError::InvalidArgument`] when a position in `outputs` is out of range.
    pub fn with_outputs(self, outputs: &[usize]) -> Result<Program<V, O, Vec<V>, Vec<V>>, ProgramError> {
        if outputs.iter().copied().eq(0..self.output_count()) {
            return Ok(self.into_flat_program());
        }
        let input_order = (0..self.input_count()).collect::<Vec<_>>();
        self.with_boundary(&input_order, outputs)
    }

    /// Renders this [`Program`] with the provided indentation level that is useful for situations where [`Program`]s
    /// are nested within other programs like with control flow [`Operation`]s. [`Instruction`]s with attached
    /// [`Region`]s render a bracketed region section after their inputs, pairing each region with its declared
    /// name from [`Operation::region_slots`] (falling back to the region index for undeclared regions). A region
    /// referenced exactly once renders nested beneath its referencing instruction, while a region referenced multiple
    /// times renders its body exactly once (at its first reference, labeled with its [`RegionId`]), and every later
    /// reference renders as that identifier alone. [`RegionId`]s are arena indices and therefore deterministic
    /// [`Program`]-local names.
    ///
    /// A [`Region`] body renders as a sequence of statements between its `lambda` header and its `in (...)` output
    /// list, where the first statement carries the `let` keyword and every later one is aligned beneath it. A statement
    /// is either a binding of the form `%0:f64 = operation ...inputs`, a constant binding of the form `%0:f64 = const
    /// 1.0`, or, for an [`Instruction`] that binds no output atom (e.g., an effectful assertion), the empty binding
    /// `() = operation ...inputs`. Constant payloads render through their [`Display`] implementation, whose [`Value`]
    /// contract requires a deterministic and semantically complete representation. Zero-output instructions render in
    /// [`Instruction`] order relative to the instructions that do bind atoms, so programs whose only difference is the
    /// presence or ordering of such instructions render differently.
    pub fn render(
        &self,
        formatter: &mut std::fmt::Formatter<'_>,
        indentation: usize,
        mode: ProgramRenderingMode,
    ) -> std::fmt::Result {
        /// Renders one [`Instruction`] as a single statement of the enclosing region's `let` block, recursively
        /// rendering its attached regions according to `reference_counts` and `rendered`. An instruction that binds
        /// no output atom renders with an empty `()` binding. `statement_count` is the number of statements already
        /// rendered in this block and selects the `let` keyword for the first one. Optional provenance and effect
        /// annotations follow the complete statement, after the final closing bracket for multiline instructions.
        #[allow(clippy::too_many_arguments)]
        fn render_instruction<V: Value, O: Operation<Type = V::Type>>(
            regions: &RegionArena<V, O>,
            id: InstructionId,
            formatter: &mut std::fmt::Formatter<'_>,
            indentation: usize,
            statement_count: usize,
            reference_counts: &[usize],
            rendered: &mut [bool],
            mode: ProgramRenderingMode,
        ) -> std::fmt::Result {
            let region = RegionRef::new(regions, id.region()).unwrap();
            let atoms = region.atoms();
            let instruction = &region.instructions()[id.index()];
            let line_indentation = if statement_count == 0 { indentation } else { indentation + 4 };
            write!(formatter, "{:indentation$}", "")?;
            write!(formatter, "{} ", if statement_count == 0 { "let" } else { "   " })?;
            if instruction.outputs.is_empty() {
                write!(formatter, "()")?;
            } else {
                instruction.outputs.iter().enumerate().try_for_each(|(index, output)| {
                    if index > 0 {
                        write!(formatter, ", {output}:{}", atoms[output.index()].r#type())
                    } else {
                        write!(formatter, "{output}:{}", atoms[output.index()].r#type())
                    }
                })?;
            }
            write!(formatter, " = ")?;
            instruction.operation.render(formatter, line_indentation)?;
            instruction.inputs.iter().try_for_each(|input| write!(formatter, " {input}"))?;
            if !instruction.regions.is_empty() {
                let slots = instruction.operation.region_slots();
                write!(formatter, " [")?;
                for (slot, attached) in instruction.regions.iter().copied().enumerate() {
                    writeln!(formatter)?;
                    write!(formatter, "{:width$}", "", width = line_indentation + 4)?;
                    match slots.get(slot) {
                        Some(slot) => write!(formatter, "{}=", slot.name)?,
                        None => write!(formatter, "{slot}=")?,
                    }
                    let is_shared = reference_counts[attached.index()] > 1;
                    if is_shared && rendered[attached.index()] {
                        write!(formatter, "{attached},")?;
                        continue;
                    }
                    rendered[attached.index()] = true;
                    if is_shared {
                        write!(formatter, "{attached}=")?;
                    }
                    writeln!(formatter, "{{")?;
                    render_region(
                        regions,
                        attached,
                        formatter,
                        line_indentation + 8,
                        reference_counts,
                        rendered,
                        mode,
                    )?;
                    writeln!(formatter)?;
                    write!(formatter, "{:width$}", "", width = line_indentation + 4)?;
                    write!(formatter, "}},")?;
                }
                writeln!(formatter)?;
                write!(formatter, "{:width$}", "", width = line_indentation)?;
                write!(formatter, "]")?;
            }

            if matches!(mode, ProgramRenderingMode::WithEffects | ProgramRenderingMode::WithEffectsAndProvenance) {
                let effects = region.instruction_effects(id.index()).unwrap().classes();
                if !effects.is_empty() {
                    write!(formatter, " ; effects=[")?;
                    for (index, effect) in effects.into_iter().enumerate() {
                        if index > 0 {
                            write!(formatter, ", ")?;
                        }
                        write!(formatter, "{effect}")?;
                    }
                    write!(formatter, "]")?;
                }
            }

            if matches!(mode, ProgramRenderingMode::WithProvenance | ProgramRenderingMode::WithEffectsAndProvenance)
                && !instruction.provenance.is_unknown()
            {
                write!(formatter, " ; provenance={}", instruction.provenance)?;
            }

            writeln!(formatter)
        }

        /// Renders one [`Region`] as a `lambda ... in (...)` block, recursively rendering the regions attached to its
        /// instructions according to `reference_counts` and `rendered`.
        fn render_region<V: Value, O: Operation<Type = V::Type>>(
            regions: &RegionArena<V, O>,
            id: RegionId,
            formatter: &mut std::fmt::Formatter<'_>,
            indentation: usize,
            reference_counts: &[usize],
            rendered: &mut [bool],
            mode: ProgramRenderingMode,
        ) -> std::fmt::Result {
            let region = &regions[id.index()];
            write!(formatter, "{:indentation$}", "")?;
            write!(formatter, "lambda ")?;
            region.input_ids.iter().enumerate().try_for_each(|(index, input_id)| {
                if index > 0 {
                    write!(formatter, ", {input_id}:{}", region.atoms[input_id.index()].r#type())
                } else {
                    write!(formatter, "{input_id}:{}", region.atoms[input_id.index()].r#type())
                }
            })?;
            writeln!(formatter, " .")?;
            let mut instructions_by_first_output = vec![None; region.atoms.len()];
            for (index, instruction) in region.instructions.iter().enumerate() {
                if let Some(output_id) = instruction.outputs.first() {
                    instructions_by_first_output[output_id.index()] = Some(index);
                }
            }
            let mut statement_count = 0usize;
            let mut is_input = vec![false; region.atoms.len()];
            for input_id in region.input_ids.iter().copied() {
                is_input[input_id.index()] = true;
            }

            // The atom walk drives rendering because bindings are named by their atoms, but an instruction that binds
            // no output atom is invisible to it. Such instructions are flushed in instruction order just before the
            // next instruction the walk reaches, and the remainder is flushed after the walk, so the rendered statement
            // sequence always reflects the region's instruction order.
            let mut next_instruction_index = 0usize;
            for (atom_id, atom) in region.atoms.iter().enumerate() {
                match atom {
                    Atom::Constant(value) => {
                        write!(formatter, "{:indentation$}", "")?;
                        writeln!(
                            formatter,
                            "{} {}:{} = const {}",
                            if statement_count == 0 { "let" } else { "   " },
                            AtomId::new(atom_id),
                            region.atoms[atom_id].r#type(),
                            value,
                        )?;
                        statement_count += 1;
                    }
                    Atom::Variable(_) if is_input[atom_id] => {}
                    Atom::Variable(_) => {
                        if let Some(instruction_index) = instructions_by_first_output[atom_id] {
                            for pending_index in next_instruction_index..instruction_index {
                                let pending = &region.instructions[pending_index];
                                if pending.outputs.is_empty() {
                                    render_instruction(
                                        regions,
                                        InstructionId::new(id, pending_index),
                                        formatter,
                                        indentation,
                                        statement_count,
                                        reference_counts,
                                        rendered,
                                        mode,
                                    )?;
                                    statement_count += 1;
                                }
                            }
                            next_instruction_index = next_instruction_index.max(instruction_index + 1);
                            render_instruction(
                                regions,
                                InstructionId::new(id, instruction_index),
                                formatter,
                                indentation,
                                statement_count,
                                reference_counts,
                                rendered,
                                mode,
                            )?;
                            statement_count += 1;
                        };
                    }
                }
            }
            for (index, pending) in region.instructions.iter().enumerate().skip(next_instruction_index) {
                if pending.outputs.is_empty() {
                    render_instruction(
                        regions,
                        InstructionId::new(id, index),
                        formatter,
                        indentation,
                        statement_count,
                        reference_counts,
                        rendered,
                        mode,
                    )?;
                    statement_count += 1;
                }
            }
            write!(formatter, "{:indentation$}", "")?;
            write!(formatter, "in (")?;
            region.output_ids.iter().enumerate().try_for_each(|(index, output)| {
                if index > 0 { write!(formatter, ", {output}") } else { write!(formatter, "{output}") }
            })?;
            write!(formatter, ")")
        }

        let mut reference_counts = vec![0usize; self.regions.len()];
        for region in self.regions.iter() {
            for instruction in &region.instructions {
                for attached in instruction.regions().iter().copied() {
                    reference_counts[attached.index()] += 1;
                }
            }
        }

        let mut rendered = vec![false; self.regions.len()];
        render_region(
            &self.regions,
            self.entry,
            formatter,
            indentation,
            reference_counts.as_slice(),
            rendered.as_mut_slice(),
            mode,
        )
    }

    /// Returns the input and output counts of each [`Region`] that `instruction`, an instruction
    /// of this [`Program`], attaches, in [`Instruction::regions`] order. These are the region boundaries that
    /// a [`RegionDataFlowBoundary`](crate::RegionDataFlowBoundary) of the instruction requires when querying the
    /// [`RegionDataFlow`](crate::RegionDataFlow) of its operation. They are read from the attached regions themselves,
    /// without pruning the regions or changing their order. [`RegionId`]s are positions in the region arena of this
    /// program, so the regions of an instruction of another program may resolve to unrelated regions of this one.
    ///
    /// # Errors
    ///
    /// Returns [`ProgramError::MalformedProgram`] when an attached [`RegionId`] is out of range for this [`Program`].
    pub(crate) fn region_data_flow_boundaries(
        &self,
        instruction: &Instruction<O>,
    ) -> Result<Vec<RegionDataFlowRegionBoundary>, ProgramError> {
        instruction
            .regions()
            .iter()
            .map(|&region| {
                let region = self.region_ref(region)?;
                Ok(RegionDataFlowRegionBoundary {
                    input_count: region.input_ids().len(),
                    output_count: region.output_ids().len(),
                })
            })
            .collect()
    }

    /// Analyzes entry-region liveness for a filtered program boundary. `inputs` must be a deduplicated collection of
    /// [`Atom::Variable`]s. Reverse reachability begins at `outputs`, the provided `keep_alive` atoms, and every
    /// instruction with observable effects or deferred work, including instructions without outputs. Reaching a
    /// variable that is neither listed in `inputs` nor produced by an [`Instruction`] is reported as a
    /// [`ProgramError::MalformedProgram`].
    fn analyze_liveness(
        &self,
        inputs: &[AtomId],
        outputs: &[AtomId],
        keep_alive: &[AtomId],
    ) -> Result<ProgramLivenessAnalysis, ProgramError> {
        let mut input_position = vec![None; self.atoms().len()];
        for (position, id) in inputs.iter().copied().enumerate() {
            let atom = self.atoms().get(id.index()).ok_or(ProgramError::UnboundAtomId { id })?;
            if !atom.is_variable() {
                return Err(ProgramError::MalformedProgram(format!("filter input atom {id} is not a variable")));
            }
            let slot = &mut input_position[id.index()];
            if slot.is_some() {
                return Err(ProgramError::MalformedProgram(format!(
                    "filter input atom {id} was provided more than once",
                )));
            }
            *slot = Some(position);
        }

        // An instruction that is retained when unused is live whether or not anything uses its outputs, even when
        // they are selected inputs, so its inputs are roots.
        let instruction_by_output = self.instruction_by_output();
        let mut live_instructions = vec![false; self.instructions().len()];
        let mut effect_roots = Vec::new();
        for (instruction_index, instruction) in self.instructions().iter().enumerate() {
            let instruction_id = InstructionId::new(self.entry, instruction_index);
            if self.instruction_effects(instruction_id)?.is_retained_when_unused() {
                live_instructions[instruction_index] = true;
                effect_roots.extend_from_slice(instruction.inputs());
            }
        }

        let mut needed = vec![false; self.atoms().len()];
        let mut input_liveness = vec![false; inputs.len()];
        let mut stack = Vec::new();
        for output in outputs.iter().chain(keep_alive).chain(effect_roots.iter()).copied() {
            if output.index() >= self.atoms().len() {
                return Err(ProgramError::UnboundAtomId { id: output });
            }
            if !needed[output.index()] {
                needed[output.index()] = true;
                stack.push(output);
            }
        }

        // A selected input replaces its atom for everything that uses it, so the walk stops there and never reaches
        // the instruction that produces that atom, if any.
        while let Some(atom_id) = stack.pop() {
            if let Some(position) = input_position[atom_id.index()] {
                input_liveness[position] = true;
                continue;
            }

            match &self.atoms()[atom_id.index()] {
                Atom::Constant(_) => {}
                Atom::Variable(_) => {
                    let instruction_index =
                        instruction_by_output.get(atom_id.index()).copied().flatten().ok_or_else(|| {
                            ProgramError::MalformedProgram(format!(
                                "filter atom {atom_id} is not a selected input and has no producer",
                            ))
                        })?;

                    // The inputs of an instruction that is already live were visited when it became live.
                    if !std::mem::replace(&mut live_instructions[instruction_index], true) {
                        for input in self.instructions()[instruction_index].inputs.iter().copied() {
                            if !needed[input.index()] {
                                needed[input.index()] = true;
                                stack.push(input);
                            }
                        }
                    }
                }
            }
        }

        // The type of a constant can refer to an identity that another constant defines or that inputs of this
        // program establish (e.g., a constant whose extent is a dimension that an input provides). Nothing needs to
        // read the value of that constant or input, so the walk above can miss it. The dependencies that were recorded
        // when this program was sealed name the atoms that establish each such identity, and a live one of them
        // satisfies the dependency. So does a selected instruction result that is used and whose type mentions the
        // identity. A constant that defines that identity is then not retained, because an identity has one
        // definition, and neither is whatever only the type of that constant refers to.
        let dependencies = self.regions.constant_type_dependencies(self.entry).unwrap();
        let mut result_identities = None;
        let mut unestablished = Vec::new();
        let identity_constants = dependencies.mark_live(needed.as_mut_slice(), |identity, providers| {
            let result_identities = result_identities.get_or_insert_with(|| {
                let mut identities = Vec::new();
                for (input, _) in inputs.iter().zip(&input_liveness).filter(|(_, live)| **live) {
                    if instruction_by_output[input.index()].is_some() {
                        let r#type = self.atoms()[input.index()].r#type();
                        for (_, identity) in r#type.identities() {
                            if !identities.contains(identity) {
                                identities.push(identity.clone());
                            }
                        }
                    }
                }
                identities
            });

            if result_identities.contains(identity) {
                None
            } else if self.atoms()[providers[0].index()].as_constant().is_some() {
                Some(providers[0])
            } else {
                unestablished.push((identity, providers));
                None
            }
        });

        // What remains are identities that only inputs of this program establish, none of which is used. Keeping
        // one of those inputs cannot affect anything else, because the identities that its type mentions have no
        // other definition. An input that is the only selected one to establish an identity is kept first, and each
        // identity that is still not established then takes the first selected input that establishes it. Neither
        // step depends on the order of the constants. An instruction result is never kept for its type alone,
        // because keeping it can change which constants and instructions remain.
        let mut alternatives = Vec::new();
        let mut missing = Vec::new();
        for (identity, providers) in unestablished {
            let mut positions = providers.iter().filter_map(|provider| input_position[provider.index()]);
            match positions.clone().min() {
                Some(first) if positions.nth(1).is_none() => input_liveness[first] = true,
                Some(first) => alternatives.push((first, providers)),
                None => missing.push((providers[0], identity)),
            }
        }

        // The identity that is reported is the first one that the type of the earliest formal input mentions, so that
        // the error does not depend on the order of the constants or of the atom table.
        if let Some(&input) =
            self.input_ids().iter().find(|&&input| missing.iter().any(|&(candidate, _)| candidate == input))
        {
            let r#type = self.atoms()[input.index()].r#type();
            let is_missing = |identity| missing.contains(&(input, identity));
            let identity = r#type.identities().map(|(_, identity)| identity).find(|identity| is_missing(*identity));
            return Err(ProgramError::MalformedProgram(format!(
                "a retained constant refers to type identity {}, which neither a used input nor a selected input of \
                 this program establishes",
                identity.unwrap(),
            )));
        }

        alternatives.sort_unstable_by_key(|(first, _)| *first);
        for (first, providers) in alternatives {
            let is_established = providers
                .iter()
                .any(|provider| input_position[provider.index()].is_some_and(|position| input_liveness[position]));
            if !is_established {
                input_liveness[first] = true;
            }
        }

        // A selected input that something uses takes the place of the definition of its atom, so the instruction
        // that produces that atom cannot remain.
        for (input, _) in inputs.iter().zip(&input_liveness).filter(|(_, live)| **live) {
            if instruction_by_output[input.index()]
                .is_some_and(|instruction_index| live_instructions[instruction_index])
            {
                return Err(ProgramError::MalformedProgram(format!(
                    "filter input atom {input} is produced by an instruction that the filtered program retains",
                )));
            }
        }

        let live_instruction_indices = live_instructions
            .into_iter()
            .enumerate()
            .filter_map(|(instruction_index, live)| live.then_some(instruction_index))
            .collect();
        Ok(ProgramLivenessAnalysis { input_liveness, live_instruction_indices, identity_constants })
    }

    /// Returns whether simplification preserves every region's complete contents and ordering. The sealed effect
    /// summaries rule out effect roots and deferred work before the atom-only identity analysis is attempted.
    fn simplification_is_identity(&self) -> bool {
        (0..self.regions.len()).all(|index| self.regions.simplification_is_identity(RegionId::new(index)).unwrap())
            && reachable_region_mask(self.regions.len(), [self.entry], |id| &self.regions[id.index()])
                .into_iter()
                .all(|reachable| reachable)
    }
}

impl<V: Value, O: Clone, Input: Parameterized<V>, Output: Parameterized<V>> Clone for Program<V, O, Input, Output> {
    #[inline]
    fn clone(&self) -> Self {
        Self {
            input_structure: self.input_structure.clone(),
            output_structure: self.output_structure.clone(),
            regions: self.regions.clone(),
            entry: self.entry,
            marker: PhantomData,
        }
    }
}

impl<V: Value, O: Operation<Type = V::Type>, Input: Parameterized<V>, Output: Parameterized<V>> Display
    for Program<V, O, Input, Output>
{
    #[inline]
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.render(formatter, 0, ProgramRenderingMode::Semantic)
    }
}

impl<V: Value, O: Operation<Type = V::Type>, Input: Parameterized<V>, Output: Parameterized<V>> TypedProgram
    for Program<V, O, Input, Output>
{
    type Type = V::Type;

    #[inline]
    fn input_count(&self) -> usize {
        self.entry_region_ref().input_ids().len()
    }

    #[inline]
    fn input_types(&self) -> Cow<'_, [V::Type]> {
        Cow::Borrowed(self.regions.interface(self.entry).unwrap().input_types())
    }

    #[inline]
    fn output_count(&self) -> usize {
        self.entry_region_ref().output_ids().len()
    }

    #[inline]
    fn output_types(&self) -> Cow<'_, [V::Type]> {
        Cow::Borrowed(self.regions.interface(self.entry).unwrap().output_types())
    }
}

/// _Flat_ [`Program`] (i.e., with flat `Vec`-valued inputs and outputs) over a [`Domain`]'s constant and operation
/// universe. This is the canonical shape for nested computations constructed standalone, including owned region
/// programs and shared callees composed into the [`AttachedRegions`](crate::AttachedRegions) passed to
/// [`Context::bind`](crate::Context::bind). Borrowed replay exposes regions through
/// [`AttachedRegions::Replay`](crate::AttachedRegions::Replay) without converting them into this owned shape.
pub type FlatProgram<D> = Program<
    <D as Domain>::Constant,
    <D as Domain>::Operation,
    Vec<<D as Domain>::Constant>,
    Vec<<D as Domain>::Constant>,
>;

/// Flat liveness masks indexed by the original [`Atom`] and [`Instruction`] positions of one [`Region`]. The query
/// producing these masks determines its roots and retention policy. [`Program::live_sets`] and its variants compute
/// entry-region dependencies of their requested roots. Boundary-pruning analysis can query any source region and
/// additionally retain instructions for observable effects or deferred work, accounting for nested boundary pruning.
/// Each mask still describes only that source region; nested regions have their own masks and local positions.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct ProgramLiveSets {
    /// Whether each original atom is needed by the query's requested roots or retained work.
    atoms: Vec<bool>,

    /// Whether each original instruction is needed by the query's requested roots or retained work.
    instructions: Vec<bool>,
}

impl ProgramLiveSets {
    /// Creates new [`ProgramLiveSets`].
    #[inline]
    fn new(atoms: Vec<bool>, instructions: Vec<bool>) -> Self {
        Self { atoms, instructions }
    }

    /// Returns whether each original atom is needed by the query's requested roots or retained work.
    #[inline]
    pub fn atoms(&self) -> &[bool] {
        self.atoms.as_slice()
    }

    /// Returns whether each original instruction is needed by the query's requested roots or retained work.
    #[inline]
    pub fn instructions(&self) -> &[bool] {
        self.instructions.as_slice()
    }
}

/// Demand-specific boundary-pruning analysis of one borrowed [`RegionArena`]. Queries account for nested boundary
/// pruning and instructions retained for their effects or deferred work, and keep the original region, atom, and
/// instruction identifiers. Each region's pruning plan is memoized by its set of used outputs, so one instance can
/// serve a complete traversal, including repeated queries and loop-feedback iterations. The arena is immutable for
/// the lifetime of the analysis and its cache is local to this instance and cannot mix results from different arenas.
///
/// [`Program::into_pruned`] uses the private pruning plans to rebuild regions, while transforms that only inspect
/// demand use [`Self::live_sets`]. This analysis neither emits regions nor changes their boundaries.
pub(crate) struct RegionPruningAnalysis<'o, V: Value, O: Operation<Type = V::Type>> {
    /// Immutable source arena whose original identifiers index every query and result.
    arena: &'o RegionArena<V, O>,

    /// Pruning queries indexed by stable region identifier, then by the set of used outputs.
    prunings: Vec<HashMap<Vec<bool>, Rc<RegionPruning<O>>>>,
}

impl<'o, V: Value, O: Operation<Type = V::Type>> RegionPruningAnalysis<'o, V, O> {
    /// Creates an analysis with an empty query cache for the borrowed `arena`.
    #[inline]
    pub(crate) fn new(arena: &'o RegionArena<V, O>) -> Self {
        Self { arena, prunings: (0..arena.len()).map(|_| HashMap::new()).collect() }
    }

    /// Returns liveness of `region` for the output positions in `outputs`, accounting for nested boundary pruning
    /// and instructions retained for their effects or deferred work. Atom and instruction positions refer to the
    /// original region, so callers can inspect shared descendants without rebuilding or renumbering their arena.
    ///
    /// # Errors
    ///
    /// Returns [`ProgramError::InvalidArgument`] for an out-of-range output position, and errors from region lookup
    /// or boundary-pruning analysis.
    pub(crate) fn live_sets(&mut self, region: RegionId, outputs: &[usize]) -> Result<ProgramLiveSets, ProgramError> {
        let source = RegionRef::new(self.arena, region)?;
        let output_count = source.output_ids().len();
        let mut used_outputs = vec![false; output_count];
        for &output in outputs {
            let Some(used) = used_outputs.get_mut(output) else {
                return Err(ProgramError::InvalidArgument {
                    message: format!("output index {output} is out of range for a program with {output_count} outputs"),
                });
            };
            *used = true;
        }
        let pruning = self.region_pruning(region, &used_outputs)?;
        let instructions = pruning
            .instructions
            .iter()
            .map(|instruction| !matches!(instruction, InstructionPruning::Removed))
            .collect();
        Ok(ProgramLiveSets::new(pruning.live_atoms.clone(), instructions))
    }

    /// Returns the pruning of `region` when only the outputs of it that `used_outputs` marks are used.
    fn region_pruning(
        &mut self,
        region: RegionId,
        used_outputs: &[bool],
    ) -> Result<Rc<RegionPruning<O>>, ProgramError> {
        if let Some(region_pruning) = self.prunings.get(region.index()).and_then(|cache| cache.get(used_outputs)) {
            return Ok(region_pruning.clone());
        }
        let arena = self.arena;
        let source = RegionRef::new(arena, region)?;
        check_count!("output", used_outputs, source.output_ids().len(), ProgramError);

        // Liveness flows backwards from the used outputs, so instructions are visited in reverse program order, and the
        // inputs of an instruction become live once the instruction is known to be kept.
        let mut live = vec![false; source.atoms().len()];
        for (output, used) in source.output_ids().iter().zip(used_outputs) {
            live[output.index()] |= *used;
        }
        let mut instructions = Vec::with_capacity(source.instructions().len());
        for (index, instruction) in source.instructions().iter().enumerate().rev() {
            // Instructions with effects that remain observable when unused, or that carry deferred work, are kept even
            // when no used value depends on them, exactly as in simplification.
            let used_outputs = instruction.outputs().iter().map(|output| live[output.index()]).collect::<Vec<_>>();
            if !used_outputs.contains(&true) && !source.instruction_effects(index)?.is_retained_when_unused() {
                instructions.push(InstructionPruning::Removed);
                continue;
            }

            // Region-carrying instructions may prune their boundaries. A pruning that keeps everything is treated like
            // no pruning, so that the instruction and its regions are not needlessly rebuilt.
            let pruning = if instruction.regions().is_empty() {
                None
            } else {
                let input_types = instruction
                    .inputs()
                    .iter()
                    .map(|input| source.atoms()[input.index()].r#type().into_owned())
                    .collect::<Vec<_>>();
                let operation = instruction.operation();
                let mut liveness = AttachedRegionLiveness::new(self, operation, &input_types, instruction.regions());
                operation.prune_boundary(&input_types, &used_outputs, &mut liveness)?
            };

            let instruction_pruning = match pruning {
                None => InstructionPruning::Kept,
                Some(pruning) => {
                    pruning.validate(instruction, &used_outputs)?;
                    let (kept_region_inputs, kept_region_outputs) =
                        pruning.kept_region_boundaries(instruction, arena)?;
                    let prunes = pruning.kept_inputs.contains(&false)
                        || pruning.kept_outputs.contains(&false)
                        || kept_region_inputs.iter().chain(&kept_region_outputs).any(|kept| kept.contains(&false));

                    // An operation may infer more refined output types from inputs that its regions never read (e.g.,
                    // a `condition` input whose static extent fixes a dynamic dimension of every branch input that
                    // shares it), so a pruning that drops such an input would change the types of the kept outputs.
                    // Such a pruning is rejected as a whole and the instruction keeps its boundary, because only the
                    // operation could propose a narrower one. The comparison is exact, like the output type validation
                    // of the pruned program in `Program::into_pruned`, so an instruction whose recorded output types
                    // differ from the inferred ones (e.g., one added with `ProgramBuilder::add_instruction_unchecked`)
                    // conservatively keeps its boundary too.
                    let preserves_output_types = prunes && {
                        let keep = |types: &[V::Type], kept: &[bool]| {
                            types
                                .iter()
                                .zip(kept)
                                .filter(|(_, kept)| **kept)
                                .map(|(r#type, _)| r#type.clone())
                                .collect::<Vec<_>>()
                        };

                        let atom_types = |atoms: &[AtomId]| {
                            atoms
                                .iter()
                                .map(|atom| source.atoms()[atom.index()].r#type().into_owned())
                                .collect::<Vec<_>>()
                        };

                        // The pruned region interfaces keep the effects and deferred work of the original regions,
                        // which is a conservative superset of what their pruned copies retain.
                        let region_interfaces = instruction
                            .regions()
                            .iter()
                            .zip(kept_region_inputs.iter().zip(&kept_region_outputs))
                            .map(|(region, (kept_inputs, kept_outputs))| {
                                let interface = RegionRef::new(arena, *region)?.interface();
                                Ok(RegionInterface::new(
                                    keep(interface.input_types(), kept_inputs),
                                    keep(interface.output_types(), kept_outputs),
                                    interface.effects(),
                                )
                                .with_deferred_work(interface.has_deferred_work()))
                            })
                            .collect::<Result<Vec<_>, ProgramError>>()?;

                        // Re-infer the kept outputs from the pruned operation over the kept instruction inputs. An
                        // inference error means that the pruned boundary is not well-typed, which also rejects it.
                        let input_types = keep(&atom_types(instruction.inputs()), &pruning.kept_inputs);
                        let output_types = keep(&atom_types(instruction.outputs()), &pruning.kept_outputs);
                        pruning
                            .operation
                            .infer_output_types(&input_types, &region_interfaces)
                            .is_ok_and(|inferred_output_types| inferred_output_types == output_types)
                    };

                    if preserves_output_types {
                        InstructionPruning::Pruned { pruning, kept_region_inputs, kept_region_outputs }
                    } else {
                        InstructionPruning::Kept
                    }
                }
            };
            for (position, input) in instruction.inputs().iter().enumerate() {
                if !matches!(
                    &instruction_pruning,
                    InstructionPruning::Pruned { pruning, .. } if !pruning.kept_inputs[position]
                ) {
                    live[input.index()] = true;
                }
            }

            instructions.push(instruction_pruning);
        }
        instructions.reverse();

        // The types of the live constants can depend on inputs and constants that nothing reads, which are kept too.
        let dependencies = arena.constant_type_dependencies(region).unwrap();
        dependencies.mark_live(live.as_mut_slice(), |_, providers| Some(providers[0]));

        let region_pruning = Rc::new(RegionPruning { live_atoms: live, instructions });
        self.prunings[region.index()].insert(used_outputs.to_vec(), region_pruning.clone());
        Ok(region_pruning)
    }
}

/// Entry-[`Region`] liveness analysis result of [`Program::into_filtered`].
struct ProgramLivenessAnalysis {
    /// Liveness flag for each input [`Atom`], in caller-provided input order.
    input_liveness: Vec<bool>,

    /// Indices of the live entry-[`Region`] [`Instruction`]s, in [`Program`] order.
    live_instruction_indices: Vec<usize>,

    /// Constants that nothing uses and that are retained for the [`TypeIdentity`](crate::TypeIdentity)s that their
    /// types define.
    identity_constants: Vec<AtomId>,
}

/// State of [`Program::into_pruned`], which determines the pruning of regions under sets of used outputs and emits
/// pruned copies of regions for kept boundaries.
struct BoundaryPruner<'o, V: Value, O: Operation<Type = V::Type>> {
    /// Reusable analysis of the original arena and its demanded region boundaries.
    analysis: RegionPruningAnalysis<'o, V, O>,

    /// Pruned copy of each region for each kept boundary that was emitted so far, keyed by the source region, its kept
    /// inputs, and its kept outputs.
    copies: HashMap<(RegionId, Vec<bool>, Vec<bool>), RegionId>,

    /// Emitted regions, in sealing order (i.e., attached regions before the regions that attach them).
    regions: Vec<Region<V, O>>,

    /// Positions of the emitted instructions whose boundaries were pruned.
    pruned_instructions: Vec<InstructionId>,
}

impl<'o, V: Value, O: Operation<Type = V::Type>> BoundaryPruner<'o, V, O> {
    /// Creates a new [`BoundaryPruner`] for the program whose arena is `arena`.
    #[inline]
    fn new(arena: &'o RegionArena<V, O>) -> Self {
        Self {
            analysis: RegionPruningAnalysis::new(arena),
            copies: HashMap::new(),
            regions: Vec::new(),
            pruned_instructions: Vec::new(),
        }
    }

    /// Returns whether emitting `entry` with its complete boundary would prune any instruction boundary. The
    /// analysis is retained for emission when a boundary changes, while an unchanged program avoids cloning its
    /// atoms, operations, and attached regions only to discard those copies afterward.
    fn has_boundary_pruning(&mut self, entry: RegionId) -> Result<bool, ProgramError> {
        let arena = self.analysis.arena;
        let mut visited = vec![false; arena.len()];
        let mut pending = vec![entry];
        while let Some(region) = pending.pop() {
            if std::mem::replace(&mut visited[region.index()], true) {
                continue;
            }
            let source = RegionRef::new(arena, region)?;
            let kept_outputs = vec![true; source.output_ids().len()];
            let pruning = self.analysis.region_pruning(region, &kept_outputs)?;
            let mut attached = Vec::new();
            for (instruction, decision) in source.instructions().iter().zip(&pruning.instructions) {
                match decision {
                    InstructionPruning::Removed => {}
                    InstructionPruning::Kept => attached.extend(instruction.regions().iter().copied()),
                    InstructionPruning::Pruned { .. } => return Ok(true),
                }
            }

            // Emission visits every region of retained instructions, including dormant rule regions, in declaration
            // order. Their boundaries stay complete until the first actual boundary pruning is found.
            pending.extend(attached.into_iter().rev());
        }
        Ok(false)
    }

    /// Emits the pruned copy of `region` whose boundary keeps the inputs and outputs that `kept_inputs` and
    /// `kept_outputs` mark, and returns its identifier among the emitted regions.
    fn emit_pruned_region(
        &mut self,
        region: RegionId,
        kept_inputs: &[bool],
        kept_outputs: &[bool],
    ) -> Result<RegionId, ProgramError> {
        let key = (region, kept_inputs.to_vec(), kept_outputs.to_vec());
        if let Some(copy) = self.copies.get(&key) {
            return Ok(*copy);
        }

        let arena = self.analysis.arena;
        let source = RegionRef::new(arena, region)?;
        check_count!("input", kept_inputs, source.input_ids().len(), ProgramError);

        // The instructions of the copy are those that the kept outputs use, and a pruned boundary may keep region
        // inputs that are not live but must keep every live one.
        let region_pruning = self.analysis.region_pruning(region, kept_outputs)?;
        if source
            .input_ids()
            .iter()
            .zip(kept_inputs)
            .any(|(input, kept)| region_pruning.live_atoms[input.index()] && !*kept)
        {
            return Err(ProgramError::MalformedProgram(format!(
                "boundary pruning drops a live input of region {region}",
            )));
        }

        // Atoms of the copy are created as they are defined or first used, so that the atoms of removed instructions,
        // dropped inputs, and dropped outputs disappear, and constants are copied only when something uses them or
        // needs them for its type.
        let source_atoms = source.atoms();
        let mut atoms = Vec::new();
        let mut mapping = vec![None; source_atoms.len()];
        let define = |atom: AtomId, atoms: &mut Vec<Atom<V>>, mapping: &mut [Option<AtomId>]| {
            let copy = AtomId::new(atoms.len());
            atoms.push(source_atoms[atom.index()].clone());
            mapping[atom.index()] = Some(copy);
            copy
        };
        let resolve =
            |atom: AtomId, atoms: &mut Vec<Atom<V>>, mapping: &mut [Option<AtomId>]| match mapping[atom.index()] {
                Some(copy) => Ok(copy),
                None if source_atoms[atom.index()].as_constant().is_some() => Ok(define(atom, atoms, mapping)),
                None => Err(ProgramError::UnboundAtomId { id: atom }),
            };
        let input_ids = source
            .input_ids()
            .iter()
            .zip(kept_inputs)
            .filter(|(_, kept)| **kept)
            .map(|(input, _)| define(*input, &mut atoms, &mut mapping))
            .collect::<Vec<_>>();

        // Kept instructions are copied in program order. Whole instructions attach copies of their regions with
        // complete boundaries, which may still prune the instructions nested in them, while pruned instructions
        // attach the copies that their pruning keeps and consume and produce only their kept inputs and outputs.
        let mut instructions = Vec::new();
        let mut pruned_positions = Vec::new();
        for (instruction, instruction_pruning) in source.instructions().iter().zip(&region_pruning.instructions) {
            let (operation, kept_inputs, kept_outputs, regions) = match instruction_pruning {
                InstructionPruning::Removed => continue,
                InstructionPruning::Kept => {
                    let regions = instruction
                        .regions()
                        .iter()
                        .map(|attached| {
                            let attached_region = RegionRef::new(arena, *attached)?;
                            let kept_inputs = vec![true; attached_region.input_ids().len()];
                            let kept_outputs = vec![true; attached_region.output_ids().len()];
                            self.emit_pruned_region(*attached, &kept_inputs, &kept_outputs)
                        })
                        .collect::<Result<Vec<_>, _>>()?;
                    (instruction.operation().clone(), None, None, regions)
                }
                InstructionPruning::Pruned { pruning, kept_region_inputs, kept_region_outputs } => {
                    let regions = instruction
                        .regions()
                        .iter()
                        .zip(kept_region_inputs.iter().zip(kept_region_outputs))
                        .map(|(attached, (kept_inputs, kept_outputs))| {
                            self.emit_pruned_region(*attached, kept_inputs, kept_outputs)
                        })
                        .collect::<Result<Vec<_>, _>>()?;
                    pruned_positions.push(instructions.len());
                    (pruning.operation.clone(), Some(&pruning.kept_inputs), Some(&pruning.kept_outputs), regions)
                }
            };
            let inputs = instruction
                .inputs()
                .iter()
                .enumerate()
                .filter(|(position, _)| kept_inputs.is_none_or(|kept_inputs| kept_inputs[*position]))
                .map(|(_, input)| resolve(*input, &mut atoms, &mut mapping))
                .collect::<Result<Vec<_>, _>>()?;
            let outputs = instruction
                .outputs()
                .iter()
                .enumerate()
                .filter(|(position, _)| kept_outputs.is_none_or(|kept_outputs| kept_outputs[*position]))
                .map(|(_, output)| define(*output, &mut atoms, &mut mapping))
                .collect::<Vec<_>>();
            instructions.push(
                Instruction::new(operation, inputs, outputs, regions).with_provenance(instruction.provenance().clone()),
            );
        }

        let output_ids = source
            .output_ids()
            .iter()
            .zip(kept_outputs)
            .filter(|(_, kept)| **kept)
            .map(|(output, _)| resolve(*output, &mut atoms, &mut mapping))
            .collect::<Result<Vec<_>, _>>()?;

        // A constant that nothing uses is copied too when the type of a copied constant depends on it. Such constants
        // follow the other atoms, in atom order.
        let mut dependencies = source
            .constant_type_dependencies()
            .providers()
            .filter(|dependency| region_pruning.live_atoms[dependency.index()])
            .filter(|dependency| source_atoms[dependency.index()].as_constant().is_some())
            .collect::<Vec<_>>();
        dependencies.sort_unstable_by_key(|dependency| dependency.index());
        for dependency in dependencies {
            resolve(dependency, &mut atoms, &mut mapping)?;
        }

        self.regions.push(Region::new(atoms, input_ids, output_ids, instructions));
        let copy = RegionId::new(self.regions.len() - 1);
        self.pruned_instructions
            .extend(pruned_positions.into_iter().map(|index| InstructionId::new(copy, index)));
        self.copies.insert(key, copy);
        Ok(copy)
    }
}

/// Pruning of one [`Region`] under one set of used outputs, as determined by [`RegionPruningAnalysis`],
/// which specifies which of its inputs are live and what happens to each of its instructions.
struct RegionPruning<O> {
    /// Whether each original atom is live, including inputs needed by retained effects or deferred work. Region input
    /// liveness is derived by indexing this mask with [`Region::input_ids`] in boundary order.
    live_atoms: Vec<bool>,

    /// Pruning of each instruction of the region, in instruction order.
    instructions: Vec<InstructionPruning<O>>,
}

/// Pruning decision for one [`Instruction`] of a [`Region`] under one set of used region outputs.
enum InstructionPruning<O> {
    /// The instruction is removed, because no used value and no retained work depends on it.
    Removed,

    /// The instruction is kept whole.
    Kept,

    /// The instruction is kept with a pruned boundary.
    Pruned {
        /// Pruned boundary of the instruction.
        pruning: OperationBoundaryPruning<O>,

        /// Whether each input of each attached region is kept, in attachment order, as derived from `pruning`.
        kept_region_inputs: Vec<Vec<bool>>,

        /// Whether each output of each attached region is kept, in attachment order, as derived from `pruning`.
        kept_region_outputs: Vec<Vec<bool>>,
    },
}

/// [`RegionLiveness`] of the regions attached to one [`Instruction`], backed by a shared [`RegionPruningAnalysis`]
/// and its cache. Operations use it to compute boundary pruning or execution demand (e.g., the fixed point of the
/// carries of a `scan`).
pub(crate) struct AttachedRegionLiveness<'o, 'a, V: Value, O: Operation<Type = V::Type>> {
    /// Analysis that determines the liveness of the attached regions.
    analysis: &'o mut RegionPruningAnalysis<'a, V, O>,

    /// [`Operation`] of the instruction, which derives the types with which its [`Region`]s are entered.
    operation: &'o O,

    /// Input [`Type`]s of the instruction, in instruction input order.
    input_types: &'o [V::Type],

    /// IDs of the [`Region`]s attached to the instruction, in [`Instruction::regions`] order.
    regions: &'o [RegionId],

    /// Identities of each attached region's input signature types whose relationships the application of the
    /// instruction does not prove, in attachment order. This is an [`Option`] as it is computed on the first query.
    /// This is a performance optimization because most pruned instructions never ask for this.
    region_identities_needing_runtime_checks: Option<Vec<Vec<<V::Type as Type>::Identity>>>,
}

impl<'o, 'a, V: Value, O: Operation<Type = V::Type>> AttachedRegionLiveness<'o, 'a, V, O> {
    /// Creates liveness queries for an application of `operation` to inputs of the types `input_types`, with `regions`
    /// in attachment order, using the shared `analysis` and its cache. Region identifiers must refer to the arena
    /// borrowed by `analysis`. Slots and demand masks are validated when queried through
    /// [`RegionLiveness::used_region_inputs`].
    #[inline]
    pub(crate) fn new(
        analysis: &'o mut RegionPruningAnalysis<'a, V, O>,
        operation: &'o O,
        input_types: &'o [V::Type],
        regions: &'o [RegionId],
    ) -> Self {
        Self { analysis, operation, input_types, regions, region_identities_needing_runtime_checks: None }
    }

    /// Returns the identities of each attached region's input signature whose relationships the application of the
    /// instruction does not prove (refer to [`type_identities_needing_runtime_checks`] for more information on this),
    /// so that only the region boundary checks them. For example, `[f32[m], f32[m]]` or `[f32[3], f32[3]]` entering
    /// `[f32[n], f32[n]]` proves `n`, while a mixed entry such as `[f32[n], f32[3]]` leaves it to the region boundary
    /// to check that the runtime extent is `3`.
    ///
    /// Entry types come from [`Operation::infer_region_input_types`]. When the operation keeps the declared region
    /// signature instead (which it also does for mixed entries that admit no specialization), each region input that
    /// [`Operation::input_region_provenance`] forwards from an instruction input whose type refines the declared one
    /// enters with that type. Any other region input (e.g., a slice of a stacked input, or an operation-local input)
    /// has an unknown entry type, which leaves every identity that it carries unproven.
    fn region_identities_needing_runtime_checks(
        &mut self,
    ) -> Result<&[Vec<<V::Type as Type>::Identity>], ProgramError> {
        if self.region_identities_needing_runtime_checks.is_none() {
            let unforwarded_types = self.unforwarded_input_types()?;
            let sources = self
                .regions
                .iter()
                .map(|&region| RegionRef::new(self.analysis.arena, region))
                .collect::<Result<Vec<_>, _>>()?;
            let interfaces = RegionInterface::collect(sources.iter().map(|source| source.interface()));
            let inferred_entry_types = self.operation.infer_region_input_types(self.input_types, &interfaces)?;
            if inferred_entry_types.len() != sources.len() {
                return Err(ProgramError::MalformedProgram(format!(
                    "operation `{}` inferred input types for {} regions but has {} attached regions",
                    self.operation.name(),
                    inferred_entry_types.len(),
                    sources.len(),
                )));
            }
            let mut region_identities_needing_runtime_checks = Vec::with_capacity(sources.len());
            for (region_index, (source, inferred_entry_types)) in sources.iter().zip(inferred_entry_types).enumerate() {
                let mut declared_types = source.interface().input_types().iter().collect::<Vec<_>>();
                let mut entry_types = match inferred_entry_types.as_ref() {
                    Some(entry_types) => {
                        if entry_types.len() != declared_types.len() {
                            return Err(ProgramError::MalformedProgram(format!(
                                "operation `{}` inferred {} input types for region {} but it has {} inputs",
                                self.operation.name(),
                                entry_types.len(),
                                region_index,
                                declared_types.len(),
                            )));
                        }
                        entry_types.iter().map(Some).collect::<Vec<_>>()
                    }
                    None => declared_types
                        .iter()
                        .enumerate()
                        .map(|(input_index, declared)| {
                            match self.operation.input_region_provenance(region_index, input_index) {
                                InputRegionProvenance::Input { index } => {
                                    self.input_types.get(index).filter(|actual| declared.is_refined_by(actual))
                                }
                                InputRegionProvenance::None | InputRegionProvenance::Local => None,
                            }
                        })
                        .collect(),
                };

                // The instruction inputs that no region receives take part in the boundary's relationships with
                // their actual types (e.g., a `scan` carry declared `f32[length]` relates to the runtime length
                // `dimension<length>`), so they join the comparison as members whose entry type is known exactly.
                declared_types.extend(unforwarded_types.iter().copied());
                entry_types.extend(unforwarded_types.iter().map(|r#type| Some(*r#type)));
                region_identities_needing_runtime_checks
                    .push(type_identities_needing_runtime_checks(&declared_types, &entry_types)?);
            }
            self.region_identities_needing_runtime_checks = Some(region_identities_needing_runtime_checks);
        }
        Ok(self.region_identities_needing_runtime_checks.as_deref().unwrap())
    }

    /// Returns the types of the instruction inputs that no attached region receives through
    /// [`Operation::input_region_provenance`] (e.g., the runtime length of a `scan`). The operation consumes such an
    /// input itself and keeps it whatever its regions use, so it takes part in the boundary's identity relationships
    /// as a member whose actual type is known exactly, and the region inputs that share an unproven identity with it
    /// are its validation peers: dropping one would erase the runtime check that relates it to the kept input.
    fn unforwarded_input_types(&self) -> Result<Vec<&V::Type>, ProgramError> {
        let mut forwarded = vec![false; self.input_types.len()];
        for (region_index, &region) in self.regions.iter().enumerate() {
            let input_count = RegionRef::new(self.analysis.arena, region)?.input_ids().len();
            for input_index in 0..input_count {
                if let InputRegionProvenance::Input { index } =
                    self.operation.input_region_provenance(region_index, input_index)
                    && let Some(is_forwarded) = forwarded.get_mut(index)
                {
                    *is_forwarded = true;
                }
            }
        }
        Ok(self
            .input_types
            .iter()
            .zip(&forwarded)
            .filter(|(_, is_forwarded)| !**is_forwarded)
            .map(|(r#type, _)| r#type)
            .collect())
    }
}

impl<V: Value, O: Operation<Type = V::Type>> RegionLiveness for AttachedRegionLiveness<'_, '_, V, O> {
    fn used_region_inputs(&mut self, region_index: usize, used_outputs: &[bool]) -> Result<Vec<bool>, ProgramError> {
        let region = *self.regions.get(region_index).ok_or_else(|| {
            ProgramError::MalformedProgram(format!("the instruction has no attached region {region_index}"))
        })?;
        let source = RegionRef::new(self.analysis.arena, region)?;

        // Start with ordinary liveness (i.e., inputs needed by the used outputs, retained effects, or deferred work).
        // The remaining steps add inputs needed only to preserve the region boundary's validation.
        let pruning = self.analysis.region_pruning(region, used_outputs)?;
        let mut live = source.input_ids().iter().map(|input| pruning.live_atoms[input.index()]).collect::<Vec<_>>();

        // Collect the identities of the instruction inputs that no attached region receives, which seed the retention
        // below in the same way as live region inputs (refer to `unforwarded_input_types`).
        let unforwarded_identities = self
            .unforwarded_input_types()?
            .into_iter()
            .flat_map(|r#type| r#type.identities().map(|(_, identity)| identity.clone()).collect::<Vec<_>>())
            .collect::<Vec<_>>();

        // The region boundary validates the identities that its inputs share. When the application leaves such a
        // relationship unproven (refer to `region_identities_needing_runtime_checks`), every peer of a retained input
        // remains live even if the body never reads it: dropping one would erase a runtime equality check without
        // necessarily changing any output type. Proven relationships and independent inputs follow ordinary data and
        // effect liveness, so redundant peers (e.g., two carries fed by the same `f32[n]` value) stay prunable.
        let identities_needing_runtime_checks = &self.region_identities_needing_runtime_checks()?[region_index];
        if identities_needing_runtime_checks.is_empty() {
            // Inference and its boundary validation have already run. With no unproven identity there is no
            // validation peer to add, so ordinary data/effect liveness is the complete answer.
            return Ok(live);
        }

        // Record which identities each declared input carries. An input such as `f32[m, n]` connects two groups
        // of peers, so retaining it can make inputs carrying either `m` or `n` necessary for validation.
        let declared_identities = source
            .interface()
            .input_types()
            .iter()
            .map(|r#type| r#type.identities().map(|(_, identity)| identity.clone()).collect::<Vec<_>>())
            .collect::<Vec<_>>();
        let mut retained_identities = Vec::new();
        let retain = |identities: &[_], retained_identities: &mut Vec<_>| {
            // Already-proven identities do not create validation dependencies on otherwise unused inputs.
            for identity in identities {
                if identities_needing_runtime_checks.contains(identity) && !retained_identities.contains(identity) {
                    retained_identities.push(identity.clone());
                }
            }
        };

        // Seed validation dependencies from inputs that ordinary liveness kept. A group with no live input does not
        // become live merely because its members share an unproven identity.
        for (identities, &is_live) in declared_identities.iter().zip(&live) {
            if is_live {
                retain(identities, &mut retained_identities);
            }
        }

        // Inputs consumed by the instruction itself (e.g., a scan's runtime length) remain live independently of
        // region liveness. Seed their unchecked identities too, so the loop below retains region inputs that share
        // those identities and preserves the runtime equality checks between them.
        retain(&unforwarded_identities, &mut retained_identities);

        // Retain peers of those inputs, collecting any further unproven identities they introduce. Repeat until no
        // input is added: with unproven `m` and `n` in `[f32[m], f32[m, n], f32[n]]`, keeping the last input retains
        // the middle one, which then requires the first one even if it was visited earlier in the pass.
        loop {
            let mut changed = false;
            for (identities, is_live) in declared_identities.iter().zip(&mut live) {
                if !*is_live && identities.iter().any(|identity| retained_identities.contains(identity)) {
                    *is_live = true;
                    retain(identities, &mut retained_identities);
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }

        Ok(live)
    }
}

/// Drops the [`Region`]s in `regions` that are not reachable from `entry` (following [`Instruction`] attached-region
/// references), compacts the surviving regions' identifiers while preserving their relative order, and rewrites every
/// surviving instruction's references accordingly. Returns the compacted arena together with the remapped entry
/// [`RegionId`]. Order preservation keeps the sealed-before-referenced invariant intact, so the compacted arena
/// remains valid for ascending-order recursive metadata derivation by [`RegionArena`].
pub(super) fn compact_regions<V: Typed + Parameter, O>(
    regions: Vec<Region<V, O>>,
    entry: RegionId,
) -> (Vec<Region<V, O>>, RegionId) {
    let remapping = compacted_region_ids(&regions, entry);
    let mut compacted = Vec::with_capacity(remapping.iter().flatten().count());
    for (index, mut region) in regions.into_iter().enumerate() {
        if remapping[index].is_none() {
            continue;
        }
        for instruction in &mut region.instructions {
            for attached in &mut instruction.regions {
                *attached = remapping[attached.index()].unwrap();
            }
        }
        compacted.push(region);
    }
    (compacted, remapping[entry.index()].unwrap())
}

/// Returns the [`RegionId`] that [`compact_regions`] assigns to each region of `regions`, or [`None`] for the regions
/// that it drops because they are not reachable from `entry`.
fn compacted_region_ids<V: Typed + Parameter, O>(regions: &[Region<V, O>], entry: RegionId) -> Vec<Option<RegionId>> {
    let reachable = reachable_region_mask(regions.len(), [entry], |id| &regions[id.index()]);
    let mut remapping = vec![None; regions.len()];
    let mut kept = 0usize;
    for (index, is_reachable) in reachable.iter().copied().enumerate() {
        if is_reachable {
            remapping[index] = Some(RegionId::new(kept));
            kept += 1;
        }
    }
    remapping
}

/// Moves the [`Instruction`] at `instruction_index` out of `instructions` and appends it to `new_instructions`. Its
/// output [`Atom`]s, and each constant that it is the first to use, move out of `atoms` and are appended to
/// `new_atoms`, and `atom_id_mapping`, whose slots correspond to source atom positions, records where each one went.
/// Atoms and instructions are relocated instead of cloned, including the unchanged attached-region references of the
/// instruction, so each is taken from its slot at most once. Unreferenced regions are dropped and identifiers
/// rewritten afterward by [`RegionArena::try_rebuild_regions`].
///
/// Callers move the live instructions of a region in program order. That keeps their relative order, and it means
/// that every variable input is already in the mapping, because a sealed region defines each atom before its uses and
/// the producers of a live instruction are live (refer to [`move_operand_to_program`]). The work is proportional to
/// the size of the instruction, whatever the size of the region.
fn move_instruction_to_program<V: Value, O: Operation<Type = V::Type>>(
    atom_id_mapping: &mut [Option<AtomId>],
    instruction_index: usize,
    atoms: &mut [Option<Atom<V>>],
    instructions: &mut [Option<Instruction<O>>],
    new_atoms: &mut Vec<Atom<V>>,
    new_instructions: &mut Vec<Instruction<O>>,
) -> Result<(), ProgramError> {
    let instruction = instructions
        .get_mut(instruction_index)
        .and_then(Option::take)
        .ok_or_else(|| ProgramError::MalformedProgram("instruction was already moved".to_string()))?;
    let inputs = instruction
        .inputs
        .iter()
        .map(|input| move_operand_to_program(atom_id_mapping, *input, atoms, new_atoms))
        .collect::<Result<Vec<_>, _>>()?;

    let mut outputs = Vec::with_capacity(instruction.outputs.len());
    for output in instruction.outputs.iter().copied() {
        let output_atom =
            atoms.get_mut(output.index()).ok_or(ProgramError::UnboundAtomId { id: output })?.take().ok_or_else(
                || ProgramError::MalformedProgram("instruction output atom was already moved".to_string()),
            )?;
        if !output_atom.is_variable() {
            return Err(ProgramError::MalformedProgram("instruction output atom was not a variable".to_string()));
        }
        let new_output = AtomId::new(new_atoms.len());
        new_atoms.push(output_atom);
        atom_id_mapping[output.index()] = Some(new_output);
        outputs.push(new_output);
    }

    new_instructions.push(
        Instruction::new(instruction.operation, inputs, outputs, instruction.regions)
            .with_provenance(instruction.provenance),
    );

    Ok(())
}

/// Returns where the source [`Atom`] with the provided `atom_id` is in the rebuilt [`Region`], for something that
/// uses it (i.e., an [`Instruction`] or the region outputs). An atom that is already in `atom_id_mapping` is reused. A
/// constant that is not is moved out of `atoms`, appended to `new_atoms`, and recorded in the mapping, so each
/// constant is numbered where it is first used. Any other atom is a variable that is used before the instruction
/// that defines it was moved, which is reported as a [`ProgramError::MalformedProgram`].
fn move_operand_to_program<V: Value>(
    atom_id_mapping: &mut [Option<AtomId>],
    atom_id: AtomId,
    atoms: &mut [Option<Atom<V>>],
    new_atoms: &mut Vec<Atom<V>>,
) -> Result<AtomId, ProgramError> {
    if let Some(mapped) = atom_id_mapping.get(atom_id.index()).copied().flatten() {
        return Ok(mapped);
    }
    let constant = atoms
        .get_mut(atom_id.index())
        .ok_or(ProgramError::UnboundAtomId { id: atom_id })?
        .take_if(|atom| matches!(atom, Atom::Constant(_)))
        .ok_or_else(|| {
            ProgramError::MalformedProgram(format!("variable atom {atom_id} is used before it is defined"))
        })?;
    let new_atom = AtomId::new(new_atoms.len());
    new_atoms.push(constant);
    atom_id_mapping[atom_id.index()] = Some(new_atom);
    Ok(new_atom)
}

#[cfg(test)]
mod tests {
    use std::borrow::Cow;
    use std::cell::{Cell, RefCell};
    use std::fmt::Display;
    use std::rc::Rc;
    use std::sync::Arc;

    use indoc::indoc;
    use pretty_assertions::assert_eq;

    use ryft_macros::Parameter;

    use crate::arrays::{
        Array, ArrayIrOperation, ArrayIrType, ArrayIrValue, ArrayOperation, ArrayType, DataType, Dimension,
        DimensionBounds, DimensionType, DimensionVariable, Shape,
    };
    use crate::captures::CaptureReference;
    use crate::contexts::EagerContext;
    use crate::macros::check_count;
    use crate::operations::{
        AddOperation, CompareOperation, ComparisonDirection, ConditionOperation, DimensionFromScalarOperation,
        DivOperation, DynamicBroadcastOperation, MulOperation, NegOperation, PrintOperation, ReferenceNewOperation,
        ReferenceReadOperation, ReferenceSwapOperation, ReferenceWriteOperation, ScanOperation, SortDirection,
        SortOperation, WhileOperation, ZeroLikeOperation,
    };
    use crate::parameters::Placeholder;
    use crate::programs::builders::ProgramBuilder;
    use crate::programs::effects::{EffectClass, EffectClasses, Effects, ReferenceEffect};
    use crate::programs::operations::{OperationBoundaryPruning, OperationFormatter};
    use crate::programs::provenance::{Provenance, ProvenanceScope};
    use crate::programs::references::ReferenceType;
    use crate::programs::regions::tests::{StructuralIdentity, StructuralOperation, StructuralType};
    use crate::programs::regions::{InputRegionProvenance, RegionInterface, RegionLiveness, RegionSlot};
    use crate::programs::types::TypeError;
    use crate::programs::values::ValueDirectDispatch;
    use crate::tests::{TestOrderedStateOperation, TestRegionOperation};

    use super::*;

    /// Returns one forwarded scalar input repeated across a wide output boundary.
    fn wide_forwarding_program() -> Program<Array, ArrayOperation<Array>, Vec<Array>, Vec<Array>> {
        let mut builder = ProgramBuilder::<Array, ArrayOperation<Array>>::new();
        let input = builder.add_input(ArrayType::scalar(DataType::F64));
        builder.build(vec![input; 128], vec![Placeholder], vec![Placeholder; 128]).unwrap()
    }

    type TestValue = ArrayIrValue<Array>;
    type TestIrOperation = ArrayIrOperation<Array>;
    type TestCapture = CaptureReference<ArrayIrType>;
    type TestCaptureProgram = Program<TestCapture, TestIrOperation, Vec<TestCapture>, Vec<TestCapture>>;

    /// Number of programs that each randomized test in this module generates.
    const RANDOM_PROGRAM_COUNT: usize = 2_000;

    /// Deterministic source of the choices that the randomized tests in this module make, so that every run generates
    /// the same programs.
    struct TestRandom(u64);

    impl TestRandom {
        /// Creates the source that every randomized test starts from.
        fn new() -> Self {
            Self(0x9E37_79B9_7F4A_7C15)
        }

        /// Returns the next choice, which is less than `bound`.
        fn below(&mut self, bound: usize) -> usize {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            (self.0 % bound as u64) as usize
        }
    }

    /// Program that [`random_capture_program`] generates, with what the randomized tests need to choose boundaries.
    struct RandomCaptureProgram {
        /// Generated program.
        program: TestCaptureProgram,

        /// Atoms of `program` that the generator tracked, which are all of them except the results of prints.
        atoms: Vec<AtomId>,

        /// Atoms of `program` that instructions produce.
        instruction_outputs: Vec<AtomId>,

        /// Outputs of `program`.
        outputs: Vec<AtomId>,
    }

    /// Generates a program whose types share dimensions in every way that rebuilding a program must preserve. Its
    /// inputs are scalars, vectors and matrices with symbolic extents, and dimensions. Its constants are captured
    /// dimensions, which define an extent, and captured vectors, whose types refer to an extent that an input or a
    /// captured dimension establishes. Its instructions are checked conversions to dimensions, broadcasts to one or
    /// two extents, arithmetic, and prints, which are retained when unused. Returns [`None`] when the generated
    /// program is not well-formed.
    fn random_capture_program(random: &mut TestRandom) -> Option<RandomCaptureProgram> {
        #[derive(Clone, Copy, PartialEq)]
        enum Kind {
            Scalar,
            Integer,
            Vector(usize),
            Dimension(usize),
            Matrix,
        }

        fn pick(
            random: &mut TestRandom,
            atoms: &[(AtomId, Kind)],
            accepts: impl Fn(Kind) -> bool,
        ) -> Option<(AtomId, Kind)> {
            let candidates = atoms.iter().copied().filter(|(_, kind)| accepts(*kind)).collect::<Vec<_>>();
            (!candidates.is_empty()).then(|| candidates[random.below(candidates.len())])
        }

        let is_array = |kind: Kind| matches!(kind, Kind::Scalar | Kind::Vector(_));

        let is_dimension = |kind: Kind| matches!(kind, Kind::Dimension(_));

        let variable = |index: usize| {
            DimensionVariable::new(format!("d{index}").as_str(), DimensionBounds::positive(Some(8)).unwrap())
        };

        let vector = |variable: &DimensionVariable| {
            ArrayIrType::from(ArrayType::new(DataType::F64, Shape::new(vec![Dimension::Dynamic(variable.clone())])))
        };

        let mut builder = ProgramBuilder::<TestCapture, TestIrOperation>::new();
        let mut variables = Vec::new();
        let mut atoms = Vec::new();
        let mut instruction_outputs = Vec::new();
        let mut capture_count = 0;
        for _ in 0..1 + random.below(3) {
            atoms.push((builder.add_input(ArrayType::scalar(DataType::F64).into()), Kind::Scalar));
        }

        for _ in 0..random.below(3) {
            atoms.push((builder.add_input(ArrayType::scalar(DataType::I32).into()), Kind::Integer));
        }

        for _ in 0..random.below(3) {
            if variables.is_empty() || random.below(2) == 0 {
                variables.push(variable(variables.len()));
            }

            let index = random.below(variables.len());
            atoms.push((builder.add_input(vector(&variables[index])), Kind::Vector(index)));
        }

        for _ in 0..random.below(3) {
            if !variables.is_empty() {
                let extents = [random.below(variables.len()), random.below(variables.len())];
                let shape =
                    Shape::new(extents.iter().map(|index| Dimension::Dynamic(variables[*index].clone())).collect());
                atoms.push((builder.add_input(ArrayType::new(DataType::F64, shape).into()), Kind::Matrix));
            }
        }

        for _ in 0..random.below(2) {
            variables.push(variable(variables.len()));
            let r#type = DimensionType::from(variables[variables.len() - 1].clone());
            atoms.push((builder.add_input(r#type.into()), Kind::Dimension(variables.len() - 1)));
        }

        let input_count = atoms.len();
        for _ in 0..random.below(10) {
            match random.below(12) {
                0 | 8 | 9 => {
                    variables.push(variable(variables.len()));
                    let r#type = DimensionType::from(variables[variables.len() - 1].clone());
                    let capture = builder.add_constant(CaptureReference::new(capture_count, r#type.into()));
                    atoms.push((capture, Kind::Dimension(variables.len() - 1)));
                    capture_count += 1;
                }
                1 | 10 | 11 if !variables.is_empty() => {
                    let index = random.below(variables.len());
                    let capture = builder.add_constant(CaptureReference::new(capture_count, vector(&variables[index])));
                    atoms.push((capture, Kind::Vector(index)));
                    capture_count += 1;
                }
                2 => {
                    if let Some((operand, _)) = pick(random, &atoms, |kind| kind == Kind::Integer) {
                        variables.push(variable(variables.len()));
                        let r#type = DimensionType::from(variables[variables.len() - 1].clone());
                        let operation = DimensionFromScalarOperation::new(r#type);
                        if let Ok(outputs) = builder.add_instruction(operation, Vec::new(), vec![operand], None) {
                            atoms.push((outputs[0], Kind::Dimension(variables.len() - 1)));
                            instruction_outputs.push(outputs[0]);
                        }
                    }
                }
                3 => {
                    let value = pick(random, &atoms, |kind| kind == Kind::Scalar);
                    let first = pick(random, &atoms, is_dimension);
                    let second = pick(random, &atoms, is_dimension).filter(|_| random.below(2) == 0);
                    if let (Some((value, _)), Some((first, Kind::Dimension(index)))) = (value, first) {
                        let (operands, kind) = match second {
                            Some((second, kind)) if kind != Kind::Dimension(index) => {
                                (vec![value, first, second], Kind::Matrix)
                            }
                            _ => (vec![value, first], Kind::Vector(index)),
                        };

                        let operation = DynamicBroadcastOperation::new(Vec::new());
                        if let Ok(outputs) = builder.add_instruction(operation, Vec::new(), operands, None) {
                            atoms.push((outputs[0], kind));
                            instruction_outputs.push(outputs[0]);
                        }
                    }
                }
                4 => {
                    if let Some((operand, kind)) = pick(random, &atoms, is_array) {
                        let operation = ArrayIrOperation::Array(ArrayOperation::Neg(NegOperation::new()));
                        if let Ok(outputs) = builder.add_instruction(operation, Vec::new(), vec![operand], None) {
                            atoms.push((outputs[0], kind));
                            instruction_outputs.push(outputs[0]);
                        }
                    }
                }
                5 => {
                    if let Some((left, kind)) = pick(random, &atoms, is_array)
                        && let Some((right, _)) = pick(random, &atoms, |candidate| candidate == kind)
                    {
                        let operation = ArrayIrOperation::Array(ArrayOperation::Add(AddOperation::new()));
                        if let Ok(outputs) = builder.add_instruction(operation, Vec::new(), vec![left, right], None) {
                            atoms.push((outputs[0], kind));
                            instruction_outputs.push(outputs[0]);
                        }
                    }
                }
                6 => {
                    if let Some((operand, _)) = pick(random, &atoms, is_array) {
                        let operation = ArrayIrOperation::Array(ArrayOperation::Print(PrintOperation::new("x")));
                        builder.add_instruction(operation, Vec::new(), vec![operand], None).ok()?;
                    }
                }
                _ => {}
            }
        }

        let atoms = atoms.into_iter().map(|(atom, _)| atom).collect::<Vec<_>>();
        let outputs = (0..random.below(4)).map(|_| atoms[random.below(atoms.len())]).collect::<Vec<_>>();
        let program = builder
            .build(outputs.clone(), vec![Placeholder; input_count], vec![Placeholder; outputs.len()])
            .ok()?;

        Some(RandomCaptureProgram { program, atoms, instruction_outputs, outputs })
    }

    /// Returns a program whose only instruction is a condition with `program` as both of its branches and that returns
    /// some of the results of that condition, or [`None`] when `program` cannot be such a branch.
    fn random_condition_program(random: &mut TestRandom, program: &TestCaptureProgram) -> Option<TestCaptureProgram> {
        if program.entry_region().output_ids().is_empty() {
            return None;
        }

        let mut builder = ProgramBuilder::<TestCapture, TestIrOperation>::new();
        let branch = builder.import_program(program.clone());
        let mut operands = vec![builder.add_input(ArrayType::scalar(DataType::Boolean).into())];
        for input in program.entry_region().input_ids() {
            operands.push(builder.add_input(program.atoms()[input.index()].r#type().into_owned()));
        }

        let input_count = operands.len();
        let results = builder
            .add_instruction(ConditionOperation::<ArrayIrType>::new(), vec![branch, branch], operands, None)
            .ok()?
            .to_vec();
        let outputs = results.into_iter().filter(|_| random.below(2) == 0).collect::<Vec<_>>();
        let output_count = outputs.len();
        builder.build(outputs, vec![Placeholder; input_count], vec![Placeholder; output_count]).ok()
    }

    /// Returns a copy of `program`, which must have no nested regions, that declares all its constants before its
    /// instructions, in the opposite order if `reversed` is set, together with the atom of that copy for each atom of
    /// `program`. The copies for both values of `reversed` number their other atoms in the same way.
    fn with_constants_first(program: &TestCaptureProgram, reversed: bool) -> (TestCaptureProgram, Vec<AtomId>) {
        let mut builder = ProgramBuilder::<TestCapture, TestIrOperation>::new();
        let mut atoms = vec![None; program.atoms().len()];
        for input in program.input_ids() {
            atoms[input.index()] = Some(builder.add_input(program.atoms()[input.index()].r#type().into_owned()));
        }

        let mut constants = (0..program.atoms().len()).collect::<Vec<_>>();
        if reversed {
            constants.reverse();
        }

        for index in constants {
            if let Atom::Constant(value) = &program.atoms()[index] {
                atoms[index] = Some(builder.add_constant(value.clone()));
            }
        }

        for instruction in program.instructions() {
            let inputs = instruction.inputs().iter().map(|input| atoms[input.index()].unwrap()).collect();
            let outputs =
                builder.add_instruction(instruction.operation().clone(), Vec::new(), inputs, None).unwrap().to_vec();
            for (source, output) in instruction.outputs().iter().zip(outputs) {
                atoms[source.index()] = Some(output);
            }
        }

        let outputs = program.output_ids().iter().map(|output| atoms[output.index()].unwrap()).collect::<Vec<_>>();
        let input_count = program.input_ids().len();
        let output_count = outputs.len();
        let copy = builder
            .build::<Vec<TestCapture>, Vec<TestCapture>>(
                outputs,
                vec![Placeholder; input_count],
                vec![Placeholder; output_count],
            )
            .unwrap();

        (copy, atoms.into_iter().map(Option::unwrap).collect())
    }

    /// Replays `program` into a new program over inputs of the same types, which fails when `program` lost something
    /// that its types depend on.
    fn replay_capture_program(program: &TestCaptureProgram) -> Result<(), ProgramError> {
        let mut builder = ProgramBuilder::<TestCapture, TestIrOperation>::new();
        let inputs = program
            .entry_region()
            .input_ids()
            .iter()
            .map(|input| builder.add_input(program.atoms()[input.index()].r#type().into_owned()))
            .collect::<Vec<_>>();
        let outputs = builder.splice_program(program, &inputs)?;
        let output_count = outputs.len();
        builder
            .build::<Vec<TestCapture>, Vec<TestCapture>>(
                outputs,
                vec![Placeholder; inputs.len()],
                vec![Placeholder; output_count],
            )
            .map(|_| ())
    }

    /// Returns whether the instructions of the entry region of `rebuilt` are instructions of the entry region of
    /// `source` in the same relative order.
    fn keeps_instruction_order(rebuilt: &TestCaptureProgram, source: &TestCaptureProgram) -> bool {
        let mut source = source.instructions().iter().map(|instruction| format!("{:?}", instruction.operation()));
        rebuilt
            .instructions()
            .iter()
            .all(|instruction| source.any(|operation| operation == format!("{:?}", instruction.operation())))
    }

    /// Effectful test operation with no results, used to pin simplification's zero-output liveness behavior.
    #[derive(Clone, Debug)]
    struct ZeroOutputEffectOperation;

    impl Operation for ZeroOutputEffectOperation {
        type Type = ArrayType;

        fn name(&self) -> &'static str {
            "zero_output_effect"
        }

        fn infer_output_types(
            &self,
            input_types: &[ArrayType],
            _region_interfaces: &[RegionInterface<ArrayType>],
        ) -> Result<Vec<ArrayType>, TypeError> {
            check_count!("input", input_types, 1, TypeError);
            Ok(Vec::new())
        }

        fn effects(&self) -> Cow<'_, Effects> {
            Cow::Owned(Effects::explicit(EffectClasses::single(EffectClass::OrderedIo)))
        }
    }

    /// Builds the provenance-preservation fixture shared by the simplification and filtering tests below. A chain `neg`
    /// (nested scopes) -> `add` (fused) -> `add` (unknown), plus a dead pure `mul` (whose provenance must drop with it)
    /// and a dead effectful `print` (which survives on its effect alone and must keep its provenance). Returns the
    /// program together with its input atom and the intermediate `add` output atom.
    fn provenance_preservation_fixture()
    -> (Program<Array, ArrayOperation<Array>, Vec<Array>, Vec<Array>>, AtomId, AtomId) {
        let nested = Provenance::scope(
            ProvenanceScope::new("outer"),
            Provenance::scope(ProvenanceScope::new("inner"), Provenance::unknown()),
        );
        let fused = Provenance::fused([
            Provenance::scope(ProvenanceScope::new("a"), Provenance::unknown()),
            Provenance::scope(ProvenanceScope::new("b"), Provenance::unknown()),
        ]);
        let mut builder = ProgramBuilder::<Array, ArrayOperation<Array>>::new();
        let input = builder.add_input(ArrayType::scalar(DataType::F64));
        let constant = builder.add_constant(Array::scalar(2.0f64).unwrap());
        let negated = builder.add_instruction(NegOperation::new(), Vec::new(), vec![input], Some(nested)).unwrap()[0];
        let shifted = builder
            .add_instruction(AddOperation::new(), Vec::new(), vec![negated, constant], Some(fused))
            .unwrap()[0];
        let doubled =
            builder.add_instruction(AddOperation::new(), Vec::new(), vec![shifted, shifted], None).unwrap()[0];
        builder
            .add_instruction(
                MulOperation::new(),
                Vec::new(),
                vec![input, input],
                Some(Provenance::scope(ProvenanceScope::new("dropped"), Provenance::unknown())),
            )
            .unwrap();
        builder
            .add_instruction(
                PrintOperation::new("x"),
                Vec::new(),
                vec![input],
                Some(Provenance::scope(ProvenanceScope::new("effectful"), Provenance::unknown())),
            )
            .unwrap();
        let program = builder
            .build::<Vec<Array>, Vec<Array>>(vec![doubled], vec![Placeholder], vec![Placeholder])
            .unwrap();
        (program, input, shifted)
    }

    /// Builds a branch region over `(x, y)` that returns `(neg(x), mul(y, y))`, printing `y` too
    /// when `print` is `true`.
    fn pruning_branch(print: bool) -> Program<Array, ArrayOperation<Array>, Vec<Array>, Vec<Array>> {
        let scalar = ArrayType::scalar(DataType::F64);
        let mut builder = ProgramBuilder::<Array, ArrayOperation<Array>>::new();
        let x = builder.add_input(scalar.clone());
        let y = builder.add_input(scalar);
        let negated = builder.add_instruction(NegOperation::new(), Vec::new(), vec![x], None).unwrap()[0];
        let squared = builder.add_instruction(MulOperation::new(), Vec::new(), vec![y, y], None).unwrap()[0];
        if print {
            builder.add_instruction(PrintOperation::new("y"), Vec::new(), vec![y], None).unwrap();
        }
        builder.build(vec![negated, squared], vec![Placeholder; 2], vec![Placeholder; 2]).unwrap()
    }

    /// Builds independent live and dead chains for the four entry-region liveness queries.
    fn liveness_program() -> Program<Array, ArrayOperation<Array>, (Array, Array), Array> {
        let mut builder = ProgramBuilder::<Array, ArrayOperation<Array>>::new();
        let live_input = builder.add_input(ArrayType::scalar(DataType::F64));
        let dead_input = builder.add_input(ArrayType::scalar(DataType::F64));
        let live_constant = builder.add_constant(Array::scalar(3.0f64).unwrap());
        let dead_constant = builder.add_constant(Array::scalar(5.0f64).unwrap());
        let scaled = builder.add_instruction(NegOperation::new(), Vec::new(), vec![live_input], None).unwrap()[0];
        let output =
            builder.add_instruction(AddOperation::new(), Vec::new(), vec![scaled, live_constant], None).unwrap()[0];
        builder
            .add_instruction(AddOperation::new(), Vec::new(), vec![dead_input, dead_constant], None)
            .unwrap();
        builder
            .build::<(Array, Array), Array>(vec![output], (Placeholder, Placeholder), Placeholder)
            .unwrap()
    }

    /// Builds a program whose nested region returns `constant`, so that constants of every region are covered.
    fn nested_constant_program(constant: f64) -> Program<Array, TestRegionOperation, Vec<Array>, Vec<Array>> {
        let mut region_builder = ProgramBuilder::<Array, TestRegionOperation>::new();
        region_builder.add_input(ArrayType::scalar(DataType::F64));
        let region_constant = region_builder.add_constant(Array::scalar(constant).unwrap());
        let region_program = region_builder
            .build::<Vec<Array>, Vec<Array>>(vec![region_constant], vec![Placeholder], vec![Placeholder])
            .unwrap();
        let mut builder = ProgramBuilder::<Array, TestRegionOperation>::new();
        let region = builder.import_region(region_program.entry_region_ref());
        let input = builder.add_input(ArrayType::scalar(DataType::F64));
        let output = builder
            .add_instruction(
                TestRegionOperation::WithRegions(const { &[RegionSlot::computation("body")] }),
                vec![region],
                vec![input],
                None,
            )
            .unwrap()[0];
        builder.build::<Vec<Array>, Vec<Array>>(vec![output], vec![Placeholder], vec![Placeholder]).unwrap()
    }

    /// Returns `f(p, x) = condition(p, x)` with an unused negation of `x`, whose branches are interned callees that
    /// negate `x`, followed by those callees. The `true` branch is simplified already, while the `false` branch
    /// computes an unused product that simplification removes.
    #[allow(clippy::type_complexity)]
    fn interned_callee_program() -> (
        Program<Array, ArrayOperation<Array>, Vec<Array>, Vec<Array>>,
        Arc<Program<Array, ArrayOperation<Array>, Vec<Array>, Vec<Array>>>,
        Arc<Program<Array, ArrayOperation<Array>, Vec<Array>, Vec<Array>>>,
    ) {
        let callee = |with_unused_product: bool| {
            let mut builder = ProgramBuilder::<Array, ArrayOperation<Array>>::new();
            let input = builder.add_input(ArrayType::scalar(DataType::F64));
            if with_unused_product {
                builder.add_instruction(MulOperation::new(), Vec::new(), vec![input, input], None).unwrap();
            }
            let output = builder.add_instruction(NegOperation::new(), Vec::new(), vec![input], None).unwrap()[0];
            Arc::new(
                builder.build::<Vec<Array>, Vec<Array>>(vec![output], vec![Placeholder], vec![Placeholder]).unwrap(),
            )
        };
        let simplified_callee = callee(false);
        let unsimplified_callee = callee(true);
        let mut builder = ProgramBuilder::<Array, ArrayOperation<Array>>::new();
        let predicate = builder.add_input(ArrayType::scalar(DataType::Boolean));
        let input = builder.add_input(ArrayType::scalar(DataType::F64));
        let true_branch = builder.intern_callee(&simplified_callee, None).unwrap();
        let false_branch = builder.intern_callee(&unsimplified_callee, None).unwrap();
        builder.add_instruction(NegOperation::new(), Vec::new(), vec![input], None).unwrap();
        let condition = ConditionOperation::<ArrayType>::new();
        let output = builder
            .add_instruction(condition, vec![true_branch, false_branch], vec![predicate, input], None)
            .unwrap()[0];
        let program = builder
            .build::<Vec<Array>, Vec<Array>>(vec![output], vec![Placeholder; 2], vec![Placeholder])
            .unwrap();
        (program, simplified_callee, unsimplified_callee)
    }

    /// Returns the interned callee of each region that the last instruction of `program` attaches, in order.
    fn interned_callees(
        program: &Program<Array, ArrayOperation<Array>, Vec<Array>, Vec<Array>>,
    ) -> Vec<Option<Arc<Program<Array, ArrayOperation<Array>, Vec<Array>, Vec<Array>>>>> {
        let instruction = program.instructions().last().unwrap();
        instruction
            .regions()
            .iter()
            .map(|region| program.region_ref(*region).unwrap().interned_callee().cloned())
            .collect()
    }

    /// Entry-projection fixture with an unused earlier callee, a retained pure body, and an effectful deferred rule.
    type FilteringProgram = Program<Array, TestRegionOperation, Vec<Array>, Vec<Array>>;

    /// Builds a projection that removes an earlier callee while preserving the body/rule closures verbatim.
    fn filtering_metadata_fixture() -> (FilteringProgram, Arc<FilteringProgram>, Arc<FilteringProgram>) {
        let scalar = ArrayType::scalar(DataType::F64);
        let mut unused_builder = ProgramBuilder::<Array, TestRegionOperation>::new();
        let input = unused_builder.add_input(scalar.clone());
        let output = unused_builder
            .add_instruction(TestRegionOperation::Add, Vec::new(), vec![input, input], None)
            .unwrap()[0];
        let unused = Arc::new(unused_builder.build(vec![output], vec![Placeholder], vec![Placeholder]).unwrap());
        let mut body_builder = ProgramBuilder::<Array, TestRegionOperation>::new();
        let input = body_builder.add_input(scalar.clone());
        let body = Arc::new(body_builder.build(vec![input], vec![Placeholder], vec![Placeholder]).unwrap());
        let mut rule_builder = ProgramBuilder::<Array, TestRegionOperation>::new();
        let input = rule_builder.add_input(scalar.clone());
        let output = rule_builder
            .add_instruction(TestRegionOperation::Effectful(EffectClass::OrderedIo), Vec::new(), vec![input], None)
            .unwrap()[0];
        let rule = Arc::new(rule_builder.build(vec![output], vec![Placeholder], vec![Placeholder]).unwrap());
        let mut builder = ProgramBuilder::<Array, TestRegionOperation>::new();
        let unused_id = builder.intern_callee(&unused, None).unwrap();
        let body_id = builder.intern_callee(&body, None).unwrap();
        let rule_id = builder.intern_callee(&rule, None).unwrap();
        let input = builder.add_input(scalar);
        builder
            .add_instruction(
                TestRegionOperation::WithRegions(const { &[RegionSlot::computation("unused")] }),
                vec![unused_id],
                vec![input],
                None,
            )
            .unwrap();
        builder
            .add_instruction(
                TestRegionOperation::WithRegions(
                    const { &[RegionSlot::computation("body"), RegionSlot::deferred_rule("backward")] },
                ),
                vec![body_id, rule_id],
                vec![input],
                None,
            )
            .unwrap();
        let program = builder.build(vec![input], vec![Placeholder], vec![Placeholder]).unwrap();
        assert_eq!(
            program.to_string(),
            indoc! {"
                lambda %0:f64[] .
                let %1:f64[] = with_regions %0 [
                    unused={
                        lambda %0:f64[] .
                        let %1:f64[] = add %0 %0
                        in (%1)
                    },
                ]
                    %2:f64[] = with_regions %0 [
                        body={
                            lambda %0:f64[] .
                            in (%0)
                        },
                        backward={
                            lambda %0:f64[] .
                            let %1:f64[] = effectful %0
                            in (%1)
                        },
                    ]
                in (%0)
            "}
            .trim_end(),
        );
        (program, body, rule)
    }

    /// Checks the complete projection contract, including fresh root provenance and callee order.
    fn assert_filtering_metadata(
        source: &FilteringProgram,
        filtered: &FilteringProgram,
        body: &Arc<FilteringProgram>,
        rule: &Arc<FilteringProgram>,
    ) {
        assert_eq!(
            filtered.to_string(),
            indoc! {"
                lambda %0:f64[] .
                let %1:f64[] = with_regions %0 [
                    body={
                        lambda %0:f64[] .
                        in (%0)
                    },
                    backward={
                        lambda %0:f64[] .
                        let %1:f64[] = effectful %0
                        in (%1)
                    },
                ]
                in (%0)
            "}
            .trim_end(),
        );
        assert_eq!(filtered.regions().len(), 3);
        assert_eq!(filtered.instructions()[0].regions(), &[RegionId::new(0), RegionId::new(1)]);
        assert_eq!(filtered.effects(), source.effects());
        assert_eq!(filtered.effects().classes(), EffectClasses::NONE);
        assert!(filtered.effects().has_deferred_work());
        assert_ne!(filtered.entry_region_ref().content_identity(), source.entry_region_ref().content_identity());
        assert!(
            filtered
                .region_ref(RegionId::new(0))
                .unwrap()
                .interned_callee()
                .is_some_and(|callee| Arc::ptr_eq(callee, body))
        );
        assert!(
            filtered
                .region_ref(RegionId::new(1))
                .unwrap()
                .interned_callee()
                .is_some_and(|callee| Arc::ptr_eq(callee, rule))
        );
        assert_eq!(
            filtered.regions.callee_entries().map(|(id, _)| id).collect::<Vec<_>>(),
            vec![RegionId::new(0), RegionId::new(1)]
        );
    }

    #[test]
    fn test_program_new() {
        // Test simple program with one argument.
        let mut builder = ProgramBuilder::<Array, ArrayOperation<Array>>::new();
        let i0 = builder.add_input(ArrayType::scalar(DataType::F64));
        let c0 = builder.add_constant(Array::scalar(3.0f64).unwrap());
        let o0 = builder.add_instruction(AddOperation::new(), Vec::new(), vec![i0, c0], None).unwrap()[0];
        let program = builder.build::<Array, Array>(vec![o0], Placeholder, Placeholder).unwrap();
        assert_eq!(program.input_types(), vec![ArrayType::scalar(DataType::F64)]);
        assert_eq!(program.output_types(), vec![ArrayType::scalar(DataType::F64)]);
        let input = program.input().unwrap();
        let output = program.output().unwrap();
        assert_eq!(
            program.to_string(),
            indoc! {"
                lambda %0:f64[] .
                let %1:f64[] = const 3.0
                    %2:f64[] = add %0 %1
                in (%2)
            "}
            .trim_end(),
        );
        assert!(matches!(input, Atom::Variable(r#type) if r#type == ArrayType::scalar(DataType::F64)));
        assert!(matches!(output, Atom::Variable(r#type) if r#type == ArrayType::scalar(DataType::F64)));

        // Test simple program with two arguments.
        let mut builder = ProgramBuilder::<Array, ArrayOperation<Array>>::new();
        let i0 = builder.add_input(ArrayType::scalar(DataType::F64));
        let i1 = builder.add_input(ArrayType::scalar(DataType::F64));
        let v0 = builder.add_instruction(NegOperation::new(), Vec::new(), vec![i0], None).unwrap()[0];
        let o0 = builder.add_instruction(AddOperation::new(), Vec::new(), vec![v0, i1], None).unwrap()[0];
        let program =
            builder.build::<(Array, Array), Array>(vec![o0], (Placeholder, Placeholder), Placeholder).unwrap();
        assert_eq!(program.input_types(), vec![ArrayType::scalar(DataType::F64), ArrayType::scalar(DataType::F64)],);
        assert_eq!(program.output_types(), vec![ArrayType::scalar(DataType::F64)]);
        let input = program.input().unwrap();
        let output = program.output().unwrap();
        assert_eq!(
            program.interpret((Array::scalar(2.0).unwrap(), Array::scalar(3.0).unwrap())),
            Ok(Array::scalar(1.0).unwrap()),
        );
        assert_eq!(
            program.to_string(),
            indoc! {"
                lambda %0:f64[], %1:f64[] .
                let %2:f64[] = neg %0
                    %3:f64[] = add %2 %1
                in (%3)
            "}
            .trim_end(),
        );
        assert!(matches!(input.0, Atom::Variable(r#type) if r#type == ArrayType::scalar(DataType::F64)));
        assert!(matches!(input.1, Atom::Variable(r#type) if r#type == ArrayType::scalar(DataType::F64)));
        assert!(matches!(output, Atom::Variable(r#type) if r#type == ArrayType::scalar(DataType::F64)));

        // Test a program with two outputs that are copies of the same value.
        let mut builder = ProgramBuilder::<Array, ArrayOperation<Array>>::new();
        let i0 = builder.add_input(ArrayType::scalar(DataType::F32));
        let o0 = builder.add_instruction(AddOperation::new(), Vec::new(), vec![i0, i0], None).unwrap()[0];
        let program = builder
            .build::<Array, (Array, Array)>(vec![o0, o0], Placeholder, (Placeholder, Placeholder))
            .unwrap();
        let input = program.input().unwrap();
        let output = program.output().unwrap();
        assert_eq!(
            program.to_string(),
            indoc! {"
                lambda %0:f32[] .
                let %1:f32[] = add %0 %0
                in (%1, %1)
            "}
            .trim_end(),
        );
        assert!(matches!(input, Atom::Variable(r#type) if r#type == ArrayType::scalar(DataType::F32)));
        assert!(matches!(output.0, Atom::Variable(r#type) if r#type == ArrayType::scalar(DataType::F32)));
        assert!(matches!(output.1, Atom::Variable(r#type) if r#type == ArrayType::scalar(DataType::F32)));

        // Test a case where we have an output atom with no parent instruction.
        let mut builder = ProgramBuilder::<Array, ArrayOperation<Array>>::new();
        builder.add_input(ArrayType::scalar(DataType::F64));
        let o0 = builder.add_variable(ArrayType::scalar(DataType::F64));
        assert!(matches!(
            builder.build::<Array, Array>(vec![o0], Placeholder, Placeholder),
            Err(ProgramError::MalformedProgram(message)) if message == "variable atom has no owning instruction",
        ));

        // Test a case where we have an instruction input atom with no parent instruction.
        let mut builder = ProgramBuilder::<Array, ArrayOperation<Array>>::new();
        let i0 = builder.add_input(ArrayType::scalar(DataType::F64));
        let v0 = builder.add_variable(ArrayType::scalar(DataType::F64));
        let o0 = builder.add_instruction(AddOperation::new(), Vec::new(), vec![i0, v0], None).unwrap()[0];
        assert!(matches!(
            builder.build::<Array, Array>(vec![o0], Placeholder, Placeholder),
            Err(ProgramError::MalformedProgram(message)) if message == "variable atom has no owning instruction",
        ));
    }

    #[test]
    fn test_program_new_rejects_unbound_atoms() {
        // Test that an unbound program input atom is reported.
        let input = AtomId::new(0);
        let program = Program::<Array, ArrayOperation<Array>, Array, ()>::new(
            Placeholder,
            (),
            vec![Region::new(Vec::new(), vec![input], Vec::new(), Vec::new())],
            RegionId::new(0),
        );
        assert!(matches!(
            program,
            Err(ProgramError::UnboundAtomId { id }) if id == input,
        ));

        // Test that an unbound instruction output atom is reported.
        let input = AtomId::new(0);
        let missing_output = AtomId::new(1);
        let program = Program::<Array, ArrayOperation<Array>, Array, Array>::new(
            Placeholder,
            Placeholder,
            vec![Region::new(
                vec![Atom::Variable(ArrayType::scalar(DataType::F64))],
                vec![input],
                vec![input],
                vec![Instruction::new(NegOperation::new().into(), vec![input], vec![missing_output], Vec::new())],
            )],
            RegionId::new(0),
        );
        assert!(matches!(
            program,
            Err(ProgramError::UnboundAtomId { id }) if id == missing_output,
        ));
    }

    #[test]
    fn test_program_new_rejects_orphan_variable_outputs() {
        let output = AtomId::new(0);
        let region =
            Region::new(vec![Atom::Variable(ArrayType::scalar(DataType::F32))], Vec::new(), vec![output], Vec::new());
        assert!(matches!(
            Program::<Array, ArrayOperation<Array>, (), Array>::new(
                (),
                Placeholder,
                vec![region],
                RegionId::new(0),
            ),
            Err(ProgramError::MalformedProgram(message)) if message == "variable atom has no owning instruction",
        ));
    }

    #[test]
    fn test_program_new_rejects_cyclic_use_def_graphs() {
        // Every safe program construction path seals each region and validates definition-before-use. A cyclic graph
        // necessarily contains a forward use, so it is rejected before any rebuild can observe it.
        let scalar = ArrayType::scalar(DataType::F64);
        let region = Region::new(
            vec![Atom::Variable(scalar.clone()), Atom::Variable(scalar.clone()), Atom::Variable(scalar)],
            vec![AtomId::new(0)],
            vec![AtomId::new(1)],
            vec![
                Instruction::new(
                    AddOperation::new().into(),
                    vec![AtomId::new(0), AtomId::new(2)],
                    vec![AtomId::new(1)],
                    Vec::new(),
                ),
                Instruction::new(NegOperation::new().into(), vec![AtomId::new(1)], vec![AtomId::new(2)], Vec::new()),
            ],
        );
        assert_eq!(
            Program::<Array, ArrayOperation<Array>, Vec<Array>, Vec<Array>>::new(
                vec![Placeholder],
                vec![Placeholder],
                vec![region],
                RegionId::new(0),
            )
            .map(|_| ()),
            Err(ProgramError::MalformedProgram("variable atom has no owning instruction".to_string())),
        );
    }

    #[test]
    fn test_program_new_validates_boundaries() {
        let mut builder = ProgramBuilder::<Array, ArrayOperation<Array>>::new();
        let input = builder.add_input(ArrayType::scalar(DataType::F64));
        let program = builder.build::<Array, Array>(vec![input], Placeholder, Placeholder).unwrap();
        let entry = program.entry();
        let regions = program.regions.clone().into_regions();

        assert!(matches!(
            Program::<Array, ArrayOperation<Array>, Vec<Array>, Vec<Array>>::new(
                Vec::new(),
                vec![Placeholder],
                regions.clone(),
                entry,
            ),
            Err(ProgramError::InvalidInputCount { actual: 1, expected: 0 }),
        ));

        let mut unreachable_regions = regions;
        unreachable_regions.push(unreachable_regions[0].clone());
        assert!(matches!(
            Program::<Array, ArrayOperation<Array>, Vec<Array>, Vec<Array>>::new(
                vec![Placeholder],
                vec![Placeholder],
                unreachable_regions.clone(),
                RegionId::new(0),
            ),
            Err(ProgramError::MalformedProgram(message))
                if message == "entry region ^0 must be the final region in the arena",
        ));
        assert!(matches!(
            Program::<Array, ArrayOperation<Array>, Vec<Array>, Vec<Array>>::new(
                vec![Placeholder],
                vec![Placeholder],
                unreachable_regions,
                RegionId::new(1),
            ),
            Err(ProgramError::MalformedProgram(message))
                if message == "region ^0 is not reachable from the program entry region",
        ));
    }

    #[test]
    fn test_program_input_type() {
        let mut builder = ProgramBuilder::<Array, ArrayOperation<Array>>::new();
        let i0 = builder.add_input(ArrayType::scalar(DataType::F64));
        builder.add_input(ArrayType::scalar(DataType::F32));
        let program =
            builder.build::<(Array, Vec<Array>), Array>(vec![i0], (Placeholder, vec![Placeholder]), Placeholder);
        let program = program.unwrap();
        assert_eq!(
            program.input_type(),
            Ok((ArrayType::scalar(DataType::F64), vec![ArrayType::scalar(DataType::F32)])),
        );
    }

    #[test]
    fn test_program_output_type() {
        let mut builder = ProgramBuilder::<Array, ArrayOperation<Array>>::new();
        let i0 = builder.add_input(ArrayType::scalar(DataType::F64));
        let c0 = builder.add_constant(Array::scalar(3.0f32).unwrap());
        let program =
            builder.build::<Array, (Array, Vec<Array>)>(vec![i0, c0], Placeholder, (Placeholder, vec![Placeholder]));
        let program = program.unwrap();
        assert_eq!(
            program.output_type(),
            Ok((ArrayType::scalar(DataType::F64), vec![ArrayType::scalar(DataType::F32)])),
        );
    }

    #[test]
    fn test_program_instruction_by_output() {
        let mut builder = ProgramBuilder::<Array, ArrayOperation<Array>>::new();
        let input = builder.add_input(ArrayType::scalar(DataType::F64));
        let constant = builder.add_constant(Array::scalar(3.0f64).unwrap());
        let scaled = builder.add_instruction(NegOperation::new(), Vec::new(), vec![input], None).unwrap()[0];
        let output = builder.add_instruction(AddOperation::new(), Vec::new(), vec![scaled, constant], None).unwrap()[0];
        let dead_output = builder.add_instruction(NegOperation::new(), Vec::new(), vec![input], None).unwrap()[0];
        let program = builder.build::<Array, Array>(vec![output], Placeholder, Placeholder).unwrap();

        assert_eq!(
            program.instruction_by_output(),
            vec![
                None,    // `input`
                None,    // `constant`
                Some(0), // `scaled`
                Some(1), // `output`
                Some(2), // `dead_output`
            ],
        );
        assert_eq!(dead_output, AtomId::new(4));
    }

    #[test]
    fn test_program_atom_use_counts() {
        let scalar = ArrayType::scalar(DataType::F64);
        let mut branch = ProgramBuilder::<Array, ArrayOperation<Array>>::new();
        let input = branch.add_input(scalar.clone());
        let doubled = branch.add_instruction(AddOperation::new(), Vec::new(), vec![input, input], None).unwrap()[0];
        let branch = branch.build::<Array, Array>(vec![doubled], Placeholder, Placeholder).unwrap();

        let mut builder = ProgramBuilder::<Array, ArrayOperation<Array>>::new();
        let predicate = builder.add_input(ArrayType::scalar(DataType::Boolean));
        let value = builder.add_input(scalar);
        let constant = builder.add_constant(Array::scalar(3f64).unwrap());
        let doubled = builder.add_instruction(AddOperation::new(), Vec::new(), vec![value, value], None).unwrap()[0];
        let branch = builder.import_program(branch);
        let selected = builder
            .add_instruction(ConditionOperation::new(), vec![branch, branch], vec![predicate, doubled], None)
            .unwrap()[0];
        let output =
            builder.add_instruction(AddOperation::new(), Vec::new(), vec![selected, constant], None).unwrap()[0];
        builder.add_instruction(NegOperation::new(), Vec::new(), vec![constant], None).unwrap();
        let program = builder
            .build::<(Array, Array), (Array, Array)>(
                vec![output, output],
                (Placeholder, Placeholder),
                (Placeholder, Placeholder),
            )
            .unwrap();
        assert_eq!(
            program.to_string(),
            indoc! {"
                lambda %0:bool[], %1:f64[] .
                let %2:f64[] = const 3.0
                    %3:f64[] = add %1 %1
                    %4:f64[] = condition %0 %3 [
                        true=^0={
                            lambda %0:f64[] .
                            let %1:f64[] = add %0 %0
                            in (%1)
                        },
                        false=^0,
                    ]
                    %5:f64[] = add %4 %2
                    %6:f64[] = neg %2
                in (%5, %5)"},
        );
        assert_eq!(
            program.atom_use_counts(),
            vec![
                1, // The predicate feeds only the condition; uses inside its shared branch are excluded.
                2, // Both inputs of the first addition count separately.
                2, // The constant feeds both the live addition and the unused negation.
                1, // The doubled value feeds the condition.
                1, // The selected value feeds the final addition.
                0, // Returning the result twice adds no instruction input uses.
                0, // The unused negation result has no uses.
            ],
        );
    }

    #[test]
    fn test_program_live_sets() {
        let program = liveness_program();
        let dead_output = program.instructions()[2].outputs()[0];
        let live_sets = program.live_sets();
        assert_eq!(
            live_sets.atoms(),
            &[
                true,  // `live_input`
                false, // `dead_input`
                true,  // `live_constant`
                false, // `dead_constant`
                true,  // `scaled`
                true,  // `output`
                false, // `dead_output`
            ],
        );
        assert_eq!(
            live_sets.instructions(),
            &[
                true,  // `scaled`
                true,  // `output`
                false, // `dead_output`
            ],
        );
        assert_eq!(dead_output, AtomId::new(6));
    }

    #[test]
    fn test_program_live_sets_with() {
        let program = liveness_program();
        let live_sets = program
            .live_sets_with(|_, instruction, _, input_liveness| {
                input_liveness.resize(instruction.inputs().len(), false);
                if let Some(first_input_liveness) = input_liveness.first_mut() {
                    *first_input_liveness = true;
                }
                Ok(())
            })
            .unwrap();
        assert_eq!(
            live_sets.atoms(),
            &[
                true,  // `live_input`
                false, // `dead_input`
                false, // `live_constant` (dropped: only the first `add` input stays live)
                false, // `dead_constant`
                true,  // `scaled`
                true,  // `output`
                false, // `dead_output`
            ],
        );
        assert_eq!(live_sets.instructions(), &[true, true, false]);
    }

    #[test]
    fn test_program_live_sets_for_atoms() {
        let program = liveness_program();
        let scaled = program.instructions()[0].outputs()[0];
        let live_sets = program.live_sets_for_atoms(&[scaled]).unwrap();
        assert_eq!(
            live_sets.atoms(),
            &[
                true,  // `live_input`
                false, // `dead_input`
                false, // `live_constant`
                false, // `dead_constant`
                true,  // `scaled`
                false, // `output`
                false, // `dead_output`
            ],
        );
        assert_eq!(
            live_sets.instructions(),
            &[
                true,  // `scaled`
                false, // `output`
                false, // `dead_output`
            ],
        );
        assert!(matches!(
            program.live_sets_for_atoms(&[AtomId::new(99)]),
            Err(ProgramError::UnboundAtomId { id }) if id == AtomId::new(99),
        ));
    }

    #[test]
    fn test_program_live_sets_for_atoms_with() {
        let program = liveness_program();
        let live_input = program.input_ids()[0];
        let dead_input = program.input_ids()[1];
        let scaled = program.instructions()[0].outputs()[0];
        let propagation_calls = Cell::new(0);
        let live_sets = program
            .live_sets_for_atoms_with(&[scaled], |source_program, instruction, output_liveness, input_liveness| {
                assert_eq!(source_program.input_ids(), &[live_input, dead_input]);
                assert_eq!(instruction.outputs(), &[scaled]);
                assert_eq!(output_liveness, &[true]);
                assert!(input_liveness.is_empty());
                propagation_calls.set(propagation_calls.get() + 1);
                input_liveness.resize(instruction.inputs().len(), true);
                Ok(())
            })
            .unwrap();
        assert_eq!(propagation_calls.get(), 1);
        assert_eq!(
            live_sets.atoms(),
            &[
                true,  // `live_input`
                false, // `dead_input`
                false, // `live_constant`
                false, // `dead_constant`
                true,  // `scaled`
                false, // `output`
                false, // `dead_output`
            ],
        );
        assert_eq!(live_sets.instructions(), &[true, false, false]);
    }

    #[test]
    fn test_program_output_dependence() {
        // The program maps `[index, left, right]` to `[index, left + right, index * index, right]`. The outputs that
        // depend on `right` are `left + right` and `right`, while `index * index` depends only on `index`.
        let mut builder = ProgramBuilder::<Array, ArrayOperation<Array>>::new();
        let index = builder.add_input(ArrayType::scalar(DataType::F64));
        let left = builder.add_input(ArrayType::scalar(DataType::F64));
        let right = builder.add_input(ArrayType::scalar(DataType::F64));
        let sum = builder.add_instruction(AddOperation::new(), Vec::new(), vec![left, right], None).unwrap()[0];
        let square = builder.add_instruction(MulOperation::new(), Vec::new(), vec![index, index], None).unwrap()[0];
        let program = builder
            .build::<Vec<Array>, Vec<Array>>(
                vec![index, sum, square, right],
                vec![Placeholder; 3],
                vec![Placeholder; 4],
            )
            .unwrap();
        assert_eq!(program.output_dependence(&[2]), Ok(vec![false, true, false, true]));
        assert_eq!(program.output_dependence(&[0, 2]), Ok(vec![true, true, true, true]));
        assert_eq!(program.output_dependence(&[]), Ok(vec![false; 4]));
        assert!(matches!(
            program.output_dependence(&[3]),
            Err(ProgramError::InvalidArgument { message })
                if message == "input index 3 is out of range for a program with 3 inputs",
        ));

        // Values can flow through writes into references, which data flow does not track, so every output of a program
        // that holds a reference counts as dependent, including `index`, which reads no selected input. An explicitly
        // zero output is the exception, because it is zero regardless of every input.
        let mut builder = ProgramBuilder::<TestValue, TestIrOperation>::new();
        let index = builder.add_input(ArrayType::scalar(DataType::I64).into());
        builder.add_input(ArrayType::scalar(DataType::F32).into());
        let reference = builder.add_input(ReferenceType::new(ArrayType::scalar(DataType::F32)).into());
        let read =
            builder.add_instruction(ReferenceReadOperation::new(), Vec::new(), vec![reference], None).unwrap()[0];
        let zero = builder
            .add_instruction(ZeroLikeOperation::<ArrayIrType>::new(), Vec::new(), vec![read], None)
            .unwrap()[0];
        let program = builder
            .build::<Vec<TestValue>, Vec<TestValue>>(
                vec![index, read, zero],
                vec![Placeholder; 3],
                vec![Placeholder; 3],
            )
            .unwrap();
        assert_eq!(program.output_dependence(&[1]), Ok(vec![true, true, false]));
    }

    #[test]
    fn test_program_instruction_effects() {
        /// Pure test operation whose attached region is transform metadata rather than an executable computation.
        #[derive(Clone, Debug)]
        enum DormantRegionOperation {
            Dormant,
            Effectful,
        }

        impl Operation for DormantRegionOperation {
            type Type = ArrayType;

            fn name(&self) -> &'static str {
                match self {
                    Self::Dormant => "dormant_region",
                    Self::Effectful => "effectful",
                }
            }

            fn region_slots(&self) -> &'static [RegionSlot] {
                match self {
                    Self::Dormant => const { &[RegionSlot::rule("rule")] },
                    Self::Effectful => &[],
                }
            }

            fn infer_output_types(
                &self,
                input_types: &[ArrayType],
                _region_interfaces: &[RegionInterface<ArrayType>],
            ) -> Result<Vec<ArrayType>, TypeError> {
                check_count!("input", input_types, 1, TypeError);
                Ok(input_types.to_vec())
            }

            fn effects(&self) -> Cow<'_, Effects> {
                Cow::Owned(Effects::explicit(if matches!(self, Self::Effectful) {
                    EffectClasses::single(EffectClass::OrderedIo)
                } else {
                    EffectClasses::NONE
                }))
            }
        }

        // An instruction whose operation is pure but whose attached region contains an effectful instruction reports
        // impure effects, while a sibling pure instruction stays pure. Using ordered state here also pins the effect
        // class that pre-discharge simplification and rematerialization rely on.
        let mut builder = ProgramBuilder::<Array, TestRegionOperation>::new();
        let mut region_builder = ProgramBuilder::<Array, TestRegionOperation>::new();
        let region_input = region_builder.add_input(ArrayType::scalar(DataType::F64));
        let region_output = region_builder
            .add_instruction(
                TestRegionOperation::Effectful(EffectClass::OrderedState),
                Vec::new(),
                vec![region_input],
                None,
            )
            .unwrap()[0];
        let region_program = region_builder
            .build::<Vec<Array>, Vec<Array>>(vec![region_output], vec![Placeholder], vec![Placeholder])
            .unwrap();
        let sealed = builder.import_region(region_program.entry_region_ref());
        let input = builder.add_input(ArrayType::scalar(DataType::F64));
        let with_regions = builder
            .add_instruction(
                TestRegionOperation::WithRegions(const { &[RegionSlot::computation("body")] }),
                vec![sealed],
                vec![input],
                None,
            )
            .unwrap()[0];
        let output = builder
            .add_instruction(TestRegionOperation::Add, Vec::new(), vec![input, with_regions], None)
            .unwrap();
        let output = output[0];
        let program =
            builder.build::<Vec<Array>, Vec<Array>>(vec![output], vec![Placeholder], vec![Placeholder]).unwrap();
        let entry = program.entry();
        let effects = program.instruction_effects(InstructionId::new(entry, 0)).unwrap();
        assert_eq!(effects.classes(), EffectClasses::single(EffectClass::OrderedState));
        assert!(effects.has_observable_effects_when_unused());
        let effects = program.instruction_effects(InstructionId::new(entry, 1)).unwrap();
        assert_eq!(effects.classes(), EffectClasses::NONE);
        assert!(!effects.has_observable_effects_when_unused());
        let effects = program.effects();
        assert_eq!(effects.classes(), EffectClasses::single(EffectClass::OrderedState));
        assert!(effects.has_observable_effects_when_unused());
        assert_eq!(
            std::fmt::from_fn(|formatter| program.render(formatter, 0, ProgramRenderingMode::WithEffects)).to_string(),
            indoc! {"
                lambda %0:f64[] .
                let %1:f64[] = with_regions %0 [
                    body={
                        lambda %0:f64[] .
                        let %1:f64[] = effectful %0 ; effects=[ordered_state]
                        in (%1)
                    },
                ] ; effects=[ordered_state]
                    %2:f64[] = add %0 %1
                in (%2)
            "}
            .trim_end(),
        );

        // Effect classes in transform-only rule regions are dormant during ordinary execution and therefore
        // do not make the containing instruction or program effectful.
        let mut rule_builder = ProgramBuilder::<Array, DormantRegionOperation>::new();
        let rule_input = rule_builder.add_input(ArrayType::scalar(DataType::F64));
        let rule_output = rule_builder
            .add_instruction(DormantRegionOperation::Effectful, Vec::new(), vec![rule_input], None)
            .unwrap()[0];
        let rule_program = rule_builder.build::<Array, Array>(vec![rule_output], Placeholder, Placeholder).unwrap();
        let mut builder = ProgramBuilder::<Array, DormantRegionOperation>::new();
        let dormant = builder.import_region(rule_program.entry_region_ref());
        let input = builder.add_input(ArrayType::scalar(DataType::F64));
        let output =
            builder.add_instruction(DormantRegionOperation::Dormant, vec![dormant], vec![input], None).unwrap()[0];
        let program = builder.build::<Array, Array>(vec![output], Placeholder, Placeholder).unwrap();
        let effects = program.instruction_effects(InstructionId::new(program.entry(), 0)).unwrap();
        assert_eq!(effects.classes(), EffectClasses::NONE);
        assert!(!effects.has_observable_effects_when_unused());
        let effects = program.effects();
        assert_eq!(effects.classes(), EffectClasses::NONE);
        assert!(!effects.has_observable_effects_when_unused());
        assert_eq!(
            std::fmt::from_fn(|formatter| program.render(formatter, 0, ProgramRenderingMode::WithEffects)).to_string(),
            indoc! {"
                lambda %0:f64[] .
                let %1:f64[] = dormant_region %0 [
                    rule={
                        lambda %0:f64[] .
                        let %1:f64[] = effectful %0 ; effects=[ordered_io]
                        in (%1)
                    },
                ]
                in (%1)
            "}
            .trim_end(),
        );
    }

    #[test]
    fn test_program_map_operations() {
        let mut builder = ProgramBuilder::<Array, ArrayOperation<Array>>::new();
        let input = builder.add_input(ArrayType::scalar(DataType::F64));
        let constant = builder.add_constant(Array::scalar(3.0f64).unwrap());
        let negated = builder.add_instruction(NegOperation::new(), Vec::new(), vec![input], None).unwrap()[0];
        let combined =
            builder.add_instruction(AddOperation::new(), Vec::new(), vec![negated, constant], None).unwrap()[0];
        let output = builder
            .add_instruction(
                CompareOperation::new(ComparisonDirection::LessThan),
                Vec::new(),
                vec![combined, constant],
                None,
            )
            .unwrap()[0];
        let program = builder.build::<Array, Array>(vec![output], Placeholder, Placeholder).unwrap();

        // `map_operations` rebuilds the value graph while rewriting operations: the binary `add` is replaced by a
        // different operation (`mul`), the `compare` payload field is rewritten in place (its direction is flipped),
        // and the unary `neg` is forwarded unchanged. The atom table and rendered structure are preserved.
        let mapped = program
            .map_operations(|operation| {
                Ok::<_, ProgramError>(match operation {
                    ArrayOperation::Compare(operation) => {
                        assert_eq!(operation.direction(), ComparisonDirection::LessThan);
                        ArrayOperation::Compare(CompareOperation::new(ComparisonDirection::GreaterThan))
                    }
                    ArrayOperation::Add(_) => ArrayOperation::Mul(MulOperation::new()),
                    operation => operation.clone(),
                })
            })
            .unwrap();

        // Original: `(-input + 3) < 3`, so for `input = 2` this is `1 < 3 = true`.
        assert_eq!(program.interpret(Array::scalar(2.0f64).unwrap()), Ok(Array::scalar(true).unwrap()));
        // Mapped: `(-input * 3) > 3`, so for `input = 2` this is `-6 > 3 = false`.

        assert_eq!(mapped.interpret(Array::scalar(2.0f64).unwrap()), Ok(Array::scalar(false).unwrap()));

        assert_eq!(
            program.to_string(),
            indoc! {"
                lambda %0:f64[] .
                let %1:f64[] = const 3.0
                    %2:f64[] = neg %0
                    %3:f64[] = add %2 %1
                    %4:bool[] = compare [direction=LessThan] %3 %1
                in (%4)
            "}
            .trim_end(),
        );

        assert_eq!(
            mapped.to_string(),
            indoc! {"
                lambda %0:f64[] .
                let %1:f64[] = const 3.0
                    %2:f64[] = neg %0
                    %3:f64[] = mul %2 %1
                    %4:bool[] = compare [direction=GreaterThan] %3 %1
                in (%4)
            "}
            .trim_end(),
        );
    }

    #[test]
    fn test_program_to_flat_program() {
        let mut builder = ProgramBuilder::<Array, ArrayOperation<Array>>::new();
        let i0 = builder.add_input(ArrayType::scalar(DataType::F64));
        let i1 = builder.add_input(ArrayType::scalar(DataType::F64));
        let v0 = builder.add_instruction(NegOperation::new(), Vec::new(), vec![i0], None).unwrap()[0];
        let o0 = builder.add_instruction(AddOperation::new(), Vec::new(), vec![v0, i1], None).unwrap()[0];
        let program =
            builder.build::<(Array, Array), Array>(vec![o0], (Placeholder, Placeholder), Placeholder).unwrap();

        let flat_program = program.to_flat_program();
        assert_eq!(flat_program.input_structure(), &vec![Placeholder, Placeholder]);
        assert_eq!(flat_program.output_structure(), &vec![Placeholder]);
        assert_eq!(
            flat_program.interpret(vec![Array::scalar(2.0).unwrap(), Array::scalar(3.0).unwrap()]),
            Ok(vec![Array::scalar(1.0).unwrap()]),
        );
    }

    #[test]
    fn test_program_into_flat_program() {
        let mut builder = ProgramBuilder::<Array, ArrayOperation<Array>>::new();
        let i0 = builder.add_input(ArrayType::scalar(DataType::F64));
        let i1 = builder.add_input(ArrayType::scalar(DataType::F64));
        let v0 = builder.add_instruction(NegOperation::new(), Vec::new(), vec![i0], None).unwrap()[0];
        let o0 = builder.add_instruction(AddOperation::new(), Vec::new(), vec![v0, i1], None).unwrap()[0];
        let program =
            builder.build::<(Array, Array), Array>(vec![o0], (Placeholder, Placeholder), Placeholder).unwrap();

        let flat_program = program.into_flat_program();
        assert_eq!(flat_program.input_structure(), &vec![Placeholder, Placeholder]);
        assert_eq!(flat_program.output_structure(), &vec![Placeholder]);
        assert_eq!(
            flat_program.interpret(vec![Array::scalar(2.0).unwrap(), Array::scalar(3.0).unwrap()]),
            Ok(vec![Array::scalar(1.0).unwrap()]),
        );
    }

    #[test]
    fn test_program_restructured() {
        let mut builder = ProgramBuilder::<Array, ArrayOperation<Array>>::new();
        let input = builder.add_input(ArrayType::scalar(DataType::F64));
        let program = builder.build::<Array, Array>(vec![input], Placeholder, Placeholder).unwrap();
        assert!(matches!(
            program.to_flat_program().restructured::<Vec<Array>, Vec<Array>>(Vec::new(), vec![Placeholder]),
            Err(ProgramError::InvalidInputCount { actual: 1, expected: 0 }),
        ));
    }

    #[test]
    fn test_program_into_unprojected() {
        let dynamic_dimension = DimensionVariable::new("elements", DimensionBounds::new(1, Some(8)).unwrap());
        let array_type = ArrayType::new(DataType::F64, Shape::new(vec![Dimension::Dynamic(dynamic_dimension)]));

        // Build a scan body containing a while loop so un-projection must recursively promote
        // all three control-flow carriers.
        let mut while_condition_builder = ProgramBuilder::<Array, ArrayOperation<Array>>::new();
        let while_condition_input = while_condition_builder.add_input(ArrayType::scalar(DataType::F64));
        let false_predicate = while_condition_builder.add_constant(Array::scalar(false).unwrap());
        let while_condition = while_condition_builder
            .build::<Vec<Array>, Vec<Array>>(vec![false_predicate], vec![Placeholder], vec![Placeholder])
            .unwrap();
        assert_eq!(while_condition.input_ids(), &[while_condition_input]);

        let mut while_body_builder = ProgramBuilder::<Array, ArrayOperation<Array>>::new();
        let while_body_input = while_body_builder.add_input(ArrayType::scalar(DataType::F64));
        let while_body = while_body_builder
            .build::<Vec<Array>, Vec<Array>>(vec![while_body_input], vec![Placeholder], vec![Placeholder])
            .unwrap();

        let mut scan_body_builder = ProgramBuilder::<Array, ArrayOperation<Array>>::new();
        scan_body_builder.add_input(ArrayType::scalar(DataType::I64));
        let scan_carry = scan_body_builder.add_input(ArrayType::scalar(DataType::F64));
        let scan_element = scan_body_builder.add_input(ArrayType::scalar(DataType::F64));
        let while_condition_region = scan_body_builder.import_program(while_condition);
        let while_body_region = scan_body_builder.import_program(while_body);
        let next_carry = scan_body_builder
            .add_instruction(
                WhileOperation::new().with_iteration_bound(1).unwrap(),
                vec![while_condition_region, while_body_region],
                vec![scan_carry],
                None,
            )
            .unwrap()[0];
        let scan_body = scan_body_builder
            .build::<Vec<Array>, Vec<Array>>(
                vec![next_carry, scan_element],
                vec![Placeholder; 3],
                vec![Placeholder, Placeholder],
            )
            .unwrap();

        // Build one branch and attach the same imported region to both condition slots. The branch's dynamic type
        // exercises identity preservation, while the otherwise-unused entry constant exercises value lifting.
        let mut branch_builder = ProgramBuilder::<Array, ArrayOperation<Array>>::new();
        let branch_input = branch_builder.add_input(array_type.clone());
        let branch_output =
            branch_builder.add_instruction(NegOperation::new(), Vec::new(), vec![branch_input], None).unwrap()[0];
        let scan_carry = branch_builder.add_constant(Array::scalar(1.0_f64).unwrap());
        let scan_stack = branch_builder.add_constant(Array::vector(vec![2.0_f64, 3.0]).unwrap());
        let scan_body_region = branch_builder.import_program(scan_body);
        branch_builder
            .add_instruction(
                ScanOperation::<ArrayType>::new(1, 2).with_reverse(true).with_unroll(2).unwrap(),
                vec![scan_body_region],
                vec![scan_carry, scan_stack],
                None,
            )
            .unwrap();
        let branch = branch_builder
            .build::<Vec<Array>, Vec<Array>>(vec![branch_output], vec![Placeholder], vec![Placeholder])
            .unwrap();

        let mut builder = ProgramBuilder::<Array, ArrayOperation<Array>>::new();
        let predicate = builder.add_input(ArrayType::scalar(DataType::Boolean));
        let input = builder.add_input(array_type.clone());
        let constant = builder.add_constant(Array::scalar(2.0_f64).unwrap());
        let shared_branch = builder.import_program(branch);
        let output = builder
            .add_instruction(
                ConditionOperation::<ArrayType>::new(),
                vec![shared_branch, shared_branch],
                vec![predicate, input],
                None,
            )
            .unwrap()[0];
        let source = builder
            .build::<(Array, Array), Array>(vec![output], (Placeholder, Placeholder), Placeholder)
            .unwrap();
        let source_signature = source.type_identity_signature().clone();
        let source_effects = source.effects();
        let source_region_count = source.regions().len();
        let source_entry = source.entry();
        let source_structure = source
            .regions()
            .iter()
            .map(|region| {
                (
                    region.atoms().len(),
                    region.input_ids().to_vec(),
                    region.output_ids().to_vec(),
                    region
                        .instructions()
                        .iter()
                        .map(|instruction| {
                            (
                                instruction.inputs().to_vec(),
                                instruction.outputs().to_vec(),
                                instruction.regions().to_vec(),
                            )
                        })
                        .collect::<Vec<_>>(),
                )
            })
            .collect::<Vec<_>>();

        let array_ir: Program<
            ArrayIrValue<Array>,
            ArrayIrOperation<Array>,
            (ArrayIrValue<Array>, ArrayIrValue<Array>),
            ArrayIrValue<Array>,
        > = source.into_unprojected().unwrap();

        assert_eq!(
            array_ir.input_types(),
            vec![ArrayIrType::Array(ArrayType::scalar(DataType::Boolean)), ArrayIrType::Array(array_type.clone()),],
        );
        assert_eq!(array_ir.output_types(), vec![ArrayIrType::Array(array_type)]);
        assert_eq!(array_ir.input_structure(), &(Placeholder, Placeholder));
        assert_eq!(array_ir.output_structure(), &Placeholder);
        assert_eq!(array_ir.effects(), source_effects);
        assert_eq!(array_ir.type_identity_signature(), &source_signature);
        assert_eq!(array_ir.regions().len(), source_region_count);
        assert_eq!(array_ir.entry(), source_entry);
        for ((atom_count, input_ids, output_ids, instructions), region) in
            source_structure.iter().zip(array_ir.regions().iter())
        {
            assert_eq!(region.atoms().len(), *atom_count);
            assert_eq!(region.input_ids(), input_ids);
            assert_eq!(region.output_ids(), output_ids);
            assert_eq!(region.instructions().len(), instructions.len());
            for ((inputs, outputs, regions), instruction) in instructions.iter().zip(region.instructions()) {
                assert_eq!(instruction.inputs(), inputs);
                assert_eq!(instruction.outputs(), outputs);
                assert_eq!(instruction.regions(), regions);
            }
        }

        let entry = array_ir.entry_region();
        assert_eq!(entry.instructions().len(), 1);
        let branch_region = entry.instructions()[0].regions()[0];
        assert_eq!(entry.instructions()[0].regions(), &[branch_region, branch_region]);
        assert!(matches!(entry.instructions()[0].operation(), ArrayIrOperation::Condition(_),));
        assert!(matches!(
            &entry.atoms()[constant.index()],
            Atom::Constant(ArrayIrValue::Array(value)) if value == &Array::scalar(2.0_f64).unwrap(),
        ));
        let branch = array_ir.region(branch_region).unwrap();
        assert!(matches!(branch.instructions()[0].operation(), ArrayIrOperation::Array(ArrayOperation::Neg(_))));
        let scan_instruction = branch
            .instructions()
            .iter()
            .find(|instruction| matches!(instruction.operation(), ArrayIrOperation::Scan(_)))
            .unwrap();
        let ArrayIrOperation::Scan(scan) = scan_instruction.operation() else {
            unreachable!();
        };
        assert_eq!(scan.carry_count(), 1);
        assert_eq!(scan.iteration_count(), &Dimension::Static(2));
        assert!(scan.reverse());
        assert_eq!(scan.unroll(), 2);
        let scan_body = array_ir.region(scan_instruction.regions()[0]).unwrap();
        let while_instruction = scan_body
            .instructions()
            .iter()
            .find(|instruction| matches!(instruction.operation(), ArrayIrOperation::While(_)))
            .unwrap();
        assert_eq!(while_instruction.regions().len(), 2);
        assert!(matches!(while_instruction.operation(), ArrayIrOperation::While(_)));
    }

    #[test]
    fn test_program_into_simplified() {
        let mut builder = ProgramBuilder::<Array, ArrayOperation<Array>>::new();
        let i0 = builder.add_input(ArrayType::scalar(DataType::F64));
        let c0 = builder.add_constant(Array::scalar(2.0f64).unwrap());
        let c1 = builder.add_constant(Array::scalar(3.0f64).unwrap());
        let _ = builder.add_instruction(AddOperation::new(), Vec::new(), vec![i0, c0], None).unwrap()[0];
        let v1 = builder.add_instruction(AddOperation::new(), Vec::new(), vec![i0, c1], None).unwrap()[0];
        let program = builder
            .build::<Array, (Array, Array)>(vec![v1, v1], Placeholder, (Placeholder, Placeholder))
            .unwrap();
        let simplified = program.clone().into_simplified().unwrap();

        assert_eq!(c0, AtomId::new(1));
        assert_eq!(
            simplified.interpret(Array::scalar(2.0f64).unwrap()),
            Ok((Array::scalar(5.0f64).unwrap(), Array::scalar(5.0f64).unwrap()))
        );
        assert_eq!(
            simplified.to_string(),
            indoc! {"
                lambda %0:f64[] .
                let %1:f64[] = const 3.0
                    %2:f64[] = add %0 %1
                in (%2, %2)
            "}
            .trim_end(),
        );
        assert_eq!(
            program.to_string(),
            indoc! {"
                lambda %0:f64[] .
                let %1:f64[] = const 2.0
                    %2:f64[] = const 3.0
                    %3:f64[] = add %0 %1
                    %4:f64[] = add %0 %2
                in (%4, %4)
            "}
            .trim_end(),
        );

        // The pure program above reports no effects, and simplification removed its dead `add` as asserted. Effectful
        // instructions, in contrast, are kept alive by simplification even when they are dead code: nothing consumes
        // the print's output below, so only its effect keeps it in the simplified program.
        let effects = program.effects();
        assert_eq!(effects.classes(), EffectClasses::NONE);
        assert!(!effects.has_observable_effects_when_unused());
        let build = || {
            let mut builder = ProgramBuilder::<Array, ArrayOperation<Array>>::new();
            let input = builder.add_input(ArrayType::scalar(DataType::F64));
            let doubled =
                builder.add_instruction(AddOperation::new(), Vec::new(), vec![input, input], None).unwrap()[0];
            let _printed = builder.add_instruction(PrintOperation::new("x"), Vec::new(), vec![input], None).unwrap()[0];
            builder.build::<Array, Array>(vec![doubled], Placeholder, Placeholder).unwrap()
        };
        let effectful = build();
        let effects = effectful.effects();
        assert_eq!(effects.classes(), EffectClasses::single(EffectClass::OrderedIo));
        assert!(effects.has_observable_effects_when_unused());
        let expected = indoc! {"
            lambda %0:f64[] .
            let %1:f64[] = add %0 %0
                %2:f64[] = print [label=x] %0
            in (%1)
        "}
        .trim_end();
        assert_eq!(effectful.into_simplified().unwrap().to_string(), expected);

        // An effectful instruction with no outputs must still render with an empty binding and remain rooted as
        // there is no output atom from which rendering or simplification could discover it.
        let build_zero_output_effect = || {
            let mut builder = ProgramBuilder::<Array, ZeroOutputEffectOperation>::new();
            let input = builder.add_input(ArrayType::scalar(DataType::F64));
            assert!(
                builder
                    .add_instruction(ZeroOutputEffectOperation, Vec::new(), vec![input], None)
                    .unwrap()
                    .is_empty()
            );
            builder.build::<Array, Vec<Array>>(Vec::new(), Placeholder, Vec::new()).unwrap()
        };
        let zero_output_effect = build_zero_output_effect();
        assert_eq!(
            zero_output_effect.to_string(),
            indoc! {"
                lambda %0:f64[] .
                let () = zero_output_effect %0
                in ()
            "}
            .trim_end(),
        );
        assert_eq!(zero_output_effect.into_simplified().unwrap().instructions().len(), 1);
    }

    #[test]
    fn test_program_into_simplified_preserves_identity_without_rebuilding() {
        let mut builder = ProgramBuilder::<Array, ArrayOperation<Array>>::new();
        let input = builder.add_input(ArrayType::scalar(DataType::F64));
        let constant = builder.add_constant(Array::scalar(2.0f64).unwrap());
        let first = builder.add_instruction(AddOperation::new(), Vec::new(), vec![input, constant], None).unwrap()[0];
        let second = builder.add_instruction(NegOperation::new(), Vec::new(), vec![first], None).unwrap()[0];
        let program = builder
            .build::<Vec<Array>, Vec<Array>>(vec![second, first, constant], vec![Placeholder], vec![Placeholder; 3])
            .unwrap();
        let expected = program.to_string();
        assert!(program.simplification_is_identity());
        assert_eq!(program.into_simplified().unwrap().to_string(), expected);
    }

    #[test]
    fn test_program_into_simplified_identity_keeps_program_order() {
        let mut builder = ProgramBuilder::<Array, ArrayOperation<Array>>::new();
        let input = builder.add_input(ArrayType::scalar(DataType::F64));
        let first = builder.add_instruction(NegOperation::new(), Vec::new(), vec![input], None).unwrap()[0];
        let second = builder.add_instruction(AddOperation::new(), Vec::new(), vec![input, input], None).unwrap()[0];
        let program = builder
            .build::<Vec<Array>, Vec<Array>>(vec![second, first], vec![Placeholder], vec![Placeholder; 2])
            .unwrap();

        // The outputs name the instructions against program order. Simplification keeps program order, so this
        // program is already in simplified form.
        assert!(program.simplification_is_identity());
        let simplified = program.into_simplified().unwrap();
        assert_eq!(
            simplified.to_string(),
            indoc! {"
                lambda %0:f64[] .
                let %1:f64[] = neg %0
                    %2:f64[] = add %0 %0
                in (%2, %1)
            "}
            .trim_end(),
        );
        assert!(simplified.simplification_is_identity());
    }

    #[test]
    fn test_program_into_simplified_identity_compacts_unreachable_regions() {
        let mut builder = ProgramBuilder::<Array, ArrayOperation<Array>>::new();
        let input = builder.add_input(ArrayType::scalar(DataType::F64));
        let output = builder.add_instruction(NegOperation::new(), Vec::new(), vec![input], None).unwrap()[0];
        let mut program =
            builder.build::<Vec<Array>, Vec<Array>>(vec![output], vec![Placeholder], vec![Placeholder]).unwrap();
        let expected = program.to_string();

        // Published programs reject orphan regions. Construct this malformed private fixture explicitly to ensure
        // that the identity preflight still honors simplification's compaction when an arena contains one.
        let root = program.entry_region().clone();
        program.regions = RegionArena::from_regions(vec![root.clone(), root]).unwrap();
        program.entry = RegionId::new(1);
        assert_eq!(program.regions.simplification_is_identity(RegionId::new(0)), Some(true));
        assert_eq!(program.regions.simplification_is_identity(program.entry), Some(true));
        assert!(!program.simplification_is_identity());
        let simplified = program.into_simplified().unwrap();
        assert_eq!(simplified.regions().len(), 1);
        assert_eq!(simplified.entry(), RegionId::new(0));
        assert_eq!(simplified.to_string(), expected);
    }

    #[test]
    fn test_program_into_simplified_identity_preserves_boundary_count_errors() {
        let mut program = wide_forwarding_program();
        program.input_structure.push(Placeholder);
        program.output_structure.push(Placeholder);
        assert!(matches!(
            program.clone().into_simplified(),
            Err(ProgramError::InvalidInputCount { actual: 1, expected: 2 }),
        ));

        program.input_structure.pop();
        assert!(matches!(
            program.into_simplified(),
            Err(ProgramError::InvalidOutputCount { actual: 128, expected: 129 }),
        ));
    }

    #[test]
    fn test_program_into_simplified_preserves_ordered_state_in_program_order() {
        let build = || {
            let mut builder = ProgramBuilder::<Array, TestOrderedStateOperation>::new();
            let input = builder.add_input(ArrayType::scalar(DataType::F64));
            let first =
                builder.add_instruction(TestOrderedStateOperation::State(0), Vec::new(), vec![input], None).unwrap()[0];
            builder.add_instruction(TestOrderedStateOperation::Pure, Vec::new(), vec![first], None).unwrap();
            builder.add_instruction(TestOrderedStateOperation::State(1), Vec::new(), vec![input], None).unwrap();
            builder.build::<Array, Array>(vec![input], Placeholder, Placeholder).unwrap()
        };

        // Both state results are dead and the pure instruction between them is dead. The state effect alone retains
        // both accesses, and their ordinals prove that simplification preserves source order.
        let expected = vec![TestOrderedStateOperation::State(0), TestOrderedStateOperation::State(1)];
        assert_eq!(
            build()
                .into_simplified()
                .unwrap()
                .instructions()
                .iter()
                .map(|instruction| instruction.operation().clone())
                .collect::<Vec<_>>(),
            expected,
        );
    }

    #[test]
    fn test_program_into_simplified_keeps_program_order_around_effects() {
        // The first pure instruction precedes the state access, and only the output of the program uses its result.
        // Simplification removes the dead pure instruction and never moves the instructions that it keeps, so the
        // live pure instruction stays ahead of the access.
        let mut builder = ProgramBuilder::<Array, TestOrderedStateOperation>::new();
        let input = builder.add_input(ArrayType::scalar(DataType::F64));
        let output =
            builder.add_instruction(TestOrderedStateOperation::Pure, Vec::new(), vec![input], None).unwrap()[0];
        builder.add_instruction(TestOrderedStateOperation::Pure, Vec::new(), vec![input], None).unwrap();
        builder.add_instruction(TestOrderedStateOperation::State(0), Vec::new(), vec![input], None).unwrap();
        let program = builder.build::<Array, Array>(vec![output], Placeholder, Placeholder).unwrap();
        assert_eq!(
            program
                .into_simplified()
                .unwrap()
                .instructions()
                .iter()
                .map(|instruction| instruction.operation().clone())
                .collect::<Vec<_>>(),
            vec![TestOrderedStateOperation::Pure, TestOrderedStateOperation::State(0)],
        );
    }

    #[test]
    fn test_program_into_simplified_removes_unused_reference_new_but_keeps_reference_read() {
        // Create a program with two allocations: one that nothing accesses and one whose (unused) read is retained.
        // An allocation has no observable consequence when unused, so the first allocation disappears, while a read
        // does and is retained, which keeps the allocation it reads alive as its dependency.
        let build_program = || {
            let mut builder = ProgramBuilder::<TestValue, TestIrOperation>::new();
            let input = builder.add_input(ArrayType::scalar(DataType::F32).into());
            builder.add_instruction(ReferenceNewOperation::new(), Vec::new(), vec![input], None).unwrap();
            let read = builder.add_instruction(ReferenceNewOperation::new(), Vec::new(), vec![input], None).unwrap()[0];
            builder.add_instruction(ReferenceReadOperation::new(), Vec::new(), vec![read], None).unwrap();
            builder
                .build::<Vec<TestValue>, Vec<TestValue>>(vec![input], vec![Placeholder], vec![Placeholder])
                .unwrap()
        };
        let expected = indoc! {"
            lambda %0:f32[] .
            let %1:ref<f32[]> = reference_new %0
                %2:f32[] = reference_read %1
            in (%0)
        "}
        .trim_end();
        assert_eq!(build_program().into_simplified().unwrap().to_string(), expected);
    }

    #[test]
    fn test_program_into_simplified_roots_reference_accesses_but_not_allocations() {
        // Dead-code elimination roots an output-dead instruction exactly when its effect summary has an observable
        // consequence when unused. Untouched scalar and vector allocations disappear. Accesses remain, whatever their
        // mode (i.e., the unused read and the write, which has no outputs at all, are retained, and each keeps the
        // allocation it accesses alive as its dependency). A live allocation is retained by ordinary liveness.
        let build_program = || {
            let mut builder = ProgramBuilder::<TestValue, TestIrOperation>::new();
            let scalar = builder.add_input(ArrayType::scalar(DataType::F32).into());
            let vector = builder.add_input(ArrayType::new_static(DataType::F32, [3]).into());
            builder.add_instruction(ReferenceNewOperation::new(), Vec::new(), vec![scalar], None).unwrap();
            builder.add_instruction(ReferenceNewOperation::new(), Vec::new(), vec![vector], None).unwrap();
            let read =
                builder.add_instruction(ReferenceNewOperation::new(), Vec::new(), vec![scalar], None).unwrap()[0];
            builder.add_instruction(ReferenceReadOperation::new(), Vec::new(), vec![read], None).unwrap();
            let written =
                builder.add_instruction(ReferenceNewOperation::new(), Vec::new(), vec![scalar], None).unwrap()[0];
            builder
                .add_instruction(ReferenceWriteOperation::new(), Vec::new(), vec![written, scalar], None)
                .unwrap();
            let live =
                builder.add_instruction(ReferenceNewOperation::new(), Vec::new(), vec![scalar], None).unwrap()[0];
            builder
                .build::<Vec<TestValue>, Vec<TestValue>>(vec![live], vec![Placeholder; 2], vec![Placeholder])
                .unwrap()
        };
        let names = |program: Program<TestValue, TestIrOperation, Vec<TestValue>, Vec<TestValue>>| {
            program.instructions().iter().map(|instruction| instruction.operation().name()).collect::<Vec<_>>()
        };
        let expected = vec!["reference_new", "reference_read", "reference_new", "reference_write", "reference_new"];
        assert_eq!(names(build_program().into_simplified().unwrap()), expected);
    }

    #[test]
    fn test_program_into_simplified_keeps_allocations_in_program_order() {
        // Both allocations precede both writes, and the second allocation is written first. An allocation has no
        // observable consequence when unused, and a live one still keeps its place, so the lifetimes that the
        // program was written with are the lifetimes of its simplified form.
        let mut builder = ProgramBuilder::<TestValue, TestIrOperation>::new();
        let input = builder.add_input(ArrayType::scalar(DataType::F32).into());
        let first = builder.add_instruction(ReferenceNewOperation::new(), Vec::new(), vec![input], None).unwrap()[0];
        builder.add_instruction(ReferenceNewOperation::new(), Vec::new(), vec![input], None).unwrap();
        let second = builder.add_instruction(ReferenceNewOperation::new(), Vec::new(), vec![input], None).unwrap()[0];
        builder
            .add_instruction(ReferenceWriteOperation::new(), Vec::new(), vec![second, input], None)
            .unwrap();
        builder
            .add_instruction(ReferenceWriteOperation::new(), Vec::new(), vec![first, input], None)
            .unwrap();
        let program =
            builder.build::<Vec<TestValue>, Vec<TestValue>>(Vec::new(), vec![Placeholder], Vec::new()).unwrap();
        assert_eq!(
            program.into_simplified().unwrap().to_string(),
            indoc! {"
                lambda %0:f32[] .
                let %1:ref<f32[]> = reference_new %0
                    %2:ref<f32[]> = reference_new %0
                    () = reference_write %2 %0
                    () = reference_write %1 %0
                in ()
            "}
            .trim_end(),
        );
    }

    #[test]
    fn test_program_into_simplified_composes_nested_effect_summaries() {
        // A region-carrying operation whose own declaration is allocation-only, so that whether an output-dead
        // application is retained is decided entirely by the summaries of its attached regions. `Effectful`
        // supplies each explicit effect class for the bodies, `Deferred` supplies deferred work, and `Native`
        // supplies the reference primitives.
        #[allow(clippy::large_enum_variant)]
        #[derive(Clone, Debug)]
        enum TestOperation {
            Native(ArrayIrOperation<Array>),
            Effectful(EffectClass),
            Deferred,
            AllocateWith(&'static [RegionSlot]),
        }

        impl<O: Into<ArrayIrOperation<Array>>> From<O> for TestOperation {
            fn from(operation: O) -> Self {
                Self::Native(operation.into())
            }
        }

        impl Operation for TestOperation {
            type Type = ArrayIrType;

            fn name(&self) -> &'static str {
                match self {
                    Self::Native(operation) => operation.name(),
                    Self::Effectful(_) => "effectful",
                    Self::Deferred => "deferred",
                    Self::AllocateWith(_) => "allocate_with",
                }
            }

            fn region_slots(&self) -> &'static [RegionSlot] {
                match self {
                    Self::Native(_) | Self::Effectful(_) | Self::Deferred => &[],
                    Self::AllocateWith(slots) => slots,
                }
            }

            fn infer_output_types(
                &self,
                input_types: &[ArrayIrType],
                region_interfaces: &[RegionInterface<ArrayIrType>],
            ) -> Result<Vec<ArrayIrType>, TypeError> {
                match self {
                    Self::Native(operation) => operation.infer_output_types(input_types, region_interfaces),
                    Self::Effectful(_) | Self::Deferred => Ok(input_types.to_vec()),
                    Self::AllocateWith(_) => match input_types {
                        [ArrayIrType::Array(r#type)] => Ok(vec![ReferenceType::new(r#type.clone()).into()]),
                        _ => Err(TypeError::invalid("`allocate_with` expects one array input")),
                    },
                }
            }

            fn effects(&self) -> Cow<'_, Effects> {
                match self {
                    Self::Native(operation) => operation.effects(),
                    Self::Effectful(effect) => Cow::Owned(Effects::explicit(EffectClasses::single(*effect))),
                    Self::Deferred => Cow::Owned(Effects::empty().clone().with_deferred_work()),
                    Self::AllocateWith(_) => Cow::Owned(
                        Effects::new(EffectClasses::NONE, vec![ReferenceEffect::Allocate { output_index: 0 }]).unwrap(),
                    ),
                }
            }
        }

        // Builds a body over one scalar input whose instructions are appended by `populate`, then attaches it to an
        // output-dead `allocate_with` application in the declared slot and returns the simplified instruction names.
        let simplified =
            |slots: &'static [RegionSlot], populate: &dyn Fn(&mut ProgramBuilder<TestValue, TestOperation>, AtomId)| {
                let mut body_builder = ProgramBuilder::<TestValue, TestOperation>::new();
                let body_input = body_builder.add_input(ArrayType::scalar(DataType::F32).into());
                populate(&mut body_builder, body_input);
                let body = body_builder
                    .build::<Vec<TestValue>, Vec<TestValue>>(vec![body_input], vec![Placeholder], vec![Placeholder])
                    .unwrap();
                let mut builder = ProgramBuilder::<TestValue, TestOperation>::new();
                let body = builder.import_region(body.entry_region_ref());
                let input = builder.add_input(ArrayType::scalar(DataType::F32).into());
                builder.add_instruction(TestOperation::AllocateWith(slots), vec![body], vec![input], None).unwrap();
                let program = builder
                    .build::<Vec<TestValue>, Vec<TestValue>>(vec![input], vec![Placeholder], vec![Placeholder])
                    .unwrap();
                program
                    .into_simplified()
                    .unwrap()
                    .instructions()
                    .iter()
                    .map(|instruction| instruction.operation().name())
                    .collect::<Vec<_>>()
            };
        const COMPUTATION: &[RegionSlot] = &[RegionSlot::computation("body")];
        const RULE: &[RegionSlot] = &[RegionSlot::rule("rule")];
        let effectful = |effect| {
            move |builder: &mut ProgramBuilder<TestValue, TestOperation>, input: AtomId| {
                builder.add_instruction(TestOperation::Effectful(effect), Vec::new(), vec![input], None).unwrap();
            }
        };

        // An allocation-only application over a pure or allocation-only computation has no observable consequence when
        // unused and is removed as a whole, together with its attached region.
        assert_eq!(simplified(COMPUTATION, &|_, _| {}), Vec::<&str>::new());
        assert_eq!(
            simplified(COMPUTATION, &|builder, input| {
                builder.add_instruction(ReferenceNewOperation::new(), Vec::new(), vec![input], None).unwrap();
            }),
            Vec::<&str>::new(),
        );

        // Any observable nested effect retains the enclosing application even though its own declaration is
        // discardable (I/O, an assertion, opaque state, and a reference access inside the computation region).
        assert_eq!(simplified(COMPUTATION, &effectful(EffectClass::OrderedIo)), vec!["allocate_with"]);
        assert_eq!(simplified(COMPUTATION, &effectful(EffectClass::UnorderedIo)), vec!["allocate_with"]);
        assert_eq!(simplified(COMPUTATION, &effectful(EffectClass::OrderedAssertion)), vec!["allocate_with"]);
        assert_eq!(simplified(COMPUTATION, &effectful(EffectClass::OrderedState)), vec!["allocate_with"]);
        assert_eq!(
            simplified(COMPUTATION, &|builder, input| {
                let reference =
                    builder.add_instruction(ReferenceNewOperation::new(), Vec::new(), vec![input], None).unwrap()[0];
                builder.add_instruction(ReferenceReadOperation::new(), Vec::new(), vec![reference], None).unwrap();
            }),
            vec!["allocate_with"],
        );

        // Nested deferred work retains the enclosing application like an observable effect, even though it adds no
        // effect class, because simplification must not discharge a selected transformation obligation.
        let deferred = |builder: &mut ProgramBuilder<TestValue, TestOperation>, input: AtomId| {
            builder.add_instruction(TestOperation::Deferred, Vec::new(), vec![input], None).unwrap();
        };
        assert_eq!(simplified(COMPUTATION, &deferred), vec!["allocate_with"]);

        // A dormant rule region is not executed by the application, so neither its effects nor its deferred work
        // (i.e., a registered but unselected derivative) retain it.
        assert_eq!(simplified(RULE, &effectful(EffectClass::OrderedIo)), Vec::<&str>::new());
        assert_eq!(simplified(RULE, &deferred), Vec::<&str>::new());

        // A deferred rule region retains the application when a later transform that executes it would have an
        // observable consequence. An allocation that nothing uses has none, so one pass removes both the allocation
        // and the application, and the result does not depend on what simplification removes from the region.
        const DEFERRED_RULE: &[RegionSlot] = &[RegionSlot::deferred_rule("backward")];
        assert_eq!(simplified(DEFERRED_RULE, &effectful(EffectClass::OrderedIo)), vec!["allocate_with"]);
        assert_eq!(simplified(DEFERRED_RULE, &deferred), vec!["allocate_with"]);
        assert_eq!(
            simplified(DEFERRED_RULE, &|builder, input| {
                builder.add_instruction(ReferenceNewOperation::new(), Vec::new(), vec![input], None).unwrap();
            }),
            Vec::<&str>::new(),
        );
    }

    #[test]
    fn test_program_into_simplified_multi_region() {
        // We use two sealed regions: a pure one (^0) referenced only by a dead instruction, and an effectful one (^1)
        // referenced by another dead instruction. Simplification drops the pure dead instruction together with its
        // region, keeps the effectful dead instruction alive (its attached region's effects are observable), and
        // compacts the surviving region identifiers (the effectful region moves from ^1 to ^0).
        let mut builder = ProgramBuilder::<Array, TestRegionOperation>::new();
        let mut pure_builder = ProgramBuilder::<Array, TestRegionOperation>::new();
        let pure_input = pure_builder.add_input(ArrayType::scalar(DataType::F64));
        let pure_program = pure_builder
            .build::<Vec<Array>, Vec<Array>>(vec![pure_input], vec![Placeholder], vec![Placeholder])
            .unwrap();
        let pure_region = builder.import_region(pure_program.entry_region_ref());
        let mut effectful_builder = ProgramBuilder::<Array, TestRegionOperation>::new();
        let effectful_input = effectful_builder.add_input(ArrayType::scalar(DataType::F64));
        let effectful_output = effectful_builder
            .add_instruction(
                TestRegionOperation::Effectful(EffectClass::OrderedIo),
                Vec::new(),
                vec![effectful_input],
                None,
            )
            .unwrap()[0];
        let effectful_program = effectful_builder
            .build::<Vec<Array>, Vec<Array>>(vec![effectful_output], vec![Placeholder], vec![Placeholder])
            .unwrap();
        let effectful_region = builder.import_region(effectful_program.entry_region_ref());
        let input = builder.add_input(ArrayType::scalar(DataType::F64));
        builder
            .add_instruction(
                TestRegionOperation::WithRegions(const { &[RegionSlot::computation("body")] }),
                vec![pure_region],
                vec![input],
                None,
            )
            .unwrap();
        builder
            .add_instruction(
                TestRegionOperation::WithRegions(const { &[RegionSlot::computation("body")] }),
                vec![effectful_region],
                vec![input],
                None,
            )
            .unwrap();
        let output =
            builder.add_instruction(TestRegionOperation::Add, Vec::new(), vec![input, input], None).unwrap()[0];
        let program =
            builder.build::<Vec<Array>, Vec<Array>>(vec![output], vec![Placeholder], vec![Placeholder]).unwrap();
        assert_eq!(program.regions().len(), 3);
        let simplified = program.into_simplified().unwrap();
        assert_eq!(simplified.regions().len(), 2);
        assert_eq!(simplified.instructions().len(), 2);
        assert_eq!(
            simplified.instructions()[0].operation(),
            &TestRegionOperation::WithRegions(const { &[RegionSlot::computation("body")] }),
        );
        assert_eq!(simplified.instructions()[0].regions(), &[RegionId::new(0)]);
        assert_eq!(simplified.instructions()[1].operation(), &TestRegionOperation::Add);
        assert!(
            simplified.region(RegionId::new(0)).unwrap().instructions()[0]
                .operation()
                .effects()
                .has_execution_effects(),
        );
    }

    #[test]
    fn test_program_into_simplified_invalidates_transform_caches_transitively() {
        // A region's transforms consume its attached descendants too, so a parent whose own rebuild was the identity
        // must still lose its retained transforms when a descendant was rewritten. Here the entry region is untouched
        // by simplification while its shared branch region loses dead work.
        let mut branch_builder = ProgramBuilder::<Array, ArrayOperation<Array>>::new();
        let branch_input = branch_builder.add_input(ArrayType::scalar(DataType::F64));
        let branch_output =
            branch_builder.add_instruction(NegOperation::new(), Vec::new(), vec![branch_input], None).unwrap()[0];
        branch_builder.add_instruction(NegOperation::new(), Vec::new(), vec![branch_output], None).unwrap();
        let branch = branch_builder
            .build::<Vec<Array>, Vec<Array>>(vec![branch_output], vec![Placeholder], vec![Placeholder])
            .unwrap();

        let mut builder = ProgramBuilder::<Array, ArrayOperation<Array>>::new();
        let predicate = builder.add_input(ArrayType::scalar(DataType::Boolean));
        let input = builder.add_input(ArrayType::scalar(DataType::F64));
        let branch_region = builder.import_program(branch);
        let output = builder
            .add_instruction(
                ConditionOperation::<ArrayType>::new(),
                vec![branch_region, branch_region],
                vec![predicate, input],
                None,
            )
            .unwrap()[0];
        let program = builder
            .build::<Vec<Array>, Vec<Array>>(vec![output], vec![Placeholder, Placeholder], vec![Placeholder])
            .unwrap();

        let before = program.entry_region_ref().linearize_shared(&[0, 1]).unwrap();
        let simplified = program.clone().into_simplified().unwrap();
        assert_eq!(simplified.atoms().len(), program.atoms().len());
        assert_eq!(simplified.instructions().len(), program.instructions().len());
        assert_eq!(simplified.regions()[0].instructions().len(), 1);
        let after = simplified.entry_region_ref().linearize_shared(&[0, 1]).unwrap();
        assert!(!Arc::ptr_eq(after.primal(), before.primal()));
        assert!(!Arc::ptr_eq(after.tangent(), before.tangent()));
    }

    #[test]
    fn test_program_into_simplified_refuses_cache_adoption_for_reordered_instructions() {
        // Atom evidence pins instruction order only when the source numbers its atoms in instruction order. This
        // hand-built region numbers them against it (the first instruction produces atom 2 and the second produces
        // atom 1). The rebuild keeps the two instructions in program order and numbers their outputs in that order,
        // so it is not the identity and must not adopt.
        let scalar = ArrayType::scalar(DataType::F64);
        let region = Region::new(
            vec![Atom::Variable(scalar.clone()), Atom::Variable(scalar.clone()), Atom::Variable(scalar)],
            vec![AtomId::new(0)],
            vec![AtomId::new(1), AtomId::new(2)],
            vec![
                Instruction::new(NegOperation::new().into(), vec![AtomId::new(0)], vec![AtomId::new(2)], Vec::new()),
                Instruction::new(
                    AddOperation::new().into(),
                    vec![AtomId::new(0), AtomId::new(0)],
                    vec![AtomId::new(1)],
                    Vec::new(),
                ),
            ],
        );
        let program = Program::<Array, ArrayOperation<Array>, Vec<Array>, Vec<Array>>::new(
            vec![Placeholder],
            vec![Placeholder, Placeholder],
            vec![region],
            RegionId::new(0),
        )
        .unwrap();
        let before = program.entry_region_ref().linearize_shared(&[0]).unwrap();
        let simplified = program.into_simplified().unwrap();
        assert_eq!(simplified.instructions()[0].outputs(), [AtomId::new(1)]);
        assert_eq!(simplified.instructions()[1].outputs(), [AtomId::new(2)]);
        let after = simplified.entry_region_ref().linearize_shared(&[0]).unwrap();
        assert!(!Arc::ptr_eq(after.primal(), before.primal()));
    }

    #[test]
    fn test_program_into_simplified_preserves_provenance() {
        // Simplification is a structural rebuild, so every surviving instruction must keep its provenance verbatim,
        // including the nested-scope, fused, and unknown shapes, while the dead pure multiplication drops together
        // with its provenance.
        let expected = vec![
            (
                "neg",
                Provenance::scope(
                    ProvenanceScope::new("outer"),
                    Provenance::scope(ProvenanceScope::new("inner"), Provenance::unknown()),
                ),
            ),
            (
                "add",
                Provenance::fused([
                    Provenance::scope(ProvenanceScope::new("a"), Provenance::unknown()),
                    Provenance::scope(ProvenanceScope::new("b"), Provenance::unknown()),
                ]),
            ),
            ("add", Provenance::unknown()),
            ("print", Provenance::scope(ProvenanceScope::new("effectful"), Provenance::unknown())),
        ];
        assert_eq!(
            provenance_preservation_fixture()
                .0
                .into_simplified()
                .unwrap()
                .instructions()
                .iter()
                .map(|instruction| (instruction.operation().name(), instruction.provenance().clone()))
                .collect::<Vec<_>>(),
            expected,
        );
    }

    #[test]
    fn test_program_into_simplified_moves_values_without_cloning() {
        #[derive(Debug, Parameter)]
        struct CloneCountingValue {
            value: f64,
            clone_count: Rc<Cell<usize>>,
        }

        impl CloneCountingValue {
            fn new(value: f64, clone_count: Rc<Cell<usize>>) -> Self {
                Self { value, clone_count }
            }
        }

        impl Clone for CloneCountingValue {
            fn clone(&self) -> Self {
                self.clone_count.set(self.clone_count.get() + 1);
                Self { value: self.value, clone_count: Rc::clone(&self.clone_count) }
            }
        }

        impl Display for CloneCountingValue {
            fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                write!(formatter, "{}", self.value)
            }
        }

        impl Typed for CloneCountingValue {
            type Type = DataType;

            fn r#type(&self) -> Cow<'_, DataType> {
                Cow::Owned(DataType::F64)
            }
        }

        impl Value for CloneCountingValue {
            type Dispatch = ValueDirectDispatch;
            type Domain = EagerContext<Self>;

            fn domain(&self) -> EagerContext<Self> {
                EagerContext::new()
            }
        }

        let value_clone_count = Rc::new(Cell::new(0));
        let mut builder = ProgramBuilder::<_, AddOperation<DataType>>::new();
        let i0 = builder.add_input(DataType::F64);
        let c0 = builder.add_constant(CloneCountingValue::new(2.0, Rc::clone(&value_clone_count)));
        let c1 = builder.add_constant(CloneCountingValue::new(3.0, Rc::clone(&value_clone_count)));
        let v0 = builder.add_instruction(AddOperation::new(), Vec::new(), vec![i0, c0], None).unwrap()[0];
        let v1 = builder.add_instruction(AddOperation::new(), Vec::new(), vec![i0, c1], None).unwrap()[0];
        let program = builder
            .build::<CloneCountingValue, (CloneCountingValue, CloneCountingValue)>(
                vec![v1, v1],
                Placeholder,
                (Placeholder, Placeholder),
            )
            .unwrap();

        assert_eq!(v0, AtomId::new(3));
        assert_eq!(v1, AtomId::new(4));
        assert_eq!(value_clone_count.get(), 0);
        assert_eq!(
            program.to_string(),
            indoc! {"
                lambda %0:f64 .
                let %1:f64 = const 2
                    %2:f64 = const 3
                    %3:f64 = add %0 %1
                    %4:f64 = add %0 %2
                in (%4, %4)
            "}
            .trim_end(),
        );

        let simplified = program.into_simplified().unwrap();
        assert_eq!(value_clone_count.get(), 0);
        assert_eq!(simplified.input_ids(), vec![AtomId::new(0)]);
        assert_eq!(simplified.output_ids(), vec![AtomId::new(2), AtomId::new(2)]);
        assert_eq!(simplified.atoms().len(), 3);
        assert!(matches!(simplified.atoms().get(1), Some(Atom::Constant(value)) if value.value == 3.0));
        assert_eq!(simplified.instructions().len(), 1);
        assert_eq!(simplified.instructions()[0].inputs(), vec![AtomId::new(0), AtomId::new(1)]);
        assert_eq!(simplified.instructions()[0].outputs(), vec![AtomId::new(2)]);
        assert_eq!(
            simplified.to_string(),
            indoc! {"
                lambda %0:f64 .
                let %1:f64 = const 3
                    %2:f64 = add %0 %1
                in (%2, %2)
            "}
            .trim_end(),
        );
    }

    #[test]
    fn test_program_into_simplified_resets_negative_identity_cache() {
        let mut builder = ProgramBuilder::<Array, ArrayOperation<Array>>::new();
        let input = builder.add_input(ArrayType::scalar(DataType::F64));
        builder.add_instruction(NegOperation::new(), Vec::new(), vec![input], None).unwrap();
        let output = builder.add_instruction(NegOperation::new(), Vec::new(), vec![input], None).unwrap()[0];
        let program =
            builder.build::<Vec<Array>, Vec<Array>>(vec![output], vec![Placeholder], vec![Placeholder]).unwrap();
        assert_eq!(
            program.to_string(),
            indoc! {"
                lambda %0:f64[] .
                let %1:f64[] = neg %0
                    %2:f64[] = neg %0
                in (%2)
            "}
            .trim_end(),
        );
        assert_eq!(program.regions.simplification_is_identity(program.entry), Some(false));
        let simplified = program.into_simplified().unwrap();
        assert_eq!(
            simplified.to_string(),
            indoc! {"
                lambda %0:f64[] .
                let %1:f64[] = neg %0
                in (%1)
            "}
            .trim_end(),
        );
        assert_eq!(simplified.instructions().len(), 1);
        assert_eq!(simplified.regions.simplification_is_identity(simplified.entry), Some(true));
        assert!(simplified.simplification_is_identity());
    }

    #[test]
    fn test_program_into_simplified_preserves_wide_forwarding_boundary() {
        let program = wide_forwarding_program();
        let expected = program.to_string();
        let simplified = program.into_simplified().unwrap();
        assert_eq!(simplified.to_string(), expected);
        let input = Array::scalar(3f64).unwrap();
        assert_eq!(simplified.interpret(vec![input.clone()]), Ok(vec![input; 128]));
    }

    #[test]
    fn test_program_into_simplified_retains_transform_caches_for_identity_rebuilds() {
        // The move-based rebuild recognizes the identity exactly like the cloning one, which matters because the
        // standard pipeline builds a program and immediately consumes it with `into_simplified`.
        let mut builder = ProgramBuilder::<Array, ArrayOperation<Array>>::new();
        let input = builder.add_input(ArrayType::scalar(DataType::F64));
        let output = builder.add_instruction(NegOperation::new(), Vec::new(), vec![input], None).unwrap()[0];
        let program =
            builder.build::<Vec<Array>, Vec<Array>>(vec![output], vec![Placeholder], vec![Placeholder]).unwrap();

        let before = program.entry_region_ref().linearize_shared(&[0]).unwrap();
        let simplified = program.into_simplified().unwrap();
        let after = simplified.entry_region_ref().linearize_shared(&[0]).unwrap();
        assert!(Arc::ptr_eq(after.primal(), before.primal()));
        assert!(Arc::ptr_eq(after.tangent(), before.tangent()));
    }

    #[test]
    fn test_program_into_simplified_preserves_sealed_identity_descendants() {
        let (program, callee, _) = interned_callee_program();
        let source = program.clone();
        let expected = program.clone().into_simplified().unwrap();
        let source_entry_identity = source.entry_region_ref().content_identity();
        let simplified = program.into_simplified().unwrap();
        assert_eq!(simplified.to_string(), expected.to_string());
        assert_ne!(source_entry_identity, simplified.entry_region_ref().content_identity());
        let callees = interned_callees(&simplified);
        assert!(callees[0].as_ref().is_some_and(|retained| Arc::ptr_eq(retained, &callee)));
        assert!(callees[1].is_none());
    }

    #[test]
    fn test_program_into_simplified_invalidates_changed_dormant_rule() {
        let mut rule_builder = ProgramBuilder::<Array, TestRegionOperation>::new();
        let input = rule_builder.add_input(ArrayType::scalar(DataType::F64));
        rule_builder
            .add_instruction(TestRegionOperation::Add, Vec::new(), vec![input, input], None)
            .unwrap();
        let output = rule_builder
            .add_instruction(TestRegionOperation::Add, Vec::new(), vec![input, input], None)
            .unwrap()[0];
        let rule = rule_builder
            .build::<Vec<Array>, Vec<Array>>(vec![output], vec![Placeholder], vec![Placeholder])
            .unwrap();
        let mut builder = ProgramBuilder::<Array, TestRegionOperation>::new();
        let rule = builder.import_program(rule);
        let input = builder.add_input(ArrayType::scalar(DataType::F64));
        let output = builder
            .add_instruction(
                TestRegionOperation::WithRegions(const { &[RegionSlot::rule("rule")] }),
                vec![rule],
                vec![input],
                None,
            )
            .unwrap()[0];
        let program =
            builder.build::<Vec<Array>, Vec<Array>>(vec![output], vec![Placeholder], vec![Placeholder]).unwrap();
        let source_identity = program.entry_region_ref().content_identity();
        let expected = program.clone().into_simplified().unwrap();
        assert!(program.entry_region().simplification_is_identity());
        let simplified = program.into_simplified().unwrap();
        assert_eq!(simplified.to_string(), expected.to_string());
        assert_eq!(simplified.regions()[0].instructions().len(), 1);
        assert_eq!(simplified.instructions().len(), 1);
        assert_ne!(source_identity, simplified.entry_region_ref().content_identity());
        assert!(simplified.effects().is_pure());
    }

    #[test]
    fn test_program_into_simplified_refreshes_parent_effects_after_child_changes() {
        let mut child_builder = ProgramBuilder::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
        let input = child_builder.add_input(ArrayType::scalar(DataType::F64).into());
        child_builder.add_instruction(ReferenceNewOperation::new(), Vec::new(), vec![input], None).unwrap();
        let child = child_builder
            .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(
                vec![input],
                vec![Placeholder],
                vec![Placeholder],
            )
            .unwrap();
        let mut builder = ProgramBuilder::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
        let child = builder.import_program(child);
        let predicate = builder.add_input(ArrayType::scalar(DataType::Boolean).into());
        let input = builder.add_input(ArrayType::scalar(DataType::F64).into());
        let output = builder
            .add_instruction(ConditionOperation::<ArrayIrType>::new(), vec![child, child], vec![predicate, input], None)
            .unwrap()[0];
        let program = builder
            .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(
                vec![output],
                vec![Placeholder; 2],
                vec![Placeholder],
            )
            .unwrap();
        assert!(!program.effects().is_pure());
        assert!(!program.effects().is_retained_when_unused());
        assert!(program.entry_region().simplification_is_identity());
        let expected = program.clone().into_simplified().unwrap();
        let simplified = program.into_simplified().unwrap();
        assert_eq!(simplified.to_string(), expected.to_string());
        assert_eq!(simplified.effects(), expected.effects());
        assert!(simplified.effects().is_pure());
        assert!(simplified.regions()[0].instructions().is_empty());
    }

    #[test]
    fn test_program_into_simplified_keeps_constants_that_constant_types_depend_on() {
        // Nothing uses the values of the captured dimensions, and they are the extents of the captured vectors, which
        // are returned against the order in which they were added.
        let length = DimensionVariable::new("length", DimensionBounds::positive(Some(8)).unwrap());
        let width = DimensionVariable::new("width", DimensionBounds::positive(Some(8)).unwrap());

        let vector = |extent: &DimensionVariable| {
            ArrayIrType::from(ArrayType::new(DataType::F64, Shape::new(vec![Dimension::Dynamic(extent.clone())])))
        };

        let mut builder = ProgramBuilder::<CaptureReference<ArrayIrType>, TestIrOperation>::new();
        builder.add_constant(CaptureReference::new(0, DimensionType::from(length.clone()).into()));
        let first = builder.add_constant(CaptureReference::new(1, vector(&length)));
        builder.add_constant(CaptureReference::new(2, DimensionType::from(width.clone()).into()));
        let second = builder.add_constant(CaptureReference::new(3, vector(&width)));
        let program = builder
            .build::<Vec<CaptureReference<ArrayIrType>>, Vec<CaptureReference<ArrayIrType>>>(
                vec![second, first],
                Vec::new(),
                vec![Placeholder; 2],
            )
            .unwrap();
        let simplified = program.into_simplified().unwrap();
        assert_eq!(
            simplified.to_string(),
            indoc! {"
                lambda  .
                let %0:f64[width] = const capture#3:f64[width]
                    %1:f64[length] = const capture#1:f64[length]
                    %2:dimension<length ∈ [1, 8)> = const capture#0:dimension<length ∈ [1, 8)>
                    %3:dimension<width ∈ [1, 8)> = const capture#2:dimension<width ∈ [1, 8)>
                in (%0, %1)"},
        );

        // The dimensions keep their order, so simplifying the result again changes nothing.
        assert_eq!(simplified.clone().into_simplified().unwrap().to_string(), simplified.to_string());
    }

    #[test]
    fn test_program_into_simplified_keeps_random_programs_sealed() {
        // Simplification succeeds on every generated program, on its own and as the branches of a condition. The
        // result keeps the order of the instructions, is unchanged by a second simplification, and can be replayed.
        let mut random = TestRandom::new();
        for case in 0..RANDOM_PROGRAM_COUNT {
            let Some(RandomCaptureProgram { program, .. }) = random_capture_program(&mut random) else {
                continue;
            };
            let condition = random_condition_program(&mut random, &program);
            for program in [Some(program), condition].into_iter().flatten() {
                let simplified = program.clone().into_simplified();
                assert_eq!(simplified.as_ref().map(|_| ()), Ok(()), "case {case}:\n{program}");
                let simplified = simplified.unwrap();
                assert!(keeps_instruction_order(&simplified, &program), "case {case}:\n{program}");
                assert_eq!(
                    simplified.clone().into_simplified().map(|program| program.to_string()),
                    Ok(simplified.to_string()),
                    "case {case}:\n{program}",
                );
                assert_eq!(replay_capture_program(&simplified), Ok(()), "case {case}:\n{program}");
            }
        }
    }

    #[test]
    fn test_program_into_simplified_keeps_parent_order_when_only_a_child_changes() {
        // The entry region has no dead work and returns its results against its instruction order. Only the branch
        // of its condition changes, by losing an allocation that nothing uses.
        let mut child_builder = ProgramBuilder::<TestValue, TestIrOperation>::new();
        let input = child_builder.add_input(ArrayType::scalar(DataType::F64).into());
        child_builder.add_instruction(ReferenceNewOperation::new(), Vec::new(), vec![input], None).unwrap();
        let child = child_builder
            .build::<Vec<TestValue>, Vec<TestValue>>(vec![input], vec![Placeholder], vec![Placeholder])
            .unwrap();
        let mut builder = ProgramBuilder::<TestValue, TestIrOperation>::new();
        let child = builder.import_program(child);
        let predicate = builder.add_input(ArrayType::scalar(DataType::Boolean).into());
        let input = builder.add_input(ArrayType::scalar(DataType::F64).into());
        let negated = builder
            .add_instruction(
                ArrayIrOperation::Array(ArrayOperation::Neg(NegOperation::new())),
                Vec::new(),
                vec![input],
                None,
            )
            .unwrap()[0];
        let selected = builder
            .add_instruction(ConditionOperation::<ArrayIrType>::new(), vec![child, child], vec![predicate, input], None)
            .unwrap()[0];
        let program = builder
            .build::<Vec<TestValue>, Vec<TestValue>>(
                vec![selected, negated],
                vec![Placeholder; 2],
                vec![Placeholder; 2],
            )
            .unwrap();
        assert!(program.entry_region().simplification_is_identity());
        let simplified = program.into_simplified().unwrap();
        assert!(simplified.regions()[0].instructions().is_empty());
        assert_eq!(
            simplified
                .instructions()
                .iter()
                .map(|instruction| instruction.operation().name())
                .collect::<Vec<_>>(),
            vec!["neg", "condition"],
        );
        assert_eq!(simplified.output_ids(), &[selected, negated]);
    }

    #[test]
    fn test_program_into_simplified_retains_interned_callees_for_identity_rebuilds() {
        // An interned callee whose region simplification leaves unchanged stays interned, so that importing the
        // simplified program still shares it, while a callee whose region simplification rewrites is no longer
        // interned.
        let (program, simplified_callee, _) = interned_callee_program();
        let simplified = program.into_simplified().unwrap();
        assert_eq!(simplified.instructions().len(), 1);
        let callees = interned_callees(&simplified);
        assert!(callees[0].as_ref().is_some_and(|callee| Arc::ptr_eq(callee, &simplified_callee)));
        assert!(callees[1].is_none());
    }

    #[test]
    fn test_program_into_pruned() {
        // `f(p, x, y)` returns only the first output of a condition over `pruning_branch`, so the condition drops its
        // second output together with the input `y`, which only that output uses.
        let mut builder = ProgramBuilder::<Array, ArrayOperation<Array>>::new();
        let p = builder.add_input(ArrayType::scalar(DataType::Boolean));
        let x = builder.add_input(ArrayType::scalar(DataType::F64));
        let y = builder.add_input(ArrayType::scalar(DataType::F64));
        let branch = builder.import_program(pruning_branch(false));
        let outputs = builder
            .add_instruction(ConditionOperation::<ArrayType>::new(), vec![branch, branch], vec![p, x, y], None)
            .unwrap()
            .to_vec();
        let program = builder
            .build::<Vec<Array>, Vec<Array>>(vec![outputs[0]], vec![Placeholder; 3], vec![Placeholder])
            .unwrap();
        let pruned = program.clone().into_pruned().unwrap();
        assert_eq!(
            pruned.to_string(),
            indoc! {"
                lambda %0:bool[], %1:f64[], %2:f64[] .
                let %3:f64[] = condition %0 %1 [
                    true=^0={
                        lambda %0:f64[] .
                        let %1:f64[] = neg %0
                        in (%1)
                    },
                    false=^0,
                ]
                in (%3)"},
        );

        // Pruning keeps the signature and the semantics of the program.
        let inputs = vec![Array::scalar(true).unwrap(), Array::scalar(2.0f64).unwrap(), Array::scalar(3.0f64).unwrap()];
        assert_eq!(pruned.interpret(inputs.clone()).unwrap(), program.interpret(inputs).unwrap());
    }

    #[test]
    fn test_program_into_pruned_keeps_constants_that_constant_types_depend_on() {
        // Nothing in the branch uses the value of the captured dimension, and it is the extent of the captured
        // vector that the branch prints. Pruning the second output of the condition rebuilds the branch.
        let length = DimensionVariable::new("length", DimensionBounds::positive(Some(8)).unwrap());
        let vector = ArrayType::new(DataType::F64, Shape::new(vec![Dimension::Dynamic(length.clone())]));
        let neg = || ArrayIrOperation::Array(ArrayOperation::Neg(NegOperation::new()));
        let mut branch_builder = ProgramBuilder::<CaptureReference<ArrayIrType>, TestIrOperation>::new();
        let first = branch_builder.add_input(ArrayType::scalar(DataType::F64).into());
        let second = branch_builder.add_input(ArrayType::scalar(DataType::F64).into());
        branch_builder.add_constant(CaptureReference::new(0, DimensionType::from(length).into()));
        let captured = branch_builder.add_constant(CaptureReference::new(1, vector.into()));
        branch_builder
            .add_instruction(
                ArrayIrOperation::Array(ArrayOperation::Print(PrintOperation::new("x"))),
                Vec::new(),
                vec![captured],
                None,
            )
            .unwrap();
        let first = branch_builder.add_instruction(neg(), Vec::new(), vec![first], None).unwrap()[0];
        let second = branch_builder.add_instruction(neg(), Vec::new(), vec![second], None).unwrap()[0];
        let branch = branch_builder
            .build::<Vec<CaptureReference<ArrayIrType>>, Vec<CaptureReference<ArrayIrType>>>(
                vec![first, second],
                vec![Placeholder; 2],
                vec![Placeholder; 2],
            )
            .unwrap();
        let mut builder = ProgramBuilder::<CaptureReference<ArrayIrType>, TestIrOperation>::new();
        let branch = builder.import_program(branch);
        let predicate = builder.add_input(ArrayType::scalar(DataType::Boolean).into());
        let x = builder.add_input(ArrayType::scalar(DataType::F64).into());
        let y = builder.add_input(ArrayType::scalar(DataType::F64).into());
        let outputs = builder
            .add_instruction(
                ConditionOperation::<ArrayIrType>::new(),
                vec![branch, branch],
                vec![predicate, x, y],
                None,
            )
            .unwrap()
            .to_vec();
        let program = builder
            .build::<Vec<CaptureReference<ArrayIrType>>, Vec<CaptureReference<ArrayIrType>>>(
                vec![outputs[0]],
                vec![Placeholder; 3],
                vec![Placeholder],
            )
            .unwrap();
        assert_eq!(
            program.into_pruned().unwrap().to_string(),
            indoc! {"
                lambda %0:bool[], %1:f64[], %2:f64[] .
                let %3:f64[] = condition %0 %1 [
                    true=^0={
                        lambda %0:f64[] .
                        let %1:f64[length] = const capture#1:f64[length]
                            %2:f64[length] = print [label=x] %1
                            %3:f64[] = neg %0
                            %4:dimension<length ∈ [1, 8)> = const capture#0:dimension<length ∈ [1, 8)>
                        in (%3)
                    },
                    false=^0,
                ]
                in (%3)"},
        );
    }

    #[test]
    fn test_program_into_pruned_keeps_inputs_that_constant_types_depend_on() {
        // Nothing in the branch reads its first input, which establishes the extent of the captured vector that the
        // branch prints. That input and the operand that feeds it are kept.
        let length = DimensionVariable::new("length", DimensionBounds::positive(Some(8)).unwrap());
        let vector = ArrayIrType::from(ArrayType::new(DataType::F64, Shape::new(vec![Dimension::Dynamic(length)])));
        let mut branch_builder = ProgramBuilder::<CaptureReference<ArrayIrType>, TestIrOperation>::new();
        branch_builder.add_input(vector.clone());
        let scalar = branch_builder.add_input(ArrayType::scalar(DataType::F64).into());
        let captured = branch_builder.add_constant(CaptureReference::new(0, vector.clone()));
        branch_builder
            .add_instruction(
                ArrayIrOperation::Array(ArrayOperation::Print(PrintOperation::new("x"))),
                Vec::new(),
                vec![captured],
                None,
            )
            .unwrap();
        let negated = branch_builder
            .add_instruction(
                ArrayIrOperation::Array(ArrayOperation::Neg(NegOperation::new())),
                Vec::new(),
                vec![scalar],
                None,
            )
            .unwrap()[0];
        let branch = branch_builder
            .build::<Vec<CaptureReference<ArrayIrType>>, Vec<CaptureReference<ArrayIrType>>>(
                vec![negated],
                vec![Placeholder; 2],
                vec![Placeholder],
            )
            .unwrap();
        let mut builder = ProgramBuilder::<CaptureReference<ArrayIrType>, TestIrOperation>::new();
        let branch = builder.import_program(branch);
        let predicate = builder.add_input(ArrayType::scalar(DataType::Boolean).into());
        let x = builder.add_input(vector);
        let y = builder.add_input(ArrayType::scalar(DataType::F64).into());
        let outputs = builder
            .add_instruction(
                ConditionOperation::<ArrayIrType>::new(),
                vec![branch, branch],
                vec![predicate, x, y],
                None,
            )
            .unwrap()
            .to_vec();
        let program = builder
            .build::<Vec<CaptureReference<ArrayIrType>>, Vec<CaptureReference<ArrayIrType>>>(
                outputs,
                vec![Placeholder; 3],
                vec![Placeholder],
            )
            .unwrap();
        assert_eq!(
            program.into_pruned().unwrap().to_string(),
            indoc! {"
                lambda %0:bool[], %1:f64[length], %2:f64[] .
                let %3:f64[] = condition %0 %1 %2 [
                    true=^0={
                        lambda %0:f64[length], %1:f64[] .
                        let %2:f64[length] = const capture#0:f64[length]
                            %3:f64[length] = print [label=x] %2
                            %4:f64[] = neg %1
                        in (%4)
                    },
                    false=^0,
                ]
                in (%3)"},
        );

        // When the branch reads another input with the same extent, that input already establishes it, and the
        // input that nothing reads is pruned with the operand that feeds it.
        let length = DimensionVariable::new("length", DimensionBounds::positive(Some(8)).unwrap());
        let vector = ArrayIrType::from(ArrayType::new(DataType::F64, Shape::new(vec![Dimension::Dynamic(length)])));
        let mut branch_builder = ProgramBuilder::<CaptureReference<ArrayIrType>, TestIrOperation>::new();
        branch_builder.add_input(vector.clone());
        let used = branch_builder.add_input(vector.clone());
        let captured = branch_builder.add_constant(CaptureReference::new(0, vector.clone()));
        branch_builder
            .add_instruction(
                ArrayIrOperation::Array(ArrayOperation::Print(PrintOperation::new("x"))),
                Vec::new(),
                vec![captured],
                None,
            )
            .unwrap();
        let negated = branch_builder
            .add_instruction(
                ArrayIrOperation::Array(ArrayOperation::Neg(NegOperation::new())),
                Vec::new(),
                vec![used],
                None,
            )
            .unwrap()[0];
        let branch = branch_builder
            .build::<Vec<CaptureReference<ArrayIrType>>, Vec<CaptureReference<ArrayIrType>>>(
                vec![negated],
                vec![Placeholder; 2],
                vec![Placeholder],
            )
            .unwrap();
        let mut builder = ProgramBuilder::<CaptureReference<ArrayIrType>, TestIrOperation>::new();
        let branch = builder.import_program(branch);
        let predicate = builder.add_input(ArrayType::scalar(DataType::Boolean).into());
        let x = builder.add_input(vector.clone());
        let y = builder.add_input(vector);
        let outputs = builder
            .add_instruction(
                ConditionOperation::<ArrayIrType>::new(),
                vec![branch, branch],
                vec![predicate, x, y],
                None,
            )
            .unwrap()
            .to_vec();
        let program = builder
            .build::<Vec<CaptureReference<ArrayIrType>>, Vec<CaptureReference<ArrayIrType>>>(
                outputs,
                vec![Placeholder; 3],
                vec![Placeholder],
            )
            .unwrap();
        assert_eq!(
            program.into_pruned().unwrap().to_string(),
            indoc! {"
                lambda %0:bool[], %1:f64[length], %2:f64[length] .
                let %3:f64[length] = condition %0 %2 [
                    true=^0={
                        lambda %0:f64[length] .
                        let %1:f64[length] = const capture#0:f64[length]
                            %2:f64[length] = print [label=x] %1
                            %3:f64[length] = neg %0
                        in (%3)
                    },
                    false=^0,
                ]
                in (%3)"},
        );
    }

    #[test]
    fn test_program_into_pruned_keeps_random_programs_sealed() {
        // Boundary pruning succeeds on every generated program, on its own and as the branches of a condition of
        // which only some results are used, and its result can be replayed.
        let mut random = TestRandom::new();
        for case in 0..RANDOM_PROGRAM_COUNT {
            let Some(RandomCaptureProgram { program, .. }) = random_capture_program(&mut random) else {
                continue;
            };
            let condition = random_condition_program(&mut random, &program);
            for program in [Some(program), condition].into_iter().flatten() {
                let pruned = program.clone().into_pruned();
                assert_eq!(pruned.as_ref().map(|_| ()), Ok(()), "case {case}:\n{program}");
                assert_eq!(replay_capture_program(&pruned.unwrap()), Ok(()), "case {case}:\n{program}");
            }
        }
    }

    #[test]
    fn test_program_into_pruned_returns_programs_without_unused_boundaries_unchanged() {
        // Both outputs of the condition are used, so nothing is pruned and the program keeps its transform caches.
        let mut builder = ProgramBuilder::<Array, ArrayOperation<Array>>::new();
        let p = builder.add_input(ArrayType::scalar(DataType::Boolean));
        let x = builder.add_input(ArrayType::scalar(DataType::F64));
        let y = builder.add_input(ArrayType::scalar(DataType::F64));
        let branch = builder.import_program(pruning_branch(false));
        let outputs = builder
            .add_instruction(ConditionOperation::<ArrayType>::new(), vec![branch, branch], vec![p, x, y], None)
            .unwrap()
            .to_vec();
        let program = builder
            .build::<Vec<Array>, Vec<Array>>(outputs, vec![Placeholder; 3], vec![Placeholder; 2])
            .unwrap();
        let rendering = program.to_string();
        let before = program.entry_region_ref().linearize_shared(&[0, 1, 2]).unwrap();
        let pruned = program.into_pruned().unwrap();
        assert_eq!(pruned.to_string(), rendering);
        let after = pruned.entry_region_ref().linearize_shared(&[0, 1, 2]).unwrap();
        assert!(Arc::ptr_eq(after.primal(), before.primal()));
        assert!(Arc::ptr_eq(after.tangent(), before.tangent()));
    }

    #[test]
    fn test_program_into_pruned_does_not_clone_programs_without_unused_boundaries() {
        /// Identity whose clone count detects an otherwise discarded reconstruction of the program.
        #[derive(Debug)]
        struct CloneCountingOperation {
            /// Number of copies of this operation made since the counter was reset.
            clones: Rc<Cell<usize>>,
        }

        impl Clone for CloneCountingOperation {
            fn clone(&self) -> Self {
                self.clones.set(self.clones.get() + 1);
                Self { clones: Rc::clone(&self.clones) }
            }
        }

        impl Operation for CloneCountingOperation {
            type Type = ArrayType;

            fn name(&self) -> &'static str {
                "clone_counting_identity"
            }

            fn infer_output_types(
                &self,
                input_types: &[ArrayType],
                _region_interfaces: &[RegionInterface<ArrayType>],
            ) -> Result<Vec<ArrayType>, TypeError> {
                check_count!("input", input_types, 1, TypeError);
                Ok(input_types.to_vec())
            }
        }

        let clones = Rc::new(Cell::new(0));
        let mut builder = ProgramBuilder::<Array, CloneCountingOperation>::new();
        let input = builder.add_input(ArrayType::scalar(DataType::F64));
        let output = builder
            .add_instruction(CloneCountingOperation { clones: Rc::clone(&clones) }, Vec::new(), vec![input], None)
            .unwrap()[0];
        let program = builder.build::<Array, Array>(vec![output], Placeholder, Placeholder).unwrap();
        let rendering = program.to_string();
        clones.set(0);
        let pruned = program.into_pruned().unwrap();
        assert_eq!(clones.get(), 0);
        assert_eq!(pruned.to_string(), rendering);
    }

    #[test]
    fn test_program_into_pruned_shares_pruned_regions() {
        // Three conditions attach the same branch region. The first two use only their first outputs and share one
        // pruned copy of the region, while the third uses both of its outputs and keeps the region whole.
        let mut builder = ProgramBuilder::<Array, ArrayOperation<Array>>::new();
        let p = builder.add_input(ArrayType::scalar(DataType::Boolean));
        let x = builder.add_input(ArrayType::scalar(DataType::F64));
        let y = builder.add_input(ArrayType::scalar(DataType::F64));
        let branch = builder.import_program(pruning_branch(false));
        let mut condition = |inputs: Vec<AtomId>| {
            builder
                .add_instruction(ConditionOperation::<ArrayType>::new(), vec![branch, branch], inputs, None)
                .unwrap()
                .to_vec()
        };
        let first = condition(vec![p, x, y]);
        let second = condition(vec![p, y, x]);
        let third = condition(vec![p, x, y]);
        let program = builder
            .build::<Vec<Array>, Vec<Array>>(
                vec![first[0], second[0], third[0], third[1]],
                vec![Placeholder; 3],
                vec![Placeholder; 4],
            )
            .unwrap();
        assert_eq!(
            program.into_pruned().unwrap().to_string(),
            indoc! {"
                lambda %0:bool[], %1:f64[], %2:f64[] .
                let %3:f64[] = condition %0 %1 [
                    true=^0={
                        lambda %0:f64[] .
                        let %1:f64[] = neg %0
                        in (%1)
                    },
                    false=^0,
                ]
                    %4:f64[] = condition %0 %2 [
                        true=^0,
                        false=^0,
                    ]
                    %5:f64[], %6:f64[] = condition %0 %1 %2 [
                        true=^1={
                            lambda %0:f64[], %1:f64[] .
                            let %2:f64[] = neg %0
                                %3:f64[] = mul %1 %1
                            in (%2, %3)
                        },
                        false=^1,
                    ]
                in (%3, %4, %5, %6)"},
        );
    }

    #[test]
    fn test_program_into_pruned_preserves_region_input_order() {
        // Input boundary positions need not match atom positions: this branch receives atoms 2 and 0, in that
        // order. Only its first output is demanded, so the region liveness query and emitter must keep atom 2.
        let scalar = ArrayType::scalar(DataType::F64);
        let branch: Program<Array, ArrayOperation<Array>, Vec<Array>, Vec<Array>> = Program::new(
            vec![Placeholder; 2],
            vec![Placeholder; 2],
            vec![Region::new(
                vec![Atom::Variable(scalar.clone()); 4],
                vec![AtomId::new(2), AtomId::new(0)],
                vec![AtomId::new(1), AtomId::new(3)],
                vec![
                    Instruction::new(
                        NegOperation::new().into(),
                        vec![AtomId::new(2)],
                        vec![AtomId::new(1)],
                        Vec::new(),
                    ),
                    Instruction::new(
                        NegOperation::new().into(),
                        vec![AtomId::new(0)],
                        vec![AtomId::new(3)],
                        Vec::new(),
                    ),
                ],
            )],
            RegionId::new(0),
        )
        .unwrap();
        let mut builder = ProgramBuilder::<Array, ArrayOperation<Array>>::new();
        let predicate = builder.add_input(ArrayType::scalar(DataType::Boolean));
        let first = builder.add_input(scalar.clone());
        let second = builder.add_input(scalar);
        let branch = builder.import_program(branch);
        let outputs = builder
            .add_instruction(
                ConditionOperation::<ArrayType>::new(),
                vec![branch, branch],
                vec![predicate, first, second],
                None,
            )
            .unwrap()
            .to_vec();
        let program = builder
            .build::<Vec<Array>, Vec<Array>>(vec![outputs[0]], vec![Placeholder; 3], vec![Placeholder])
            .unwrap();
        assert_eq!(
            program.to_string(),
            indoc! {"
                lambda %0:bool[], %1:f64[], %2:f64[] .
                let %3:f64[], %4:f64[] = condition %0 %1 %2 [
                    true=^0={
                        lambda %2:f64[], %0:f64[] .
                        let %1:f64[] = neg %2
                            %3:f64[] = neg %0
                        in (%1, %3)
                    },
                    false=^0,
                ]
                in (%3)"},
        );
        assert_eq!(
            program.into_pruned().unwrap().to_string(),
            indoc! {"
                lambda %0:bool[], %1:f64[], %2:f64[] .
                let %3:f64[] = condition %0 %1 [
                    true=^0={
                        lambda %0:f64[] .
                        let %1:f64[] = neg %0
                        in (%1)
                    },
                    false=^0,
                ]
                in (%3)"},
        );
    }

    #[test]
    fn test_program_into_pruned_keeps_retained_work() {
        // The second output of the condition is unused, but the branch prints `y`, so the condition drops the output
        // and keeps the input `y` for the print, which stays in the branch.
        let mut builder = ProgramBuilder::<Array, ArrayOperation<Array>>::new();
        let p = builder.add_input(ArrayType::scalar(DataType::Boolean));
        let x = builder.add_input(ArrayType::scalar(DataType::F64));
        let y = builder.add_input(ArrayType::scalar(DataType::F64));
        let branch = builder.import_program(pruning_branch(true));
        let outputs = builder
            .add_instruction(ConditionOperation::<ArrayType>::new(), vec![branch, branch], vec![p, x, y], None)
            .unwrap()
            .to_vec();
        let program = builder
            .build::<Vec<Array>, Vec<Array>>(vec![outputs[0]], vec![Placeholder; 3], vec![Placeholder])
            .unwrap();
        assert_eq!(
            program.into_pruned().unwrap().to_string(),
            indoc! {"
                lambda %0:bool[], %1:f64[], %2:f64[] .
                let %3:f64[] = condition %0 %1 %2 [
                    true=^0={
                        lambda %0:f64[], %1:f64[] .
                        let %2:f64[] = neg %0
                            %3:f64[] = print [label=y] %1
                        in (%2)
                    },
                    false=^0,
                ]
                in (%3)"},
        );
    }

    #[test]
    fn test_program_into_pruned_prunes_nested_regions() {
        // The outer condition uses both outputs of its branch, so it keeps its boundary, but its branch returns only the
        // first output of an inner condition, which is pruned inside the copy of the outer branch.
        let scalar = ArrayType::scalar(DataType::F64);
        let mut outer_branch = ProgramBuilder::<Array, ArrayOperation<Array>>::new();
        let p = outer_branch.add_input(ArrayType::scalar(DataType::Boolean));
        let x = outer_branch.add_input(scalar.clone());
        let y = outer_branch.add_input(scalar.clone());
        let inner_branch = outer_branch.import_program(pruning_branch(false));
        let inner = outer_branch
            .add_instruction(
                ConditionOperation::<ArrayType>::new(),
                vec![inner_branch, inner_branch],
                vec![p, x, y],
                None,
            )
            .unwrap()
            .to_vec();
        let outer_branch = outer_branch
            .build::<Vec<Array>, Vec<Array>>(vec![inner[0], y], vec![Placeholder; 3], vec![Placeholder; 2])
            .unwrap();

        let mut builder = ProgramBuilder::<Array, ArrayOperation<Array>>::new();
        let p = builder.add_input(ArrayType::scalar(DataType::Boolean));
        let x = builder.add_input(scalar.clone());
        let y = builder.add_input(scalar);
        let outer_branch = builder.import_program(outer_branch);
        let outputs = builder
            .add_instruction(
                ConditionOperation::<ArrayType>::new(),
                vec![outer_branch, outer_branch],
                vec![p, p, x, y],
                None,
            )
            .unwrap()
            .to_vec();
        let program = builder
            .build::<Vec<Array>, Vec<Array>>(outputs, vec![Placeholder; 3], vec![Placeholder; 2])
            .unwrap();
        assert_eq!(
            program.into_pruned().unwrap().to_string(),
            indoc! {"
                lambda %0:bool[], %1:f64[], %2:f64[] .
                let %3:f64[], %4:f64[] = condition %0 %0 %1 %2 [
                    true=^1={
                        lambda %0:bool[], %1:f64[], %2:f64[] .
                        let %3:f64[] = condition %0 %1 [
                            true=^0={
                                lambda %0:f64[] .
                                let %1:f64[] = neg %0
                                in (%1)
                            },
                            false=^0,
                        ]
                        in (%3, %2)
                    },
                    false=^1,
                ]
                in (%3, %4)"},
        );
    }

    #[test]
    fn test_program_into_pruned_rejects_invalid_prunings() {
        // Operations over a `neg` body, which they supply with their input, whose prunings drop the output that is
        // used or the instruction input that supplies the body input that it needs.
        #[derive(Clone, Debug)]
        enum InvalidPruningOperation {
            Neg,
            DropsUsedOutput,
            DropsLiveInput,
        }

        impl Operation for InvalidPruningOperation {
            type Type = ArrayType;

            fn name(&self) -> &'static str {
                match self {
                    Self::Neg => "neg",
                    Self::DropsUsedOutput | Self::DropsLiveInput => "invalid_pruning",
                }
            }

            fn region_slots(&self) -> &'static [RegionSlot] {
                match self {
                    Self::Neg => &[],
                    Self::DropsUsedOutput | Self::DropsLiveInput => const { &[RegionSlot::computation("body")] },
                }
            }

            fn infer_output_types(
                &self,
                input_types: &[ArrayType],
                region_interfaces: &[RegionInterface<ArrayType>],
            ) -> Result<Vec<ArrayType>, TypeError> {
                match self {
                    Self::Neg => Ok(input_types.to_vec()),
                    Self::DropsUsedOutput | Self::DropsLiveInput => Ok(region_interfaces[0].output_types().to_vec()),
                }
            }

            fn input_region_provenance(&self, _region_index: usize, input_index: usize) -> InputRegionProvenance {
                InputRegionProvenance::Input { index: input_index }
            }

            fn prune_boundary(
                &self,
                input_types: &[Self::Type],
                used_outputs: &[bool],
                _regions: &mut dyn RegionLiveness,
            ) -> Result<Option<OperationBoundaryPruning<Self>>, ProgramError> {
                let (kept_inputs, kept_outputs) = match self {
                    Self::Neg => return Ok(None),
                    Self::DropsUsedOutput => (vec![true; input_types.len()], vec![false; used_outputs.len()]),
                    Self::DropsLiveInput => (vec![false; input_types.len()], used_outputs.to_vec()),
                };
                Ok(Some(OperationBoundaryPruning { operation: self.clone(), kept_inputs, kept_outputs }))
            }
        }

        let program = |operation: InvalidPruningOperation| {
            let mut body = ProgramBuilder::<Array, InvalidPruningOperation>::new();
            let x = body.add_input(ArrayType::scalar(DataType::F64));
            let negated = body.add_instruction(InvalidPruningOperation::Neg, Vec::new(), vec![x], None).unwrap()[0];
            let body =
                body.build::<Vec<Array>, Vec<Array>>(vec![negated], vec![Placeholder], vec![Placeholder]).unwrap();
            let mut builder = ProgramBuilder::<Array, InvalidPruningOperation>::new();
            let x = builder.add_input(ArrayType::scalar(DataType::F64));
            let body = builder.import_program(body);
            let output = builder.add_instruction(operation, vec![body], vec![x], None).unwrap()[0];
            builder.build::<Vec<Array>, Vec<Array>>(vec![output], vec![Placeholder], vec![Placeholder]).unwrap()
        };
        assert!(matches!(
            program(InvalidPruningOperation::DropsUsedOutput).into_pruned(),
            Err(ProgramError::MalformedProgram(message))
                if message == "the boundary pruning of operation `invalid_pruning` drops its used output 0",
        ));
        assert!(matches!(
            program(InvalidPruningOperation::DropsLiveInput).into_pruned(),
            Err(ProgramError::MalformedProgram(message)) if message == "boundary pruning drops a live input of region ^0",
        ));
    }

    #[test]
    fn test_program_into_filtered() {
        let mut builder = ProgramBuilder::<Array, ArrayOperation<Array>>::new();
        let i0 = builder.add_input(ArrayType::scalar(DataType::F64));
        let i1 = builder.add_input(ArrayType::scalar(DataType::F64));
        let c0 = builder.add_constant(Array::scalar(2.0f64).unwrap());
        let v0 = builder.add_instruction(NegOperation::new(), Vec::new(), vec![i0], None).unwrap()[0];
        let v1 = builder.add_instruction(AddOperation::new(), Vec::new(), vec![v0, c0], None).unwrap()[0];
        let program =
            builder.build::<(Array, Array), Array>(vec![v1], (Placeholder, Placeholder), Placeholder).unwrap();

        // Dead inputs are pruned and constants are lifted: `i1` is dead for `v1`, so it is dropped,
        // and `c0` is rebuilt into the projected program.
        let (pruned, pruned_live) = program.clone().into_filtered(&[i0, i1], &[v1], &[]).unwrap();
        assert_eq!(pruned_live, vec![0]);
        assert_eq!(pruned.input_ids().len(), 1);
        assert_eq!(pruned.interpret(vec![Array::scalar(4.0).unwrap()]), Ok(vec![Array::scalar(-2.0).unwrap()]));

        // Selecting an intermediate atom (i.e., `v0`) as the output drops the downstream `add`
        // and the now-dead constant.
        let (intermediate, intermediate_live) = program.clone().into_filtered(&[i0], &[v0], &[]).unwrap();
        assert_eq!(intermediate_live, vec![0]);
        assert_eq!(intermediate.instructions().len(), 1);
        assert_eq!(intermediate.interpret(vec![Array::scalar(5.0).unwrap()]), Ok(vec![Array::scalar(-5.0).unwrap()]));

        // Forwarding an input directly as an output yields an instruction-free program over only that input.
        let (forwarded, forwarded_live) = program.clone().into_filtered(&[i0, i1], &[i0], &[]).unwrap();
        assert_eq!(forwarded_live, vec![0]);
        assert_eq!(forwarded.instructions().len(), 0);
        assert_eq!(forwarded.interpret(vec![Array::scalar(7.0).unwrap()]), Ok(vec![Array::scalar(7.0).unwrap()]));

        // Reaching a variable that is neither a selected input nor produced by an instruction is rejected:
        // `v1` depends on `i0`, which is omitted from the selected inputs here.
        assert!(matches!(program.clone().into_filtered(&[i1], &[v1], &[]), Err(ProgramError::MalformedProgram(_))));

        // Providing the same input atom more than once is rejected.
        assert!(matches!(program.clone().into_filtered(&[i0, i0], &[v1], &[]), Err(ProgramError::MalformedProgram(_))));

        // A keep-alive entry naming an otherwise-pruned atom retains its producing instruction chain without
        // widening the projection's outputs: projecting onto `v0` alone drops the downstream `add` and the constant,
        // while keeping `v1` alive pulls them back in.
        let (kept, kept_live) = program.clone().into_filtered(&[i0], &[v0], &[v1]).unwrap();
        assert_eq!(kept_live, vec![0]);
        assert_eq!(kept.instructions().len(), 2);
        assert_eq!(kept.output_ids().len(), 1);
        assert_eq!(kept.interpret(vec![Array::scalar(5.0).unwrap()]), Ok(vec![Array::scalar(-5.0).unwrap()]));

        // A keep-alive entry naming a dead input pins it as a live public input instead of pruning it.
        let (pinned, pinned_live) = program.into_filtered(&[i0, i1], &[v1], &[i1]).unwrap();
        assert_eq!(pinned_live, vec![0, 1]);
        assert_eq!(pinned.input_ids().len(), 2);
        assert_eq!(
            pinned.interpret(vec![Array::scalar(4.0).unwrap(), Array::scalar(9.0).unwrap()]),
            Ok(vec![Array::scalar(-2.0).unwrap()]),
        );

        // Observable effects are implicit roots even when neither their results nor their inputs are explicitly
        // kept alive.
        let mut builder = ProgramBuilder::<Array, ArrayOperation<Array>>::new();
        let input = builder.add_input(ArrayType::scalar(DataType::F64));
        let output = builder.add_instruction(NegOperation::new(), Vec::new(), vec![input], None).unwrap()[0];
        builder.add_instruction(PrintOperation::new("x"), Vec::new(), vec![input], None).unwrap();
        let effectful = builder.build::<Array, Array>(vec![output], Placeholder, Placeholder).unwrap();
        let (filtered, live) = effectful.into_filtered(&[input], &[output], &[]).unwrap();
        assert_eq!(live, vec![0]);
        assert_eq!(filtered.instructions().len(), 2);
        assert_eq!(filtered.effects().classes(), EffectClasses::single(EffectClass::OrderedIo));

        // Zero-output effects are preserved explicitly because they have no result atom that can serve as a root.
        let mut builder = ProgramBuilder::<Array, ZeroOutputEffectOperation>::new();
        let input = builder.add_input(ArrayType::scalar(DataType::F64));
        builder.add_instruction(ZeroOutputEffectOperation, Vec::new(), vec![input], None).unwrap();
        let effectful = builder.build::<Array, Vec<Array>>(Vec::new(), Placeholder, Vec::new()).unwrap();
        let (filtered, live) = effectful.into_filtered(&[input], &[], &[]).unwrap();
        assert_eq!(live, vec![0]);
        assert_eq!(filtered.instructions().len(), 1);
    }

    #[test]
    fn test_program_into_filtered_removes_unused_reference_new_but_keeps_reference_read() {
        // Liveness analysis roots the same instructions as simplification: an allocation that nothing accesses has no
        // observable consequence when unused and is pruned, while an unused read does and is retained together with the
        // allocation it reads.
        let build_program = || {
            let mut builder = ProgramBuilder::<TestValue, TestIrOperation>::new();
            let input = builder.add_input(ArrayType::scalar(DataType::F32).into());
            builder.add_instruction(ReferenceNewOperation::new(), Vec::new(), vec![input], None).unwrap();
            let read = builder.add_instruction(ReferenceNewOperation::new(), Vec::new(), vec![input], None).unwrap()[0];
            builder.add_instruction(ReferenceReadOperation::new(), Vec::new(), vec![read], None).unwrap();
            let program = builder
                .build::<Vec<TestValue>, Vec<TestValue>>(vec![input], vec![Placeholder], vec![Placeholder])
                .unwrap();
            (program, input)
        };
        let expected = indoc! {"
            lambda %0:f32[] .
            let %1:ref<f32[]> = reference_new %0
                %2:f32[] = reference_read %1
            in (%0)
        "}
        .trim_end();
        let (program, input) = build_program();
        let (filtered, live) = program.into_filtered(&[input], &[input], &[]).unwrap();
        assert_eq!(live, vec![0]);
        assert_eq!(filtered.to_string(), expected);
    }

    #[test]
    fn test_program_into_filtered_retains_deferred_work() {
        // Zero-output operation that carries only deferred work, so no result atom or effect class can root it.
        #[derive(Clone, Debug)]
        struct DeferredOperation;

        impl Operation for DeferredOperation {
            type Type = ArrayType;

            fn name(&self) -> &'static str {
                "deferred"
            }

            fn infer_output_types(
                &self,
                input_types: &[ArrayType],
                _region_interfaces: &[RegionInterface<ArrayType>],
            ) -> Result<Vec<ArrayType>, TypeError> {
                check_count!("input", input_types, 1, TypeError);
                Ok(Vec::new())
            }

            fn effects(&self) -> Cow<'_, Effects> {
                Cow::Owned(Effects::empty().clone().with_deferred_work())
            }
        }

        // Deferred work is an implicit liveness root for the projection, which keeps the input it consumes live even
        // though no requested output depends on it.
        let build_program = || {
            let mut builder = ProgramBuilder::<Array, DeferredOperation>::new();
            let input = builder.add_input(ArrayType::scalar(DataType::F64));
            builder.add_instruction(DeferredOperation, Vec::new(), vec![input], None).unwrap();
            let program = builder.build::<Array, Vec<Array>>(Vec::new(), Placeholder, Vec::new()).unwrap();
            (program, input)
        };
        let expected = indoc! {"
            lambda %0:f64[] .
            let () = deferred %0
            in ()
        "}
        .trim_end();
        let (program, input) = build_program();
        assert_eq!(program.clone().into_simplified().unwrap().to_string(), expected);
        let (filtered, live) = program.into_filtered(&[input], &[], &[]).unwrap();
        assert_eq!(live, vec![0]);
        assert_eq!(filtered.to_string(), expected);
    }

    #[test]
    fn test_program_into_filtered_preserves_provenance() {
        // Projection onto an intermediate atom keeps the provenance of the instructions it retains and, like
        // simplification, retains the effectful instruction without widening the projection's outputs.
        let (program, input, shifted) = provenance_preservation_fixture();
        let (filtered, live) = program.into_filtered(&[input], &[shifted], &[]).unwrap();
        assert_eq!(live, vec![0]);
        assert_eq!(
            filtered
                .instructions()
                .iter()
                .map(|instruction| (instruction.operation().name(), instruction.provenance().clone()))
                .collect::<Vec<_>>(),
            vec![
                (
                    "neg",
                    Provenance::scope(
                        ProvenanceScope::new("outer"),
                        Provenance::scope(ProvenanceScope::new("inner"), Provenance::unknown()),
                    ),
                ),
                (
                    "add",
                    Provenance::fused([
                        Provenance::scope(ProvenanceScope::new("a"), Provenance::unknown()),
                        Provenance::scope(ProvenanceScope::new("b"), Provenance::unknown()),
                    ]),
                ),
                ("print", Provenance::scope(ProvenanceScope::new("effectful"), Provenance::unknown())),
            ],
        );
    }

    #[test]
    fn test_program_into_filtered_preserves_sealed_descendants_through_compaction() {
        let (program, body, rule) = filtering_metadata_fixture();
        let source = program.clone();
        let inputs = program.input_ids().to_vec();
        let outputs = program.output_ids().to_vec();
        let (filtered, live) = program.into_filtered(&inputs, &outputs, &[]).unwrap();
        assert_eq!(live, vec![0]);
        assert_filtering_metadata(&source, &filtered, &body, &rule);
    }

    #[test]
    fn test_program_into_filtered_retains_interned_callees() {
        // Filtering carries every nested region over verbatim, so every interned callee stays interned.
        let (program, simplified_callee, unsimplified_callee) = interned_callee_program();
        let inputs = program.input_ids().to_vec();
        let outputs = program.output_ids().to_vec();
        let (filtered, _) = program.into_filtered(&inputs, &outputs, &[]).unwrap();
        assert_eq!(filtered.instructions().len(), 1);
        let callees = interned_callees(&filtered);
        assert!(callees[0].as_ref().is_some_and(|callee| Arc::ptr_eq(callee, &simplified_callee)));
        assert!(callees[1].as_ref().is_some_and(|callee| Arc::ptr_eq(callee, &unsimplified_callee)));
    }

    #[test]
    fn test_program_into_filtered_keeps_inputs_that_constant_types_depend_on() {
        // Nothing reads the value of either input, and the type of the returned constant refers to the dimension
        // that both of them establish. The first one is kept, so that the rebuilt program still establishes it.
        let length = DimensionVariable::new("length", DimensionBounds::positive(Some(8)).unwrap());
        let vector = ArrayType::new(DataType::F32, Shape::new(vec![Dimension::Dynamic(length)]));
        let mut builder = ProgramBuilder::<ArrayType, TestRegionOperation>::new();
        let first = builder.add_input(vector.clone());
        let second = builder.add_input(vector.clone());
        let constant = builder.add_constant(vector.clone());
        let program = builder
            .build::<Vec<ArrayType>, Vec<ArrayType>>(vec![constant], vec![Placeholder; 2], vec![Placeholder])
            .unwrap();
        let (filtered, live) = program.clone().into_filtered(&[first, second], &[constant], &[]).unwrap();
        assert_eq!(live, vec![0]);
        assert_eq!(filtered.input_types().as_ref(), std::slice::from_ref(&vector));
        assert_eq!(filtered.output_types().as_ref(), &[vector]);

        // An input that is kept for another reason and establishes the dimension is enough.
        let (_, live) = program.into_filtered(&[first, second], &[constant], &[second]).unwrap();
        assert_eq!(live, vec![1]);
    }

    #[test]
    fn test_program_into_filtered_rejects_used_inputs_that_retained_instructions_produce() {
        let rejection = |input: AtomId| {
            Err(ProgramError::MalformedProgram(format!(
                "filter input atom {input} is produced by an instruction that the filtered program retains",
            )))
        };

        // The swap has an observable effect, so it remains, and its result cannot also be an input that is used.
        let mut builder = ProgramBuilder::<TestValue, TestIrOperation>::new();
        let input = builder.add_input(ArrayType::scalar(DataType::F64).into());
        let replacement = builder.add_constant(TestValue::Array(Array::scalar(11.0f64).unwrap()));
        let reference =
            builder.add_instruction(ReferenceNewOperation::new(), Vec::new(), vec![input], None).unwrap()[0];
        let previous = builder
            .add_instruction(ReferenceSwapOperation::new(), Vec::new(), vec![reference, replacement], None)
            .unwrap()[0];
        let read =
            builder.add_instruction(ReferenceReadOperation::new(), Vec::new(), vec![reference], None).unwrap()[0];
        let program = builder
            .build::<Vec<TestValue>, Vec<TestValue>>(vec![read, previous], vec![Placeholder], vec![Placeholder; 2])
            .unwrap();
        assert_eq!(
            program.clone().into_filtered(&[input, previous], &[read, previous], &[]).map(|(_, live)| live),
            rejection(previous),
        );

        // When nothing uses that input it is dropped, and the swap is still performed.
        let (filtered, live) = program.into_filtered(&[input, previous], &[read], &[]).unwrap();
        assert_eq!(live, vec![0]);
        assert_eq!(
            filtered.instructions().iter().map(|instruction| instruction.operation().name()).collect::<Vec<_>>(),
            vec!["reference_new", "reference_swap", "reference_read"],
        );
        assert_eq!(
            filtered.interpret(vec![TestValue::Array(Array::scalar(7.0f64).unwrap())]),
            Ok(vec![TestValue::Array(Array::scalar(11.0f64).unwrap())]),
        );

        // A checked conversion to a dimension remains for its check, so its result cannot be a used input either.
        let extent = DimensionType::from(DimensionVariable::new("extent", DimensionBounds::new(1, Some(9)).unwrap()));
        let mut builder = ProgramBuilder::<TestValue, TestIrOperation>::new();
        let scalar = builder.add_input(ArrayType::scalar(DataType::I32).into());
        let dimension = builder
            .add_instruction(DimensionFromScalarOperation::new(extent), Vec::new(), vec![scalar], None)
            .unwrap()[0];
        let program = builder
            .build::<Vec<TestValue>, Vec<TestValue>>(vec![dimension], vec![Placeholder], vec![Placeholder])
            .unwrap();
        assert_eq!(
            program.into_filtered(&[scalar, dimension], &[dimension], &[]).map(|(_, live)| live),
            rejection(dimension),
        );

        // The sort remains for its second result, so its first result cannot be a used input.
        let vector = ArrayType::new_static(DataType::F64, [3]);
        let mut builder = ProgramBuilder::<Array, ArrayOperation<Array>>::new();
        let keys = builder.add_input(vector.clone());
        let values = builder.add_input(vector);
        let sorted = builder
            .add_instruction(SortOperation::new(0, SortDirection::Ascending), Vec::new(), vec![keys, values], None)
            .unwrap()
            .to_vec();
        let program = builder
            .build::<Vec<Array>, Vec<Array>>(sorted.clone(), vec![Placeholder; 2], vec![Placeholder; 2])
            .unwrap();
        assert_eq!(
            program.clone().into_filtered(&[keys, values, sorted[0]], &sorted, &[]).map(|(_, live)| live),
            rejection(sorted[0]),
        );

        // When every result is an input, nothing retains the sort and the program is cut there.
        let (filtered, live) = program.into_filtered(&[keys, values, sorted[0], sorted[1]], &sorted, &[]).unwrap();
        assert_eq!(live, vec![2, 3]);
        assert!(filtered.instructions().is_empty());
    }

    #[test]
    fn test_program_into_filtered_keeps_constants_that_constant_types_depend_on() {
        // The captured vector has the captured dimension as its extent. The broadcast result has that extent too
        // and is offered as an input, but nothing uses it.
        let length = DimensionVariable::new("length", DimensionBounds::positive(Some(8)).unwrap());
        let vector = ArrayType::new(DataType::F64, Shape::new(vec![Dimension::Dynamic(length.clone())]));
        let mut builder = ProgramBuilder::<CaptureReference<ArrayIrType>, TestIrOperation>::new();
        let input = builder.add_input(ArrayType::scalar(DataType::F64).into());
        let dimension = builder.add_constant(CaptureReference::new(0, DimensionType::from(length).into()));
        let captured = builder.add_constant(CaptureReference::new(1, vector.into()));
        let broadcast = builder
            .add_instruction(DynamicBroadcastOperation::new(Vec::new()), Vec::new(), vec![input, dimension], None)
            .unwrap()[0];
        let program = builder
            .build::<Vec<CaptureReference<ArrayIrType>>, Vec<CaptureReference<ArrayIrType>>>(
                vec![dimension, captured],
                vec![Placeholder],
                vec![Placeholder; 2],
            )
            .unwrap();

        // The retained dimension already defines the extent, so no input is kept for it.
        let (filtered, live) = program.clone().into_filtered(&[input, broadcast], &[dimension, captured], &[]).unwrap();
        assert_eq!(live, Vec::<usize>::new());
        assert_eq!(
            filtered.to_string(),
            indoc! {"
                lambda  .
                let %0:dimension<length ∈ [1, 8)> = const capture#0:dimension<length ∈ [1, 8)>
                    %1:f64[length] = const capture#1:f64[length]
                in (%0, %1)"},
        );

        // The dimension is retained for the vector even when nothing uses its value.
        let (filtered, live) = program.into_filtered(&[input, broadcast], &[captured], &[]).unwrap();
        assert_eq!(live, Vec::<usize>::new());
        assert_eq!(
            filtered.to_string(),
            indoc! {"
                lambda  .
                let %0:f64[length] = const capture#1:f64[length]
                    %1:dimension<length ∈ [1, 8)> = const capture#0:dimension<length ∈ [1, 8)>
                in (%0)"},
        );

        // The matrix is the only selected input, and nothing uses it. It is the result of an instruction, so it is
        // not kept for the extent that only an input of the program establishes. Once it is listed as kept alive,
        // it establishes both extents, so the captured dimension that defines the other one is not retained.
        let length = DimensionVariable::new("length", DimensionBounds::positive(Some(8)).unwrap());
        let width = DimensionVariable::new("width", DimensionBounds::positive(Some(8)).unwrap());
        let vector = |extent: &DimensionVariable| {
            ArrayIrType::from(ArrayType::new(DataType::F64, Shape::new(vec![Dimension::Dynamic(extent.clone())])))
        };
        let mut builder = ProgramBuilder::<CaptureReference<ArrayIrType>, TestIrOperation>::new();
        let input = builder.add_input(ArrayType::scalar(DataType::F64).into());
        let rows = builder.add_input(DimensionType::from(length.clone()).into());
        let columns = builder.add_constant(CaptureReference::new(0, DimensionType::from(width.clone()).into()));
        let first = builder.add_constant(CaptureReference::new(1, vector(&length)));
        let second = builder.add_constant(CaptureReference::new(2, vector(&width)));
        let matrix = builder
            .add_instruction(DynamicBroadcastOperation::new(Vec::new()), Vec::new(), vec![input, rows, columns], None)
            .unwrap()[0];
        let program = builder
            .build::<Vec<CaptureReference<ArrayIrType>>, Vec<CaptureReference<ArrayIrType>>>(
                vec![first, second],
                vec![Placeholder; 2],
                vec![Placeholder; 2],
            )
            .unwrap();
        assert!(matches!(
            program.clone().into_filtered(&[matrix], &[first, second], &[]),
            Err(ProgramError::MalformedProgram(message))
                if message == "a retained constant refers to type identity length, which neither a used input nor a \
                               selected input of this program establishes",
        ));
        let (filtered, live) = program.into_filtered(&[matrix], &[first, second], &[matrix]).unwrap();
        assert_eq!(live, vec![0]);
        assert_eq!(
            filtered.to_string(),
            indoc! {"
                lambda %0:f64[length, width] .
                let %1:f64[length] = const capture#1:f64[length]
                    %2:f64[width] = const capture#2:f64[width]
                in (%1, %2)"},
        );
    }

    #[test]
    fn test_program_into_filtered_drops_what_only_dropped_constants_depend_on() {
        // The returned constant refers to `second`. The constant that defines `second` refers to `first`, which only
        // the input of the program establishes. The selected result of the instruction establishes `second`, so
        // neither that constant nor anything that establishes `first` is needed.
        let first = StructuralIdentity::new("first");
        let second = StructuralIdentity::new("second");
        let mut builder = ProgramBuilder::<StructuralType, StructuralOperation>::new();
        let input = builder.add_input(StructuralType::reference(first.clone()));
        builder.add_constant(StructuralType { definitions: vec![second.clone()], references: vec![first] });
        let constant = builder.add_constant(StructuralType::reference(second.clone()));
        let result = builder.add_instruction(StructuralOperation, Vec::new(), vec![constant], None).unwrap()[0];
        let program = builder
            .build::<Vec<StructuralType>, Vec<StructuralType>>(
                vec![constant, result],
                vec![Placeholder],
                vec![Placeholder; 2],
            )
            .unwrap();
        for inputs in [vec![result], vec![result, input]] {
            let (filtered, live) = program.clone().into_filtered(&inputs, &[constant, result], &[]).unwrap();
            assert_eq!(live, vec![0]);
            assert_eq!(
                filtered.atoms(),
                &[
                    Atom::Variable(StructuralType::reference(second.clone())),
                    Atom::Constant(StructuralType::reference(second.clone())),
                ],
            );
            assert!(filtered.instructions().is_empty());
        }
    }

    #[test]
    fn test_program_into_filtered_keeps_inputs_independently_of_constant_order() {
        // The returned constants refer to `first` and `second` and one of them defines `third`. Of the inputs of
        // the program, the first one establishes `first`, the second one `first` and `second`, and the third one
        // `first`. The result of the instruction mentions `first` and `third`.
        let first = StructuralIdentity::new("first");
        let second = StructuralIdentity::new("second");
        let third = StructuralIdentity::new("third");
        let references = |identities: &[&StructuralIdentity]| StructuralType {
            definitions: Vec::new(),
            references: identities.iter().map(|identity| (*identity).clone()).collect(),
        };
        for reversed in [false, true] {
            let mut builder = ProgramBuilder::<StructuralType, StructuralOperation>::new();
            let x = builder.add_input(references(&[&first]));
            let y = builder.add_input(references(&[&first, &second]));
            let z = builder.add_input(references(&[&first]));
            let mut constants = vec![references(&[&first]), references(&[&second])];
            if reversed {
                constants.reverse();
            }

            let mut outputs = constants.into_iter().map(|constant| builder.add_constant(constant)).collect::<Vec<_>>();
            outputs.push(builder.add_constant(StructuralType::definition(third.clone())));
            let operand = builder.add_constant(references(&[&first, &third]));
            let result = builder.add_instruction(StructuralOperation, Vec::new(), vec![operand], None).unwrap()[0];
            let program = builder
                .build::<Vec<StructuralType>, Vec<StructuralType>>(
                    outputs.clone(),
                    vec![Placeholder; 3],
                    vec![Placeholder; 3],
                )
                .unwrap();

            // Only one selected input establishes `second`, and it establishes `first` too, so nothing else is kept,
            // in whatever order the constants were declared. The result of the instruction is never kept for its
            // type, which would give `third` a second definition.
            let filter = |inputs: &[AtomId], outputs: &[AtomId]| {
                program.clone().into_filtered(inputs, outputs, &[]).map(|(_, live)| live)
            };
            assert_eq!(filter(&[result, x, y, z], &outputs), Ok(vec![2]));
            assert_eq!(filter(&[result, z, y, x], &outputs), Ok(vec![2]));

            // Several selected inputs establish `first`, and the first of them is kept.
            let first_output = outputs[usize::from(reversed)];
            assert_eq!(filter(&[result, z, x], &[first_output]), Ok(vec![1]));
            assert_eq!(filter(&[result, x, y, z], &[first_output]), Ok(vec![1]));

            // An input that is used establishes `first` already.
            assert_eq!(filter(&[result, x, z], &[first_output, z]), Ok(vec![2]));

            // No selected input of the program establishes `second`.
            assert_eq!(
                filter(&[result, x, z], &outputs),
                Err(ProgramError::MalformedProgram(
                    "a retained constant refers to type identity second, which neither a used input nor a selected \
                     input of this program establishes"
                        .to_string()
                )),
            );

            // When no input is selected, the first input that establishes either identity is `x` for `first` and
            // `y` for `second`, and the one that is reported is the one whose input comes first.
            assert_eq!(
                filter(&[result], &outputs),
                Err(ProgramError::MalformedProgram(
                    "a retained constant refers to type identity first, which neither a used input nor a selected \
                     input of this program establishes"
                        .to_string()
                )),
            );

            // The first formal input mentions `second` before `first`. The other input has a smaller atom number
            // and establishes `third`, which is missing too.
            let mut atoms = vec![Atom::Variable(references(&[&third])), Atom::Variable(references(&[&second, &first]))];
            let mut constants = vec![references(&[&first]), references(&[&second]), references(&[&third])];
            if reversed {
                constants.reverse();
            }

            atoms.extend(constants.into_iter().map(Atom::Constant));
            let outputs = [2, 3, 4].map(AtomId::new);
            let region = Region::new(atoms, vec![AtomId::new(1), AtomId::new(0)], outputs.to_vec(), Vec::new());
            let program = Program::<_, StructuralOperation, Vec<StructuralType>, Vec<StructuralType>>::new(
                vec![Placeholder; 2],
                vec![Placeholder; 3],
                vec![region],
                RegionId::new(0),
            )
            .unwrap();
            assert_eq!(
                program.into_filtered(&[], &outputs, &[]).map(|(_, live)| live),
                Err(ProgramError::MalformedProgram(
                    "a retained constant refers to type identity second, which neither a used input nor a selected \
                     input of this program establishes"
                        .to_string()
                )),
            );
        }
    }

    #[test]
    fn test_program_into_filtered_keeps_instruction_results_only_when_asked() {
        // One returned constant refers to `second`, which another constant defines with a type that refers to
        // `third`. The other returned constant refers to `first`. The inputs of the program establish `first` and
        // `third`, and neither is selected. The result of the instruction mentions `first` and `second`.
        let first = StructuralIdentity::new("first");
        let second = StructuralIdentity::new("second");
        let third = StructuralIdentity::new("third");
        for reversed in [false, true] {
            let mut builder = ProgramBuilder::<StructuralType, StructuralOperation>::new();
            builder.add_input(StructuralType::reference(first.clone()));
            builder.add_input(StructuralType::reference(third.clone()));
            let mut constants =
                vec![StructuralType::reference(second.clone()), StructuralType::reference(first.clone())];
            if reversed {
                constants.reverse();
            }

            let outputs = constants.into_iter().map(|constant| builder.add_constant(constant)).collect::<Vec<_>>();
            builder.add_constant(StructuralType { definitions: vec![second.clone()], references: vec![third.clone()] });
            let operand = builder.add_constant(StructuralType {
                definitions: Vec::new(),
                references: vec![first.clone(), second.clone()],
            });
            let result = builder.add_instruction(StructuralOperation, Vec::new(), vec![operand], None).unwrap()[0];
            let program = builder
                .build::<Vec<StructuralType>, Vec<StructuralType>>(
                    outputs.clone(),
                    vec![Placeholder; 2],
                    vec![Placeholder; 2],
                )
                .unwrap();

            // Keeping the result would establish `first` and `second` and make `third` unnecessary, but the filter
            // does not choose that on its own. The identity that it reports does not depend on the order of the
            // constants.
            assert!(matches!(
                program.clone().into_filtered(&[result], &outputs, &[]),
                Err(ProgramError::MalformedProgram(message))
                    if message == "a retained constant refers to type identity first, which neither a used input nor \
                                   a selected input of this program establishes",
            ));

            // The caller chooses it by keeping it alive.
            let (filtered, live) = program.clone().into_filtered(&[result], &outputs, &[result]).unwrap();
            assert_eq!(live, vec![0]);
            assert_eq!(filtered.atoms().len(), 3);
            assert_eq!(filtered.atoms().iter().filter(|atom| atom.is_variable()).count(), 1);
            assert!(filtered.instructions().is_empty());
        }
    }

    #[test]
    fn test_program_into_filtered_keeps_random_programs_sealed() {
        let mut random = TestRandom::new();
        for case in 0..RANDOM_PROGRAM_COUNT {
            let Some(RandomCaptureProgram { program, atoms, instruction_outputs, outputs }) =
                random_capture_program(&mut random)
            else {
                continue;
            };
            let entry_inputs = program.entry_region().input_ids().to_vec();
            // The constants are returned more often than the generator returns them, because what a filter must
            // keep for types depends on which constants remain.
            let is_constant = |atom: &AtomId| program.atoms()[atom.index()].as_constant().is_some();
            let mut outputs = outputs.into_iter().filter(|_| random.below(3) != 0).collect::<Vec<_>>();
            outputs.extend(atoms.iter().copied().filter(|atom| is_constant(atom) && random.below(2) == 0));
            let keep_alive = if random.below(4) == 0 { vec![atoms[random.below(atoms.len())]] } else { Vec::new() };

            // A filter over the inputs of the program succeeds whatever it is asked to return. Its result keeps the
            // order of the instructions and can be replayed.
            let filtered = program.clone().into_filtered(&entry_inputs, &outputs, &keep_alive);
            assert_eq!(filtered.as_ref().map(|_| ()), Ok(()), "case {case}:\n{program}");
            let (filtered, _) = filtered.unwrap();
            assert!(keeps_instruction_order(&filtered, &program), "case {case}:\n{program}");
            assert_eq!(replay_capture_program(&filtered), Ok(()), "case {case}:\n{program}");

            // A filter that omits inputs of the program or cuts it at results of its instructions either succeeds,
            // with a result that can be replayed, or is rejected for one of the documented reasons.
            let mut inputs = entry_inputs.into_iter().filter(|_| random.below(4) != 0).collect::<Vec<_>>();
            inputs.extend(instruction_outputs.into_iter().filter(|_| random.below(3) == 0));
            let filtered = program.clone().into_filtered(&inputs, &outputs, &keep_alive);

            // Declaring the constants in the opposite order changes neither which inputs and instructions the filter
            // keeps nor the reason for which it rejects the selection. Sealing reports the first constant that
            // defines an identity again, which follows the order of the constants, so its message is not compared.
            let [ordered, reversed] = [false, true].map(|reversed| {
                let (copy, copy_atoms) = with_constants_first(&program, reversed);
                let copy_atoms =
                    |atoms: &[AtomId]| atoms.iter().map(|atom| copy_atoms[atom.index()]).collect::<Vec<_>>();
                copy.into_filtered(&copy_atoms(&inputs), &copy_atoms(&outputs), &copy_atoms(&keep_alive))
                    .map(|(filtered, live)| (live, filtered.instructions().len()))
                    .map_err(|error| match error {
                        ProgramError::MalformedProgram(message) => message,
                        _ => String::new(),
                    })
            });
            assert_eq!(reversed, ordered, "case {case}:\n{program}");
            assert_eq!(
                ordered.as_ref().map(|(live, _)| live).ok(),
                filtered.as_ref().map(|(_, live)| live).ok(),
                "case {case}:\n{program}",
            );

            match filtered {
                Ok((filtered, _)) => {
                    assert_eq!(replay_capture_program(&filtered), Ok(()), "case {case}:\n{program}");
                }
                Err(error) => {
                    let message = match &error {
                        ProgramError::MalformedProgram(message) => message.as_str(),
                        ProgramError::Type(TypeError::Invalid { message }) => message.as_str(),
                        _ => "",
                    };
                    assert!(
                        message.ends_with("is produced by an instruction that the filtered program retains")
                            || message.ends_with("is not a selected input and has no producer")
                            || message.ends_with("nor a selected input of this program establishes")
                            || message.ends_with("more than once in this region"),
                        "case {case}: {error:?}\n{program}",
                    );

                    // The filter chooses among the selected inputs of the program on its own, so keeping all of
                    // them alive cannot succeed instead.
                    let mut keep_alive = keep_alive.clone();
                    keep_alive.extend(inputs.iter().copied().filter(|input| program.input_ids().contains(input)));
                    assert!(
                        program.clone().into_filtered(&inputs, &outputs, &keep_alive).is_err(),
                        "case {case}: {error:?}\n{program}",
                    );
                }
            }
        }
    }

    #[test]
    fn test_program_with_boundary() {
        // Reordering permutes both public boundaries without changing the computation.
        let mut builder = ProgramBuilder::<Array, ArrayOperation<Array>>::new();
        let index = builder.add_input(ArrayType::scalar(DataType::I64));
        let left = builder.add_input(ArrayType::scalar(DataType::F64));
        let right = builder.add_input(ArrayType::scalar(DataType::F64));
        let quotient = builder.add_instruction(DivOperation::new(), Vec::new(), vec![left, right], None).unwrap()[0];
        let program = builder
            .build::<(Array, Array, Array), (Array, Array)>(
                vec![quotient, index],
                (Placeholder, Placeholder, Placeholder),
                (Placeholder, Placeholder),
            )
            .unwrap();
        assert_eq!(
            program.clone().with_boundary(&[2, 0, 1], &[1, 0]).unwrap().to_string(),
            indoc! {"
                lambda %0:f64[], %1:i64[], %2:f64[] .
                let %3:f64[] = div %2 %0
                in (%1, %3)
            "}
            .trim_end(),
        );

        // Selected inputs remain even when unused, while omitted unused inputs disappear and outputs may repeat.
        assert_eq!(
            program.clone().with_boundary(&[2, 0, 1], &[0]).unwrap().to_string(),
            indoc! {"
                lambda %0:f64[], %1:i64[], %2:f64[] .
                let %3:f64[] = div %2 %0
                in (%3)
            "}
            .trim_end(),
        );
        assert_eq!(
            program.with_boundary(&[2, 1], &[0, 0]).unwrap().to_string(),
            indoc! {"
                lambda %0:f64[], %1:f64[] .
                let %2:f64[] = div %1 %0
                in (%2, %2)
            "}
            .trim_end(),
        );
    }

    #[test]
    fn test_program_with_boundary_without_inputs() {
        let mut builder = ProgramBuilder::<Array, ArrayOperation<Array>>::new();
        let first = builder.add_constant(Array::scalar(1.0).unwrap());
        let second = builder.add_constant(Array::scalar(2.0).unwrap());
        let program = builder
            .build::<Vec<Array>, Vec<Array>>(vec![first, second], Vec::new(), vec![Placeholder; 2])
            .unwrap();
        let reordered = program.with_boundary(&[], &[1, 0]).unwrap();
        assert_eq!(
            reordered.to_string(),
            indoc! {"
                lambda  .
                let %0:f64[] = const 2.0
                    %1:f64[] = const 1.0
                in (%0, %1)
            "}
            .trim_end(),
        );
        assert_eq!(reordered.interpret(vec![]), Ok(vec![Array::scalar(2.0).unwrap(), Array::scalar(1.0).unwrap()]));
    }

    #[test]
    fn test_program_with_boundary_invalid_selection() {
        let mut builder = ProgramBuilder::<Array, ArrayOperation<Array>>::new();
        let input = builder.add_input(ArrayType::scalar(DataType::F64));
        let program = builder.build::<Array, Array>(vec![input], Placeholder, Placeholder).unwrap();
        assert!(matches!(
            program.clone().with_boundary(&[1], &[0]),
            Err(ProgramError::InvalidArgument { message })
                if message == "input index 1 is out of range for a program with 1 inputs",
        ));
        assert!(matches!(
            program.clone().with_boundary(&[0], &[1]),
            Err(ProgramError::InvalidArgument { message })
                if message == "output index 1 is out of range for a program with 1 outputs",
        ));
        assert!(matches!(
            program.clone().with_boundary(&[0, 0], &[0]),
            Err(ProgramError::MalformedProgram(message))
                if message == "filter input atom %0 was provided more than once",
        ));
        assert!(matches!(
            program.with_boundary(&[], &[0]),
            Err(ProgramError::MalformedProgram(message))
                if message == "filter atom %0 is not a selected input and has no producer",
        ));
    }

    #[test]
    fn test_program_with_boundary_preserves_effects() {
        let mut builder = ProgramBuilder::<Array, ZeroOutputEffectOperation>::new();
        let input = builder.add_input(ArrayType::scalar(DataType::F64));
        builder.add_input(ArrayType::scalar(DataType::F64));
        builder.add_instruction(ZeroOutputEffectOperation, Vec::new(), vec![input], None).unwrap();
        let program = builder.build::<Vec<Array>, Vec<Array>>(Vec::new(), vec![Placeholder; 2], Vec::new()).unwrap();
        assert_eq!(
            program.clone().with_boundary(&[1, 0], &[]).unwrap().to_string(),
            indoc! {"
                lambda %0:f64[], %1:f64[] .
                let () = zero_output_effect %1
                in ()
            "}
            .trim_end(),
        );
        assert!(matches!(
            program.with_boundary(&[1], &[]),
            Err(ProgramError::MalformedProgram(message))
                if message == "filter atom %0 is not a selected input and has no producer",
        ));
    }

    #[test]
    fn test_program_with_outputs() {
        // Selection keeps the whole input boundary, even inputs that the selected outputs no longer read,
        // removes the instructions that no selected output needs, and follows the requested output order.
        let mut builder = ProgramBuilder::<Array, ArrayOperation<Array>>::new();
        builder.add_input(ArrayType::scalar(DataType::I64));
        let left = builder.add_input(ArrayType::scalar(DataType::F64));
        let right = builder.add_input(ArrayType::scalar(DataType::F64));
        let sum = builder.add_instruction(AddOperation::new(), Vec::new(), vec![left, right], None).unwrap()[0];
        let square = builder.add_instruction(MulOperation::new(), Vec::new(), vec![left, left], None).unwrap()[0];
        let program = builder
            .build::<(Array, Array, Array), (Array, Array, Array)>(
                vec![sum, square, right],
                (Placeholder, Placeholder, Placeholder),
                (Placeholder, Placeholder, Placeholder),
            )
            .unwrap();
        assert_eq!(program.clone().with_outputs(&[0, 1, 2]).unwrap().to_string(), program.to_string());
        assert_eq!(
            program.clone().with_outputs(&[1]).unwrap().to_string(),
            indoc! {"
                lambda %0:i64[], %1:f64[], %2:f64[] .
                let %3:f64[] = mul %1 %1
                in (%3)
            "}
            .trim_end(),
        );
        assert_eq!(
            program.clone().with_outputs(&[2, 0]).unwrap().to_string(),
            indoc! {"
                lambda %0:i64[], %1:f64[], %2:f64[] .
                let %3:f64[] = add %1 %2
                in (%2, %3)
            "}
            .trim_end(),
        );
        assert_eq!(
            program.clone().with_outputs(&[]).unwrap().to_string(),
            indoc! {"
                lambda %0:i64[], %1:f64[], %2:f64[] .
                in ()
            "}
            .trim_end(),
        );
        assert!(matches!(
            program.with_outputs(&[3]),
            Err(ProgramError::InvalidArgument { message })
                if message == "output index 3 is out of range for a program with 3 outputs",
        ));
    }

    #[test]
    fn test_program_rebuilds_handle_deep_instruction_chains() {
        // Program rebuilds walk use-def chains whose depth grows with the longest instruction chain. That walk used
        // to recurse once per producer instruction, so rebuilding a program with a few hundred chained instructions
        // overflowed the default `libtest` thread stack in debug builds. The worklist-driven rebuild must survive a
        // chain an order of magnitude past that threshold on a default-size test thread.
        const CHAIN_LENGTH: usize = 4000;
        let build = || {
            let mut builder = ProgramBuilder::<Array, ArrayOperation<Array>>::new();
            let input = builder.add_input(ArrayType::scalar(DataType::F64));
            let mut value = input;
            for _ in 0..CHAIN_LENGTH {
                value = builder.add_instruction(AddOperation::new(), Vec::new(), vec![value, input], None).unwrap()[0];
            }
            let program = builder.build::<Array, Array>(vec![value], Placeholder, Placeholder).unwrap();
            (program, input, value)
        };

        // The interpretation checks pin the chain's data flow (each step adds the original input once).
        let (program, _, _) = build();
        let simplified = program.into_simplified().unwrap();
        assert_eq!(simplified.instructions().len(), CHAIN_LENGTH);
        assert_eq!(
            simplified.interpret(Array::scalar(1.0f64).unwrap()),
            Ok(Array::scalar(1.0 + CHAIN_LENGTH as f64).unwrap())
        );
        let (program, input, output) = build();
        let (filtered, live) = program.into_filtered(&[input], &[output], &[]).unwrap();
        assert_eq!(live, vec![0]);
        assert_eq!(filtered.instructions().len(), CHAIN_LENGTH);
        assert_eq!(
            filtered.interpret(vec![Array::scalar(1.0f64).unwrap()]),
            Ok(vec![Array::scalar(1.0 + CHAIN_LENGTH as f64).unwrap()])
        );
    }

    #[test]
    fn test_program_render() {
        // A shared region renders its body once (labeled with its identifier, at its first reference) and later
        // references render as that identifier alone, while a singly referenced region renders nested inline.
        // Regions are labeled with the operation-declared names.
        let mut builder = ProgramBuilder::<Array, TestRegionOperation>::new();
        let mut region_builder = ProgramBuilder::<Array, TestRegionOperation>::new();
        let region_input = region_builder.add_input(ArrayType::scalar(DataType::F64));
        let region_program = region_builder
            .build::<Vec<Array>, Vec<Array>>(vec![region_input], vec![Placeholder], vec![Placeholder])
            .unwrap();
        let shared = builder.import_region(region_program.entry_region_ref());
        let inline = builder.import_region(region_program.entry_region_ref());
        let input = builder.add_input(ArrayType::scalar(DataType::F64));
        let first = builder
            .add_instruction(
                TestRegionOperation::WithRegions(
                    const { &[RegionSlot::computation("first"), RegionSlot::computation("second")] },
                ),
                vec![shared, shared],
                vec![input],
                None,
            )
            .unwrap()[0];
        let second = builder
            .add_instruction(
                TestRegionOperation::WithRegions(const { &[RegionSlot::computation("body")] }),
                vec![inline],
                vec![first],
                None,
            )
            .unwrap()[0];
        let program =
            builder.build::<Vec<Array>, Vec<Array>>(vec![second], vec![Placeholder], vec![Placeholder]).unwrap();
        assert_eq!(
            program.to_string(),
            indoc! {"
                lambda %0:f64[] .
                let %1:f64[] = with_regions %0 [
                    first=^0={
                        lambda %0:f64[] .
                        in (%0)
                    },
                    second=^0,
                ]
                    %2:f64[] = with_regions %1 [
                        body={
                            lambda %0:f64[] .
                            in (%0)
                        },
                    ]
                in (%2)
            "}
            .trim_end(),
        );
    }

    #[test]
    fn test_program_render_with_multiline_metadata() {
        /// Test operation whose long metadata renders on multiple lines.
        #[derive(Clone, Debug)]
        struct LongMetadataOperation;

        impl LongMetadataOperation {
            const METADATA_VALUE: &str = concat!(
                "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
                "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
                "aaaaaaaaaaaaaaaaaaaa",
            );
        }

        impl Operation for LongMetadataOperation {
            type Type = ArrayType;

            #[inline]
            fn name(&self) -> &'static str {
                "long_metadata"
            }

            fn infer_output_types(
                &self,
                input_types: &[ArrayType],
                _region_interfaces: &[RegionInterface<ArrayType>],
            ) -> Result<Vec<ArrayType>, TypeError> {
                check_count!("input", input_types, 1, TypeError);
                Ok(vec![input_types[0].clone()])
            }

            fn render(&self, formatter: &mut std::fmt::Formatter<'_>, indentation: usize) -> std::fmt::Result {
                OperationFormatter::new(formatter, indentation, self.name())?
                    .bracketed(|operation| operation.field("value", Self::METADATA_VALUE))
            }
        }

        // Test a program that contains an operation with long metadata that should be rendered on multiple lines.
        let mut builder = ProgramBuilder::<Array, LongMetadataOperation>::new();
        let i0 = builder.add_input(ArrayType::scalar(DataType::F64));
        let o0 = builder.add_instruction(LongMetadataOperation, Vec::new(), vec![i0], None).unwrap()[0];
        let program = builder.build::<Array, Array>(vec![o0], Placeholder, Placeholder).unwrap();
        let input = program.input().unwrap();
        let output = program.output().unwrap();
        assert_eq!(
            program.to_string(),
            format!(
                indoc! {"
                    lambda %0:f64[] .
                    let %1:f64[] = long_metadata [
                        value={metadata_value},
                    ] %0
                    in (%1)
                "},
                metadata_value = LongMetadataOperation::METADATA_VALUE,
            )
            .trim_end(),
        );
        assert!(matches!(input, Atom::Variable(r#type) if r#type == ArrayType::scalar(DataType::F64)));
        assert!(matches!(output, Atom::Variable(r#type) if r#type == ArrayType::scalar(DataType::F64)));
    }

    #[test]
    fn test_program_render_includes_constant_payloads() {
        // The nested region's constant payload is part of the ordinary program rendering, making that one rendering
        // complete enough to distinguish programs whose only semantic difference is an embedded literal.
        let first = nested_constant_program(1.0).to_string();
        assert_eq!(
            first,
            indoc! {"
                lambda %0:f64[] .
                let %1:f64[] = with_regions %0 [
                    body={
                        lambda %0:f64[] .
                        let %1:f64[] = const 1.0
                        in (%1)
                    },
                ]
                in (%1)
            "}
            .trim_end(),
        );
        assert_ne!(first, nested_constant_program(2.0).to_string());
        assert_eq!(first, nested_constant_program(1.0).to_string());
    }

    #[test]
    fn test_program_render_with_effects() {
        let mut builder = ProgramBuilder::<Array, ZeroOutputEffectOperation>::new();
        let input = builder.add_input(ArrayType::scalar(DataType::F64));
        assert!(
            builder
                .add_instruction(
                    ZeroOutputEffectOperation,
                    Vec::new(),
                    vec![input],
                    Some(Provenance::scope(ProvenanceScope::new("check"), Provenance::unknown())),
                )
                .unwrap()
                .is_empty(),
        );
        let program = builder.build::<Array, Vec<Array>>(Vec::new(), Placeholder, Vec::new()).unwrap();
        assert_eq!(
            std::fmt::from_fn(|formatter| program.render(formatter, 0, ProgramRenderingMode::Semantic)).to_string(),
            indoc! {"
                lambda %0:f64[] .
                let () = zero_output_effect %0
                in ()
            "}
            .trim_end(),
        );
        assert_eq!(
            std::fmt::from_fn(|formatter| program.render(formatter, 0, ProgramRenderingMode::WithProvenance))
                .to_string(),
            indoc! {"
                lambda %0:f64[] .
                let () = zero_output_effect %0 ; provenance=check
                in ()
            "}
            .trim_end(),
        );
        assert_eq!(
            std::fmt::from_fn(|formatter| program.render(formatter, 0, ProgramRenderingMode::WithEffects)).to_string(),
            indoc! {"
                lambda %0:f64[] .
                let () = zero_output_effect %0 ; effects=[ordered_io]
                in ()
            "}
            .trim_end(),
        );
        assert_eq!(
            std::fmt::from_fn(|formatter| program.render(formatter, 0, ProgramRenderingMode::WithEffectsAndProvenance))
                .to_string(),
            indoc! {"
                lambda %0:f64[] .
                let () = zero_output_effect %0 ; effects=[ordered_io] ; provenance=check
                in ()
            "}
            .trim_end(),
        );
    }

    #[test]
    fn test_program_render_with_provenance() {
        let mut builder = ProgramBuilder::<Array, ArrayOperation<Array>>::new();
        let input = builder.add_input(ArrayType::scalar(DataType::F64));
        let scoped = builder
            .add_instruction(
                AddOperation::new(),
                Vec::new(),
                vec![input, input],
                Some(Provenance::scope(
                    ProvenanceScope::new("outer"),
                    Provenance::scope(ProvenanceScope::new("inner"), Provenance::unknown()),
                )),
            )
            .unwrap()[0];
        let fused = builder
            .add_instruction(
                MulOperation::new(),
                Vec::new(),
                vec![scoped, scoped],
                Some(Provenance::fused([
                    Provenance::scope(ProvenanceScope::new("b"), Provenance::unknown()),
                    Provenance::scope(ProvenanceScope::new("quo\"te"), Provenance::unknown()),
                ])),
            )
            .unwrap()[0];
        let output = builder.add_instruction(NegOperation::new(), Vec::new(), vec![fused], None).unwrap()[0];
        let program =
            builder.build::<Vec<Array>, Vec<Array>>(vec![output], vec![Placeholder], vec![Placeholder]).unwrap();

        // The canonical semantic rendering (and hence `Display` and structural fingerprints) never includes
        // provenance, and the semantic and diagnostic modes agree on everything else.
        let semantic = indoc! {"
            lambda %0:f64[] .
            let %1:f64[] = add %0 %0
                %2:f64[] = mul %1 %1
                %3:f64[] = neg %2
            in (%3)
        "}
        .trim_end();
        assert_eq!(program.to_string(), semantic);
        assert_eq!(
            std::fmt::from_fn(|formatter| program.render(formatter, 0, ProgramRenderingMode::Semantic)).to_string(),
            semantic,
        );

        // The diagnostic mode appends nested scope paths and deterministic fused origins (with non-identifier names
        // escaped as Rust string literals) before each statement's final newline, and instructions with unknown
        // provenance render without a suffix.
        assert_eq!(
            std::fmt::from_fn(|formatter| program.render(formatter, 0, ProgramRenderingMode::WithProvenance))
                .to_string(),
            indoc! {r#"
                lambda %0:f64[] .
                let %1:f64[] = add %0 %0 ; provenance=outer::inner
                    %2:f64[] = mul %1 %1 ; provenance=fused[b, "quo\"te"]
                    %3:f64[] = neg %2
                in (%3)
            "#}
            .trim_end(),
        );
    }

    #[test]
    fn test_program_render_with_provenance_multiline_instruction() {
        // For an instruction whose rendering spans multiple lines, the provenance suffix lands after the final
        // closing bracket on the statement's last line, never inside the nested body.
        let mut region_builder = ProgramBuilder::<Array, TestRegionOperation>::new();
        let region_input = region_builder.add_input(ArrayType::scalar(DataType::F64));
        let region_program = region_builder
            .build::<Vec<Array>, Vec<Array>>(vec![region_input], vec![Placeholder], vec![Placeholder])
            .unwrap();
        let mut builder = ProgramBuilder::<Array, TestRegionOperation>::new();
        let region = builder.import_region(region_program.entry_region_ref());
        let input = builder.add_input(ArrayType::scalar(DataType::F64));
        let output = builder
            .add_instruction(
                TestRegionOperation::WithRegions(const { &[RegionSlot::computation("body")] }),
                vec![region],
                vec![input],
                Some(Provenance::scope(ProvenanceScope::new("scoped"), Provenance::unknown())),
            )
            .unwrap()[0];
        let program =
            builder.build::<Vec<Array>, Vec<Array>>(vec![output], vec![Placeholder], vec![Placeholder]).unwrap();
        assert_eq!(
            std::fmt::from_fn(|formatter| program.render(formatter, 0, ProgramRenderingMode::WithProvenance))
                .to_string(),
            indoc! {"
                lambda %0:f64[] .
                let %1:f64[] = with_regions %0 [
                    body={
                        lambda %0:f64[] .
                        in (%0)
                    },
                ] ; provenance=scoped
                in (%1)
            "}
            .trim_end(),
        );
    }

    #[test]
    fn test_program_region_data_flow_boundaries() {
        // The counts come from the attached regions in attachment order, and an instruction without regions has none.
        let mut builder = ProgramBuilder::<Array, ArrayOperation<Array>>::new();
        let predicate = builder.add_input(ArrayType::scalar(DataType::Boolean));
        let input = builder.add_input(ArrayType::scalar(DataType::F64));
        let negated = builder.add_instruction(NegOperation::new(), Vec::new(), vec![input], None).unwrap()[0];
        let true_branch = builder.import_program(pruning_branch(false));
        let false_branch = builder.import_program(pruning_branch(true));
        let outputs = builder
            .add_instruction(
                ConditionOperation::<ArrayType>::new(),
                vec![true_branch, false_branch],
                vec![predicate, input, negated],
                None,
            )
            .unwrap()
            .to_vec();
        let program = builder
            .build::<Vec<Array>, Vec<Array>>(outputs, vec![Placeholder; 2], vec![Placeholder; 2])
            .unwrap();
        let boundary = RegionDataFlowRegionBoundary { input_count: 2, output_count: 2 };
        assert_eq!(program.region_data_flow_boundaries(&program.instructions()[1]), Ok(vec![boundary, boundary]));
        assert_eq!(program.region_data_flow_boundaries(&program.instructions()[0]), Ok(Vec::new()));

        // A program with a single region cannot resolve the identifiers of both branches.
        let mut builder = ProgramBuilder::<Array, ArrayOperation<Array>>::new();
        let input = builder.add_input(ArrayType::scalar(DataType::F64));
        let other = builder.build::<Vec<Array>, Vec<Array>>(vec![input], vec![Placeholder], vec![Placeholder]).unwrap();
        assert_eq!(
            other.region_data_flow_boundaries(&program.instructions()[1]),
            Err(ProgramError::MalformedProgram("region ^1 is out of range".to_string())),
        );
    }

    #[test]
    fn test_region_pruning_analysis_new() {
        let program = pruning_branch(false);
        let mut analysis = RegionPruningAnalysis::new(&program.regions);
        assert!(std::ptr::eq(analysis.arena, &program.regions));
        assert_eq!(analysis.prunings.len(), program.regions.len());
        assert!(analysis.prunings.iter().all(HashMap::is_empty));
        assert!(matches!(
            analysis.region_pruning(RegionId::new(1), &[true, false]),
            Err(ProgramError::MalformedProgram(message)) if message == "region ^1 is out of range",
        ));
        assert!(matches!(
            analysis.region_pruning(program.entry(), &[true]),
            Err(ProgramError::InvalidOutputCount { actual: 1, expected: 2 }),
        ));
        assert!(analysis.prunings.iter().all(HashMap::is_empty));
    }

    #[test]
    fn test_region_pruning_analysis_live_sets() {
        // Only the first condition output is demanded. Its branches do not read their second input, so neither
        // that input's producer nor its dependency is live. The independent print remains solely for its effect.
        let mut builder = ProgramBuilder::<Array, ArrayOperation<Array>>::new();
        let predicate = builder.add_input(ArrayType::scalar(DataType::Boolean));
        let selected = builder.add_input(ArrayType::scalar(DataType::F64));
        let unused = builder.add_input(ArrayType::scalar(DataType::F64));
        let printed = builder.add_input(ArrayType::scalar(DataType::F64));
        let negated = builder.add_instruction(NegOperation::new(), Vec::new(), vec![unused], None).unwrap()[0];
        builder.add_instruction(PrintOperation::new("effect"), Vec::new(), vec![printed], None).unwrap();
        let branch = builder.import_program(pruning_branch(false));
        let outputs = builder
            .add_instruction(
                ConditionOperation::<ArrayType>::new(),
                vec![branch, branch],
                vec![predicate, selected, negated],
                None,
            )
            .unwrap()
            .to_vec();
        let program = builder
            .build::<Vec<Array>, Vec<Array>>(outputs, vec![Placeholder; 4], vec![Placeholder; 2])
            .unwrap();
        let mut analysis = RegionPruningAnalysis::new(&program.regions);
        let live = analysis.live_sets(program.entry(), &[0]).unwrap();
        assert_eq!(
            live.atoms(),
            &[
                true,  // `predicate`
                true,  // `selected`
                false, // `unused`
                true,  // `printed`
                false, // `negated`
                false, // The unused print output is not live merely because the instruction is retained.
                true,  // The first condition output.
                false, // The second condition output.
            ],
        );
        assert_eq!(live.instructions(), &[false, true, true]);
        assert_eq!(
            program.clone().with_outputs(&[0]).unwrap().into_pruned().unwrap().to_string(),
            indoc! {"
                lambda %0:bool[], %1:f64[], %2:f64[], %3:f64[] .
                let %4:f64[] = print [label=effect] %3
                    %5:f64[] = condition %0 %1 [
                        true=^0={
                            lambda %0:f64[] .
                            let %1:f64[] = neg %0
                            in (%1)
                        },
                        false=^0,
                    ]
                in (%5)"},
        );

        // Attached-region queries retain their original atom and instruction positions too.
        let live = analysis.live_sets(branch, &[0]).unwrap();
        assert_eq!(live.atoms(), &[true, false, true, false]);
        assert_eq!(live.instructions(), &[true, false]);

        // With no demanded outputs, only the print and its input remain live.
        let live = analysis.live_sets(program.entry(), &[]).unwrap();
        assert_eq!(live.atoms(), &[false, false, false, true, false, false, false, false]);
        assert_eq!(live.instructions(), &[false, true, false]);
        assert_eq!(
            analysis.live_sets(program.entry(), &[2]),
            Err(ProgramError::InvalidArgument {
                message: "output index 2 is out of range for a program with 2 outputs".to_string(),
            }),
        );
        assert_eq!(
            analysis.live_sets(RegionId::new(42), &[0]),
            Err(ProgramError::MalformedProgram("region ^42 is out of range".to_string())),
        );
    }

    #[test]
    fn test_region_pruning_analysis_live_sets_reuses_nested_queries() {
        let mut builder = ProgramBuilder::<Array, ArrayOperation<Array>>::new();
        let predicate = builder.add_input(ArrayType::scalar(DataType::Boolean));
        let first = builder.add_input(ArrayType::scalar(DataType::F64));
        let second = builder.add_input(ArrayType::scalar(DataType::F64));
        let branch = builder.import_program(pruning_branch(false));
        let outputs = builder
            .add_instruction(
                ConditionOperation::<ArrayType>::new(),
                vec![branch, branch],
                vec![predicate, first, second],
                None,
            )
            .unwrap()
            .to_vec();
        let program = builder
            .build::<Vec<Array>, Vec<Array>>(outputs, vec![Placeholder; 3], vec![Placeholder; 2])
            .unwrap();
        assert_eq!(
            program.to_string(),
            indoc! {"
                lambda %0:bool[], %1:f64[], %2:f64[] .
                let %3:f64[], %4:f64[] = condition %0 %1 %2 [
                    true=^0={
                        lambda %0:f64[], %1:f64[] .
                        let %2:f64[] = neg %0
                            %3:f64[] = mul %1 %1
                        in (%2, %3)
                    },
                    false=^0,
                ]
                in (%3, %4)"},
        );
        let mut analysis = RegionPruningAnalysis::new(&program.regions);

        // A parent query must reuse the child's existing plan for both attachments of that child.
        let live = analysis.live_sets(branch, &[0]).unwrap();
        assert_eq!(live.atoms(), &[true, false, true, false]);
        assert_eq!(live.instructions(), &[true, false]);
        let first_branch_key = (branch, vec![true, false]);
        let first_branch = analysis.prunings[first_branch_key.0.index()][&first_branch_key.1].clone();
        let first = analysis.live_sets(program.entry(), &[0]).unwrap();
        assert_eq!(first.atoms(), &[true, true, false, true, false]);
        assert_eq!(first.instructions(), &[true]);
        assert_eq!(analysis.prunings.iter().map(HashMap::len).sum::<usize>(), 2);
        assert!(Rc::ptr_eq(&first_branch, &analysis.prunings[first_branch_key.0.index()][&first_branch_key.1]));
        let first_key = (program.entry(), vec![true, false]);
        let first_plan = analysis.prunings[first_key.0.index()][&first_key.1].clone();

        // Repeating an output position does not create another demand key or replace either cached plan.
        assert_eq!(analysis.live_sets(program.entry(), &[0, 0]), Ok(first));
        assert_eq!(analysis.prunings.iter().map(HashMap::len).sum::<usize>(), 2);
        assert!(Rc::ptr_eq(&first_plan, &analysis.prunings[first_key.0.index()][&first_key.1]));
        assert!(Rc::ptr_eq(&first_branch, &analysis.prunings[first_branch_key.0.index()][&first_branch_key.1]));

        // Selecting the other output creates distinct plans and follows the other input in both regions.
        let second = analysis.live_sets(program.entry(), &[1]).unwrap();
        assert_eq!(second.atoms(), &[true, false, true, false, true]);
        assert_eq!(second.instructions(), &[true]);
        let second_branch = analysis.live_sets(branch, &[1]).unwrap();
        assert_eq!(second_branch.atoms(), &[false, true, false, true]);
        assert_eq!(second_branch.instructions(), &[false, true]);
        assert_eq!(analysis.prunings.iter().map(HashMap::len).sum::<usize>(), 4);
        assert!(!Rc::ptr_eq(&first_plan, &analysis.prunings[program.entry().index()][[false, true].as_slice()]));
        assert!(!Rc::ptr_eq(&first_branch, &analysis.prunings[branch.index()][[false, true].as_slice()]));

        // Demand order and multiplicity are irrelevant: all equivalent selections reuse the all-output plans.
        let both = analysis.live_sets(program.entry(), &[1, 0, 1]).unwrap();
        assert_eq!(both.atoms(), &[true; 5]);
        assert_eq!(both.instructions(), &[true]);
        let both_key = (program.entry(), vec![true, true]);
        let both_branch_key = (branch, vec![true, true]);
        let both_plan = analysis.prunings[both_key.0.index()][&both_key.1].clone();
        let both_branch = analysis.prunings[both_branch_key.0.index()][&both_branch_key.1].clone();
        assert_eq!(analysis.live_sets(program.entry(), &[0, 1]), Ok(both));
        let live = analysis.live_sets(branch, &[1, 0]).unwrap();
        assert_eq!(live.atoms(), &[true; 4]);
        assert_eq!(live.instructions(), &[true; 2]);
        assert_eq!(analysis.prunings.iter().map(HashMap::len).sum::<usize>(), 6);
        assert!(Rc::ptr_eq(&both_plan, &analysis.prunings[both_key.0.index()][&both_key.1]));
        assert!(Rc::ptr_eq(&both_branch, &analysis.prunings[both_branch_key.0.index()][&both_branch_key.1]));
    }

    #[test]
    fn test_region_pruning_analysis_live_sets_scopes_cache_to_arena() {
        // Both entries have the same RegionId and output mask, but only the second arena retains a print and its
        // otherwise unused input. A cache shared by RegionId alone would return the first arena's smaller masks.
        let pure = pruning_branch(false);
        let effectful = pruning_branch(true);
        assert_eq!(pure.entry(), effectful.entry());
        let mut pure_analysis = RegionPruningAnalysis::new(&pure.regions);
        let mut effectful_analysis = RegionPruningAnalysis::new(&effectful.regions);
        let pure_live = pure_analysis.live_sets(pure.entry(), &[0]).unwrap();
        assert_eq!(pure_live.atoms(), &[true, false, true, false]);
        assert_eq!(pure_live.instructions(), &[true, false]);
        let effectful_live = effectful_analysis.live_sets(effectful.entry(), &[0]).unwrap();
        assert_eq!(effectful_live.atoms(), &[true, true, true, false, false]);
        assert_eq!(effectful_live.instructions(), &[true, false, true]);
        let key = (pure.entry(), vec![true, false]);
        assert!(!Rc::ptr_eq(
            &pure_analysis.prunings[key.0.index()][&key.1],
            &effectful_analysis.prunings[key.0.index()][&key.1]
        ));
        assert_eq!(pure_analysis.live_sets(pure.entry(), &[0]), Ok(pure_live));
    }

    #[test]
    fn test_attached_region_liveness_used_region_inputs() {
        // Each branch reads its first input only for its first output and its second input only for its second output.
        let mut builder = ProgramBuilder::<Array, ArrayOperation<Array>>::new();
        let predicate = builder.add_input(ArrayType::scalar(DataType::Boolean));
        let first = builder.add_input(ArrayType::scalar(DataType::F64));
        let second = builder.add_input(ArrayType::scalar(DataType::F64));
        let branch = builder.import_program(pruning_branch(false));
        let outputs = builder
            .add_instruction(
                ConditionOperation::<ArrayType>::new(),
                vec![branch, branch],
                vec![predicate, first, second],
                None,
            )
            .unwrap()
            .to_vec();
        let program = builder
            .build::<Vec<Array>, Vec<Array>>(outputs, vec![Placeholder; 3], vec![Placeholder; 2])
            .unwrap();
        let instruction = &program.instructions()[0];
        let input_types = vec![
            ArrayType::scalar(DataType::Boolean),
            ArrayType::scalar(DataType::F64),
            ArrayType::scalar(DataType::F64),
        ];
        let mut analysis = RegionPruningAnalysis::new(&program.regions);
        let mut liveness =
            AttachedRegionLiveness::new(&mut analysis, instruction.operation(), &input_types, instruction.regions());
        assert_eq!(liveness.used_region_inputs(0, &[true, false]), Ok(vec![true, false]));
        assert_eq!(liveness.used_region_inputs(1, &[false, true]), Ok(vec![false, true]));
        assert_eq!(
            liveness.used_region_inputs(2, &[true, true]),
            Err(ProgramError::MalformedProgram("the instruction has no attached region 2".to_string())),
        );
    }

    #[test]
    fn test_attached_region_liveness_empty_checks_preserve_callback_order() {
        /// Operation fixture observing real provenance/preparation callbacks on a static region boundary.
        #[derive(Clone, Debug)]
        struct CallbackOperation {
            /// Callback name and boundary positions, in invocation order.
            calls: Rc<RefCell<Vec<(&'static str, usize, usize)>>>,
        }

        impl Operation for CallbackOperation {
            type Type = ArrayType;

            fn name(&self) -> &'static str {
                "callback_region"
            }

            fn region_slots(&self) -> &'static [RegionSlot] {
                const { &[RegionSlot::computation("body")] }
            }

            fn infer_region_input_types(
                &self,
                _input_types: &[ArrayType],
                region_interfaces: &[RegionInterface<ArrayType>],
            ) -> Result<Vec<Option<Vec<ArrayType>>>, TypeError> {
                self.calls.borrow_mut().push(("infer", 0, 0));
                Ok(vec![None; region_interfaces.len()])
            }

            fn infer_output_types(
                &self,
                _input_types: &[ArrayType],
                region_interfaces: &[RegionInterface<ArrayType>],
            ) -> Result<Vec<ArrayType>, TypeError> {
                Ok(region_interfaces[0].output_types().to_vec())
            }

            fn input_region_provenance(&self, region_index: usize, input_index: usize) -> InputRegionProvenance {
                self.calls.borrow_mut().push(("provenance", region_index, input_index));
                InputRegionProvenance::Input { index: input_index }
            }
        }

        for (scalar, expected) in [
            (
                ArrayType::scalar(DataType::F64),
                indoc! {"
                    lambda %0:f64[], %1:f64[] .
                    in (%0)
                "}
                .trim_end(),
            ),
            (
                ArrayType::new(
                    DataType::F64,
                    Shape::new(vec![Dimension::Dynamic(DimensionVariable::new(
                        "n",
                        DimensionBounds::positive(Some(8)).unwrap(),
                    ))]),
                ),
                indoc! {"
                    lambda %0:f64[n], %1:f64[n] .
                    in (%0)
                "}
                .trim_end(),
            ),
        ] {
            let calls = Rc::new(RefCell::new(Vec::new()));
            let operation = CallbackOperation { calls: calls.clone() };
            let mut builder = ProgramBuilder::<Array, CallbackOperation>::new();
            let input = builder.add_input(scalar.clone());
            builder.add_input(scalar.clone());
            let program = builder
                .build::<Vec<Array>, Vec<Array>>(vec![input], vec![Placeholder; 2], vec![Placeholder])
                .unwrap();
            assert_eq!(program.to_string(), expected);
            let input_types = vec![scalar.clone(), scalar];
            let attached = [program.entry()];
            let mut analysis = RegionPruningAnalysis::new(&program.regions);
            let mut liveness = AttachedRegionLiveness::new(&mut analysis, &operation, &input_types, &attached);
            assert_eq!(liveness.used_region_inputs(0, &[true]), Ok(vec![true, false]));
            assert_eq!(
                *calls.borrow(),
                vec![
                    ("provenance", 0, 0),
                    ("provenance", 0, 1),
                    ("provenance", 0, 0),
                    ("provenance", 0, 1),
                    ("infer", 0, 0),
                    ("provenance", 0, 0),
                    ("provenance", 0, 1),
                ],
            );
            assert!(liveness.region_identities_needing_runtime_checks.as_ref().unwrap()[0].is_empty());

            // The metadata is already validated, but each query still performs its initial provenance observations.
            calls.borrow_mut().clear();
            assert_eq!(liveness.used_region_inputs(0, &[false]), Ok(vec![false, false]));
            assert_eq!(*calls.borrow(), vec![("provenance", 0, 0), ("provenance", 0, 1)]);
        }
    }

    #[test]
    fn test_attached_region_liveness_validates_static_region_signatures() {
        let scalar = ArrayType::scalar(DataType::F64);
        let mut builder = ProgramBuilder::<Array, TestRegionOperation>::new();
        let input = builder.add_input(scalar.clone());
        builder.add_input(scalar.clone());
        let program = builder
            .build::<Vec<Array>, Vec<Array>>(vec![input], vec![Placeholder; 2], vec![Placeholder])
            .unwrap();
        assert_eq!(
            program.to_string(),
            indoc! {"
                lambda %0:f64[], %1:f64[] .
                in (%0)
            "}
            .trim_end(),
        );
        let attached = [program.entry()];
        let input_types = [scalar];
        for (operation, expected) in [
            (
                TestRegionOperation::PreparationFailure,
                ProgramError::Type(TypeError::invalid("region preparation failed")),
            ),
            (
                TestRegionOperation::Staging { region_input_type_count: 0, fail_region_input_inference: false },
                ProgramError::MalformedProgram(
                    "operation `staging_region` inferred input types for 0 regions but has 1 attached regions"
                        .to_string(),
                ),
            ),
            (
                TestRegionOperation::IdentityInstantiating { dependent_regions: false },
                ProgramError::MalformedProgram(
                    "operation `identity_instantiating_region` inferred 1 input types for region 0 but it has 2 inputs"
                        .to_string(),
                ),
            ),
        ] {
            let mut analysis = RegionPruningAnalysis::new(&program.regions);
            let mut liveness = AttachedRegionLiveness::new(&mut analysis, &operation, &input_types, &attached);
            assert_eq!(liveness.used_region_inputs(0, &[true]), Err(expected));
        }

        // Querying a valid static region must still validate the inferred boundary of a non-queried sibling.
        let mut builder = ProgramBuilder::<Array, TestRegionOperation>::new();
        let input = builder.add_input(ArrayType::scalar(DataType::F64));
        let single =
            builder.build::<Vec<Array>, Vec<Array>>(vec![input], vec![Placeholder], vec![Placeholder]).unwrap();
        assert_eq!(
            single.to_string(),
            indoc! {"
                lambda %0:f64[] .
                in (%0)
            "}
            .trim_end(),
        );
        let single_entry = single.entry();
        let mut arena = program.regions.clone();
        let offset = arena.append(single.regions);
        let attached = [RegionId::new(offset + single_entry.index()), program.entry(), program.entry()];
        let operation = TestRegionOperation::IdentityInstantiating { dependent_regions: true };
        let mut analysis = RegionPruningAnalysis::new(&arena);
        let mut liveness = AttachedRegionLiveness::new(&mut analysis, &operation, &input_types, &attached);
        assert_eq!(
            liveness.used_region_inputs(0, &[true]),
            Err(ProgramError::MalformedProgram(
                "operation `identity_instantiating_region` inferred 1 input types for region 1 but it has 2 inputs"
                    .to_string(),
            )),
        );
    }

    #[test]
    fn test_attached_region_liveness_keeps_unproven_validation_peers() {
        // An operation that neither infers region input types nor forwards instruction inputs proves no relationship
        // of the region boundary. The middle input relates `m` and `n`, so retaining the last input keeps the whole
        // connected boundary, which takes a second pass to reach the leading reference. The independent `p` input can
        // still be removed, and without data or effects none of the groups is live.
        let n = DimensionVariable::new("n", DimensionBounds::positive(Some(8)).unwrap());
        let m = DimensionVariable::new("m", DimensionBounds::positive(Some(8)).unwrap());
        let p = DimensionVariable::new("p", DimensionBounds::positive(Some(8)).unwrap());
        let mut builder = ProgramBuilder::<TestValue, TestIrOperation>::new();
        let reference = builder.add_input(
            ReferenceType::new(ArrayType::new(DataType::F32, Shape::new(vec![Dimension::Dynamic(m.clone())]))).into(),
        );
        builder.add_input(
            ArrayType::new(DataType::F32, Shape::new(vec![Dimension::Dynamic(m), Dimension::Dynamic(n.clone())]))
                .into(),
        );
        builder.add_input(ArrayType::new(DataType::F32, Shape::new(vec![Dimension::Dynamic(p)])).into());
        let last = builder.add_input(ArrayType::new(DataType::F32, Shape::new(vec![Dimension::Dynamic(n)])).into());
        let program = builder
            .clone()
            .build::<Vec<TestValue>, Vec<TestValue>>(vec![last], vec![Placeholder; 4], vec![Placeholder])
            .unwrap();
        let operation = TestIrOperation::from(ReferenceReadOperation::new());
        let attached = [program.entry()];
        let mut analysis = RegionPruningAnalysis::new(&program.regions);
        let mut liveness = AttachedRegionLiveness::new(&mut analysis, &operation, &[], &attached);
        assert_eq!(liveness.used_region_inputs(0, &[true]), Ok(vec![true, true, false, true]));
        assert_eq!(liveness.used_region_inputs(0, &[false]), Ok(vec![false; 4]));

        // A discarded reference read is observable, so its validation peers remain live even with no used outputs.
        builder.add_instruction(ReferenceReadOperation::new(), Vec::new(), vec![reference], None).unwrap();
        let effectful = builder
            .build::<Vec<TestValue>, Vec<TestValue>>(Vec::new(), vec![Placeholder; 4], Vec::new())
            .unwrap();
        let attached = [effectful.entry()];
        let mut analysis = RegionPruningAnalysis::new(&effectful.regions);
        let mut liveness = AttachedRegionLiveness::new(&mut analysis, &operation, &[], &attached);
        assert_eq!(liveness.used_region_inputs(0, &[]), Ok(vec![true, true, false, true]));
    }

    #[test]
    fn test_attached_region_liveness_keeps_peers_of_unforwarded_instruction_inputs() {
        // The runtime length of a dynamic-length `scan` is an instruction input that no region receives, so the
        // operation keeps it whatever the body uses. A carry declared `f32[length]` but fed `f32[3]` is checked only
        // at the scan boundary against that length, so it stays live as the length's validation peer even though
        // the body never reads it, while the index input that nothing reads is pruned as usual.
        let length = DimensionVariable::new("length", DimensionBounds::positive(Some(8)).unwrap());
        let mut body = ProgramBuilder::<TestValue, TestIrOperation>::new();
        body.add_input(ArrayType::scalar(DataType::I64).into());
        let related =
            body.add_input(ArrayType::new(DataType::F32, Shape::new(vec![Dimension::Dynamic(length.clone())])).into());
        let sum = body.add_input(ArrayType::scalar(DataType::F32).into());
        let body = body
            .build::<Vec<TestValue>, Vec<TestValue>>(vec![related, sum], vec![Placeholder; 3], vec![Placeholder; 2])
            .unwrap();
        let operation = TestIrOperation::from(ScanOperation::<ArrayIrType>::new(2, Dimension::Dynamic(length.clone())));
        let input_types = vec![
            ArrayType::new_static(DataType::F32, [3]).into(),
            ArrayType::scalar(DataType::F32).into(),
            DimensionType::from(length).into(),
        ];
        let attached = [body.entry()];
        let mut analysis = RegionPruningAnalysis::new(&body.regions);
        let mut liveness = AttachedRegionLiveness::new(&mut analysis, &operation, &input_types, &attached);
        assert_eq!(liveness.used_region_inputs(0, &[false, true]), Ok(vec![false, true, true]));
    }

    #[test]
    fn test_attached_region_liveness_prunes_proven_validation_peers() {
        // Both branches declare `[f32[n], f32[n]]` and return only their first input. The condition proves the shared
        // `n` when its inputs carry one symbolic identity or one static extent, so the unread second input stays
        // prunable. A mixed application leaves `n` unproven in either order, so the branch boundary is the only check
        // that the symbolic input's runtime extent is 3, and the unread input remains live as its witness.
        let n = DimensionVariable::new("n", DimensionBounds::positive(Some(8)).unwrap());
        let symbolic = ArrayType::new(DataType::F32, Shape::new(vec![Dimension::Dynamic(n)]));
        let exact = ArrayType::new(DataType::F32, Shape::new(vec![Dimension::Static(3)]));
        let used_branch_inputs = |first: &ArrayType, second: &ArrayType| {
            let mut branch_builder = ProgramBuilder::<TestValue, TestIrOperation>::new();
            let branch_input = branch_builder.add_input(symbolic.clone().into());
            branch_builder.add_input(symbolic.clone().into());
            let branch = branch_builder
                .build::<Vec<TestValue>, Vec<TestValue>>(vec![branch_input], vec![Placeholder; 2], vec![Placeholder])
                .unwrap();
            let mut builder = ProgramBuilder::<TestValue, TestIrOperation>::new();
            let predicate = builder.add_input(ArrayType::scalar(DataType::Boolean).into());
            let first = builder.add_input(first.clone().into());
            let second = builder.add_input(second.clone().into());
            let branch = builder.import_program(branch);
            let outputs = builder
                .add_instruction(
                    ConditionOperation::<ArrayIrType>::new(),
                    vec![branch, branch],
                    vec![predicate, first, second],
                    None,
                )
                .unwrap()
                .to_vec();
            let program = builder
                .build::<Vec<TestValue>, Vec<TestValue>>(outputs, vec![Placeholder; 3], vec![Placeholder])
                .unwrap();
            let instruction = &program.instructions()[0];
            let input_types = instruction
                .inputs()
                .iter()
                .map(|input| program.atoms()[input.index()].r#type().into_owned())
                .collect::<Vec<_>>();
            let mut analysis = RegionPruningAnalysis::new(&program.regions);
            let mut liveness = AttachedRegionLiveness::new(
                &mut analysis,
                instruction.operation(),
                &input_types,
                instruction.regions(),
            );
            liveness.used_region_inputs(0, &[true]).unwrap()
        };
        assert_eq!(used_branch_inputs(&symbolic, &symbolic), vec![true, false]);
        assert_eq!(used_branch_inputs(&exact, &exact), vec![true, false]);
        assert_eq!(used_branch_inputs(&symbolic, &exact), vec![true, true]);
        assert_eq!(used_branch_inputs(&exact, &symbolic), vec![true, true]);
    }
}
