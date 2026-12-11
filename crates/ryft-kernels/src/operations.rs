//! Kernel operation families over the canonical array, dimension, and reference universe.
//!
//! A kernel body is an ordinary [`Program`](ryft_core::Program) whose instructions are [`KernelOperation`]s. This
//! family embeds the portable [`ArrayIrOperation`] family without copying its primitive variants or redefining their
//! semantics, and adds the operations that this crate owns (i.e., [`KernelCallOperation`], [`ScratchOperation`],
//! [`TileLoadOperation`], [`TileStoreOperation`], [`AsyncCopyOperation`], [`WaitOperation`], [`MaskedLoadOperation`],
//! [`MaskedStoreOperation`], [`MaskedSwapOperation`], [`MaskedAtomicAddUpdateOperation`], and [`WindowMaskOperation`]).
//! Every variant uses [`ArrayIrType`] and retains the [`Effects`](ryft_core::Effects), reference identities, region
//! contracts, and diagnostics of its payload.
//!
//! # Extensions
//!
//! Adapters supply one typed extension family for their target-specific operations by implementing [`KernelExtension`].
//! Its [`KernelExtensionMemorySemantics`] classification specifies when the reference accesses of an extension
//! operation complete, and its semantic key identifies the operation exactly. [`NoKernelExtension`] makes the extension
//! branch uninhabited for portable kernels, and [`KernelOperation::map_extension`] converts only the extension payload
//! when a kernel moves to another execution integration. Membership in an operation family alone is not target
//! admission, because kernel validation and compiler capability checks still determine which operations a
//! particular kernel may contain.
//!
//! # Conversions and Projections
//!
//! Canonical payloads convert into the portable variant through [`From`] implementations that reuse their array IR
//! conversions, and the payloads that this crate owns convert into their own variants. The family also implements the
//! [payload projection](ryft_core::OperationPayloadProjection), [collective](ryft_core::CollectiveOperation), and
//! [lockstep](ryft_core::LockstepOperation) contracts of `ryft-core`, in which only the portable variant can be a
//! collective or have a lockstep rule, and an extension payload is never consulted.

use std::fmt::{Display, Formatter};

use serde::{Deserialize, Serialize};

use ryft_core::programs::serialization::{
    SerializableOperation, SerializableReferenceTransform, SerializationDecoder, SerializationEncoder,
    SerializationError,
};
use ryft_core::{
    AddOperation, Array, ArrayIrOperation, ArrayIrOperationKey, ArrayIrType, ArrayIrValue, ArrayOperation,
    ArrayReferenceTransform, ArrayType, AssertOperation, AttachedRegions, CallOperation, CastOperation,
    CompareOperation, CompositeOperation, CompositeTransposeOperation, ConcatenateOperation, ConditionOperation,
    ConstantOperation, Context, CustomCallOperation, DimensionAddOperation, DimensionDivOperation,
    DimensionFromScalarOperation, DimensionMaxOperation, DimensionMinOperation, DimensionMulOperation,
    DimensionOperation, DimensionPowOperation, DimensionRemOperation, DimensionSizeOperation, DimensionSubOperation,
    DimensionToScalarOperation, DimensionType, DimensionValue, DimensionVariable, Domain, DynamicBroadcastOperation,
    DynamicReshapeOperation, DynamicSliceOperation, FillLikeOperation, InterpretableOperation, InterpretationDriver,
    IotaLikeOperation, IotaOperation, LiftedCustomRules, LinearCallOperation, MAX_DIMENSION_EXTENT, OneLikeOperation,
    OneOperation, Operation, OperationProjection, OperationProvider, PadOperation, ParallelAllGatherOperation,
    ParallelAllToAllOperation, ParallelBroadcastOperation, ParallelCastOperation, ParallelPermuteOperation,
    ParallelRaggedAllToAllOperation, ParallelSumScatterOperation, ParallelVaryOperation, PartialEvaluationContext,
    PartialEvaluationDriver, PartialEvaluationValue, PartiallyEvaluatableOperation, PrintOperation, ProgramError,
    ReferenceAccessDescriptor, ReferenceAccessOperation, ReferenceAddUpdateOperation,
    ReferenceAtomicAddUpdateOperation, ReferenceDischargeContext, ReferenceDischargeDriver, ReferenceDischargePolicy,
    ReferenceDischargeValue, ReferenceDischargeableOperation, ReferenceFreezeOperation, ReferenceNewOperation,
    ReferenceReadOperation, ReferenceSwapOperation, ReferenceWriteOperation, RegionInterface, RegionRef,
    RematerializeOperation, ResidualDemandSplit, RngBitGeneratorOperation, SaturatingSubOperation, ScanOperation,
    SelectOperation, SemanticKeyEncoder, SemanticKeyOperation, SerializedArrayIrOperation, ShardMapOperation,
    StopGradientOperation, TagOperation, TracingContext, TypeError, Typed, WhileOperation, ZeroLikeOperation,
    ZeroOperation,
};
use ryft_macros::Operation;

use crate::authoring::validate_kernel_call;
use crate::calls::{KernelCallOperation, KernelCallOperationKey, KernelDefinition};
use crate::indexing::{TILE_LOAD_OPERATION_NAME, TILE_STORE_OPERATION_NAME, TileLoadOperation, TileStoreOperation};
use crate::memory::{
    AsyncCopyOperation, MaskedAtomicAddUpdateOperation, MaskedLoadOperation, MaskedStoreOperation, MaskedSwapOperation,
    ScratchOperation, SerializedScratchOperation, WaitOperation, WindowMaskOperation,
};
use crate::validation::KernelReferenceOperation;

/// Initialization and lifetime behavior not implied by ordinary reference effects. Access modes, aliases, and allocated
/// referents come exclusively from canonical operation effects and types. This descriptor specifies when those accesses
/// complete, and it does not declare an independent memory model.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum KernelExtensionMemorySemantics {
    /// All declared accesses complete synchronously, and reference views retain their canonical alias semantics.
    Synchronous,

    /// Creates one uninitialized local reference allocation with no accesses.
    Allocation {
        /// Index of the output that holds the new allocation.
        output_index: usize,
    },

    /// Reserves all declared accesses until the newly allocated completion reference is waited.
    Asynchronous {
        /// Index of the output that holds the new completion reference.
        completion_output_index: usize,

        /// Protocol followed by the new completion token.
        protocol: KernelExtensionCompletionProtocol,
    },

    /// Observes a pending completion token of the declared protocol. The token and its writes remain pending until
    /// the wait. The adapter enforces hardware group counts and any additional commit ordering.
    Commit {
        /// Index of the input that holds the observed completion reference.
        completion_input_index: usize,

        /// Protocol accepted by this commit.
        protocol: KernelExtensionCompletionProtocol,
    },

    /// Consumes a pending completion token of the declared protocol and publishes its deferred writes.
    Wait {
        /// Index of the input that holds the consumed completion reference.
        completion_input_index: usize,

        /// Protocol accepted by this wait.
        protocol: KernelExtensionCompletionProtocol,
    },

    /// Consumes a local allocation after all outstanding accesses complete.
    Release {
        /// Index of the input that holds the consumed allocation.
        input_index: usize,
    },
}

/// Protocol that an asynchronous kernel extension operation assigns to its completion token through
/// [`KernelExtensionMemorySemantics::Asynchronous`]. A [commit](KernelExtensionMemorySemantics::Commit) or
/// [wait](KernelExtensionMemorySemantics::Wait) accepts the token when its protocol has the same name and commit
/// requirement. The verifier and the host interpreter both enforce this agreement. A protocol created with
/// [`with_required_commit`](Self::with_required_commit) requires exactly one commit before the wait.
///
/// Use a name scoped to the adapter (e.g., `mosaic_gpu.tmem`) for its own protocol. Selecting [`Default`] explicitly
/// opts into the shared `extension` protocol, which allows any number of commits before a wait, including zero.
/// Portable [`AsyncCopyOperation`] tokens can only be consumed by the portable [`WaitOperation`].
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct KernelExtensionCompletionProtocol {
    /// Name of the protocol, which includes the owner namespace of the extension (e.g., `mosaic_gpu.tmem`).
    name: &'static str,

    /// Whether exactly one commit must precede the wait.
    requires_commit: bool,
}

impl KernelExtensionCompletionProtocol {
    /// Creates a protocol named `name` whose tokens may be committed any number of times, including none,
    /// before their wait.
    pub const fn new(name: &'static str) -> Self {
        Self { name, requires_commit: false }
    }

    /// Returns this protocol with the requirement that exactly one commit precede the wait of each token.
    pub const fn with_required_commit(self) -> Self {
        Self { requires_commit: true, ..self }
    }

    /// Returns the name of this protocol, which is what identifies it. An asynchronous operation tags the completion
    /// token that it returns with its protocol, and a commit or a wait only accepts a token whose protocol has the same
    /// name as its own (and the same commit requirement). The name is therefore what stops the commits and waits of one
    /// adapter from completing the tokens of another, which is why it starts with the namespace of the adapter that
    /// owns the protocol (e.g., `mosaic_gpu.tmem`). It is also the text that this protocol is displayed as.
    pub const fn name(&self) -> &'static str {
        self.name
    }

    /// Returns whether exactly one commit must precede the wait of each token of this protocol.
    pub const fn requires_commit(&self) -> bool {
        self.requires_commit
    }
}

impl Default for KernelExtensionCompletionProtocol {
    #[inline]
    fn default() -> Self {
        Self::new("extension")
    }
}

impl Display for KernelExtensionCompletionProtocol {
    #[inline]
    fn fmt(&self, formatter: &mut Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(self.name)
    }
}

/// Family of extra operations that a kernel body may use in addition to the portable ones. Every target shares the
/// portable operations of [`KernelOperation`]. An adapter (i.e., the code that compiles kernels for one specific
/// target) implements this trait when its target has instructions that the portable operations cannot express, such
/// as the tensor memory and tensor core instructions of recent NVIDIA GPUs. The implementing type is typically an enum
/// with one variant per such instruction, and a kernel body uses its operations through [`KernelOperation::Extension`].
/// A kernel that only uses portable operations needs no implementation, because [`NoKernelExtension`], which has no
/// operations at all, is the default extension.
///
/// This crate verifies, interprets, and identifies kernels without knowing anything about the target, so an
/// implementation has to describe each of its operations to it:
///
///   - The [`Operation`] and [`ReferenceAccessOperation`] supertraits give the name of the operation, the types of its
///     outputs, and the references that it reads and writes.
///   - [`semantic_key`](Self::semantic_key) encodes the operation exactly, so that two kernels have the same identity
///     only when their extension operations are the same.
///   - [`memory_semantics`](Self::memory_semantics) says when those reads and writes take effect (e.g., immediately, or
///     only once a later wait completes) and whether the operation allocates or releases memory. The verifier uses it
///     to check that memory is initialized before it is read and that asynchronous work is completed.
///   - [`replay_cost`](Self::replay_cost) bounds the work of interpreting the operation on the host, which
///     [`KernelDefinition::interpret_interleavings`] needs in order to explore execution orders.
///
/// The defaults of these functions are conservative. An operation that does not override one of them is rejected by
/// whatever needs that description, instead of being assumed safe. An extension whose kernels should also run in the
/// host interpreter additionally implements [`InterpretableOperation`].
///
/// An implementation states what its operations mean and is trusted to state it correctly. It does not state that a
/// particular device supports them, so a compiler must still validate the exact architecture, instruction capabilities,
/// and resource requirements before compiling an extension operation.
///
/// No function of this trait needs the `'static` bound. It is here for the host interpreter, which binds operations
/// through [`Context::bind`] together with [`AttachedRegions`] that are borrowed for an arbitrary lifetime. The
/// extension must outlive that lifetime, and the compiler cannot conclude that from the bounds of [`Context::bind`]
/// when the operation type is a [`KernelOperation`] over a generic extension. A `'static` extension outlives every
/// lifetime, and extensions are plain data that own their payload, so the bound costs implementations nothing.
pub trait KernelExtension:
    'static + ReferenceAccessOperation<Type = ArrayIrType, Transform = ArrayReferenceTransform>
{
    /// Returns an exact, versioned encoding of this operation's semantic payload. The encoding must include
    /// an unambiguous owner namespace and schema version, every instruction mode and semantic option, and exact
    /// floating-point bits. It must not depend on diagnostic formatting or addresses. Inputs, results, regions, and
    /// their types are encoded by the enclosing kernel. An implementation encodes every type identity that it stores
    /// as the index that `identity` returns for it, and never by its nominal name. The enclosing kernel numbers the
    /// identities of the whole kernel through that function in order of occurrence and records their bounds, so equal
    /// identities receive equal indices, including identities that appear nowhere else in the kernel. Unsupported
    /// payloads fail explicitly, and implementing this function does not enable source deserialization.
    ///
    /// # Parameters
    ///
    ///   - `identity`: Assigns a zero-based canonical index within the enclosing kernel to each [`DimensionVariable`]
    ///     that this operation's payload references.
    ///
    /// # Errors
    ///
    /// Returns a [`TypeError`] when this extension operation provides no exact semantic identity encoding for its
    /// payload.
    fn semantic_key(&self, identity: &mut dyn FnMut(&DimensionVariable) -> usize) -> Result<Vec<u8>, TypeError> {
        let _ = identity;
        Err(TypeError::invalid(format!("kernel extension `{}` has no exact semantic identity contract", self.name())))
    }

    /// Returns the checked initialization timing and lifetime contract for this operation. The verifier checks
    /// consistency with canonical effects, output referents, and completion token types. Nested extension regions are
    /// not admitted by this contract. Unimplemented classifications fail conservatively.
    ///
    /// # Errors
    ///
    /// Returns a [`TypeError`] when this extension operation declares no initialization contract or cannot classify
    /// its memory semantics.
    fn memory_semantics(&self) -> Result<KernelExtensionMemorySemantics, TypeError> {
        Err(TypeError::invalid(format!("kernel extension `{}` has no initialization contract", self.name())))
    }

    /// Returns an upper bound on the number of host replay steps that any binding of this operation takes,
    /// or [`None`] when no bound is known. A replay step is an operation binding or a region entry, as counted by
    /// [`KernelDefinition::interpret_with_options`]. The bound covers the binding of this operation and every binding
    /// and region entry that its interpretation rule performs through its interpretation driver, including those of
    /// the operations that it binds, so it is at least 1. It also covers a binding that fails after its rule bound
    /// further operations (e.g., to produce a diagnostic), because otherwise such an order would exhaust its planned
    /// budget and report a step limit instead of its own error. It must not depend on the inputs of the binding,
    /// because [`KernelDefinition::interpret_interleavings`] plans the replay cost of every order from it before any
    /// order runs. The default is [`None`], with which the explorer rejects the operation before exploration, because
    /// an interpretation rule may bind any number of further operations.
    fn replay_cost(&self) -> Option<usize> {
        None
    }
}

/// Empty extension family for kernels containing only portable operations. This enum has no values, so a portable
/// kernel cannot contain an unknown or unchecked target payload.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum NoKernelExtension {}

impl Display for NoKernelExtension {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> std::fmt::Result {
        let _ = formatter;
        match *self {}
    }
}

impl Operation for NoKernelExtension {
    type Type = ArrayIrType;

    fn name(&self) -> &'static str {
        match *self {}
    }

    fn infer_output_types(
        &self,
        input_types: &[ArrayIrType],
        region_interfaces: &[RegionInterface<ArrayIrType>],
    ) -> Result<Vec<ArrayIrType>, TypeError> {
        let _ = (input_types, region_interfaces);
        match *self {}
    }
}

impl ReferenceAccessOperation for NoKernelExtension {
    type Transform = ArrayReferenceTransform;

    fn base_input_count(&self) -> usize {
        match *self {}
    }

    fn reference_access_descriptor(
        &self,
        input_index: usize,
    ) -> Option<ReferenceAccessDescriptor<'_, ArrayReferenceTransform>> {
        let _ = input_index;
        match *self {}
    }

    fn with_reference_access_transforms(
        &self,
        input_index: usize,
        transforms: Vec<ArrayReferenceTransform>,
    ) -> Result<Self, ProgramError> {
        let _ = (input_index, transforms);
        match *self {}
    }
}

impl<C: Domain<Type = ArrayIrType>> InterpretableOperation<C> for NoKernelExtension {
    fn interpret<D: InterpretationDriver<C>>(
        &self,
        context: &C,
        driver: &D,
        inputs: &[C::Value],
    ) -> Result<Vec<C::Value>, ProgramError> {
        let _ = (context, driver, inputs);
        match *self {}
    }
}

impl KernelExtension for NoKernelExtension {
    fn semantic_key(&self, identity: &mut dyn FnMut(&DimensionVariable) -> usize) -> Result<Vec<u8>, TypeError> {
        let _ = identity;
        match *self {}
    }

    fn memory_semantics(&self) -> Result<KernelExtensionMemorySemantics, TypeError> {
        match *self {}
    }
}

/// Kernel body operation with a canonical portable family and an extension family that an adapter owns.
///
/// All variants use [`ArrayIrType`] and retain their payload's effects, reference identities, region contracts, and
/// diagnostics. The extension has no implicit conversion into portable operations and no fallback interpretation.
/// Construct an extension explicitly with [`KernelOperation::Extension`]. Backend selection is not stored here.
///
/// The [`Operation`] contract, reference access layout, interpretation, payload projection, collective and lockstep
/// contracts, guard provider, and payload conversions are derived through `#[derive(Operation)]`, which treats
/// [`Portable`](Self::Portable) as a nested operation family of the same type universe (i.e., `#[ryft(family)]`),
/// so that payload projection and guard provision delegate through it.
///
/// Partial evaluation delegates portable operations to their array IR rules, folding or residualizing portable
/// [`CallOperation`]s whole while sharing their callee regions through [`AttachedRegions::Callees`] and clearing their
/// function meshes under staged parents, and specializes concrete scalar prefetch inputs that do not vary across manual
/// mesh axes on kernel calls. It keeps target extensions and operations that must run inside a kernel call residual,
/// and it folds or residualizes direct kernel memory operations according to the active reference placement. Outer
/// reference discharge passes [`Call`](Self::Call) through with pure outer value inputs and its local body references
/// intact, and rejects all other kernel operations outside their owning call.
// Keep `Portable` inline so that pattern matching across kernel passes and backends stays direct and allocation-free.
// This is what results in the need for `#[allow(clippy::large_enum_variant)]` here.
#[allow(clippy::large_enum_variant)]
#[derive(Clone, Debug, PartialEq, Eq, Hash, Operation)]
#[ryft(
    crate = "ryft_core",
    type(ArrayIrType),
    constant(ArrayIrValue<Array>),
    dispatch(access(ArrayReferenceTransform)),
)]
pub enum KernelOperation<Extension: Operation<Type = ArrayIrType> = NoKernelExtension> {
    #[ryft(family, collective, lockstep)]
    Portable(ArrayIrOperation<Array>),
    Call(KernelCallOperation),
    Scratch(ScratchOperation),
    TileLoad(TileLoadOperation),
    TileStore(TileStoreOperation),
    AsyncCopy(AsyncCopyOperation),
    Wait(WaitOperation),
    MaskedLoad(MaskedLoadOperation),
    MaskedStore(MaskedStoreOperation),
    MaskedSwap(MaskedSwapOperation),
    MaskedAtomicAddUpdate(MaskedAtomicAddUpdateOperation),
    WindowMask(WindowMaskOperation),
    Extension(Extension),
}

impl KernelOperation<NoKernelExtension> {
    /// Widens the uninhabited extension parameter of this portable kernel operation to `Extension`.
    #[inline]
    pub fn with_extension<Extension: Operation<Type = ArrayIrType>>(self) -> KernelOperation<Extension> {
        self.map_extension(|extension| match extension {}).unwrap()
    }
}

impl<Extension: Operation<Type = ArrayIrType>> KernelOperation<Extension> {
    /// Converts only the extension payload that the adapter owns, preserving every canonical portable and kernel
    /// operation unchanged. The conversion can reject an extension family unavailable to the destination execution
    /// integration.
    ///
    /// # Errors
    ///
    /// Returns the [`ProgramError`] produced by `map` when this operation is [`Self::Extension`] and the conversion
    /// rejects its payload.
    #[inline]
    pub fn map_extension<Other: Operation<Type = ArrayIrType>>(
        self,
        map: impl FnOnce(Extension) -> Result<Other, ProgramError>,
    ) -> Result<KernelOperation<Other>, ProgramError> {
        Ok(match self {
            Self::Portable(operation) => KernelOperation::Portable(operation),
            Self::Call(operation) => KernelOperation::Call(operation),
            Self::Scratch(operation) => KernelOperation::Scratch(operation),
            Self::TileLoad(operation) => KernelOperation::TileLoad(operation),
            Self::TileStore(operation) => KernelOperation::TileStore(operation),
            Self::AsyncCopy(operation) => KernelOperation::AsyncCopy(operation),
            Self::Wait(operation) => KernelOperation::Wait(operation),
            Self::MaskedLoad(operation) => KernelOperation::MaskedLoad(operation),
            Self::MaskedStore(operation) => KernelOperation::MaskedStore(operation),
            Self::MaskedSwap(operation) => KernelOperation::MaskedSwap(operation),
            Self::MaskedAtomicAddUpdate(operation) => KernelOperation::MaskedAtomicAddUpdate(operation),
            Self::WindowMask(operation) => KernelOperation::WindowMask(operation),
            Self::Extension(operation) => KernelOperation::Extension(map(operation)?),
        })
    }
}

impl<Extension: Operation<Type = ArrayIrType>, C, P> ReferenceDischargeableOperation<C, P>
    for KernelOperation<Extension>
where
    C: Context<Type = ArrayIrType, Operation: From<Self>>,
    P: ReferenceDischargePolicy<C>,
{
    fn discharge_references<D: ReferenceDischargeDriver<C, P>>(
        &self,
        context: &ReferenceDischargeContext<C, P>,
        driver: &D,
        inputs: &[ReferenceDischargeValue<C, P>],
    ) -> Result<Vec<ReferenceDischargeValue<C, P>>, ProgramError> {
        // The caller passes values into the kernel and gets values back. The kernel manages its own references,
        // so we reject reference inputs and rebuild the call with its body unchanged. Individual operations inside
        // the body must be handled by the kernel that owns them.
        let Self::Call(call) = self else {
            return Err(ProgramError::MalformedProgram(format!(
                "kernel operation `{}` requires owner reference discharge",
                self.name(),
            )));
        };

        self.validate_region_count(driver.region_count())?;

        let value_inputs = inputs
            .iter()
            .enumerate()
            .map(|(input_index, input)| {
                input.try_as_value(&format!("a value input {} of `{}`", input_index, self.name())).cloned()
            })
            .collect::<Result<Vec<_>, _>>()?;
        let body = driver.region(0)?.to_program();
        let outputs = context.parent().bind(Self::Call(call.clone()), vec![body], &value_inputs)?;

        Ok(outputs.into_iter().map(ReferenceDischargeValue::Value).collect())
    }
}

// TODO(eaplatanios): Review from here onwards.

impl<Extension: KernelExtension, C> PartiallyEvaluatableOperation<C> for KernelOperation<Extension>
where
    C: Context<Type = ArrayIrType, Constant = ArrayIrValue<Array>, Operation = Self>,
{
    fn partially_evaluate<D: PartialEvaluationDriver<C>>(
        &self,
        context: &PartialEvaluationContext<C>,
        driver: &D,
        inputs: &[PartialEvaluationValue<C::Value>],
    ) -> Result<Vec<PartialEvaluationValue<C::Value>>, ProgramError> {
        match self {
            Self::Portable(operation) => match operation {
                ArrayIrOperation::Zero(_) | ArrayIrOperation::One(_) | ArrayIrOperation::Iota(_) => {
                    context.fold_or_residualize(self.clone(), driver.region_programs(), inputs, None)
                }
                ArrayIrOperation::Array(operation) => {
                    operation.partially_evaluate_member(self.clone(), context, driver, inputs)
                }
                ArrayIrOperation::Dimension(_)
                | ArrayIrOperation::DimensionSize(_)
                | ArrayIrOperation::DimensionFromScalar(_)
                | ArrayIrOperation::DimensionToScalar(_)
                | ArrayIrOperation::ReferenceNew(_)
                | ArrayIrOperation::ReferenceRead(_)
                | ArrayIrOperation::ReferenceWrite(_)
                | ArrayIrOperation::ReferenceSwap(_)
                | ArrayIrOperation::ReferenceAddUpdate(_)
                | ArrayIrOperation::ReferenceAtomicAddUpdate(_)
                | ArrayIrOperation::ReferenceFreeze(_)
                | ArrayIrOperation::ParallelAllGather(_)
                | ArrayIrOperation::ParallelSumScatter(_)
                | ArrayIrOperation::ParallelAllToAll(_)
                | ArrayIrOperation::ParallelRaggedAllToAll(_) => {
                    context.fold_or_residualize(self.clone(), driver.region_programs(), inputs, None)
                }
                ArrayIrOperation::Compare(operation) => operation.partially_evaluate(context, driver, inputs),
                ArrayIrOperation::Reshape(operation) => operation.partially_evaluate(context, driver, inputs),
                ArrayIrOperation::Broadcast(operation) => operation.partially_evaluate(context, driver, inputs),
                ArrayIrOperation::Pad(operation) => operation.partially_evaluate(context, driver, inputs),
                ArrayIrOperation::Concatenate(operation) => operation.partially_evaluate(context, driver, inputs),
                ArrayIrOperation::DynamicSlice(operation) => operation.partially_evaluate(context, driver, inputs),
                ArrayIrOperation::ShardMap(operation) => operation.partially_evaluate(context, driver, inputs),
                ArrayIrOperation::Condition(operation) => operation.partially_evaluate(context, driver, inputs),
                ArrayIrOperation::While(operation) => operation.partially_evaluate(context, driver, inputs),
                ArrayIrOperation::Scan(operation) => operation.partially_evaluate(context, driver, inputs),
                ArrayIrOperation::Rematerialize(operation) => operation.partially_evaluate(context, driver, inputs),
                ArrayIrOperation::LinearCall(_) => {
                    context.fold_or_residualize(self.clone(), driver.region_programs(), inputs, None)
                }
                ArrayIrOperation::Call(operation) => {
                    let callees = driver.regions().map(RegionRef::to_shared_program).collect::<Vec<_>>();
                    let operation =
                        if context.parent().is_eager() { operation.clone() } else { operation.without_function_mesh() };
                    context.fold_or_residualize(
                        Self::Portable(ArrayIrOperation::Call(operation)),
                        AttachedRegions::Callees(&callees),
                        inputs,
                        None,
                    )
                }
                ArrayIrOperation::RngBitGenerator(_) => {
                    context.fold_or_residualize(self.clone(), driver.region_programs(), inputs, None)
                }
                ArrayIrOperation::Assert(operation) => operation.partially_evaluate(context, driver, inputs),
                ArrayIrOperation::Guard(operation) => {
                    operation.infer_output_types(
                        &inputs.iter().map(|input| input.r#type().into_owned()).collect::<Vec<_>>(),
                        &driver.region_interfaces(),
                    )?;
                    context.fold_or_residualize(self.clone(), Vec::new(), inputs, None)
                }
                ArrayIrOperation::Cast(operation) => operation.partially_evaluate(context, driver, inputs),
                ArrayIrOperation::CustomCall(_) => {
                    context.fold_or_residualize(self.clone(), driver.region_programs(), inputs, None)
                }
                ArrayIrOperation::Composite(_) => {
                    let callees = driver.regions().map(RegionRef::to_shared_program).collect::<Vec<_>>();
                    context.fold_or_residualize(self.clone(), AttachedRegions::Callees(&callees), inputs, None)
                }
                ArrayIrOperation::CompositeTranspose(_) => {
                    context.fold_or_residualize(self.clone(), driver.region_programs(), inputs, None)
                }
                ArrayIrOperation::LiftedComposite(_) => {
                    let callees = driver.regions().map(RegionRef::to_shared_program).collect::<Vec<_>>();
                    context.fold_or_residualize(self.clone(), AttachedRegions::Callees(&callees), inputs, None)
                }
                ArrayIrOperation::LiftedCompositeTranspose(_) => {
                    context.fold_or_residualize(self.clone(), driver.region_programs(), inputs, None)
                }
            },
            Self::Call(call) => {
                // The inputs are validated against the original call signature first, because the trailing scalar
                // prefetch values are split off by position.
                let input_types = inputs.iter().map(|input| input.r#type().into_owned()).collect::<Vec<_>>();
                let output_types = call.infer_output_types(&input_types, &driver.region_interfaces())?;

                // Only concrete scalar prefetch values that do not vary across manual mesh axes specialize the call.
                // Ordinary data inputs remain residual, even when known, because static transforms must never execute
                // the mutations of a kernel. Specialization executes the prefetch conversions and the mapping
                // arithmetic over constants now, so it folds their assertions exactly as the default rule folds a
                // known operation. When the context cannot fold those effects (e.g., because an earlier ordered effect
                // is residual), the original call keeps its prefetched inputs, so that a failure is reported in
                // program order when the residual program runs.
                if !call.prefetch_types().is_empty() && context.can_fold_effects(call.mapping_program_effects()) {
                    let remaining = inputs.len() - call.prefetch_types().len();
                    let prefetch_does_not_vary_manually = input_types[remaining..].iter().all(|input_type| {
                        matches!(
                            input_type,
                            ArrayIrType::Array(array_type)
                                if array_type
                                    .sharding()
                                    .is_none_or(|sharding| sharding.varying_manual_axes().is_empty()),
                        )
                    });
                    if prefetch_does_not_vary_manually {
                        let values = inputs[remaining..]
                            .iter()
                            .map(|input| match context.parent().resolve(input.as_known()?).into_constant()? {
                                ArrayIrValue::Array(array) => Some(array),
                                _ => None,
                            })
                            .collect::<Option<Vec<_>>>();
                        if let Some(values) = values {
                            // The signature check above admits a prefetched value whose type is its physical prefetch
                            // type up to a sharding, so the value specializes the call as an element of that physical
                            // type.
                            let values = values
                                .iter()
                                .zip(call.prefetch_types())
                                .map(|(value, r#type)| {
                                    Array::from_logical_bytes(r#type.clone(), &value.logical_bytes())
                                })
                                .collect::<Result<Vec<_>, _>>()?;
                            let definition = KernelDefinition::new(call.clone(), driver.region(0)?.to_program())
                                .map_err(ProgramError::custom)?;
                            match definition.specialize_prefetch(&values) {
                                Ok(definition) => {
                                    // The placement of a prefetched value can contribute to the placement of the
                                    // results (e.g., variation along a manual mesh axis), which the specialized call
                                    // no longer receives. The original call then remains residual, so that its results
                                    // keep the types inferred from all of its inputs. The original call also remains
                                    // when the specialized definition fails qualification, because the specialized call
                                    // drops the prefetch conversions and with them the assertion that keeps that
                                    // failure observable when the results are unused. Every specialized call that
                                    // staging accepts replaces the original one. That includes a call whose
                                    // qualification exceeds the default budget and a launch with a dynamic grid,
                                    // because each declares its own assertion for the qualification that its consumer
                                    // still performs.
                                    if definition
                                        .operation()
                                        .output_types_for(&input_types[..remaining])
                                        .is_ok_and(|specialized| specialized == output_types)
                                        && validate_kernel_call(&definition).is_ok()
                                    {
                                        return context.residualize(
                                            Self::Call(definition.operation().clone()),
                                            vec![definition.body().clone()],
                                            &inputs[..remaining],
                                        );
                                    }
                                }
                                Err(error) if context.parent().is_eager() => {
                                    return Err(ProgramError::custom(error));
                                }
                                // Under a staging parent, leave the unspecialized call residual so runtime assertions
                                // in untaken branches remain staged instead of aborting partitioning at trace time.
                                Err(_) => {}
                            }
                        }
                    }
                }
                context.residualize(self.clone(), driver.region_programs(), inputs)
            }
            Self::Scratch(_) => context.residualize(self.clone(), driver.region_programs(), inputs),
            Self::TileLoad(_) | Self::TileStore(_) => {
                context.fold_or_residualize(self.clone(), driver.region_programs(), inputs, None)
            }
            Self::AsyncCopy(_) | Self::Wait(_) => context.residualize(self.clone(), driver.region_programs(), inputs),
            Self::MaskedLoad(_) | Self::MaskedStore(_) | Self::MaskedSwap(_) | Self::MaskedAtomicAddUpdate(_) => {
                context.fold_or_residualize(self.clone(), driver.region_programs(), inputs, None)
            }
            Self::WindowMask(_) | Self::Extension(_) => {
                context.residualize(self.clone(), driver.region_programs(), inputs)
            }
        }
    }

    fn split_on_residual_demand<D: PartialEvaluationDriver<C>>(
        &self,
        context: &PartialEvaluationContext<C>,
        driver: &D,
        inputs: &[PartialEvaluationValue<C::Value>],
        demanded_outputs: &[bool],
    ) -> Result<Option<ResidualDemandSplit<C::Value>>, ProgramError>
    where
        C::Operation: PartiallyEvaluatableOperation<TracingContext<C::Constant, C::Operation>>,
    {
        match self {
            Self::Portable(ArrayIrOperation::Condition(operation)) => {
                operation.split_on_residual_demand(context, driver, inputs, demanded_outputs)
            }
            Self::Portable(ArrayIrOperation::Scan(operation)) => {
                operation.split_on_residual_demand(context, driver, inputs, demanded_outputs)
            }
            _ => Ok(None),
        }
    }
}

impl<Extension> KernelReferenceOperation for KernelOperation<Extension>
where
    Extension: ReferenceAccessOperation<Type = ArrayIrType, Transform = ArrayReferenceTransform>,
{
    fn swap_output_index(&self) -> Option<usize> {
        match self {
            Self::Portable(operation) => operation.swap_output_index(),
            Self::Call(_)
            | Self::Scratch(_)
            | Self::TileLoad(_)
            | Self::TileStore(_)
            | Self::AsyncCopy(_)
            | Self::Wait(_)
            | Self::MaskedLoad(_)
            | Self::MaskedStore(_) => None,
            Self::MaskedSwap(_) => Some(0),
            // Unknown extension swaps retain their declared read-write effects until explicitly recognized.
            Self::MaskedAtomicAddUpdate(_) | Self::WindowMask(_) | Self::Extension(_) => None,
        }
    }
}

impl<Extension: Operation<Type = ArrayIrType>> OperationProjection<ArrayType> for KernelOperation<Extension> {
    type Projected = ArrayOperation<Array>;
}

impl<Extension: Operation<Type = ArrayIrType>> OperationProjection<DimensionType> for KernelOperation<Extension> {
    type Projected = DimensionOperation<DimensionValue>;
}

/// Implements an operation provider on [`KernelOperation`] by delegating to [`ArrayIrOperation`].
macro_rules! kernel_operation_provider {
    // Delegates provider selection and validation to the embedded array IR family and wraps the result in `Portable`.
    ($request:ty $(,)?) => {
        impl<Extension: Operation<Type = ArrayIrType>> OperationProvider<ArrayIrType, $request>
            for KernelOperation<Extension>
        {
            type Operation = Self;

            #[inline]
            fn provide(request: $request, input_types: &[&ArrayIrType]) -> Result<Self, ProgramError> {
                Ok(Self::Portable(<ArrayIrOperation<Array> as OperationProvider<ArrayIrType, $request>>::provide(
                    request,
                    input_types,
                )?))
            }
        }
    };
}

kernel_operation_provider!(ZeroOperation<ArrayIrType>);
kernel_operation_provider!(OneOperation<ArrayIrType>);
kernel_operation_provider!(AddOperation<ArrayIrType>);

/// Implements the lift of one canonical payload into the portable variant of the kernel operation family.
macro_rules! kernel_operation_from {
    // Lifts the payload through its existing array IR conversion, which preserves its normalization.
    ($operation:ty $(,)?) => {
        impl<Extension: Operation<Type = ArrayIrType>> From<$operation> for KernelOperation<Extension> {
            #[inline]
            fn from(operation: $operation) -> Self {
                Self::Portable(operation.into())
            }
        }
    };
}

kernel_operation_from!(ZeroOperation<ArrayType>);
kernel_operation_from!(ZeroLikeOperation<ArrayIrType>);
kernel_operation_from!(OneOperation<ArrayType>);
kernel_operation_from!(OneLikeOperation<ArrayIrType>);
kernel_operation_from!(FillLikeOperation<ArrayIrType>);
kernel_operation_from!(IotaOperation<ArrayType>);
kernel_operation_from!(IotaLikeOperation<ArrayIrType>);
kernel_operation_from!(ArrayOperation<Array>);
kernel_operation_from!(AddOperation<ArrayType>);
kernel_operation_from!(PadOperation<ArrayType>);
kernel_operation_from!(ConcatenateOperation<ArrayType>);
kernel_operation_from!(DimensionOperation<DimensionValue>);
kernel_operation_from!(ConstantOperation<DimensionValue>);
kernel_operation_from!(DimensionMaxOperation);
kernel_operation_from!(DimensionMinOperation);
kernel_operation_from!(DimensionAddOperation);
kernel_operation_from!(DimensionSubOperation);
kernel_operation_from!(SaturatingSubOperation<DimensionType>);
kernel_operation_from!(DimensionMulOperation);
kernel_operation_from!(DimensionDivOperation);
kernel_operation_from!(DimensionRemOperation);
kernel_operation_from!(DimensionPowOperation);
kernel_operation_from!(DimensionSizeOperation);
kernel_operation_from!(DimensionFromScalarOperation);
kernel_operation_from!(DimensionToScalarOperation);
kernel_operation_from!(ReferenceNewOperation<ArrayType, ArrayIrType>);
kernel_operation_from!(ReferenceReadOperation<ArrayType, ArrayIrType, ArrayReferenceTransform>);
kernel_operation_from!(ReferenceWriteOperation<ArrayType, ArrayIrType, ArrayReferenceTransform>);
kernel_operation_from!(ReferenceSwapOperation<ArrayType, ArrayIrType, ArrayReferenceTransform>);
kernel_operation_from!(ReferenceAddUpdateOperation<ArrayType, ArrayIrType, ArrayReferenceTransform>);
kernel_operation_from!(ReferenceAtomicAddUpdateOperation<ArrayType, ArrayIrType, ArrayReferenceTransform>);
kernel_operation_from!(ReferenceFreezeOperation<ArrayType, ArrayIrType>);
kernel_operation_from!(ParallelVaryOperation);
kernel_operation_from!(ParallelCastOperation);
kernel_operation_from!(ParallelAllGatherOperation);
kernel_operation_from!(ParallelSumScatterOperation);
kernel_operation_from!(ParallelPermuteOperation);
kernel_operation_from!(ParallelBroadcastOperation);
kernel_operation_from!(ParallelAllToAllOperation);
kernel_operation_from!(ParallelRaggedAllToAllOperation);
kernel_operation_from!(CompareOperation<ArrayIrType>);
kernel_operation_from!(SelectOperation<ArrayIrType>);
kernel_operation_from!(DynamicReshapeOperation);
kernel_operation_from!(DynamicBroadcastOperation);
kernel_operation_from!(PadOperation<ArrayIrType>);
kernel_operation_from!(ConcatenateOperation<ArrayIrType>);
kernel_operation_from!(DynamicSliceOperation<ArrayIrType>);
kernel_operation_from!(ShardMapOperation);
kernel_operation_from!(ConditionOperation<ArrayIrType>);
kernel_operation_from!(WhileOperation<ArrayIrType>);
kernel_operation_from!(ScanOperation<ArrayIrType>);
kernel_operation_from!(StopGradientOperation<ArrayIrType>);
kernel_operation_from!(TagOperation<ArrayIrType>);
kernel_operation_from!(RematerializeOperation<ArrayIrType>);
kernel_operation_from!(LinearCallOperation<ArrayIrType>);
kernel_operation_from!(CallOperation<ArrayIrType>);
kernel_operation_from!(RngBitGeneratorOperation<ArrayIrType>);
kernel_operation_from!(PrintOperation<ArrayIrType>);
kernel_operation_from!(AssertOperation<ArrayIrType>);
kernel_operation_from!(CastOperation<ArrayIrType>);
kernel_operation_from!(CustomCallOperation);
kernel_operation_from!(CompositeOperation<ArrayIrValue<Array>, ArrayIrOperation<Array>>);
kernel_operation_from!(CompositeTransposeOperation<ArrayIrValue<Array>, ArrayIrOperation<Array>>);
kernel_operation_from!(
    CompositeOperation<ArrayIrValue<Array>, ArrayIrOperation<Array>, LiftedCustomRules<Array, ArrayOperation<Array>>>,
);
kernel_operation_from!(
    CompositeTransposeOperation<
        ArrayIrValue<Array>,
        ArrayIrOperation<Array>,
        LiftedCustomRules<Array, ArrayOperation<Array>>,
    >,
);

impl<Extension: KernelExtension> SerializableOperation<ArrayIrValue<Array>> for KernelOperation<Extension> {
    type Serialized = SerializedKernelOperation;

    fn encode(
        &self,
        input_types: &[ArrayIrType],
        encoder: &mut SerializationEncoder,
    ) -> Result<SerializedKernelOperation, SerializationError> {
        Ok(match self {
            Self::Portable(operation) => SerializedKernelOperation::Portable(operation.encode(input_types, encoder)?),
            Self::Call(operation) => {
                return Err(SerializationError::unsupported(format!("nested `{}`", operation.name())));
            }
            Self::Scratch(operation) => SerializedKernelOperation::Scratch(operation.encode(encoder)?),
            Self::TileLoad(operation) => {
                encoder.reserve_records(operation.block_shape().len())?;
                SerializedKernelOperation::TileLoad(operation.clone().with_transforms(Vec::new()))
            }
            Self::TileStore(operation) => {
                encoder.reserve_records(operation.block_shape().len())?;
                SerializedKernelOperation::TileStore(operation.clone().with_transforms(Vec::new()))
            }
            Self::AsyncCopy(_) => SerializedKernelOperation::AsyncCopy,
            Self::Wait(_) => SerializedKernelOperation::Wait,
            Self::MaskedLoad(_) => SerializedKernelOperation::MaskedLoad,
            Self::MaskedStore(_) => SerializedKernelOperation::MaskedStore,
            Self::MaskedSwap(_) => SerializedKernelOperation::MaskedSwap,
            Self::MaskedAtomicAddUpdate(_) => SerializedKernelOperation::MaskedAtomicAddUpdate,
            Self::WindowMask(operation) => {
                encoder.reserve_records(operation.transforms().len())?;
                for transform in operation.transforms() {
                    encoder.reserve_records(transform.record_count())?;
                }
                SerializedKernelOperation::WindowMask(operation.clone())
            }
            Self::Extension(operation) => {
                return Err(SerializationError::unsupported(format!("kernel extension `{}`", operation.name())));
            }
        })
    }

    fn decode(
        wire: SerializedKernelOperation,
        input_types: &[ArrayIrType],
        decoder: &SerializationDecoder,
    ) -> Result<Self, SerializationError> {
        Ok(match wire {
            SerializedKernelOperation::Portable(wire) => {
                Self::Portable(ArrayIrOperation::decode(wire, input_types, decoder)?)
            }
            SerializedKernelOperation::Scratch(wire) => Self::Scratch(ScratchOperation::decode(wire, decoder)?),
            SerializedKernelOperation::TileLoad(operation) => {
                decoder.reserve_records(operation.block_shape().len())?;
                if operation.block_shape().iter().any(|&extent| extent > MAX_DIMENSION_EXTENT) {
                    return Err(SerializationError::Program(ProgramError::Type(TypeError::invalid(format!(
                        "`{TILE_LOAD_OPERATION_NAME}` block shape exceeds the canonical dimension width",
                    )))));
                }
                Self::TileLoad(operation.with_transforms(Vec::new()))
            }
            SerializedKernelOperation::TileStore(operation) => {
                decoder.reserve_records(operation.block_shape().len())?;
                if operation.block_shape().iter().any(|&extent| extent > MAX_DIMENSION_EXTENT) {
                    return Err(SerializationError::Program(ProgramError::Type(TypeError::invalid(format!(
                        "`{TILE_STORE_OPERATION_NAME}` block shape exceeds the canonical dimension width",
                    )))));
                }
                Self::TileStore(operation.with_transforms(Vec::new()))
            }
            SerializedKernelOperation::AsyncCopy => Self::AsyncCopy(AsyncCopyOperation::new()),
            SerializedKernelOperation::Wait => Self::Wait(WaitOperation::new()),
            SerializedKernelOperation::MaskedLoad => Self::MaskedLoad(MaskedLoadOperation::new()),
            SerializedKernelOperation::MaskedStore => Self::MaskedStore(MaskedStoreOperation::new()),
            SerializedKernelOperation::MaskedSwap => Self::MaskedSwap(MaskedSwapOperation::new()),
            SerializedKernelOperation::MaskedAtomicAddUpdate => {
                Self::MaskedAtomicAddUpdate(MaskedAtomicAddUpdateOperation::new())
            }
            SerializedKernelOperation::WindowMask(operation) => {
                decoder.reserve_records(operation.transforms().len())?;
                for transform in operation.transforms() {
                    decoder.reserve_records(transform.record_count())?;
                }
                Self::WindowMask(operation)
            }
        })
    }
}

impl<Extension: KernelExtension> SemanticKeyOperation<ArrayIrValue<Array>> for KernelOperation<Extension> {
    type Key = KernelOperationKey;

    fn encode_operation_key(
        &self,
        input_types: &[ArrayIrType],
        encoder: &mut SemanticKeyEncoder,
    ) -> Result<KernelOperationKey, SerializationError> {
        Ok(match self {
            Self::Portable(operation) => {
                KernelOperationKey::Portable(operation.encode_operation_key(input_types, encoder)?)
            }
            Self::Call(operation) => KernelOperationKey::Call(Box::new(operation.encode_key(encoder)?)),
            Self::Scratch(_)
            | Self::TileLoad(_)
            | Self::TileStore(_)
            | Self::AsyncCopy(_)
            | Self::Wait(_)
            | Self::MaskedLoad(_)
            | Self::MaskedStore(_)
            | Self::MaskedSwap(_)
            | Self::MaskedAtomicAddUpdate(_)
            | Self::WindowMask(_) => KernelOperationKey::Wire(self.encode(input_types, encoder.encoder())?),
            Self::Extension(operation) => {
                let mut identity_error = None;
                let key = operation.semantic_key(&mut |variable| match encoder.encoder().identity(variable) {
                    Ok(index) => index,
                    Err(error) => {
                        if identity_error.is_none() {
                            identity_error = Some(error);
                        }
                        0
                    }
                })?;
                if let Some(error) = identity_error {
                    return Err(error);
                }
                KernelOperationKey::Extension(key)
            }
        })
    }
}

/// Checked wire representation of [`KernelOperation`] payloads.
// Keep `Portable` inline to mirror `KernelOperation` and avoid per-instruction heap allocation on decode.
// This is what results in the need for `#[allow(clippy::large_enum_variant)]` here.
#[allow(clippy::large_enum_variant)]
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub enum SerializedKernelOperation {
    /// [`KernelOperation::Portable`], holding its [`SerializedArrayIrOperation`] payload.
    Portable(SerializedArrayIrOperation),

    /// [`ScratchOperation`].
    Scratch(SerializedScratchOperation),

    /// [`TileLoadOperation`], whose source transforms are stored on the enclosing instruction.
    TileLoad(TileLoadOperation),

    /// [`TileStoreOperation`], whose destination transforms are stored on the enclosing instruction.
    TileStore(TileStoreOperation),

    /// [`AsyncCopyOperation`], whose source and destination access paths are stored on the enclosing instruction.
    AsyncCopy,

    /// [`WaitOperation`], whose consumed token access path is stored on the enclosing instruction.
    Wait,

    /// [`MaskedLoadOperation`], whose access path is stored on the enclosing instruction.
    MaskedLoad,

    /// [`MaskedStoreOperation`], whose access path is stored on the enclosing instruction.
    MaskedStore,

    /// [`MaskedSwapOperation`], whose access path is stored on the enclosing instruction.
    MaskedSwap,

    /// [`MaskedAtomicAddUpdateOperation`], whose access path is stored on the enclosing instruction.
    MaskedAtomicAddUpdate,

    /// [`WindowMaskOperation`].
    WindowMask(WindowMaskOperation),
}

/// Semantic key record of [`KernelOperation`] payloads. A payload that has a wire record uses it as its key record,
/// portable operations use the key record of their own family, and the remaining variants cover the payloads that
/// have no wire record.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub enum KernelOperationKey {
    /// Wire record of a [`KernelOperation`] that has one and that is not portable.
    Wire(SerializedKernelOperation),

    /// [`KernelOperation::Portable`], holding its [`ArrayIrOperationKey`].
    Portable(ArrayIrOperationKey),

    /// [`KernelOperation::Call`], holding the [`KernelCallOperationKey`] of the nested call.
    Call(Box<KernelCallOperationKey>),

    /// [`KernelOperation::Extension`], holding its versioned [`KernelExtension::semantic_key`] payload.
    Extension(Vec<u8>),
}

/// Returns whether a commit, when `commit` is `true`, or a wait, when `commit` is `false`, that follows the
/// `completion` protocol may complete a pending token that follows the `producer` protocol now, where `committed`
/// records whether a commit has already observed the token. [`None`] denotes the protocol of the portable
/// [`AsyncCopyOperation`] and [`WaitOperation`], which has no commit.
#[inline]
pub(crate) const fn admits_completion(
    producer: Option<KernelExtensionCompletionProtocol>,
    committed: bool,
    completion: Option<KernelExtensionCompletionProtocol>,
    commit: bool,
) -> bool {
    match (producer, completion) {
        (None, None) => !committed && !commit,
        (Some(producer), Some(completion)) => {
            if producer.requires_commit != completion.requires_commit {
                return false;
            }
            let left = producer.name.as_bytes();
            let right = completion.name.as_bytes();
            if left.len() != right.len() {
                return false;
            }
            let mut index = 0;
            while index < left.len() {
                if left[index] != right[index] {
                    return false;
                }
                index += 1;
            }
            !producer.requires_commit || committed != commit
        }
        _ => false,
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use std::borrow::Cow;
    use std::cell::Cell;
    use std::collections::HashMap;
    use std::hash::Hash;
    use std::sync::Arc;

    use indoc::indoc;
    use pretty_assertions::assert_eq;
    use ryft_core::macros::check_count;
    use ryft_core::{
        ADD_OPERATION_NAME, Add, ArrayIrOperations, ArrayReference, ArrayReferenceDischarge,
        ArrayReferenceTransformIndex, AssertionError, CALL_OPERATION_NAME, CONDITION_OPERATION_NAME, Compare,
        CompositeJvpRule, Condition, DIMENSION_DIV_OPERATION_NAME, DataType, Device, DeviceMesh, Dimension,
        DimensionBounds, DimensionError, EagerContext, EffectClass, EffectClasses, Effects, EmptyRegionDriver,
        ErasedOperation, EverythingSavable, GuardOperation, LogicalMesh, MeshAxis, MeshAxisType, NegOperation,
        NoReferenceTransform, NothingSavable, OperationFoldOutput, OperationPayloadProjection, PartialEvaluation,
        PartialEvaluationOutput, PartialValue, PartitionedProgram, PlaceOperation, Placeholder, Program,
        ProgramBuilder, REFERENCE_SWAP_OPERATION_NAME, RecursiveReferenceDischargeDriver, ReferenceAccessMode,
        ReferenceEffect, ReferencePlacement, ReferenceRead, ReferenceSwap, ReferenceType, ReferenceWrite,
        RegionDataFlow, RegionDriver, ResidualPolicyReference, Select, Shape, ShardMapBoundary, Sharding,
        StagingContext, SubOperation, Tracer, TypeIdentityRenaming,
    };

    use crate::authoring::{MappingExpression, ParameterWindow, mapped_call};
    use crate::calls::{KERNEL_CALL_OPERATION_NAME, KernelError, KernelParameter, KernelTracer};
    use crate::compilation::VerifiedKernel;
    use crate::grids::{Grid, GridAxis};
    use crate::initialization::KernelInitializationError;
    use crate::interpretation::DEFAULT_KERNEL_INTERPRETATION_MAXIMUM_PROGRAMS;
    use crate::mappings::{BlockMapping, BlockMappingError, BoundaryPolicy};
    use crate::memory::{SCRATCH_OPERATION_NAME, WAIT_OPERATION_NAME};
    use crate::validation::KernelParameterAccess;

    use super::*;

    /// Kernel extension family shared by the kernel unit tests, so that they instantiate one extended operation family.
    ///
    /// Each variant reproduces one test fixture. The trait implementations dispatch per variant, and variants that do
    /// not implement a contract fail with the same diagnostics as the corresponding [`KernelExtension`] defaults.
    #[derive(Clone, Debug, PartialEq, Eq, Hash)]
    pub(crate) enum TestExtension {
        /// Subtracts its input from itself by binding a `sub` through its interpretation driver, as higher-order rules
        /// that execute nested work on their own behalf do.
        Rebinding,

        /// Payload intentionally omitted from the diagnostic text, demonstrating conservative eligibility. Only an
        /// `exact` extension provides a versioned semantic key over its payload. It declares unordered I/O, so that
        /// simplification keeps it in a body.
        HiddenKey {
            /// Opaque numeric payload omitted from diagnostic rendering.
            key: u32,

            /// Whether [`KernelExtension::semantic_key`] encodes `key` into a versioned semantic key.
            exact: bool,
        },

        /// Carries a dimension identity in its payload, which its exact semantic key encodes by its canonical
        /// occurrence index. It has no inputs or results and declares unordered I/O, so that simplification keeps it in
        /// a body.
        Dimension(DimensionVariable),

        /// Creates one uninitialized local reference allocation with the given referent.
        Allocate(ArrayType),

        /// Allocates a reference while claiming synchronous memory semantics.
        MisclassifiedAllocation,

        /// Has no accesses, completes synchronously, and declares unordered I/O, so that simplification keeps it in a
        /// body.
        Synchronous,

        /// Synchronously copies the selection of its source reference into the selection of its destination reference.
        /// The source is input 0 and the destination input 1 when `source_first` is set, and the other way around
        /// otherwise, so the canonical effects declare the read first only in the former case. `transforms` holds the
        /// static transforms applied to each input, indexed by input position.
        CopyInto {
            /// Whether input 0 is the read source and input 1 is the written destination.
            source_first: bool,

            /// Static reference transforms applied to each input, indexed by input position.
            transforms: [Vec<ArrayReferenceTransform>; 2],
        },

        /// Asynchronous update from two sources that reads two references, writes a third, and allocates a completion.
        /// Its host interpreter writes the first source into the destination when it is issued, which no other
        /// instruction can observe before the wait, because the destination stays reserved until then. When `strict`
        /// is set, its completion follows a protocol that requires exactly one commit before the wait, and otherwise
        /// it follows [`KernelExtensionCompletionProtocol::default`].
        Update {
            /// Whether completion tokens follow the strict protocol that requires a commit.
            strict: bool,
        },

        /// Observes a pending completion reference of the protocol that `strict` selects.
        Commit {
            /// Whether this commit expects the strict protocol that requires a commit.
            strict: bool,
        },

        /// Consumes a pending completion reference of the protocol that `strict` selects.
        Wait {
            /// Whether this wait expects the strict protocol that requires a commit.
            strict: bool,
        },

        /// Consumes a local allocation.
        Release,
    }

    impl Operation for TestExtension {
        type Type = ArrayIrType;

        fn name(&self) -> &'static str {
            match self {
                Self::Rebinding => "test_rebinding",
                Self::HiddenKey { .. } => "hidden_key_extension",
                Self::Dimension(_) => "test_dimension",
                Self::Allocate(_) => "test_allocate",
                Self::MisclassifiedAllocation => "test_misclassified_allocation",
                Self::Synchronous => "test_synchronous",
                Self::CopyInto { .. } => "test_copy_into",
                Self::Update { .. } => "test_async_update",
                Self::Commit { .. } => "test_commit",
                Self::Wait { .. } => "test_wait",
                Self::Release => "test_release",
            }
        }

        fn infer_output_types(
            &self,
            input_types: &[ArrayIrType],
            region_interfaces: &[RegionInterface<ArrayIrType>],
        ) -> Result<Vec<ArrayIrType>, TypeError> {
            let _ = region_interfaces;
            Ok(match self {
                Self::Rebinding => {
                    check_count!("input", input_types, 1, TypeError);
                    input_types.to_vec()
                }
                Self::HiddenKey { .. } | Self::Dimension(_) => vec![],
                Self::Allocate(referent) => vec![ArrayIrType::Reference(ReferenceType::new(referent.clone()))],
                Self::MisclassifiedAllocation => {
                    vec![ArrayIrType::Reference(ReferenceType::new(ArrayType::scalar(DataType::I32)))]
                }
                Self::Synchronous | Self::CopyInto { .. } => vec![],
                Self::Update { .. } => {
                    vec![ArrayIrType::Reference(ReferenceType::new(ArrayType::scalar(DataType::Token)))]
                }
                Self::Commit { .. } | Self::Wait { .. } | Self::Release => vec![],
            })
        }

        fn effects(&self) -> Cow<'_, Effects> {
            let declarations = match self {
                Self::Rebinding => return Cow::Borrowed(Effects::empty()),
                Self::HiddenKey { .. } | Self::Dimension(_) => {
                    return Cow::Owned(Effects::explicit(EffectClasses::single(EffectClass::UnorderedIo)));
                }
                Self::Allocate(_) | Self::MisclassifiedAllocation => {
                    vec![ReferenceEffect::Allocate { output_index: 0 }]
                }
                Self::Synchronous => {
                    return Cow::Owned(Effects::explicit(EffectClasses::single(EffectClass::UnorderedIo)));
                }
                Self::CopyInto { source_first, .. } => {
                    let source = usize::from(!*source_first);
                    vec![
                        ReferenceEffect::Access { input_index: source, mode: ReferenceAccessMode::Read },
                        ReferenceEffect::Access { input_index: 1 - source, mode: ReferenceAccessMode::Write },
                    ]
                }
                Self::Update { .. } => vec![
                    ReferenceEffect::Access { input_index: 0, mode: ReferenceAccessMode::Read },
                    ReferenceEffect::Access { input_index: 1, mode: ReferenceAccessMode::Read },
                    ReferenceEffect::Access { input_index: 2, mode: ReferenceAccessMode::Write },
                    ReferenceEffect::Allocate { output_index: 0 },
                ],
                Self::Commit { .. } => {
                    vec![ReferenceEffect::Access { input_index: 0, mode: ReferenceAccessMode::Read }]
                }
                Self::Wait { .. } | Self::Release => {
                    vec![ReferenceEffect::Access { input_index: 0, mode: ReferenceAccessMode::Consume }]
                }
            };
            Cow::Owned(Effects::new(EffectClasses::NONE, declarations).unwrap())
        }

        fn rename_type_identities(
            &self,
            renaming: &TypeIdentityRenaming<DimensionVariable>,
        ) -> Result<Self, TypeError> {
            Ok(match self {
                Self::Dimension(variable) => Self::Dimension(renaming.rename(variable)),
                _ => self.clone(),
            })
        }
    }

    impl ReferenceAccessOperation for TestExtension {
        type Transform = ArrayReferenceTransform;

        fn base_input_count(&self) -> usize {
            match self {
                Self::Rebinding
                | Self::HiddenKey { .. }
                | Self::Dimension(_)
                | Self::Allocate(_)
                | Self::MisclassifiedAllocation
                | Self::Synchronous => 0,
                Self::CopyInto { .. } => 2,
                Self::Update { .. } => 3,
                Self::Commit { .. } | Self::Wait { .. } | Self::Release => 1,
            }
        }

        fn reference_access_descriptor(
            &self,
            input_index: usize,
        ) -> Option<ReferenceAccessDescriptor<'_, ArrayReferenceTransform>> {
            match self {
                Self::Rebinding | Self::HiddenKey { .. } | Self::Dimension(_) => None,
                Self::CopyInto { transforms, .. } => {
                    transforms.get(input_index).map(|transforms| ReferenceAccessDescriptor::new(transforms, 2..2))
                }
                _ => self.effects().reference_accesses().any(|(index, _)| index == input_index).then(|| {
                    let count = self.base_input_count();
                    ReferenceAccessDescriptor::new(&[], count..count)
                }),
            }
        }

        fn with_reference_access_transforms(
            &self,
            input_index: usize,
            transforms: Vec<ArrayReferenceTransform>,
        ) -> Result<Self, ProgramError> {
            match self {
                Self::Rebinding => Err(ProgramError::UnsupportedOperation {
                    message: "test extension has no reference accesses".to_owned(),
                }),
                Self::HiddenKey { .. } => Err(ProgramError::UnsupportedOperation {
                    message: "hidden extension has no reference accesses".to_owned(),
                }),
                Self::CopyInto { source_first, transforms: current } if input_index < 2 => {
                    let mut current = current.clone();
                    current[input_index] = transforms;
                    Ok(Self::CopyInto { source_first: *source_first, transforms: current })
                }
                _ if transforms.is_empty() && self.reference_access_descriptor(input_index).is_some() => {
                    Ok(self.clone())
                }
                _ => Err(ProgramError::UnsupportedOperation {
                    message: "test extension has no reference transforms".to_owned(),
                }),
            }
        }
    }

    impl InterpretableOperation<EagerContext<ArrayIrValue<Array>, KernelOperation<TestExtension>>> for TestExtension {
        fn interpret<D: InterpretationDriver<EagerContext<ArrayIrValue<Array>, KernelOperation<TestExtension>>>>(
            &self,
            context: &EagerContext<ArrayIrValue<Array>, KernelOperation<TestExtension>>,
            driver: &D,
            inputs: &[ArrayIrValue<Array>],
        ) -> Result<Vec<ArrayIrValue<Array>>, ProgramError> {
            match self {
                Self::Rebinding => {
                    check_count!("input", inputs, 1, ProgramError);
                    let operation =
                        KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::Sub(SubOperation::new())));
                    driver.bind(context, operation, AttachedRegions::Empty, &[inputs[0].clone(), inputs[0].clone()])
                }
                Self::Update { .. } => {
                    check_count!("input", inputs, 3, ProgramError);
                    let (ArrayIrValue::Reference(source), ArrayIrValue::Reference(destination)) =
                        (&inputs[0], &inputs[2])
                    else {
                        return Err(ProgramError::MalformedProgram("test update requires references".to_owned()));
                    };
                    destination.write(source.read()?)?;
                    let token = ArrayReference::new(Array::new(ArrayType::scalar(DataType::Token), vec![])?);
                    Ok(vec![ArrayIrValue::Reference(token)])
                }
                Self::Commit { .. } => Ok(vec![]),
                Self::Wait { .. } => {
                    let [ArrayIrValue::Reference(token)] = inputs else {
                        return Err(ProgramError::MalformedProgram("test wait requires one reference".to_owned()));
                    };
                    token.freeze()?;
                    Ok(vec![])
                }
                _ => {
                    Err(ProgramError::MalformedProgram(format!("test extension `{}` has no interpreter", self.name())))
                }
            }
        }
    }

    impl KernelExtension for TestExtension {
        fn semantic_key(&self, identity: &mut dyn FnMut(&DimensionVariable) -> usize) -> Result<Vec<u8>, TypeError> {
            match self {
                Self::HiddenKey { key: payload, exact: true } => {
                    let mut key = b"test.hidden_key_extension\0v1\0".to_vec();
                    key.extend_from_slice(&payload.to_le_bytes());
                    Ok(key)
                }
                Self::Dimension(variable) => {
                    let mut key = b"test.dimension\0v1\0".to_vec();
                    key.extend_from_slice(&identity(variable).to_le_bytes());
                    Ok(key)
                }
                _ => Err(TypeError::invalid(format!(
                    "kernel extension `{}` has no exact semantic identity contract",
                    self.name(),
                ))),
            }
        }

        fn memory_semantics(&self) -> Result<KernelExtensionMemorySemantics, TypeError> {
            let protocol = |strict: bool| {
                if strict {
                    KernelExtensionCompletionProtocol::new("test.strict").with_required_commit()
                } else {
                    KernelExtensionCompletionProtocol::default()
                }
            };
            Ok(match self {
                Self::Rebinding => KernelExtensionMemorySemantics::Synchronous,
                Self::HiddenKey { .. } => {
                    return Err(TypeError::invalid(format!(
                        "kernel extension `{}` has no initialization contract",
                        self.name(),
                    )));
                }
                Self::Dimension(_) => KernelExtensionMemorySemantics::Synchronous,
                Self::Allocate(_) => KernelExtensionMemorySemantics::Allocation { output_index: 0 },
                Self::MisclassifiedAllocation | Self::Synchronous | Self::CopyInto { .. } => {
                    KernelExtensionMemorySemantics::Synchronous
                }
                Self::Update { strict } => KernelExtensionMemorySemantics::Asynchronous {
                    completion_output_index: 0,
                    protocol: protocol(*strict),
                },
                Self::Commit { strict } => {
                    KernelExtensionMemorySemantics::Commit { completion_input_index: 0, protocol: protocol(*strict) }
                }
                Self::Wait { strict } => {
                    KernelExtensionMemorySemantics::Wait { completion_input_index: 0, protocol: protocol(*strict) }
                }
                Self::Release => KernelExtensionMemorySemantics::Release { input_index: 0 },
            })
        }

        fn replay_cost(&self) -> Option<usize> {
            match self {
                // The binding of the extension and of the `sub` that its rule binds.
                Self::Rebinding => Some(2),
                _ => None,
            }
        }
    }

    /// Minimal extension relying on every default function of [`KernelExtension`].
    #[derive(Clone, Debug)]
    struct DefaultExtension;

    impl Operation for DefaultExtension {
        type Type = ArrayIrType;

        fn name(&self) -> &'static str {
            "default_extension"
        }

        fn infer_output_types(
            &self,
            input_types: &[ArrayIrType],
            region_interfaces: &[RegionInterface<ArrayIrType>],
        ) -> Result<Vec<ArrayIrType>, TypeError> {
            let _ = (input_types, region_interfaces);
            Ok(Vec::new())
        }
    }

    impl ReferenceAccessOperation for DefaultExtension {
        type Transform = ArrayReferenceTransform;

        fn base_input_count(&self) -> usize {
            0
        }

        fn reference_access_descriptor(
            &self,
            input_index: usize,
        ) -> Option<ReferenceAccessDescriptor<'_, ArrayReferenceTransform>> {
            let _ = input_index;
            None
        }

        fn with_reference_access_transforms(
            &self,
            input_index: usize,
            transforms: Vec<ArrayReferenceTransform>,
        ) -> Result<Self, ProgramError> {
            let _ = (input_index, transforms);
            Err(ProgramError::UnsupportedOperation { message: "extension has no reference accesses".to_owned() })
        }
    }

    impl KernelExtension for DefaultExtension {}

    #[test]
    fn test_kernel_extension_memory_semantics_equality_and_hashing() {
        let synchronous = KernelExtensionMemorySemantics::Synchronous;
        let allocation = KernelExtensionMemorySemantics::Allocation { output_index: 0 };
        let other_allocation = KernelExtensionMemorySemantics::Allocation { output_index: 1 };
        let protocol = KernelExtensionCompletionProtocol::new("test.memory");
        let asynchronous = KernelExtensionMemorySemantics::Asynchronous { completion_output_index: 0, protocol };
        let commit = KernelExtensionMemorySemantics::Commit { completion_input_index: 0, protocol };
        let wait = KernelExtensionMemorySemantics::Wait { completion_input_index: 0, protocol };
        let release = KernelExtensionMemorySemantics::Release { input_index: 0 };

        let copied = allocation;
        assert_eq!(copied, allocation);
        assert_ne!(allocation, other_allocation);
        assert_ne!(synchronous, allocation);
        assert_eq!(
            format!("{asynchronous:?}"),
            format!("Asynchronous {{ completion_output_index: 0, protocol: {protocol:?} }}")
        );

        let semantics =
            HashMap::from([(synchronous, 0), (allocation, 1), (asynchronous, 2), (commit, 3), (wait, 4), (release, 5)]);
        assert_eq!(semantics.get(&synchronous), Some(&0));
        assert_eq!(semantics.get(&allocation), Some(&1));
        assert_eq!(semantics.get(&other_allocation), None);
        assert_eq!(semantics.get(&asynchronous), Some(&2));
        assert_eq!(semantics.get(&commit), Some(&3));
        assert_eq!(semantics.get(&wait), Some(&4));
        assert_eq!(semantics.get(&release), Some(&5));
    }

    #[test]
    fn test_kernel_extension_completion_protocol() {
        let relaxed = KernelExtensionCompletionProtocol::new("mosaic_gpu.tmem");
        let strict = relaxed.with_required_commit();
        let default = KernelExtensionCompletionProtocol::default();

        assert_eq!(default, KernelExtensionCompletionProtocol::new("extension"));
        assert_eq!(default.to_string(), "extension");
        assert_eq!(relaxed.to_string(), "mosaic_gpu.tmem");
        assert_eq!(strict.to_string(), "mosaic_gpu.tmem");
        assert_eq!(
            format!("{relaxed:?}"),
            "KernelExtensionCompletionProtocol { name: \"mosaic_gpu.tmem\", requires_commit: false }",
        );

        let copied = relaxed;
        assert_eq!(copied, KernelExtensionCompletionProtocol::new("mosaic_gpu.tmem"));
        assert_ne!(relaxed, strict);
        assert_ne!(relaxed, default);
        let protocols = HashMap::from([(relaxed, "relaxed"), (strict, "strict"), (default, "default")]);
        assert_eq!(protocols.get(&relaxed), Some(&"relaxed"));
        assert_eq!(protocols.get(&strict), Some(&"strict"));
        assert_eq!(protocols.get(&default), Some(&"default"));
    }

    #[test]
    fn test_kernel_extension_completion_protocol_new() {
        const PROTOCOL: KernelExtensionCompletionProtocol = KernelExtensionCompletionProtocol::new("mosaic_gpu.tmem");
        assert_eq!(PROTOCOL.name(), "mosaic_gpu.tmem");
        assert!(!PROTOCOL.requires_commit());
    }

    #[test]
    fn test_kernel_extension_completion_protocol_with_required_commit() {
        const PROTOCOL: KernelExtensionCompletionProtocol =
            KernelExtensionCompletionProtocol::new("mosaic_gpu.tmem").with_required_commit();
        assert_eq!(PROTOCOL.name(), "mosaic_gpu.tmem");
        assert!(PROTOCOL.requires_commit());
    }

    #[test]
    fn test_kernel_extension_completion_protocol_name() {
        const CUSTOM: &str = KernelExtensionCompletionProtocol::new("mosaic_gpu.tmem").name();
        assert_eq!(CUSTOM, "mosaic_gpu.tmem");
        assert_eq!(KernelExtensionCompletionProtocol::default().name(), "extension");
    }

    #[test]
    fn test_kernel_extension_completion_protocol_requires_commit() {
        const RELAXED: bool = KernelExtensionCompletionProtocol::new("mosaic_gpu.tmem").requires_commit();
        const STRICT: bool =
            KernelExtensionCompletionProtocol::new("mosaic_gpu.tmem").with_required_commit().requires_commit();
        const {
            assert!(!RELAXED);
            assert!(STRICT);
        }
    }

    #[test]
    fn test_kernel_extension_semantic_key() {
        assert_eq!(
            DefaultExtension.semantic_key(&mut |_| 0),
            Err(TypeError::invalid("kernel extension `default_extension` has no exact semantic identity contract")),
        );
        let mut expected = b"test.hidden_key_extension\0v1\0".to_vec();
        expected.extend_from_slice(&7u32.to_le_bytes());
        assert_eq!(TestExtension::HiddenKey { key: 7, exact: true }.semantic_key(&mut |_| 0), Ok(expected));
    }

    #[test]
    fn test_kernel_extension_memory_semantics() {
        assert_eq!(
            DefaultExtension.memory_semantics(),
            Err(TypeError::invalid("kernel extension `default_extension` has no initialization contract")),
        );
        assert_eq!(TestExtension::Synchronous.memory_semantics(), Ok(KernelExtensionMemorySemantics::Synchronous));
        assert_eq!(
            TestExtension::Allocate(ArrayType::scalar(DataType::I32)).memory_semantics(),
            Ok(KernelExtensionMemorySemantics::Allocation { output_index: 0 }),
        );
        for (strict, protocol) in [
            (false, KernelExtensionCompletionProtocol::default()),
            (true, KernelExtensionCompletionProtocol::new("test.strict").with_required_commit()),
        ] {
            assert_eq!(
                TestExtension::Update { strict }.memory_semantics(),
                Ok(KernelExtensionMemorySemantics::Asynchronous { completion_output_index: 0, protocol }),
            );
            assert_eq!(
                TestExtension::Commit { strict }.memory_semantics(),
                Ok(KernelExtensionMemorySemantics::Commit { completion_input_index: 0, protocol }),
            );
            assert_eq!(
                TestExtension::Wait { strict }.memory_semantics(),
                Ok(KernelExtensionMemorySemantics::Wait { completion_input_index: 0, protocol }),
            );
        }
        assert_eq!(
            TestExtension::Release.memory_semantics(),
            Ok(KernelExtensionMemorySemantics::Release { input_index: 0 })
        );
    }

    #[test]
    fn test_kernel_extension_replay_cost() {
        assert_eq!(DefaultExtension.replay_cost(), None);
        assert_eq!(TestExtension::Synchronous.replay_cost(), None);
        assert_eq!(TestExtension::Rebinding.replay_cost(), Some(2));
    }

    #[test]
    fn test_no_kernel_extension() {
        /// Asserts at compile time that an extension family implements every required trait of a portable kernel.
        fn assert_kernel_extension_contracts<
            E: Copy + Clone + std::fmt::Debug + Display + PartialEq + Eq + Hash + KernelExtension,
        >() {
        }

        /// Asserts at compile time that an operation family implements [`InterpretableOperation`] in `C`.
        fn assert_interpretable<C: Domain<Type = ArrayIrType>, O: InterpretableOperation<C>>() {}

        assert_eq!(size_of::<NoKernelExtension>(), 0);
        assert_kernel_extension_contracts::<NoKernelExtension>();
        assert_interpretable::<EagerContext<ArrayIrValue<Array>, KernelOperation>, NoKernelExtension>();
        assert_eq!(Option::<NoKernelExtension>::None, None);
    }

    #[test]
    fn test_kernel_operation() {
        /// Asserts at compile time that a value type implements the full [`ArrayIrOperations`] capability bundle.
        fn assert_array_ir_operations<V: ArrayIrOperations>() {}

        assert_array_ir_operations::<KernelTracer>();
        let operation: KernelOperation = KernelOperation::from(ArrayOperation::Add(AddOperation::new()));
        assert_eq!(operation.name(), ADD_OPERATION_NAME);
        assert_eq!(operation.to_string(), "add");
        assert_eq!(operation.region_slots(), &[]);
    }

    #[test]
    fn test_kernel_operation_with_extension() {
        let portable = KernelOperation::<NoKernelExtension>::from(ArrayOperation::Add(AddOperation::new()));
        assert_eq!(
            portable.with_extension::<TestExtension>(),
            KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::Add(AddOperation::new()))),
        );

        let tile_store = KernelOperation::<NoKernelExtension>::from(
            TileStoreOperation::new(vec![2], BoundaryPolicy::Masked).unwrap(),
        );
        assert_eq!(
            tile_store.with_extension::<TestExtension>(),
            KernelOperation::TileStore(TileStoreOperation::new(vec![2], BoundaryPolicy::Masked).unwrap()),
        );

        let wait = KernelOperation::<NoKernelExtension>::from(WaitOperation::new());
        assert_eq!(wait.with_extension::<TestExtension>(), KernelOperation::Wait(WaitOperation::new()));

        let window_mask = KernelOperation::<NoKernelExtension>::from(WindowMaskOperation::new());
        assert_eq!(
            window_mask.with_extension::<TestExtension>(),
            KernelOperation::WindowMask(WindowMaskOperation::new()),
        );
    }

    #[test]
    fn test_kernel_operation_map_extension() {
        let portable = KernelOperation::<NoKernelExtension>::from(ArrayOperation::Add(AddOperation::new()));
        assert_eq!(
            portable.map_extension::<TestExtension>(|extension| match extension {}),
            Ok(KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::Add(AddOperation::new())))),
        );
        let tile_store = KernelOperation::<NoKernelExtension>::from(
            TileStoreOperation::new(vec![2], BoundaryPolicy::Masked).unwrap(),
        );
        assert_eq!(
            tile_store.map_extension::<TestExtension>(|extension| match extension {}),
            Ok(KernelOperation::TileStore(TileStoreOperation::new(vec![2], BoundaryPolicy::Masked).unwrap())),
        );
        let atomic_add = KernelOperation::<NoKernelExtension>::from(MaskedAtomicAddUpdateOperation::new());
        assert_eq!(
            atomic_add.map_extension::<TestExtension>(|extension| match extension {}),
            Ok(KernelOperation::MaskedAtomicAddUpdate(MaskedAtomicAddUpdateOperation::new())),
        );
        let extension = KernelOperation::Extension(TestExtension::Synchronous);
        assert_eq!(extension.clone().map_extension(Ok), Ok(KernelOperation::Extension(TestExtension::Synchronous)));
        assert_eq!(
            extension.map_extension::<NoKernelExtension>(|_| {
                Err(ProgramError::UnsupportedOperation {
                    message: "destination rejects this extension family".to_owned(),
                })
            }),
            Err(ProgramError::UnsupportedOperation { message: "destination rejects this extension family".to_owned() }),
        );
    }

    #[test]
    fn test_kernel_operation_identity_forwarding() {
        /// Extension operation that defines one dimension variable identity.
        #[derive(Clone)]
        struct IdentityDefiningOperation {
            /// Dimension variable defined by this operation.
            identity: DimensionVariable,
        }

        impl Operation for IdentityDefiningOperation {
            type Type = ArrayIrType;

            fn name(&self) -> &'static str {
                "identity_defining"
            }

            fn defined_type_identities(&self) -> Cow<'_, [DimensionVariable]> {
                Cow::Borrowed(std::slice::from_ref(&self.identity))
            }

            fn infer_output_types(
                &self,
                input_types: &[ArrayIrType],
                region_interfaces: &[RegionInterface<ArrayIrType>],
            ) -> Result<Vec<ArrayIrType>, TypeError> {
                let _ = (input_types, region_interfaces);
                Ok(Vec::new())
            }
        }

        let rows = DimensionVariable::new("rows", DimensionBounds::non_negative(Some(4)).unwrap());
        let extension = KernelOperation::Extension(IdentityDefiningOperation { identity: rows.clone() });
        assert_eq!(extension.defined_type_identities().as_ref(), std::slice::from_ref(&rows));
        let portable = KernelOperation::<IdentityDefiningOperation>::from(ArrayOperation::Add(AddOperation::new()));
        assert!(portable.defined_type_identities().is_empty());
    }

    #[test]
    fn test_kernel_operation_type_inference() {
        let operation = KernelOperation::<NoKernelExtension>::from(ArrayOperation::Add(AddOperation::new()));
        let r#type = ArrayIrType::Array(ArrayType::new_static(DataType::F32, [2]));
        assert_eq!(operation.infer_output_types(&[r#type.clone(), r#type.clone()], &[]), Ok(vec![r#type]));
    }

    #[test]
    fn test_kernel_operation_condition_region_interfaces() {
        // Type inference and the validation of region interfaces dispatch through the kernel wrapper exactly like
        // through the bare `condition` operation that it wraps.
        let bare = ConditionOperation::<ArrayIrType>::new();
        let operation =
            KernelOperation::<NoKernelExtension>::Portable(ArrayIrOperation::Condition(ConditionOperation::new()));
        let extent = DimensionVariable::new("extent", DimensionBounds::positive(Some(8)).unwrap());
        let dynamic_type =
            ArrayIrType::Array(ArrayType::new(DataType::F64, Shape::new(vec![Dimension::Dynamic(extent)])));
        let predicate_type = ArrayIrType::Array(ArrayType::scalar(DataType::Boolean));
        let three_type = ArrayIrType::Array(ArrayType::new_static(DataType::F64, [3]));
        let four_type = ArrayIrType::Array(ArrayType::new_static(DataType::F64, [4]));

        // The identity and constant branches declare different outputs, `f64[extent]` and `f64[3]`, which agree once an
        // `f64[3]` input refines `f64[extent]`.
        let mut builder = ProgramBuilder::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
        let input = builder.add_input(dynamic_type.clone());
        let identity_branch = builder
            .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(
                vec![input],
                vec![Placeholder],
                vec![Placeholder],
            )
            .unwrap();
        let mut builder = ProgramBuilder::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
        builder.add_input(dynamic_type);
        let output = builder.add_constant(ArrayIrValue::Array(Array::vector(vec![2.0f64; 3]).unwrap()));
        let constant_branch = builder
            .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(
                vec![output],
                vec![Placeholder],
                vec![Placeholder],
            )
            .unwrap();
        let interfaces = [identity_branch.interface().clone(), constant_branch.interface().clone()];
        let refined_input_types = [predicate_type.clone(), three_type.clone()];
        let mismatched_input_types = [predicate_type, four_type];
        let mismatch = TypeError::invalid(format!(
            "`{CONDITION_OPERATION_NAME}` branch output type signature mismatch: expected [f64[4]] but got [f64[3]]",
        ));
        assert_eq!(operation.infer_output_types(&refined_input_types, &interfaces), Ok(vec![three_type.clone()]));
        assert_eq!(bare.infer_output_types(&refined_input_types, &interfaces), Ok(vec![three_type.clone()]));
        assert_eq!(operation.infer_output_types(&mismatched_input_types, &interfaces), Err(mismatch.clone()));
        assert_eq!(bare.infer_output_types(&mismatched_input_types, &interfaces), Err(mismatch));
        assert_eq!(operation.validate_region_interfaces(&interfaces), Ok(()));
        assert_eq!(bare.validate_region_interfaces(&interfaces), Ok(()));

        // Branches must declare the same input types, even when refinement by the actual inputs would make them agree.
        let mut builder = ProgramBuilder::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
        let input = builder.add_input(three_type);
        let static_identity_branch = builder
            .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(
                vec![input],
                vec![Placeholder],
                vec![Placeholder],
            )
            .unwrap();
        let interfaces = [identity_branch.interface().clone(), static_identity_branch.interface().clone()];
        let expected = Err(ProgramError::Type(TypeError::invalid(format!(
            "`{CONDITION_OPERATION_NAME}` branch input type signature mismatch: expected [f64[extent]] but got \
             [f64[3]]",
        ))));
        assert_eq!(operation.validate_region_interfaces(&interfaces), expected);
        assert_eq!(bare.validate_region_interfaces(&interfaces), expected);
    }

    #[test]
    fn test_kernel_operation_fold() {
        // A kernel body must fold exactly like the portable family that it wraps, so that the same source stages the
        // same instructions in both families.
        let rows = DimensionType::new("rows", DimensionBounds::non_negative(Some(8)).unwrap());
        let one = DimensionType::new("one", DimensionBounds::new(1, Some(2)).unwrap());
        let multiplication = ArrayIrOperation::<Array>::from(DimensionMulOperation::new(&rows, &one).unwrap());
        let operation = KernelOperation::<NoKernelExtension>::Portable(multiplication.clone());
        let input_types = [ArrayIrType::Dimension(rows), ArrayIrType::Dimension(one)];
        assert_eq!(multiplication.fold(&input_types, &[]), Ok(Some(vec![OperationFoldOutput::Input(0)])));
        assert_eq!(operation.fold(&input_types, &[]), Ok(Some(vec![OperationFoldOutput::Input(0)])));

        // Operations without a fold rule keep reporting that they do not fold.
        let addition = KernelOperation::<NoKernelExtension>::from(ArrayOperation::Add(AddOperation::new()));
        let r#type = ArrayIrType::Array(ArrayType::new_static(DataType::F32, [2]));
        assert_eq!(addition.fold(&[r#type.clone(), r#type], &[]), Ok(None));
    }

    #[test]
    fn test_kernel_operation_region_data_flow() {
        let opaque = KernelOperation::<NoKernelExtension>::from(ArrayOperation::Add(AddOperation::new()));
        let ordinary = KernelOperation::<NoKernelExtension>::from(ArrayOperation::Condition(ConditionOperation::new()));
        assert!(matches!(opaque.region_data_flow(), RegionDataFlow::Opaque));
        assert!(matches!(ordinary.region_data_flow(), RegionDataFlow::Provenance));

        // Kernel dispatch forwards the custom region data flow of a portable or extension payload itself.
        let recurrent = ArrayIrOperation::<Array>::from(ArrayOperation::Scan(ScanOperation::new(2, 3usize)));
        let portable = KernelOperation::<ArrayIrOperation<Array>>::Portable(recurrent.clone());
        let KernelOperation::Portable(payload) = &portable else { unreachable!() };
        assert!(matches!(
            (portable.region_data_flow(), payload.region_data_flow()),
            (RegionDataFlow::Custom(forwarded), RegionDataFlow::Custom(expected)) if std::ptr::eq(forwarded, expected),
        ));
        let extension = KernelOperation::<ArrayIrOperation<Array>>::Extension(recurrent);
        let KernelOperation::Extension(payload) = &extension else { unreachable!() };
        assert!(matches!(
            (extension.region_data_flow(), payload.region_data_flow()),
            (RegionDataFlow::Custom(forwarded), RegionDataFlow::Custom(expected)) if std::ptr::eq(forwarded, expected),
        ));
    }

    #[test]
    fn test_kernel_operation_defers_reference_discharge() {
        /// Extension operation that defers reference discharge of its attached regions.
        #[derive(Clone)]
        struct DeferringOperation;

        impl Operation for DeferringOperation {
            type Type = ArrayIrType;

            fn name(&self) -> &'static str {
                "deferring"
            }

            fn infer_output_types(
                &self,
                input_types: &[ArrayIrType],
                region_interfaces: &[RegionInterface<ArrayIrType>],
            ) -> Result<Vec<ArrayIrType>, TypeError> {
                let _ = (input_types, region_interfaces);
                Ok(Vec::new())
            }

            fn defers_reference_discharge(&self) -> bool {
                true
            }
        }

        assert!(KernelOperation::Extension(DeferringOperation).defers_reference_discharge());
        let portable = KernelOperation::<DeferringOperation>::from(ArrayOperation::Add(AddOperation::new()));
        assert!(!portable.defers_reference_discharge());
    }

    #[test]
    fn test_kernel_operation_base_input_count() {
        let add = KernelOperation::<NoKernelExtension>::from(ArrayOperation::Add(AddOperation::new()));
        let read = KernelOperation::<NoKernelExtension>::from(ReferenceReadOperation::new());
        let tile_store = KernelOperation::<NoKernelExtension>::from(
            TileStoreOperation::new(vec![2], BoundaryPolicy::Masked).unwrap(),
        );
        let atomic_add = KernelOperation::<NoKernelExtension>::from(MaskedAtomicAddUpdateOperation::new());
        let copy_into =
            KernelOperation::Extension(TestExtension::CopyInto { source_first: true, transforms: [vec![], vec![]] });
        let synchronous = KernelOperation::Extension(TestExtension::Synchronous);

        assert_eq!(add.base_input_count(), 0);
        assert_eq!(read.base_input_count(), 1);
        assert_eq!(tile_store.base_input_count(), 3);
        assert_eq!(atomic_add.base_input_count(), 3);
        assert_eq!(copy_into.base_input_count(), 2);
        assert_eq!(synchronous.base_input_count(), 0);
    }

    #[test]
    fn test_kernel_operation_reference_access_descriptor() {
        let transform = ArrayReferenceTransform::Index { axis: 0, index: ArrayReferenceTransformIndex::Static(1) };
        let canonical =
            ArrayIrOperation::<Array>::from(ReferenceReadOperation::new().with_transforms(vec![transform.clone()]));
        let operation: KernelOperation = KernelOperation::from(canonical.clone());
        assert_eq!(operation.reference_access_descriptor(0).unwrap().transforms(), std::slice::from_ref(&transform));
        assert_eq!(operation.reference_access_descriptor(0).unwrap().bindings(), 1..1);
        assert!(operation.reference_access_descriptor(1).is_none());
        assert_eq!(operation.effects(), canonical.effects());
        let source = ArrayIrType::Reference(ReferenceType::new(ArrayType::new_static(DataType::F32, [2])));
        let target = ArrayIrType::Array(ArrayType::scalar(DataType::F32));
        assert_eq!(operation.infer_output_types(&[source], &[]), Ok(vec![target]));

        let tile_store = KernelOperation::<NoKernelExtension>::from(
            TileStoreOperation::new(vec![2], BoundaryPolicy::Masked)
                .unwrap()
                .with_transforms(vec![transform.clone()]),
        );
        assert_eq!(tile_store.reference_access_descriptor(0).unwrap().transforms(), std::slice::from_ref(&transform));
        assert_eq!(tile_store.reference_access_descriptor(0).unwrap().bindings(), 3..3);
        assert!(tile_store.reference_access_descriptor(1).is_none());

        let atomic_add = KernelOperation::<NoKernelExtension>::from(
            MaskedAtomicAddUpdateOperation::new().with_transforms(vec![transform.clone()]),
        );
        assert_eq!(atomic_add.reference_access_descriptor(0).unwrap().transforms(), &[transform]);
        assert_eq!(atomic_add.reference_access_descriptor(0).unwrap().bindings(), 3..3);
        assert!(atomic_add.reference_access_descriptor(1).is_none());
    }

    #[test]
    fn test_kernel_operation_with_reference_access_transforms() {
        let transform = ArrayReferenceTransform::Index { axis: 0, index: ArrayReferenceTransformIndex::Static(1) };
        let read = KernelOperation::<NoKernelExtension>::from(ReferenceReadOperation::new());
        assert_eq!(
            read.with_reference_access_transforms(0, vec![transform.clone()]),
            Ok(KernelOperation::Portable(ArrayIrOperation::ReferenceRead(
                ReferenceReadOperation::new().with_transforms(vec![transform.clone()]),
            ))),
        );

        let tile_store = KernelOperation::<NoKernelExtension>::from(
            TileStoreOperation::new(vec![2], BoundaryPolicy::Masked)
                .unwrap()
                .with_transforms(vec![transform.clone()]),
        );
        assert_eq!(
            tile_store.with_reference_access_transforms(0, vec![]),
            Ok(KernelOperation::TileStore(TileStoreOperation::new(vec![2], BoundaryPolicy::Masked).unwrap())),
        );

        let atomic_add = KernelOperation::<NoKernelExtension>::from(
            MaskedAtomicAddUpdateOperation::new().with_transforms(vec![transform.clone()]),
        );
        assert_eq!(
            atomic_add.with_reference_access_transforms(0, vec![]),
            Ok(KernelOperation::MaskedAtomicAddUpdate(MaskedAtomicAddUpdateOperation::new())),
        );

        let copy_into =
            KernelOperation::Extension(TestExtension::CopyInto { source_first: true, transforms: [vec![], vec![]] });
        assert_eq!(
            copy_into.with_reference_access_transforms(1, vec![transform.clone()]),
            Ok(KernelOperation::Extension(TestExtension::CopyInto {
                source_first: true,
                transforms: [vec![], vec![transform]],
            })),
        );
        assert_eq!(
            KernelOperation::Extension(TestExtension::Rebinding).with_reference_access_transforms(0, vec![]),
            Err(ProgramError::UnsupportedOperation { message: "test extension has no reference accesses".to_owned() }),
        );
    }

    #[test]
    fn test_kernel_operation_interpretation() {
        let r#type = ArrayIrType::Array(ArrayType::new_static(DataType::F32, [2]));
        let (output_types, program) = TracingContext::<ArrayIrValue<Array>, KernelOperation>::trace(
            |inputs: Vec<_>| {
                inputs[0].context().bind(
                    ArrayIrOperation::from(ArrayOperation::Add(AddOperation::new())),
                    Vec::new(),
                    &inputs,
                )
            },
            vec![r#type.clone(), r#type.clone()],
        )
        .unwrap();
        let (canonical_output_types, canonical_program) =
            TracingContext::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::trace(
                |inputs: Vec<_>| {
                    inputs[0].context().bind(
                        ArrayIrOperation::from(ArrayOperation::Add(AddOperation::new())),
                        Vec::new(),
                        &inputs,
                    )
                },
                vec![r#type.clone(), r#type.clone()],
            )
            .unwrap();
        assert_eq!(output_types, vec![r#type]);
        assert_eq!(output_types, canonical_output_types);
        assert_eq!(program.to_string(), canonical_program.to_string());
        assert_eq!(
            program.interpret(vec![
                ArrayIrValue::Array(Array::vector(vec![1.0f32, 2.0]).unwrap()),
                ArrayIrValue::Array(Array::vector(vec![3.0f32, 5.0]).unwrap()),
            ]),
            Ok(vec![ArrayIrValue::Array(Array::vector(vec![4.0f32, 7.0]).unwrap())]),
        );
    }

    #[test]
    fn test_kernel_operation_interpretation_condition() {
        // `condition` serves the kernel operation family that the `#[kernel]` macro lowers Rust `if` statements to,
        // tracing each branch function exactly once and selecting its result at runtime.
        let true_calls = Cell::new(0);
        let false_calls = Cell::new(0);
        let (_, program) = TracingContext::<ArrayIrValue<Array>, KernelOperation>::trace(
            |inputs: Vec<Tracer<_>>| {
                inputs[0].condition(
                    |inputs| {
                        true_calls.set(true_calls.get() + 1);
                        inputs[0].context().bind(
                            ArrayIrOperation::<Array>::from(ArrayOperation::Add(AddOperation::new())),
                            Vec::new(),
                            &[inputs[0].clone(), inputs[0].clone()],
                        )
                    },
                    |inputs| {
                        false_calls.set(false_calls.get() + 1);
                        inputs[0].context().bind(
                            ArrayIrOperation::<Array>::from(ArrayOperation::Neg(NegOperation::new())),
                            Vec::new(),
                            &inputs,
                        )
                    },
                    vec![inputs[1].clone()],
                )
            },
            vec![
                ArrayIrType::Array(ArrayType::scalar(DataType::Boolean)),
                ArrayIrType::Array(ArrayType::scalar(DataType::I64)),
            ],
        )
        .unwrap();
        assert_eq!((true_calls.get(), false_calls.get()), (1, 1));
        assert_eq!(
            program.to_string(),
            indoc! {"
                lambda %0:bool[], %1:i64[] .
                let %2:i64[] = condition %0 %1 [
                    true={
                        lambda %0:i64[] .
                        let %1:i64[] = add %0 %0
                        in (%1)
                    },
                    false={
                        lambda %0:i64[] .
                        let %1:i64[] = neg %0
                        in (%1)
                    },
                ]
                in (%2)"},
        );
        for (predicate, expected) in [(true, 6i64), (false, -3i64)] {
            assert_eq!(
                program.interpret(vec![
                    ArrayIrValue::Array(Array::scalar(predicate).unwrap()),
                    ArrayIrValue::Array(Array::scalar(3i64).unwrap()),
                ]),
                Ok(vec![ArrayIrValue::Array(Array::scalar(expected).unwrap())]),
            );
        }
    }

    #[test]
    fn test_kernel_operation_interpretation_extension_rejection() {
        /// An adapter operation whose required input is deliberately absent.
        #[derive(Clone, Debug)]
        struct UnavailableExtension;

        impl Operation for UnavailableExtension {
            type Type = ArrayIrType;

            fn name(&self) -> &'static str {
                "unavailable_extension"
            }

            fn infer_output_types(
                &self,
                input_types: &[ArrayIrType],
                region_interfaces: &[RegionInterface<ArrayIrType>],
            ) -> Result<Vec<ArrayIrType>, TypeError> {
                let _ = (input_types, region_interfaces);
                Err(TypeError::invalid("extension requires a reference input"))
            }
        }

        impl ReferenceAccessOperation for UnavailableExtension {
            type Transform = ArrayReferenceTransform;

            fn base_input_count(&self) -> usize {
                0
            }

            fn reference_access_descriptor(
                &self,
                input_index: usize,
            ) -> Option<ReferenceAccessDescriptor<'_, ArrayReferenceTransform>> {
                let _ = input_index;
                None
            }

            fn with_reference_access_transforms(
                &self,
                input_index: usize,
                transforms: Vec<ArrayReferenceTransform>,
            ) -> Result<Self, ProgramError> {
                let _ = (input_index, transforms);
                Err(ProgramError::UnsupportedOperation { message: "extension has no reference accesses".to_owned() })
            }
        }

        impl<C: Domain<Type = ArrayIrType>> InterpretableOperation<C> for UnavailableExtension {
            fn interpret<D: InterpretationDriver<C>>(
                &self,
                context: &C,
                driver: &D,
                inputs: &[C::Value],
            ) -> Result<Vec<C::Value>, ProgramError> {
                let _ = (context, driver, inputs);
                Err(ProgramError::MalformedProgram("extension has no registered interpreter".to_owned()))
            }
        }

        impl KernelExtension for UnavailableExtension {}

        let operation = KernelOperation::Extension(UnavailableExtension);
        assert_eq!(operation.to_string(), "unavailable_extension");
        assert_eq!(
            operation.infer_output_types(&[], &[]),
            Err(TypeError::invalid("extension requires a reference input")),
        );
        assert_eq!(
            operation.interpret(&EagerContext::<ArrayIrValue<Array>, KernelOperation>::new(), &EmptyRegionDriver, &[]),
            Err(ProgramError::MalformedProgram("extension has no registered interpreter".to_owned())),
        );
        assert_eq!(
            operation.projected_payload::<ReferenceSwapOperation<ArrayType, ArrayIrType, ArrayReferenceTransform>>(),
            None,
        );
    }

    #[test]
    fn test_kernel_operation_projected_payload() {
        // Payloads that this crate owns are exposed directly, portable payloads through the array IR family, and
        // extension payloads not at all.
        let wait = KernelOperation::<NoKernelExtension>::from(WaitOperation);
        let add = KernelOperation::<NoKernelExtension>::from(ArrayOperation::Add(AddOperation::new()));
        let extension =
            KernelOperation::Extension(ArrayIrOperation::<Array>::from(ArrayOperation::Add(AddOperation::new())));
        assert_eq!(wait.projected_payload::<WaitOperation>(), Some(&WaitOperation));
        assert_eq!(wait.projected_payload::<AddOperation<ArrayType>>(), None);
        assert_eq!(add.projected_payload::<AddOperation<ArrayType>>(), Some(&AddOperation::new()));
        assert_eq!(add.projected_payload::<WaitOperation>(), None);
        assert_eq!(extension.projected_payload::<AddOperation<ArrayType>>(), None);
    }

    #[test]
    fn test_kernel_operation_from_payload() {
        // Payloads that this crate owns construct their own variants and portable payloads construct through the array
        // IR family, while payloads that no variant holds are returned unchanged.
        let wait = KernelOperation::<NoKernelExtension>::from_payload(ErasedOperation::new(WaitOperation));
        assert_eq!(wait.ok(), Some(KernelOperation::Wait(WaitOperation)));
        let add = ErasedOperation::new(AddOperation::<ArrayType>::new());
        let add = KernelOperation::<NoKernelExtension>::from_payload(add);
        assert_eq!(
            add.ok(),
            Some(KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::Add(AddOperation::new())))),
        );
        let payload = ErasedOperation::new(TagOperation::<ArrayIrType>::new("unsupported"));
        assert!(matches!(
            KernelOperation::<NoKernelExtension>::from_payload(payload),
            Err(payload) if payload.type_name() == std::any::type_name::<TagOperation<ArrayIrType>>(),
        ));
    }

    #[test]
    fn test_kernel_operation_guard_provider() {
        let extent = DimensionVariable::new("n", DimensionBounds::positive(Some(8)).unwrap());
        let declared = ArrayIrType::Array(ArrayType::new(DataType::F32, Shape::new(vec![Dimension::Dynamic(extent)])));
        let actual = ArrayIrType::Array(ArrayType::new_static(DataType::F32, [4]));
        let guard = GuardOperation::new("entry", vec![declared]);
        assert_eq!(
            <KernelOperation as OperationProvider<ArrayIrType, GuardOperation<ArrayIrType>>>::provide(
                guard.clone(),
                &[&actual],
            ),
            Ok(KernelOperation::Portable(ArrayIrOperation::Guard(guard.clone()))),
        );
        assert!(matches!(
            <KernelOperation as OperationProvider<ArrayIrType, GuardOperation<ArrayIrType>>>::provide(guard, &[]),
            Err(ProgramError::InvalidInputCount { expected: 1, actual: 0, .. }),
        ));
    }

    #[test]
    fn test_kernel_operation_discharge_references() {
        let scalar = ArrayType::scalar(DataType::F32);
        let call = mapped_call(
            Grid::new(vec![]).unwrap(),
            vec![
                (scalar.clone(), KernelParameterAccess::ReadOnly, ParameterWindow::WholeArray),
                (scalar.clone(), KernelParameterAccess::WriteOnly, ParameterWindow::WholeArray),
            ],
            vec![],
        )
        .unwrap();
        let definition: KernelDefinition = KernelDefinition::trace(call, |(references, _)| {
            let value = references[0].read()?;
            references[1].write(&value)
        })
        .unwrap();
        let outer = TracingContext::<ArrayIrValue<Array>, KernelOperation>::new();
        let discharge_context = ReferenceDischargeContext::<_, ArrayReferenceDischarge>::new(outer.clone());

        // Non-call kernel operations inside a kernel body require owner reference discharge rather than outer program
        // discharge.
        let portable = KernelOperation::<NoKernelExtension>::from(ArrayOperation::Add(AddOperation::new()));
        assert_eq!(
            portable.discharge_references(&discharge_context, &EmptyRegionDriver, &[]),
            Err(ProgramError::MalformedProgram(format!(
                "kernel operation `{ADD_OPERATION_NAME}` requires owner reference discharge",
            ))),
        );
        let scratch = KernelOperation::<NoKernelExtension>::from(ScratchOperation::new(scalar.clone(), 16).unwrap());
        assert_eq!(
            scratch.discharge_references(&discharge_context, &EmptyRegionDriver, &[]),
            Err(ProgramError::MalformedProgram(format!(
                "kernel operation `{SCRATCH_OPERATION_NAME}` requires owner reference discharge",
            ))),
        );
        let tile_load = KernelOperation::<NoKernelExtension>::from(
            TileLoadOperation::new(vec![2], BoundaryPolicy::Masked).unwrap(),
        );
        assert_eq!(
            tile_load.discharge_references(&discharge_context, &EmptyRegionDriver, &[]),
            Err(ProgramError::MalformedProgram(format!(
                "kernel operation `{TILE_LOAD_OPERATION_NAME}` requires owner reference discharge",
            ))),
        );
        let wait = KernelOperation::<NoKernelExtension>::from(WaitOperation);
        assert_eq!(
            wait.discharge_references(&discharge_context, &EmptyRegionDriver, &[]),
            Err(ProgramError::MalformedProgram(format!(
                "kernel operation `{WAIT_OPERATION_NAME}` requires owner reference discharge",
            ))),
        );

        // A kernel call validates its attached region count and rejects outer reference inputs.
        let call_operation = KernelOperation::<NoKernelExtension>::Call(definition.operation().clone());
        assert_eq!(
            call_operation.discharge_references(&discharge_context, &EmptyRegionDriver, &[]),
            Err(ProgramError::MalformedProgram(format!(
                "operation `{KERNEL_CALL_OPERATION_NAME}` declares 1 region slots but 0 regions were attached",
            ))),
        );
        let body = [Arc::new(definition.body().clone())];
        let attached = AttachedRegions::Callees(&body);
        let driver = RecursiveReferenceDischargeDriver::new(&attached, None);
        let reference = discharge_context
            .bind_discharged(ReferenceType::new(scalar.clone()), outer.input(scalar.clone().into()))
            .unwrap();
        let expected_reference_error = format!(
            "reference discharge expected a value input 0 of `{KERNEL_CALL_OPERATION_NAME}` but received {reference}",
        );
        assert_eq!(
            call_operation.discharge_references(
                &discharge_context,
                &driver,
                &[ReferenceDischargeValue::from(reference)],
            ),
            Err(ProgramError::MalformedProgram(expected_reference_error)),
        );

        // Pure outer value inputs pass through `discharge_references` while keeping the attached body's local
        // references intact.
        let outer = TracingContext::<ArrayIrValue<Array>, KernelOperation>::new();
        let discharge_context = ReferenceDischargeContext::<_, ArrayReferenceDischarge>::new(outer.clone());
        let input = outer.input(scalar.into());
        let outputs = call_operation
            .discharge_references(&discharge_context, &driver, &[ReferenceDischargeValue::Value(input)])
            .unwrap();
        assert_eq!(outputs.len(), 1);
        let output = outputs[0].try_as_value("discharged kernel output").unwrap();
        let output_atom = output.atom_id().unwrap();
        let discharged_program = outer
            .builder()
            .borrow()
            .clone()
            .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(
                vec![output_atom],
                vec![Placeholder],
                vec![Placeholder],
            )
            .unwrap();
        assert_eq!(
            discharged_program.to_string(),
            indoc! {"
                lambda %0:f32[] .
                let %1:f32[] = kernel_call [
                    grid=[],
                    parameter_0=read-only f32[] [] InBounds,
                    mapping_0={
                        lambda  .
                        in ()
                    },
                    parameter_1=write-only f32[] [] InBounds,
                    mapping_1={
                        lambda  .
                        in ()
                    },
                ] %0 [
                    body={
                        lambda %0:ref<f32[]>, %1:ref<f32[]> .
                        let %2:f32[] = reference_read %0
                            () = reference_write %1 %2
                        in ()
                    },
                ]
                in (%1)"},
        );
    }

    #[test]
    fn test_kernel_operation_discharge_references_enclosing_family() {
        /// Minimal enclosing operation family wrapping only [`KernelOperation`] without portable reference,
        /// accumulation, projection, or `shard_map` support.
        #[derive(Clone, Debug, PartialEq, Operation)]
        #[ryft(crate = "ryft_core", type(ArrayIrType), constant(ArrayIrValue<Array>), dispatch(discharge))]
        enum CallOnlyOperation {
            /// Embedded kernel operation.
            Kernel(KernelOperation),
        }

        /// Minimal reference discharge policy without accumulation or array projection requirements.
        struct MinimalDischargePolicy;

        impl<C: Context<Type = ArrayIrType>> ReferenceDischargePolicy<C> for MinimalDischargePolicy {
            type Referent = ArrayType;
            type Transform = NoReferenceTransform<ArrayType, ArrayIrType>;
            type Alias = ();

            fn storage_alias(referent: &ArrayType) {
                let _ = referent;
            }

            fn read(context: &C, current: &C::Value, alias: &()) -> Result<C::Value, ProgramError> {
                let _ = (context, alias);
                Ok(current.clone())
            }

            fn write(
                context: &C,
                current: &C::Value,
                replacement: C::Value,
                alias: &(),
            ) -> Result<C::Value, ProgramError> {
                let _ = (context, current, alias);
                Ok(replacement)
            }
        }

        let scalar = ArrayType::scalar(DataType::F32);
        let call = mapped_call(
            Grid::new(vec![]).unwrap(),
            vec![
                (scalar.clone(), KernelParameterAccess::ReadOnly, ParameterWindow::WholeArray),
                (scalar.clone(), KernelParameterAccess::WriteOnly, ParameterWindow::WholeArray),
            ],
            vec![],
        )
        .unwrap();
        let definition: KernelDefinition = KernelDefinition::trace(call, |(references, _)| {
            let value = references[0].read()?;
            references[1].write(&value)
        })
        .unwrap();
        let body = [Arc::new(
            definition
                .body()
                .map_operations(|operation| Ok(CallOnlyOperation::Kernel(operation.clone())))
                .unwrap(),
        )];
        let attached = AttachedRegions::Callees(&body);
        let driver = RecursiveReferenceDischargeDriver::new(&attached, None);
        let call_operation = KernelOperation::<NoKernelExtension>::Call(definition.operation().clone());

        let (output_types, program) = TracingContext::<ArrayIrValue<Array>, CallOnlyOperation>::trace(
            |inputs: Vec<_>| {
                let discharge =
                    ReferenceDischargeContext::<_, MinimalDischargePolicy>::new(inputs[0].context().clone());
                let outputs = call_operation.discharge_references(
                    &discharge,
                    &driver,
                    &[ReferenceDischargeValue::Value(inputs[0].clone())],
                )?;
                Ok(vec![outputs[0].clone().try_as_value("discharged kernel call output")?.clone()])
            },
            vec![ArrayIrType::Array(scalar.clone())],
        )
        .unwrap();
        assert_eq!(output_types, vec![ArrayIrType::Array(scalar)]);
        assert_eq!(
            program.to_string(),
            indoc! {"
                lambda %0:f32[] .
                let %1:f32[] = kernel_call [
                    grid=[],
                    parameter_0=read-only f32[] [] InBounds,
                    mapping_0={
                        lambda  .
                        in ()
                    },
                    parameter_1=write-only f32[] [] InBounds,
                    mapping_1={
                        lambda  .
                        in ()
                    },
                ] %0 [
                    body={
                        lambda %0:ref<f32[]>, %1:ref<f32[]> .
                        let %2:f32[] = reference_read %0
                            () = reference_write %1 %2
                        in ()
                    },
                ]
                in (%1)"},
        );
    }

    #[test]
    fn test_kernel_operation_partial_evaluation() {
        let mut mapping = ProgramBuilder::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
        mapping.add_input(DimensionType::new("offset", DimensionBounds::non_negative(Some(4)).unwrap()).into());
        let call = KernelCallOperation::new_with_prefetch(
            Grid::new(vec![]).unwrap(),
            vec![
                KernelParameter::new(
                    ArrayType::scalar(DataType::I32),
                    KernelParameterAccess::WriteOnly,
                    BlockMapping::new(
                        mapping.build(vec![], vec![Placeholder], vec![]).unwrap(),
                        vec![],
                        BoundaryPolicy::InBounds,
                    )
                    .unwrap(),
                )
                .unwrap(),
            ],
            vec![ArrayType::scalar(DataType::I32)],
        )
        .unwrap();
        let definition: KernelDefinition =
            KernelDefinition::trace_with_prefetch(call, |(references, _, values)| references[0].write(&values[0]))
                .unwrap();
        let mut builder = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
        let input = builder.add_input(ArrayType::scalar(DataType::I32).into());
        let region = builder.import_region(definition.body().entry_region_ref());
        let outputs = builder
            .add_instruction(KernelOperation::Call(definition.operation().clone()), vec![region], vec![input], None)
            .unwrap()
            .to_vec();
        let program = builder
            .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(outputs, vec![Placeholder], vec![Placeholder])
            .unwrap();
        let value = ArrayIrValue::Array(Array::scalar(2i32).unwrap());
        let evaluation = program.partially_evaluate(&[PartialValue::Known(value.clone())]).unwrap();
        assert_eq!(evaluation.outputs(), &[PartialEvaluationOutput::Unknown(0)]);
        assert_eq!(
            evaluation.program().to_string(),
            indoc! {"
                lambda  .
                let %0:i32[] = kernel_call [
                    grid=[],
                    parameter_0=write-only i32[] [] InBounds,
                    mapping_0={
                        lambda  .
                        in ()
                    },
                ] [
                    body={
                        lambda %0:ref<i32[]> .
                        let %1:i32[] = const 2
                            () = reference_write %0 %1
                        in ()
                    },
                ]
                in (%0)"},
        );
        assert_eq!(evaluation.interpret(&EagerContext::new(), &[]).unwrap(), vec![value]);
        let unknown = program
            .partially_evaluate(&[PartialValue::Unknown(ArrayType::scalar(DataType::I32).into())])
            .unwrap();
        assert_eq!(
            unknown.program().to_string(),
            indoc! {"
                lambda %0:i32[] .
                let %1:i32[] = kernel_call [
                    grid=[],
                    prefetch_0=i32[],
                    identities=[0],
                    identity_0_bounds=[0, 4),
                    parameter_0=write-only i32[] [] InBounds,
                    mapping_0={
                        lambda %0:dimension<offset ∈ [0, 4)> .
                        in ()
                    },
                ] %0 [
                    body={
                        lambda %0:ref<i32[]>, %1:i32[] .
                        let () = reference_write %0 %1
                        in ()
                    },
                ]
                in (%1)"},
        );
    }

    #[test]
    fn test_kernel_operation_partial_evaluation_mapping_failures() {
        // A read-only call with no results whose mapping computes `0 / d` for the prefetched `d`.
        let call = mapped_call(
            Grid::new(vec![]).unwrap(),
            vec![(
                ArrayType::new_static(DataType::I32, vec![4]),
                KernelParameterAccess::ReadOnly,
                ParameterWindow::ElementStarts {
                    block_shape: vec![1],
                    boundary: BoundaryPolicy::InBounds,
                    starts: vec![MappingExpression::Constant(0) / MappingExpression::Prefetch(0)],
                },
            )],
            vec![ArrayType::scalar(DataType::I32)],
        )
        .unwrap();
        let definition: KernelDefinition = KernelDefinition::trace_with_prefetch(call, |_| Ok(())).unwrap();
        let mut builder = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
        let input = builder.add_input(ArrayType::new_static(DataType::I32, vec![4]).into());
        let prefetch = builder.add_input(ArrayType::scalar(DataType::I32).into());
        let region = builder.import_region(definition.body().entry_region_ref());
        builder
            .add_instruction(
                KernelOperation::Call(definition.operation().clone()),
                vec![region],
                vec![input, prefetch],
                None,
            )
            .unwrap();
        let program = builder
            .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(vec![], vec![Placeholder; 2], vec![])
            .unwrap();
        let data = PartialValue::Unknown(ArrayType::new_static(DataType::I32, vec![4]).into());

        // An unknown prefetched value residualizes the call, which retains its assertion although it has no results.
        let unknown = program
            .partially_evaluate(&[data.clone(), PartialValue::Unknown(ArrayType::scalar(DataType::I32).into())])
            .unwrap();
        assert_eq!(
            unknown.program().to_string(),
            indoc! {"
                lambda %0:i32[4], %1:i32[] .
                let () = kernel_call [
                    grid=[],
                    prefetch_0=i32[],
                    identities=[0],
                    identity_0_bounds=[0, ∞),
                    parameter_0=read-only i32[4] [1] InBounds,
                    mapping_0={
                        lambda %0:dimension<prefetch_0 ∈ [0, ∞)> .
                        let %1:dimension<0> = const 0
                            %2:dimension<0> = dimension_div [requires_runtime_assertion=true] %1 %0
                        in (%2)
                    },
                ] %0 %1 [
                    body={
                        lambda %0:ref<i32[1]>, %1:i32[] .
                        in ()
                    },
                ]
                in ()"},
        );

        // Under an eager parent, a known zero fails specialization exactly as interpretation does.
        let zero = ArrayIrValue::Array(Array::scalar(0i32).unwrap());
        let violation = ProgramError::custom(DimensionError::RequirementViolation {
            message: format!("`{DIMENSION_DIV_OPERATION_NAME}` requires right > 0; got left=0, right=0"),
        });
        assert_eq!(
            program.partially_evaluate(&[data.clone(), PartialValue::Known(zero.clone())]).err(),
            Some(ProgramError::custom(KernelError::Mapping(BlockMappingError::Program(violation.clone())))),
        );

        // Under a staging parent, a known zero that fails prefetch specialization keeps the unspecialized call
        // residual instead of aborting partitioning at trace time, so untaken branches retain their runtime assertion.
        let staging = TracingContext::<ArrayIrValue<Array>, KernelOperation>::new();
        let staged_zero = staging.lift(zero).unwrap();
        let staged_data = PartialValue::Unknown(ArrayType::new_static(DataType::I32, vec![4]).into());
        let staged_evaluation = program
            .partially_evaluate_in_context(&staging, &[staged_data, PartialValue::Known(staged_zero)])
            .unwrap();
        assert_eq!(
            staged_evaluation.program().to_string(),
            indoc! {"
                lambda %0:i32[4], %1:i32[] .
                let () = kernel_call [
                    grid=[],
                    prefetch_0=i32[],
                    identities=[0],
                    identity_0_bounds=[0, ∞),
                    parameter_0=read-only i32[4] [1] InBounds,
                    mapping_0={
                        lambda %0:dimension<prefetch_0 ∈ [0, ∞)> .
                        let %1:dimension<0> = const 0
                            %2:dimension<0> = dimension_div [requires_runtime_assertion=true] %1 %0
                        in (%2)
                    },
                ] %0 %1 [
                    body={
                        lambda %0:ref<i32[1]>, %1:i32[] .
                        in ()
                    },
                ]
                in ()"},
        );
        assert_eq!(
            staged_evaluation.program().interpret(vec![
                ArrayIrValue::Array(Array::vector(vec![1i32, 2, 3, 4]).unwrap()),
                ArrayIrValue::Array(Array::scalar(0i32).unwrap()),
            ]),
            Err(ProgramError::custom(KernelError::Mapping(BlockMappingError::Program(violation)))),
        );

        // A known valid value specializes the mapping to a constant start, so the pure call is eliminated.
        let two = ArrayIrValue::Array(Array::scalar(2i32).unwrap());
        let known = program.partially_evaluate(&[data, PartialValue::Known(two)]).unwrap();
        assert_eq!(
            known.program().to_string(),
            indoc! {"
                lambda %0:i32[4] .
                in ()"},
        );
    }

    #[test]
    fn test_kernel_operation_partial_evaluation_unqualified_specialization() {
        // A rank-0 call whose write-only output the body never writes. Its unspecialized scalar prefetch defers
        // qualification to the launch, and the prefetch conversion keeps an assertion on the call.
        let call = mapped_call(
            Grid::new(vec![]).unwrap(),
            vec![(
                ArrayType::new_static(DataType::I32, vec![4]),
                KernelParameterAccess::WriteOnly,
                ParameterWindow::WholeArray,
            )],
            vec![ArrayType::scalar(DataType::I32)],
        )
        .unwrap();
        let definition: KernelDefinition = KernelDefinition::trace_with_prefetch(call, |_| Ok(())).unwrap();
        let mut builder = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
        let prefetch = builder.add_input(ArrayType::scalar(DataType::I32).into());
        let region = builder.import_region(definition.body().entry_region_ref());
        builder
            .add_instruction(KernelOperation::Call(definition.operation().clone()), vec![region], vec![prefetch], None)
            .unwrap();
        let program = builder
            .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(vec![], vec![Placeholder], vec![])
            .unwrap();

        // The specialized definition fails qualification, so the original call remains with its assertion and the
        // residual program still reports the failure although the result is unused.
        let two = ArrayIrValue::Array(Array::scalar(2i32).unwrap());
        let evaluation = program.partially_evaluate(&[PartialValue::Known(two)]).unwrap();
        assert_eq!(
            evaluation.program().to_string(),
            indoc! {"
                lambda %0:i32[] .
                let %1:i32[4] = kernel_call [
                    grid=[],
                    prefetch_0=i32[],
                    identities=[0],
                    identity_0_bounds=[0, ∞),
                    parameter_0=write-only i32[4] [4] InBounds,
                    mapping_0={
                        lambda %0:dimension<prefetch_0 ∈ [0, ∞)> .
                        let %1:dimension<0> = const 0
                        in (%1)
                    },
                ] %0 [
                    body={
                        lambda %0:ref<i32[4]>, %1:i32[] .
                        in ()
                    },
                ]
                in ()"},
        );
        assert_eq!(
            evaluation.interpret(&EagerContext::new(), &[]),
            Err(ProgramError::custom(KernelInitializationError::IncompleteBody { parameter: 0 })),
        );

        // A call over one more parallel grid point than the default qualification budget, whose write-only output
        // window starts at the grid coordinate plus the prefetched value. That mapping is not a tiling, so qualifying
        // the specialized definition has to enumerate the grid, which the default budget does not allow, while a
        // sufficient budget finds that the body never writes the output.
        let programs = DEFAULT_KERNEL_INTERPRETATION_MAXIMUM_PROGRAMS + 1;
        let call = mapped_call(
            Grid::new(vec![GridAxis::parallel(programs)]).unwrap(),
            vec![(
                ArrayType::new_static(DataType::I32, vec![programs + 1]),
                KernelParameterAccess::WriteOnly,
                ParameterWindow::ElementStarts {
                    block_shape: vec![1],
                    boundary: BoundaryPolicy::InBounds,
                    starts: vec![MappingExpression::GridCoordinate(0) + MappingExpression::Prefetch(0)],
                },
            )],
            vec![ArrayType::scalar(DataType::I32)],
        )
        .unwrap();
        let definition: KernelDefinition = KernelDefinition::trace_with_prefetch(call, |_| Ok(())).unwrap();
        let specialized = definition.specialize_prefetch(&[Array::scalar(1i32).unwrap()]).unwrap();
        assert_eq!(
            VerifiedKernel::new(&specialized, DEFAULT_KERNEL_INTERPRETATION_MAXIMUM_PROGRAMS).err(),
            Some(KernelInitializationError::QualificationLimit {
                programs,
                maximum: DEFAULT_KERNEL_INTERPRETATION_MAXIMUM_PROGRAMS,
            }),
        );
        assert_eq!(
            VerifiedKernel::new(&specialized, programs).err(),
            Some(KernelInitializationError::IncompleteBody { parameter: 0 }),
        );
        let mut builder = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
        let prefetch = builder.add_input(ArrayType::scalar(DataType::I32).into());
        let region = builder.import_region(definition.body().entry_region_ref());
        builder
            .add_instruction(KernelOperation::Call(definition.operation().clone()), vec![region], vec![prefetch], None)
            .unwrap();
        let program = builder
            .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(vec![], vec![Placeholder], vec![])
            .unwrap();

        // The specialized definition is not decided within the default budget, so the specialized call replaces the
        // original one and declares an assertion of its own. The residual program therefore still qualifies the launch
        // although the result is unused, and the sufficient budget above finds the failure of that call.
        let one = ArrayIrValue::Array(Array::scalar(1i32).unwrap());
        let evaluation = program.partially_evaluate(&[PartialValue::Known(one)]).unwrap();
        assert_eq!(
            evaluation.program().to_string(),
            indoc! {"
                lambda  .
                let %0:i32[10002] = kernel_call [
                    grid=[10001:parallel],
                    identities=[0, 1, 2],
                    identity_0_bounds=[0, 10001),
                    identity_1_bounds=[0, 10001),
                    identity_2_bounds=[1, 10002),
                    parameter_0=write-only i32[10002] [1] InBounds,
                    mapping_0={
                        lambda %0:dimension<grid_axis_0 ∈ [0, 10001)> .
                        let %1:dimension<1> = const 1
                            %2:dimension<grid_axis_0 + 1 ∈ [1, 10002)> = dimension_add %0 %1
                        in (%2)
                    },
                ] [
                    body={
                        lambda %0:ref<i32[1]>, %1:dimension<program_0 ∈ [0, 10001)> .
                        in ()
                    },
                ]
                in ()"},
        );
        assert_eq!(
            evaluation.interpret(&EagerContext::new(), &[]),
            Err(ProgramError::custom(KernelInitializationError::QualificationLimit {
                programs,
                maximum: DEFAULT_KERNEL_INTERPRETATION_MAXIMUM_PROGRAMS,
            })),
        );
    }

    #[test]
    fn test_kernel_operation_partial_evaluation_preserves_failure_order() {
        // An assertion precedes a read-only call whose mapping computes `0 / d` for the prefetched `d`.
        let call = mapped_call(
            Grid::new(vec![]).unwrap(),
            vec![(
                ArrayType::new_static(DataType::I32, vec![4]),
                KernelParameterAccess::ReadOnly,
                ParameterWindow::ElementStarts {
                    block_shape: vec![1],
                    boundary: BoundaryPolicy::InBounds,
                    starts: vec![MappingExpression::Constant(0) / MappingExpression::Prefetch(0)],
                },
            )],
            vec![ArrayType::scalar(DataType::I32)],
        )
        .unwrap();
        let definition: KernelDefinition = KernelDefinition::trace_with_prefetch(call, |_| Ok(())).unwrap();
        let mut builder = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
        let condition = builder.add_input(ArrayType::scalar(DataType::Boolean).into());
        let input = builder.add_input(ArrayType::new_static(DataType::I32, vec![4]).into());
        let prefetch = builder.add_input(ArrayType::scalar(DataType::I32).into());
        let assertion = KernelOperation::Portable(ArrayIrOperation::Assert(AssertOperation::new("first")));
        builder.add_instruction(assertion, vec![], vec![condition], None).unwrap();
        let region = builder.import_region(definition.body().entry_region_ref());
        builder
            .add_instruction(
                KernelOperation::Call(definition.operation().clone()),
                vec![region],
                vec![input, prefetch],
                None,
            )
            .unwrap();
        let program = builder
            .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(vec![], vec![Placeholder; 3], vec![])
            .unwrap();
        let data = Array::vector(vec![1i32, 2, 3, 4]).unwrap();
        let zero = Array::scalar(0i32).unwrap();
        let first = AssertionError::Failed { message: "first".to_owned(), observations: vec![] };
        assert!(matches!(
            program.interpret(vec![
                ArrayIrValue::Array(Array::scalar(false).unwrap()),
                ArrayIrValue::Array(data.clone()),
                ArrayIrValue::Array(zero.clone()),
            ]),
            Err(error) if error.downcast_custom::<AssertionError>() == Some(&first),
        ));

        // A residual assertion keeps the known zero from being specialized ahead of it, so the original call and its
        // prefetched input remain residual and the assertion still fails first.
        let evaluation = program
            .partially_evaluate(&[
                PartialValue::Unknown(ArrayType::scalar(DataType::Boolean).into()),
                PartialValue::Unknown(ArrayType::new_static(DataType::I32, vec![4]).into()),
                PartialValue::Known(ArrayIrValue::Array(zero)),
            ])
            .unwrap();
        assert_eq!(
            evaluation.program().to_string(),
            indoc! {r#"
                lambda %0:bool[], %1:i32[4], %2:i32[] .
                let () = assert [message="first", labels=[]] %0
                    () = kernel_call [
                        grid=[],
                        prefetch_0=i32[],
                        identities=[0],
                        identity_0_bounds=[0, ∞),
                        parameter_0=read-only i32[4] [1] InBounds,
                        mapping_0={
                            lambda %0:dimension<prefetch_0 ∈ [0, ∞)> .
                            let %1:dimension<0> = const 0
                                %2:dimension<0> = dimension_div [requires_runtime_assertion=true] %1 %0
                            in (%2)
                        },
                    ] %1 %2 [
                        body={
                            lambda %0:ref<i32[1]>, %1:i32[] .
                            in ()
                        },
                    ]
                in ()"#},
        );
        let condition = |value: bool| ArrayIrValue::Array(Array::scalar(value).unwrap());
        assert!(matches!(
            evaluation.interpret(&EagerContext::new(), &[condition(false), ArrayIrValue::Array(data.clone())]),
            Err(error) if error.downcast_custom::<AssertionError>() == Some(&first),
        ));
        let violation = ProgramError::custom(DimensionError::RequirementViolation {
            message: format!("`{DIMENSION_DIV_OPERATION_NAME}` requires right > 0; got left=0, right=0"),
        });
        assert_eq!(
            evaluation.interpret(&EagerContext::new(), &[condition(true), ArrayIrValue::Array(data)]),
            Err(ProgramError::custom(KernelError::Mapping(BlockMappingError::Program(violation)))),
        );
    }

    #[test]
    fn test_kernel_operation_partial_evaluation_inputs() {
        /// Region driver that exposes the body of one kernel call and supports no recursive partial evaluation.
        struct CallBodyDriver<'o> {
            /// Kernel definition whose entry body region this driver exposes.
            definition: &'o KernelDefinition,
        }

        impl RegionDriver<ArrayIrValue<Array>, KernelOperation> for CallBodyDriver<'_> {
            fn regions<'r>(&'r self) -> impl Iterator<Item = RegionRef<'r, ArrayIrValue<Array>, KernelOperation>>
            where
                ArrayIrValue<Array>: 'r,
                KernelOperation: 'r,
            {
                std::iter::once(self.definition.body().entry_region_ref())
            }
        }

        impl PartialEvaluationDriver<EagerContext<ArrayIrValue<Array>, KernelOperation>> for CallBodyDriver<'_> {
            fn partially_evaluate_region(
                &self,
                context: &PartialEvaluationContext<EagerContext<ArrayIrValue<Array>, KernelOperation>>,
                index: usize,
                inputs: Vec<PartialEvaluationValue<ArrayIrValue<Array>>>,
            ) -> Result<Vec<PartialEvaluationValue<ArrayIrValue<Array>>>, ProgramError> {
                let _ = (context, index, inputs);
                panic!("a kernel call never partially evaluates its body")
            }

            fn partially_evaluate_program(
                &self,
                context: &PartialEvaluationContext<EagerContext<ArrayIrValue<Array>, KernelOperation>>,
                region: RegionRef<'_, ArrayIrValue<Array>, KernelOperation>,
                knowledge: &[PartialValue<ArrayIrValue<Array>>],
            ) -> Result<PartialEvaluation<EagerContext<ArrayIrValue<Array>, KernelOperation>>, ProgramError>
            {
                let _ = (context, region, knowledge);
                panic!("a kernel call never partially evaluates its body")
            }

            fn partition_program(
                &self,
                context: &PartialEvaluationContext<EagerContext<ArrayIrValue<Array>, KernelOperation>>,
                region: RegionRef<'_, ArrayIrValue<Array>, KernelOperation>,
                input_known: &[bool],
            ) -> Result<PartitionedProgram<ArrayIrValue<Array>, KernelOperation>, ProgramError> {
                let _ = (context, region, input_known);
                panic!("a kernel call never partitions its body")
            }
        }

        // A call that copies the element of its `i32[4]` data input at the prefetched start into its `i32[1]` result,
        // whose logical inputs are therefore `[i32[4], i32[]]`.
        let data_type = ArrayType::new_static(DataType::I32, vec![4]);
        let prefetch_type = ArrayType::scalar(DataType::I32);
        let call = mapped_call(
            Grid::new(vec![]).unwrap(),
            vec![
                (
                    data_type.clone(),
                    KernelParameterAccess::ReadOnly,
                    ParameterWindow::ElementStarts {
                        block_shape: vec![1],
                        boundary: BoundaryPolicy::InBounds,
                        starts: vec![MappingExpression::Prefetch(0)],
                    },
                ),
                (
                    ArrayType::new_static(DataType::I32, vec![1]),
                    KernelParameterAccess::WriteOnly,
                    ParameterWindow::WholeArray,
                ),
            ],
            vec![prefetch_type.clone()],
        )
        .unwrap();
        let definition: KernelDefinition = KernelDefinition::trace_with_prefetch(call, |(references, _, _)| {
            let value = references[0].read()?;
            references[1].write(&value)
        })
        .unwrap();
        let driver = CallBodyDriver { definition: &definition };
        let operation = KernelOperation::Call(definition.operation().clone());
        let data = ArrayIrValue::Array(Array::vector(vec![5i32, 6, 7, 8]).unwrap());
        let two = ArrayIrValue::Array(Array::scalar(2i32).unwrap());
        let evaluate = |inputs: &[Option<ArrayIrValue<Array>>], types: &[ArrayType]| {
            let context = PartialEvaluationContext::new(EagerContext::<ArrayIrValue<Array>, KernelOperation>::new());
            let inputs = inputs
                .iter()
                .zip(types)
                .enumerate()
                .map(|(index, (input, r#type))| match input {
                    Some(value) => PartialEvaluationValue::known_input(value.clone()),
                    None => context.unknown_input(r#type.clone().into(), index),
                })
                .collect::<Vec<_>>();
            let outputs = operation.partially_evaluate(&context, &driver, &inputs)?;
            context.into_evaluation(outputs)
        };
        let mismatch = ProgramError::Type(TypeError::invalid(format!(
            "`{KERNEL_CALL_OPERATION_NAME}` input types do not match its logical signature",
        )));

        // Inputs that do not match the original signature are rejected before the prefetch values are split off,
        // whether the trailing input is known or not.
        let i64_two = ArrayIrValue::Array(Array::scalar(2i64).unwrap());
        let i64_type = ArrayType::scalar(DataType::I64);
        assert_eq!(evaluate(&[], &[]).map(|_| ()), Err(mismatch.clone()));
        let prefetch_types = std::slice::from_ref(&prefetch_type);
        assert_eq!(evaluate(&[Some(two.clone())], prefetch_types).map(|_| ()), Err(mismatch.clone()));
        assert_eq!(evaluate(&[None], prefetch_types).map(|_| ()), Err(mismatch.clone()));
        assert_eq!(
            evaluate(&[Some(data.clone())], std::slice::from_ref(&data_type)).map(|_| ()),
            Err(mismatch.clone()),
        );
        assert_eq!(
            evaluate(&[None, None, Some(two.clone())], &[data_type.clone(), data_type.clone(), prefetch_type.clone()])
                .map(|_| ()),
            Err(mismatch.clone()),
        );
        assert_eq!(
            evaluate(&[None, Some(i64_two)], &[data_type.clone(), i64_type.clone()]).map(|_| ()),
            Err(mismatch.clone()),
        );
        assert_eq!(evaluate(&[None, None], &[data_type.clone(), i64_type]).map(|_| ()), Err(mismatch.clone()));
        assert_eq!(
            evaluate(&[Some(two.clone()), None], &[prefetch_type.clone(), data_type.clone()]).map(|_| ()),
            Err(mismatch),
        );

        // A known prefetch value specializes the call, whose residual takes only the data input, known or not.
        let expected = vec![ArrayIrValue::Array(Array::vector(vec![7i32]).unwrap())];
        let specialized = indoc! {"
            lambda %0:i32[4] .
            let %1:i32[1] = kernel_call [
                grid=[],
                parameter_0=read-only i32[4] [1] InBounds,
                mapping_0={
                    lambda  .
                    let %0:dimension<2> = const 2
                    in (%0)
                },
                parameter_1=write-only i32[1] [1] InBounds,
                mapping_1={
                    lambda  .
                    let %0:dimension<0> = const 0
                    in (%0)
                },
            ] %0 [
                body={
                    lambda %0:ref<i32[1]>, %1:ref<i32[1]> .
                    let %2:i32[1] = reference_read %0
                        () = reference_write %1 %2
                    in ()
                },
            ]
            in (%1)"};
        let evaluation = evaluate(&[None, Some(two.clone())], &[data_type.clone(), prefetch_type.clone()]).unwrap();
        assert_eq!(evaluation.program().to_string(), specialized);
        assert_eq!(evaluation.interpret(&EagerContext::new(), std::slice::from_ref(&data)), Ok(expected.clone()));
        let evaluation =
            evaluate(&[Some(data.clone()), Some(two.clone())], &[data_type.clone(), prefetch_type.clone()]).unwrap();
        assert_eq!(evaluation.program().to_string(), specialized);
        assert_eq!(evaluation.interpret(&EagerContext::new(), &[]), Ok(expected.clone()));

        // An unknown prefetch value leaves the original call and its complete input list residual. The known data input
        // becomes a residual program input after the unknown prefetch value.
        let evaluation = evaluate(&[Some(data.clone()), None], &[data_type.clone(), prefetch_type.clone()]).unwrap();
        assert_eq!(
            evaluation.program().to_string(),
            indoc! {"
                lambda %0:i32[], %1:i32[4] .
                let %2:i32[1] = kernel_call [
                    grid=[],
                    prefetch_0=i32[],
                    identities=[0, 0],
                    identity_0_bounds=[0, ∞),
                    parameter_0=read-only i32[4] [1] InBounds,
                    mapping_0={
                        lambda %0:dimension<prefetch_0 ∈ [0, ∞)> .
                        in (%0)
                    },
                    parameter_1=write-only i32[1] [1] InBounds,
                    mapping_1={
                        lambda %0:dimension<prefetch_0 ∈ [0, ∞)> .
                        let %1:dimension<0> = const 0
                        in (%1)
                    },
                ] %1 %0 [
                    body={
                        lambda %0:ref<i32[1]>, %1:ref<i32[1]>, %2:i32[] .
                        let %3:i32[1] = reference_read %0
                            () = reference_write %1 %3
                        in ()
                    },
                ]
                in (%2)"},
        );
        assert_eq!(evaluation.interpret(&EagerContext::new(), std::slice::from_ref(&two)), Ok(expected.clone()));
        let evaluation = evaluate(&[None, None], &[data_type, prefetch_type]).unwrap();
        assert_eq!(evaluation.interpret(&EagerContext::new(), &[data, two]), Ok(expected));
    }

    #[test]
    fn test_kernel_operation_partial_evaluation_prefetch_placement() {
        // A call that copies its scalar prefetch into its write-only result.
        let mut mapping = ProgramBuilder::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
        mapping.add_input(DimensionType::new("offset", DimensionBounds::non_negative(Some(4)).unwrap()).into());
        let mapping = BlockMapping::new(
            mapping.build(vec![], vec![Placeholder], vec![]).unwrap(),
            vec![],
            BoundaryPolicy::InBounds,
        )
        .unwrap();
        let call = KernelCallOperation::new_with_prefetch(
            Grid::new(vec![]).unwrap(),
            vec![
                KernelParameter::new(ArrayType::scalar(DataType::I32), KernelParameterAccess::WriteOnly, mapping)
                    .unwrap(),
            ],
            vec![ArrayType::scalar(DataType::I32)],
        )
        .unwrap();
        let definition: KernelDefinition =
            KernelDefinition::trace_with_prefetch(call, |(references, _, values)| references[0].write(&values[0]))
                .unwrap();
        let program = |input_type: ArrayType| {
            let mut builder = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
            let input = builder.add_input(ArrayIrType::Array(input_type));
            let region = builder.import_region(definition.body().entry_region_ref());
            let outputs = builder
                .add_instruction(KernelOperation::Call(definition.operation().clone()), vec![region], vec![input], None)
                .unwrap()
                .to_vec();
            let structure = vec![Placeholder];
            builder
                .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(outputs, structure.clone(), structure)
                .unwrap()
        };
        let mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Manual).unwrap()]).unwrap();
        let bytes = Array::scalar(3i32).unwrap().logical_bytes();
        let placed = |sharding: Sharding| {
            let r#type = ArrayType::scalar(DataType::I32).with_sharding(Some(sharding)).unwrap();
            (r#type.clone(), ArrayIrValue::Array(Array::from_logical_bytes(r#type, &bytes).unwrap()))
        };

        // A merely replicated prefetch value specializes like its physical value, and the result keeps the type that
        // the original call infers from it.
        let (replicated_type, replicated) = placed(Sharding::replicated(mesh.clone(), 0));
        let replicated_program = program(replicated_type);
        let expected = replicated_program.interpret(vec![replicated.clone()]).unwrap();
        assert_eq!(expected, vec![ArrayIrValue::Array(Array::scalar(3i32).unwrap())]);
        let evaluation = replicated_program.partially_evaluate(&[PartialValue::Known(replicated)]).unwrap();
        assert_eq!(
            evaluation.program().to_string(),
            indoc! {"
                lambda  .
                let %0:i32[] = kernel_call [
                    grid=[],
                    parameter_0=write-only i32[] [] InBounds,
                    mapping_0={
                        lambda  .
                        in ()
                    },
                ] [
                    body={
                        lambda %0:ref<i32[]> .
                        let %1:i32[] = const 3
                            () = reference_write %0 %1
                        in ()
                    },
                ]
                in (%0)"},
        );
        assert_eq!(evaluation.interpret(&EagerContext::new(), &[]), Ok(expected));

        // A prefetch value that varies along `x` makes the result vary along `x`, which the specialized call could not
        // express, so the original call remains residual with its prefetched input.
        let varying_sharding = Sharding::replicated(mesh, 0).with_varying_manual_axes(["x"]).unwrap();
        let (varying_type, varying) = placed(varying_sharding.clone());
        let varying_program = program(varying_type.clone());
        let expected = varying_program.interpret(vec![varying.clone()]).unwrap();
        let evaluation = varying_program.partially_evaluate(&[PartialValue::Known(varying.clone())]).unwrap();
        assert_eq!(
            evaluation.program().to_string(),
            indoc! {"
                lambda %0:i32[][sharding={mesh<['x'=2:manual]>, [], varying_manual={'x'}}] .
                let %1:i32[][sharding={mesh<['x'=2:manual]>, [], varying_manual={'x'}}] = kernel_call [
                    grid=[],
                    prefetch_0=i32[],
                    identities=[0],
                    identity_0_bounds=[0, 4),
                    parameter_0=write-only i32[] [] InBounds,
                    mapping_0={
                        lambda %0:dimension<offset ∈ [0, 4)> .
                        in ()
                    },
                ] %0 [
                    body={
                        lambda %0:ref<i32[]>, %1:i32[] .
                        let () = reference_write %0 %1
                        in ()
                    },
                ]
                in (%1)"},
        );
        assert_eq!(evaluation.interpret(&EagerContext::new(), &[]), Ok(expected));

        // Even when the call has zero outputs, so specialized and original output type lists are both empty, a
        // prefetch input that varies along a manual axis must never be specialized into an invariant constant.
        let zero_output_call = mapped_call(
            Grid::new(vec![]).unwrap(),
            vec![(
                ArrayType::new_static(DataType::I32, vec![4]),
                KernelParameterAccess::ReadOnly,
                ParameterWindow::ElementStarts {
                    block_shape: vec![1],
                    boundary: BoundaryPolicy::InBounds,
                    starts: vec![MappingExpression::Prefetch(0)],
                },
            )],
            vec![ArrayType::scalar(DataType::I32)],
        )
        .unwrap();
        let zero_output_definition: KernelDefinition =
            KernelDefinition::trace_with_prefetch(zero_output_call, |_| Ok(())).unwrap();
        let mut builder = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
        let data_input = builder.add_input(ArrayType::new_static(DataType::I32, vec![4]).into());
        let prefetch_input = builder.add_input(ArrayIrType::Array(varying_type.clone()));
        let region = builder.import_region(zero_output_definition.body().entry_region_ref());
        builder
            .add_instruction(
                KernelOperation::Call(zero_output_definition.operation().clone()),
                vec![region],
                vec![data_input, prefetch_input],
                None,
            )
            .unwrap();
        let zero_output_program = builder
            .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(vec![], vec![Placeholder; 2], vec![])
            .unwrap();
        let zero_output_evaluation = zero_output_program
            .partially_evaluate(&[
                PartialValue::Unknown(ArrayType::new_static(DataType::I32, vec![4]).into()),
                PartialValue::Known(varying.clone()),
            ])
            .unwrap();
        assert_eq!(
            zero_output_evaluation.program().to_string(),
            indoc! {"
                lambda %0:i32[4], %1:i32[][sharding={mesh<['x'=2:manual]>, [], varying_manual={'x'}}] .
                let () = kernel_call [
                    grid=[],
                    prefetch_0=i32[],
                    identities=[0],
                    identity_0_bounds=[0, ∞),
                    parameter_0=read-only i32[4] [1] InBounds,
                    mapping_0={
                        lambda %0:dimension<prefetch_0 ∈ [0, ∞)> .
                        in (%0)
                    },
                ] %0 %1 [
                    body={
                        lambda %0:ref<i32[1]>, %1:i32[] .
                        in ()
                    },
                ]
                in ()"},
        );

        // Likewise, when another data input already carries the same `varying_manual` axes, so removing the prefetch
        // input leaves the output sharding unchanged, the prefetch input that varies along that manual axis must still
        // remain residual instead of being baked into one host constant across devices.
        let shared_variation_call = mapped_call(
            Grid::new(vec![]).unwrap(),
            vec![
                (ArrayType::scalar(DataType::I32), KernelParameterAccess::ReadOnly, ParameterWindow::WholeArray),
                (ArrayType::scalar(DataType::I32), KernelParameterAccess::WriteOnly, ParameterWindow::WholeArray),
            ],
            vec![ArrayType::scalar(DataType::I32)],
        )
        .unwrap();
        let shared_variation_definition: KernelDefinition =
            KernelDefinition::trace_with_prefetch(shared_variation_call, |(references, _, values)| {
                let data = references[0].read()?;
                references[1].write(&data.add(&values[0])?)
            })
            .unwrap();
        let mut builder = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
        let data_input = builder.add_input(ArrayIrType::Array(varying_type.clone()));
        let prefetch_input = builder.add_input(ArrayIrType::Array(varying_type.clone()));
        let region = builder.import_region(shared_variation_definition.body().entry_region_ref());
        let outputs = builder
            .add_instruction(
                KernelOperation::Call(shared_variation_definition.operation().clone()),
                vec![region],
                vec![data_input, prefetch_input],
                None,
            )
            .unwrap()
            .to_vec();
        let shared_variation_program = builder
            .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(
                outputs,
                vec![Placeholder; 2],
                vec![Placeholder],
            )
            .unwrap();
        let shared_variation_evaluation = shared_variation_program
            .partially_evaluate(&[
                PartialValue::Unknown(ArrayIrType::Array(varying_type)),
                PartialValue::Known(varying),
            ])
            .unwrap();
        let expected_program = indoc! {"
            lambda %0:i32[][sharding={mesh<['x'=2:manual]>, [], varying_manual={'x'}}], \
                %1:i32[][sharding={mesh<['x'=2:manual]>, [], varying_manual={'x'}}] .
            let %2:i32[][sharding={mesh<['x'=2:manual]>, [], varying_manual={'x'}}] = kernel_call [
                grid=[],
                prefetch_0=i32[],
                identities=[0, 0],
                identity_0_bounds=[0, ∞),
                parameter_0=read-only i32[] [] InBounds,
                mapping_0={
                    lambda %0:dimension<prefetch_0 ∈ [0, ∞)> .
                    in ()
                },
                parameter_1=write-only i32[] [] InBounds,
                mapping_1={
                    lambda %0:dimension<prefetch_0 ∈ [0, ∞)> .
                    in ()
                },
            ] %0 %1 [
                body={
                    lambda %0:ref<i32[]>, %1:ref<i32[]>, %2:i32[] .
                    let %3:i32[] = reference_read %0
                        %4:i32[] = add %3 %2
                        () = reference_write %1 %4
                    in ()
                },
            ]
            in (%2)"
        };
        assert_eq!(shared_variation_evaluation.program().to_string(), expected_program);
    }

    #[test]
    fn test_kernel_operation_partial_evaluation_condition_known_predicate() {
        let (_, program) = TracingContext::<ArrayIrValue<Array>, KernelOperation>::trace(
            |inputs: Vec<KernelTracer>| {
                inputs[0].condition(
                    |inputs| Ok(vec![inputs[0].add(&inputs[0])?]),
                    |inputs| {
                        let failing = inputs[0].context().lift(ArrayIrValue::Array(Array::scalar(false).unwrap()))?;
                        inputs[0].context().bind(AssertOperation::<ArrayIrType>::new("untaken"), vec![], &[failing])?;
                        inputs[0].context().bind(
                            ArrayIrOperation::<Array>::from(ArrayOperation::Neg(NegOperation::new())),
                            vec![],
                            &inputs,
                        )
                    },
                    vec![inputs[1].clone()],
                )
            },
            vec![
                ArrayIrType::Array(ArrayType::scalar(DataType::Boolean)),
                ArrayIrType::Array(ArrayType::scalar(DataType::I64)),
            ],
        )
        .unwrap();

        // A known `true` predicate selects and inlines only the `true` branch over the unknown input, eliminating the
        // `condition` and never touching the untaken failing `false` branch.
        let evaluation = program
            .partially_evaluate(&[
                PartialValue::Known(ArrayIrValue::Array(Array::scalar(true).unwrap())),
                PartialValue::Unknown(ArrayIrType::Array(ArrayType::scalar(DataType::I64))),
            ])
            .unwrap();
        assert_eq!(
            evaluation.program().to_string(),
            indoc! {"
                lambda %0:i64[] .
                let %1:i64[] = add %0 %0
                in (%1)"},
        );
        assert_eq!(
            evaluation.interpret(&EagerContext::new(), &[ArrayIrValue::Array(Array::scalar(5i64).unwrap())]),
            Ok(vec![ArrayIrValue::Array(Array::scalar(10i64).unwrap())]),
        );

        // Selecting the `false` branch replays that branch instead and executes its ordered assertion.
        let false_evaluation = program.partially_evaluate(&[
            PartialValue::Known(ArrayIrValue::Array(Array::scalar(false).unwrap())),
            PartialValue::Unknown(ArrayIrType::Array(ArrayType::scalar(DataType::I64))),
        ]);
        let untaken = AssertionError::Failed { message: "untaken".to_owned(), observations: vec![] };
        assert!(matches!(
            false_evaluation,
            Err(error) if error.downcast_custom::<AssertionError>() == Some(&untaken),
        ));
    }

    #[test]
    fn test_kernel_operation_partial_evaluation_qualification_operations() {
        // `PartialEvaluationContext::new` defaults to `ReferencePlacement::Execute`. Operations that must run inside a
        // kernel call and target extensions still residualize when all of their inputs are known. Eager execution
        // would fail with `RequiresKernelInvocation` or `MalformedProgram`.
        let context =
            PartialEvaluationContext::new(EagerContext::<ArrayIrValue<Array>, KernelOperation<TestExtension>>::new());
        assert_eq!(context.reference_placement(), ReferencePlacement::Execute);

        let vector = ArrayType::new_static(DataType::I32, [2]);
        let live_source = ArrayReference::new(Array::vector(vec![1i32, 2]).unwrap());
        let source = PartialEvaluationValue::known_input(ArrayIrValue::Reference(live_source));
        let scratch = KernelOperation::<TestExtension>::Scratch(ScratchOperation::new(vector, 16).unwrap())
            .partially_evaluate(&context, &EmptyRegionDriver, &[])
            .unwrap();
        let mask = KernelOperation::<TestExtension>::WindowMask(WindowMaskOperation::new())
            .partially_evaluate(&context, &EmptyRegionDriver, std::slice::from_ref(&source))
            .unwrap();
        let token = KernelOperation::<TestExtension>::AsyncCopy(AsyncCopyOperation::new())
            .partially_evaluate(&context, &EmptyRegionDriver, &[source, scratch[0].clone()])
            .unwrap();
        KernelOperation::<TestExtension>::Wait(WaitOperation)
            .partially_evaluate(&context, &EmptyRegionDriver, &token)
            .unwrap();
        let allocated = KernelOperation::<TestExtension>::Extension(TestExtension::Allocate(ArrayType::new_static(
            DataType::I32,
            [2],
        )))
        .partially_evaluate(&context, &EmptyRegionDriver, &[])
        .unwrap();
        KernelOperation::<TestExtension>::Extension(TestExtension::Release)
            .partially_evaluate(&context, &EmptyRegionDriver, &allocated)
            .unwrap();
        let evaluation = context.into_evaluation(mask).unwrap();
        assert_eq!(evaluation.known_reference_inputs().count(), 1);
        assert_eq!(
            evaluation.program().to_string(),
            indoc! {"
                lambda %0:ref<i32[2]> .
                let %1:ref<i32[2]> = scratch [alignment=16]
                    %2:bool[2] = window_mask %0
                    %3:ref<token[]> = async_copy %0 %1
                    () = wait %3
                    %4:ref<i32[2]> = test_allocate
                    () = test_release %4
                in (%2)"},
        );
    }

    #[test]
    fn test_kernel_operation_partial_evaluation_reference_placement() {
        let evaluate = |placement| {
            let context = PartialEvaluationContext::new(EagerContext::<ArrayIrValue<Array>, KernelOperation>::new())
                .with_reference_placement(placement);
            let reference = ArrayReference::new(Array::vector(vec![1i32, 2]).unwrap());
            let source = PartialEvaluationValue::known_input(ArrayIrValue::Reference(reference.clone()));
            let store = KernelOperation::MaskedStore(MaskedStoreOperation::new());
            let values =
                PartialEvaluationValue::known_input(ArrayIrValue::Array(Array::vector(vec![3i32, 4]).unwrap()));
            let mask =
                PartialEvaluationValue::known_input(ArrayIrValue::Array(Array::vector(vec![false, true]).unwrap()));
            store.partially_evaluate(&context, &EmptyRegionDriver, &[source.clone(), values, mask]).unwrap();

            let load = KernelOperation::TileLoad(TileLoadOperation::new(vec![2], BoundaryPolicy::Masked).unwrap());
            let start =
                PartialEvaluationValue::known_input(ArrayIrValue::Dimension(DimensionValue::constant(0).unwrap()));
            let fill = PartialEvaluationValue::known_input(ArrayIrValue::Array(Array::scalar(-1i32).unwrap()));
            let outputs = load.partially_evaluate(&context, &EmptyRegionDriver, &[source, start, fill]).unwrap();
            (reference, context.into_evaluation(outputs).unwrap())
        };
        let expected = Array::vector(vec![1i32, 4]).unwrap();
        let (reference, executed) = evaluate(ReferencePlacement::Execute);
        assert_eq!(reference.read(), Ok(expected.clone()));
        assert_eq!(executed.outputs(), &[PartialEvaluationOutput::Known(ArrayIrValue::Array(expected.clone()))]);
        assert_eq!(
            executed.program().to_string(),
            indoc! {"
                lambda  .
                in ()"},
        );

        let (reference, staged) = evaluate(ReferencePlacement::Stage);
        assert_eq!(reference.read(), Ok(Array::vector(vec![1i32, 2]).unwrap()));
        assert_eq!(
            staged.program().to_string(),
            indoc! {"
                lambda %0:ref<i32[2]>, %1:i32[2], %2:bool[2], %3:dimension<0>, %4:i32[] .
                let () = masked_store %0 %1 %2
                    %5:i32[2] = tile_load [block_shape=[2], boundary=Masked, requires_runtime_assertion=true] %0 %3 %4
                in (%5)"},
        );
        assert_eq!(staged.interpret(&EagerContext::new(), &[]), Ok(vec![ArrayIrValue::Array(expected.clone())]));
        assert_eq!(reference.read(), Ok(expected));
    }

    #[test]
    fn test_kernel_operation_partial_evaluation_projected_placement() {
        let input = ArrayIrValue::Array(Array::vector(vec![1i32, 2]).unwrap());
        let (_, program) = TracingContext::<ArrayIrValue<Array>, KernelOperation>::trace(
            |inputs: Vec<KernelTracer>| {
                let copy = ArrayOperation::Place(PlaceOperation::new(None, None).with_may_alias(false));
                let alias = ArrayOperation::Place(PlaceOperation::new(None, None));
                let mut outputs = inputs[0].context().bind(copy, vec![], &inputs)?;
                outputs.extend(inputs[0].context().bind(alias, vec![], &inputs)?);
                Ok(outputs)
            },
            vec![input.r#type().into_owned()],
        )
        .unwrap();
        let evaluation = program.partially_evaluate(&[PartialValue::Known(input.clone())]).unwrap();
        assert_eq!(evaluation.outputs(), &[PartialEvaluationOutput::Unknown(0), PartialEvaluationOutput::Known(input)]);
        assert_eq!(
            evaluation.program().to_string(),
            indoc! {"
                lambda %0:i32[2] .
                let %1:i32[2] = place [may_alias=false] %0
                in (%1)"},
        );
    }

    #[test]
    fn test_kernel_operation_partial_evaluation_invalid_portable_boundaries() {
        let context = PartialEvaluationContext::new(EagerContext::<ArrayIrValue<Array>, KernelOperation>::new());
        let guard = KernelOperation::Portable(ArrayIrOperation::Guard(GuardOperation::new(
            "entry",
            vec![ArrayType::scalar(DataType::I32).into()],
        )));
        assert_eq!(
            guard.partially_evaluate(&context, &EmptyRegionDriver, &[]).err(),
            Some(ProgramError::Type(TypeError::invalid("expected 1 input but got 0"))),
        );
        let call = KernelOperation::Portable(ArrayIrOperation::Call(CallOperation::new(0)));
        assert_eq!(
            call.partially_evaluate(&context, &EmptyRegionDriver, &[]).err(),
            Some(ProgramError::MalformedProgram(format!(
                "operation `{CALL_OPERATION_NAME}` declares 1 region slots but 0 regions were attached",
            ))),
        );
    }

    #[test]
    fn test_kernel_operation_partial_evaluation_portable_boundaries() {
        let scalar = ArrayIrType::Array(ArrayType::scalar(DataType::F32));

        // `CallOperation` shares its callee region through `AttachedRegions::Callees`, folds whole when all inputs are
        // known, residualizes whole when any input is unknown, and clears its function mesh only under staged parents.
        let mut callee_builder = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
        let known_parameter = callee_builder.add_input(scalar.clone());
        let unknown_parameter = callee_builder.add_input(scalar.clone());
        let doubled_known = callee_builder
            .add_instruction(
                ArrayOperation::<Array>::Add(AddOperation::new()),
                vec![],
                vec![known_parameter, known_parameter],
                None,
            )
            .unwrap()[0];
        let sum = callee_builder
            .add_instruction(
                ArrayOperation::<Array>::Add(AddOperation::new()),
                vec![],
                vec![doubled_known, unknown_parameter],
                None,
            )
            .unwrap()
            .to_vec();
        let callee = callee_builder
            .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(sum, vec![Placeholder; 2], vec![Placeholder])
            .unwrap();

        let mut caller_builder = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
        let caller_known = caller_builder.add_input(scalar.clone());
        let caller_unknown = caller_builder.add_input(scalar.clone());
        let callee_region = caller_builder.import_region(callee.entry_region_ref());
        let caller_outputs = caller_builder
            .add_instruction(
                CallOperation::<ArrayIrType>::new(0),
                vec![callee_region],
                vec![caller_known, caller_unknown],
                None,
            )
            .unwrap()
            .to_vec();
        let caller_program = caller_builder
            .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(
                caller_outputs,
                vec![Placeholder; 2],
                vec![Placeholder],
            )
            .unwrap();
        let call_known = caller_program
            .partially_evaluate(&[
                PartialValue::Known(ArrayIrValue::Array(Array::scalar(3.0f32).unwrap())),
                PartialValue::Known(ArrayIrValue::Array(Array::scalar(4.0f32).unwrap())),
            ])
            .unwrap();
        assert_eq!(
            call_known.program().to_string(),
            indoc! {"
                lambda  .
                in ()"},
        );
        assert_eq!(
            call_known.interpret(&EagerContext::new(), &[]),
            Ok(vec![ArrayIrValue::Array(Array::scalar(10.0f32).unwrap())]),
        );

        let call_evaluation = caller_program
            .partially_evaluate(&[
                PartialValue::Known(ArrayIrValue::Array(Array::scalar(3.0f32).unwrap())),
                PartialValue::Unknown(scalar.clone()),
            ])
            .unwrap();
        assert_eq!(
            call_evaluation.program().to_string(),
            indoc! {"
                lambda %0:f32[], %1:f32[] .
                let %2:f32[] = call %1 %0 [
                    callee={
                        lambda %0:f32[], %1:f32[] .
                        let %2:f32[] = add %0 %0
                            %3:f32[] = add %2 %1
                        in (%3)
                    },
                ]
                in (%2)"},
        );
        assert_eq!(
            call_evaluation.interpret(&EagerContext::new(), &[ArrayIrValue::Array(Array::scalar(4.0f32).unwrap())]),
            Ok(vec![ArrayIrValue::Array(Array::scalar(10.0f32).unwrap())]),
        );

        let device_mesh = DeviceMesh::new(LogicalMesh::single_device(), vec![Device::new(0, 0)]).unwrap();
        let mut meshed_caller_builder = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
        let meshed_known = meshed_caller_builder.add_input(scalar.clone());
        let meshed_unknown = meshed_caller_builder.add_input(scalar.clone());
        let meshed_callee_region = meshed_caller_builder.import_region(callee.entry_region_ref());
        let meshed_outputs = meshed_caller_builder
            .add_instruction(
                CallOperation::<ArrayIrType>::new(0).with_function_mesh(&device_mesh),
                vec![meshed_callee_region],
                vec![meshed_known, meshed_unknown],
                None,
            )
            .unwrap()
            .to_vec();
        let meshed_caller_program = meshed_caller_builder
            .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(
                meshed_outputs,
                vec![Placeholder; 2],
                vec![Placeholder],
            )
            .unwrap();
        let eager_meshed_evaluation = meshed_caller_program
            .partially_evaluate(&[
                PartialValue::Known(ArrayIrValue::Array(Array::scalar(3.0f32).unwrap())),
                PartialValue::Unknown(scalar.clone()),
            ])
            .unwrap();
        let KernelOperation::Portable(ArrayIrOperation::Call(eager_call)) =
            eager_meshed_evaluation.program().instructions()[0].operation()
        else {
            panic!("expected a portable call");
        };
        assert_eq!(eager_call.function_mesh(), Some(&device_mesh));

        let staging = TracingContext::<ArrayIrValue<Array>, KernelOperation>::new();
        let staged_known = staging.input(scalar.clone());
        let staged_meshed_evaluation = meshed_caller_program
            .partially_evaluate_in_context(
                &staging,
                &[PartialValue::Known(staged_known), PartialValue::Unknown(scalar.clone())],
            )
            .unwrap();
        assert_eq!(staged_meshed_evaluation.program().to_string(), call_evaluation.program().to_string());
        let KernelOperation::Portable(ArrayIrOperation::Call(staged_call)) =
            staged_meshed_evaluation.program().instructions()[0].operation()
        else {
            panic!("expected a portable call");
        };
        assert_eq!(staged_call.function_mesh(), None);

        // `RematerializeOperation` with `NothingSavable` recomputes known interior values on the residual side rather
        // than saving `x + x` across the boundary.
        let mut rematerialize_caller_builder = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
        let rematerialize_known = rematerialize_caller_builder.add_input(scalar.clone());
        let rematerialize_unknown = rematerialize_caller_builder.add_input(scalar.clone());
        let rematerialize_region = rematerialize_caller_builder.import_region(callee.entry_region_ref());
        let rematerialize_outputs = rematerialize_caller_builder
            .add_instruction(
                RematerializeOperation::<ArrayIrType>::new(ResidualPolicyReference::new(NothingSavable)),
                vec![rematerialize_region],
                vec![rematerialize_known, rematerialize_unknown],
                None,
            )
            .unwrap()
            .to_vec();
        let rematerialize_program = rematerialize_caller_builder
            .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(
                rematerialize_outputs,
                vec![Placeholder; 2],
                vec![Placeholder],
            )
            .unwrap();
        let rematerialize_evaluation = rematerialize_program
            .partially_evaluate(&[
                PartialValue::Known(ArrayIrValue::Array(Array::scalar(3.0f32).unwrap())),
                PartialValue::Unknown(scalar.clone()),
            ])
            .unwrap();
        assert_eq!(
            rematerialize_evaluation.program().to_string(),
            indoc! {"
                lambda %0:f32[], %1:f32[] .
                let %2:f32[] = rematerialize [differentiated=true] %0 %1 [
                    body={
                        lambda %0:f32[], %1:f32[] .
                        let %2:f32[] = add %1 %1
                            %3:f32[] = add %2 %0
                        in (%3)
                    },
                ]
                in (%2)"},
        );
        assert_eq!(
            rematerialize_evaluation
                .interpret(&EagerContext::new(), &[ArrayIrValue::Array(Array::scalar(4.0f32).unwrap())]),
            Ok(vec![ArrayIrValue::Array(Array::scalar(10.0f32).unwrap())]),
        );

        // `CompositeOperation` shares its attached primal region without losing custom rule structure when residual.
        let mut primal_builder = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
        let primal_input = primal_builder.add_input(scalar.clone());
        let primal_doubled = primal_builder
            .add_instruction(
                ArrayOperation::<Array>::Add(AddOperation::new()),
                vec![],
                vec![primal_input, primal_input],
                None,
            )
            .unwrap()
            .to_vec();
        let primal_program = primal_builder
            .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(
                primal_doubled,
                vec![Placeholder],
                vec![Placeholder],
            )
            .unwrap();
        let mut composite_builder = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
        let composite_input = composite_builder.add_input(scalar.clone());
        let composite_region = composite_builder.import_region(primal_program.entry_region_ref());
        let composite_outputs = composite_builder
            .add_instruction(
                CompositeOperation::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::from_rule_regions(
                    CompositeJvpRule::Derived,
                    false,
                ),
                vec![composite_region],
                vec![composite_input],
                None,
            )
            .unwrap()
            .to_vec();
        let composite_program = composite_builder
            .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(
                composite_outputs,
                vec![Placeholder],
                vec![Placeholder],
            )
            .unwrap();
        let composite_known = composite_program
            .partially_evaluate(&[PartialValue::Known(ArrayIrValue::Array(Array::scalar(5.0f32).unwrap()))])
            .unwrap();
        assert_eq!(
            composite_known.interpret(&EagerContext::new(), &[]),
            Ok(vec![ArrayIrValue::Array(Array::scalar(10.0f32).unwrap())]),
        );
        let composite_unknown =
            composite_program.partially_evaluate(std::slice::from_ref(&PartialValue::Unknown(scalar))).unwrap();
        assert_eq!(composite_unknown.program().to_string(), composite_program.to_string());
    }

    #[test]
    fn test_kernel_operation_split_on_residual_demand() {
        /// Region driver that delegates recursive partitioning and partial evaluation to the region's own entry points.
        struct RegionsDriver<'o> {
            /// Attached regions of the operation under test.
            regions: &'o [Program<
                ArrayIrValue<Array>,
                KernelOperation,
                Vec<ArrayIrValue<Array>>,
                Vec<ArrayIrValue<Array>>,
            >],
        }

        impl RegionDriver<ArrayIrValue<Array>, KernelOperation> for RegionsDriver<'_> {
            fn regions<'r>(&'r self) -> impl Iterator<Item = RegionRef<'r, ArrayIrValue<Array>, KernelOperation>>
            where
                ArrayIrValue<Array>: 'r,
                KernelOperation: 'r,
            {
                self.regions.iter().map(Program::entry_region_ref)
            }
        }

        impl PartialEvaluationDriver<TracingContext<ArrayIrValue<Array>, KernelOperation>> for RegionsDriver<'_> {
            fn partially_evaluate_region(
                &self,
                context: &PartialEvaluationContext<TracingContext<ArrayIrValue<Array>, KernelOperation>>,
                index: usize,
                inputs: Vec<PartialEvaluationValue<KernelTracer>>,
            ) -> Result<Vec<PartialEvaluationValue<KernelTracer>>, ProgramError> {
                let _ = (context, index, inputs);
                panic!("residual demand splitting partitions regions rather than inlining them")
            }

            fn partially_evaluate_program(
                &self,
                context: &PartialEvaluationContext<TracingContext<ArrayIrValue<Array>, KernelOperation>>,
                region: RegionRef<'_, ArrayIrValue<Array>, KernelOperation>,
                knowledge: &[PartialValue<KernelTracer>],
            ) -> Result<PartialEvaluation<TracingContext<ArrayIrValue<Array>, KernelOperation>>, ProgramError>
            {
                region.partially_evaluate_in_context(
                    context.parent(),
                    knowledge,
                    context.allow_effect_folding(),
                    context.allow_copy_folding(),
                )
            }

            fn partition_program(
                &self,
                context: &PartialEvaluationContext<TracingContext<ArrayIrValue<Array>, KernelOperation>>,
                region: RegionRef<'_, ArrayIrValue<Array>, KernelOperation>,
                input_known: &[bool],
            ) -> Result<PartitionedProgram<ArrayIrValue<Array>, KernelOperation>, ProgramError> {
                let _ = context;
                region.partition(input_known)
            }
        }

        let parent = TracingContext::<ArrayIrValue<Array>, KernelOperation>::new();
        let context = PartialEvaluationContext::new(parent.clone())
            .with_residual_policy(&ResidualPolicyReference::new(NothingSavable));
        let scalar = ArrayIrType::Array(ArrayType::scalar(DataType::F32));
        let known_input = PartialEvaluationValue::known_input(parent.input(scalar.clone()));

        // Regionless operations keep their applications whole.
        let add = KernelOperation::<NoKernelExtension>::from(ArrayOperation::Add(AddOperation::new()));
        assert!(
            add.split_on_residual_demand(
                &context,
                &EmptyRegionDriver,
                &[known_input.clone(), known_input.clone()],
                &[true],
            )
            .unwrap()
            .is_none(),
        );

        let build_unary = |operation: KernelOperation, arity: usize| {
            let mut builder = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
            let input = builder.add_input(scalar.clone());
            let inputs = vec![input; arity];
            let output = builder.add_instruction(operation, vec![], inputs, None).unwrap()[0];
            builder
                .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(
                    vec![output],
                    vec![Placeholder],
                    vec![Placeholder],
                )
                .unwrap()
        };
        let double_program = build_unary(KernelOperation::from(ArrayOperation::Add(AddOperation::new())), 2);
        let negate_program = build_unary(KernelOperation::from(ArrayOperation::Neg(NegOperation::new())), 1);

        // A portable call stays whole even when its callee contains work the residual policy would save.
        let (_, callee) = TracingContext::<ArrayIrValue<Array>, KernelOperation>::trace(
            |inputs: Vec<KernelTracer>| {
                let doubled = inputs[0].add(&inputs[0])?;
                Ok(vec![doubled.add(&inputs[0])?])
            },
            vec![scalar.clone()],
        )
        .unwrap();
        let saving = PartialEvaluationContext::new(parent.clone())
            .with_residual_policy(&ResidualPolicyReference::new(EverythingSavable));
        let call = KernelOperation::Portable(ArrayIrOperation::Call(CallOperation::new(0)));
        assert!(
            call.split_on_residual_demand(
                &saving,
                &RegionsDriver { regions: &[callee] },
                std::slice::from_ref(&known_input),
                &[true],
            )
            .unwrap()
            .is_none(),
        );

        // `Condition` splits on residual demand when its predicate is symbolic rather than constant.
        let known_predicate =
            PartialEvaluationValue::known_input(parent.input(ArrayType::scalar(DataType::Boolean).into()));
        let condition = KernelOperation::<NoKernelExtension>::from(ConditionOperation::<ArrayIrType>::new());
        let condition_regions = [double_program.clone(), negate_program];
        let condition_split = condition
            .split_on_residual_demand(
                &context,
                &RegionsDriver { regions: &condition_regions },
                &[known_predicate, known_input.clone()],
                &[true],
            )
            .unwrap()
            .unwrap();
        assert_eq!(condition_split.known_outputs().len(), 1);
        assert_eq!(condition_split.replayed_outputs().len(), 1);
        assert!(condition_split.replayed_outputs()[0].is_unknown());

        // `Scan` splits its demanded stacked outputs on residual demand.
        let mut scan_builder = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
        scan_builder.add_input(ArrayType::scalar(DataType::I64).into());
        let carry = scan_builder.add_input(scalar.clone());
        let stacked = scan_builder
            .add_instruction(ArrayOperation::<Array>::Add(AddOperation::new()), vec![], vec![carry, carry], None)
            .unwrap()[0];
        let scan_body = scan_builder
            .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(
                vec![carry, stacked],
                vec![Placeholder; 2],
                vec![Placeholder; 2],
            )
            .unwrap();
        let scan = KernelOperation::<NoKernelExtension>::from(ScanOperation::<ArrayIrType>::new(1, 2usize));
        let scan_split = scan
            .split_on_residual_demand(
                &context,
                &RegionsDriver { regions: std::slice::from_ref(&scan_body) },
                std::slice::from_ref(&known_input),
                &[false, true],
            )
            .unwrap()
            .unwrap();
        assert_eq!(scan_split.known_outputs().len(), 2);
        assert_eq!(scan_split.replayed_outputs().len(), 1);
        assert!(scan_split.replayed_outputs()[0].is_unknown());
    }

    #[test]
    fn test_kernel_operation_swap_output_index() {
        let portable_swap = KernelOperation::<NoKernelExtension>::from(ReferenceSwapOperation::new());
        let masked_swap = KernelOperation::<NoKernelExtension>::from(MaskedSwapOperation::new());
        let tile_store = KernelOperation::<NoKernelExtension>::from(
            TileStoreOperation::new(vec![2], BoundaryPolicy::Masked).unwrap(),
        );
        let atomic_add = KernelOperation::<NoKernelExtension>::from(MaskedAtomicAddUpdateOperation::new());
        assert_eq!(portable_swap.swap_output_index(), Some(0));
        assert_eq!(masked_swap.swap_output_index(), Some(0));
        assert_eq!(tile_store.swap_output_index(), None);
        assert_eq!(atomic_add.swap_output_index(), None);
    }

    #[test]
    fn test_kernel_operation_providers() {
        let scalar = ArrayType::scalar(DataType::F32);
        let scalar_ir = ArrayIrType::Array(scalar.clone());
        let dimension = ArrayIrType::Dimension(DimensionType::from(Dimension::Static(2)));

        assert_eq!(
            <KernelOperation as OperationProvider<ArrayIrType, ZeroOperation<ArrayIrType>>>::provide(
                ZeroOperation::new(scalar_ir.clone()),
                &[],
            ),
            Ok(KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::Zero(ZeroOperation::new(
                scalar.clone(),
            ))))),
        );
        assert_eq!(
            <KernelOperation as OperationProvider<ArrayIrType, ZeroOperation<ArrayIrType>>>::provide(
                ZeroOperation::new(dimension.clone()),
                &[],
            ),
            Err(ProgramError::Type(TypeError::invalid("cannot materialize a zero for a first-class dimension type"))),
        );

        assert_eq!(
            <KernelOperation as OperationProvider<ArrayIrType, OneOperation<ArrayIrType>>>::provide(
                OneOperation::new(scalar_ir.clone()),
                &[],
            ),
            Ok(KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::One(OneOperation::new(scalar))))),
        );
        assert_eq!(
            <KernelOperation as OperationProvider<ArrayIrType, OneOperation<ArrayIrType>>>::provide(
                OneOperation::new(dimension.clone()),
                &[],
            ),
            Err(ProgramError::Type(TypeError::invalid("cannot materialize a one for a first-class dimension type"))),
        );

        assert_eq!(
            <KernelOperation as OperationProvider<ArrayIrType, AddOperation<ArrayIrType>>>::provide(
                AddOperation::new(),
                &[&scalar_ir, &scalar_ir],
            ),
            Ok(KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::Add(AddOperation::new())))),
        );
        assert_eq!(
            <KernelOperation as OperationProvider<ArrayIrType, AddOperation<ArrayIrType>>>::provide(
                AddOperation::new(),
                &[&dimension, &scalar_ir],
            ),
            Err(ProgramError::Type(TypeError::invalid(format!(
                "`{ADD_OPERATION_NAME}` input 0 must be an array but got type `dimension<2>`",
            )))),
        );
    }

    #[test]
    fn test_kernel_operation_from() {
        assert_eq!(
            KernelOperation::<NoKernelExtension>::from(AddOperation::<ArrayType>::new()),
            KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::Add(AddOperation::new()))),
        );
        assert_eq!(
            KernelOperation::<NoKernelExtension>::from(TagOperation::<ArrayIrType>::new("tile")),
            KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::Tag(TagOperation::new("tile")))),
        );
        assert_eq!(
            KernelOperation::<NoKernelExtension>::from(PrintOperation::<ArrayIrType>::new("debug")),
            KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::Print(PrintOperation::new("debug")))),
        );
        assert_eq!(
            KernelOperation::<NoKernelExtension>::from(StopGradientOperation::<ArrayIrType>::new()),
            KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::StopGradient(
                StopGradientOperation::new(),
            ))),
        );
        assert_eq!(
            KernelOperation::<NoKernelExtension>::from(ParallelVaryOperation::new("x".to_owned())),
            KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::ParallelVary(
                ParallelVaryOperation::new("x".to_owned()),
            ))),
        );
        let mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Manual).unwrap()]).unwrap();
        let scalar_type = ArrayType::scalar(DataType::I32);
        let replicated = Sharding::replicated(mesh.clone(), 0);
        let (_, map_body) = TracingContext::<ArrayIrValue<Array>, KernelOperation>::trace(
            |inputs: Vec<KernelTracer>| Ok(inputs),
            vec![ArrayIrType::Array(scalar_type.clone())],
        )
        .unwrap();
        let boundary =
            ShardMapBoundary::new(mesh, vec![replicated.clone()], vec![replicated], vec!["x".to_owned()]).unwrap();
        let shard_map =
            ShardMapOperation::from_program(&map_body, vec![ArrayIrType::Array(scalar_type)], boundary).unwrap();
        assert_eq!(
            KernelOperation::<NoKernelExtension>::from(shard_map.clone()),
            KernelOperation::Portable(ArrayIrOperation::ShardMap(shard_map)),
        );
        assert_eq!(
            KernelOperation::<NoKernelExtension>::from(CallOperation::<ArrayIrType>::new(0)),
            KernelOperation::Portable(ArrayIrOperation::Call(CallOperation::new(0))),
        );
        let composite = CompositeOperation::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::from_rule_regions(
            CompositeJvpRule::Absent,
            false,
        );
        assert_eq!(
            KernelOperation::<NoKernelExtension>::from(composite.clone()),
            KernelOperation::Portable(ArrayIrOperation::Composite(composite)),
        );
    }

    #[test]
    fn test_kernel_operation_compare_and_select_staging() {
        let (_, program) = TracingContext::<ArrayIrValue<Array>, KernelOperation>::trace(
            |inputs: Vec<KernelTracer>| {
                let array_condition = inputs[0].less_than(&inputs[1])?;
                let selected_array = array_condition.select(&inputs[0], &inputs[1])?;
                let dimension_condition = inputs[2].less_than(&inputs[3])?;
                let chosen = dimension_condition.select(&selected_array, &inputs[1])?;
                Ok(vec![chosen])
            },
            vec![
                ArrayIrType::Array(ArrayType::new_static(DataType::I32, [2])),
                ArrayIrType::Array(ArrayType::new_static(DataType::I32, [2])),
                ArrayIrType::Dimension(DimensionType::new("m", DimensionBounds::non_negative(Some(8)).unwrap())),
                ArrayIrType::Dimension(DimensionType::new("n", DimensionBounds::non_negative(Some(8)).unwrap())),
            ],
        )
        .unwrap();
        assert_eq!(
            program.to_string(),
            indoc! {"
                lambda %0:i32[2], %1:i32[2], %2:dimension<m ∈ [0, 8)>, %3:dimension<n ∈ [0, 8)> .
                let %4:bool[2] = compare [direction=LessThan] %0 %1
                    %5:i32[2] = select %4 %0 %1
                    %6:bool[] = compare [direction=LessThan] %2 %3
                    %7:i32[2] = select %6 %5 %1
                in (%7)"},
        );
        assert_eq!(
            program.interpret(vec![
                ArrayIrValue::Array(Array::vector(vec![1i32, 9]).unwrap()),
                ArrayIrValue::Array(Array::vector(vec![4i32, 5]).unwrap()),
                ArrayIrValue::Dimension(DimensionValue::constant(2).unwrap()),
                ArrayIrValue::Dimension(DimensionValue::constant(6).unwrap()),
            ]),
            Ok(vec![ArrayIrValue::Array(Array::vector(vec![1i32, 5]).unwrap())]),
        );
        assert_eq!(
            program.interpret(vec![
                ArrayIrValue::Array(Array::vector(vec![1i32, 9]).unwrap()),
                ArrayIrValue::Array(Array::vector(vec![4i32, 5]).unwrap()),
                ArrayIrValue::Dimension(DimensionValue::constant(7).unwrap()),
                ArrayIrValue::Dimension(DimensionValue::constant(3).unwrap()),
            ]),
            Ok(vec![ArrayIrValue::Array(Array::vector(vec![4i32, 5]).unwrap())]),
        );
    }

    #[test]
    fn test_kernel_operation_reference_staging() {
        let r#type = ArrayIrType::Reference(ReferenceType::new(ArrayType::scalar(DataType::I32)));
        let (_, program) = TracingContext::<ArrayIrValue<Array>, KernelOperation>::trace(
            |inputs: Vec<Tracer<_>>| {
                let value = inputs[0].read()?;
                Ok(vec![inputs[0].swap(&value)?])
            },
            vec![r#type],
        )
        .unwrap();
        assert_eq!(
            program.to_string(),
            indoc! {"
                lambda %0:ref<i32[]> .
                let %1:i32[] = reference_read %0
                    %2:i32[] = reference_swap %0 %1
                in (%2)"},
        );
        let swap = program.instructions()[1].operation();
        let projected = swap
            .projected_payload::<ReferenceSwapOperation<ArrayType, ArrayIrType, ArrayReferenceTransform>>()
            .unwrap();
        assert_eq!(projected.name(), REFERENCE_SWAP_OPERATION_NAME);
        assert_eq!(swap, &KernelOperation::Portable(ArrayIrOperation::ReferenceSwap(ReferenceSwapOperation::new())));
        assert_eq!(swap.effects(), projected.effects());
    }

    #[test]
    fn test_kernel_operation_encode() {
        let call = KernelCallOperation::new(Grid::new(vec![]).unwrap(), vec![]).unwrap();
        let nested_call = KernelOperation::<TestExtension>::Call(call);
        assert_eq!(
            nested_call.encode(&[], &mut SerializationEncoder::new()),
            Err(SerializationError::unsupported(format!("nested `{KERNEL_CALL_OPERATION_NAME}`"))),
        );

        let extension = KernelOperation::Extension(TestExtension::HiddenKey { key: 42, exact: true });
        assert_eq!(
            extension.encode(&[], &mut SerializationEncoder::new()),
            Err(SerializationError::unsupported("kernel extension `hidden_key_extension`")),
        );

        let atomic_add = KernelOperation::<NoKernelExtension>::from(MaskedAtomicAddUpdateOperation::new());
        let wire = atomic_add.encode(&[], &mut SerializationEncoder::new()).unwrap();
        assert_eq!(wire, SerializedKernelOperation::MaskedAtomicAddUpdate);
        assert_eq!(serde_json::to_string(&wire).unwrap(), r#""MaskedAtomicAddUpdate""#);

        // Encoding tile operations clears attached transforms because access paths belong to the enclosing instruction.
        let transform = ArrayReferenceTransform::Index { axis: 0, index: ArrayReferenceTransformIndex::Static(1) };
        let tile_load = KernelOperation::<NoKernelExtension>::from(
            TileLoadOperation::new(vec![2], BoundaryPolicy::Masked)
                .unwrap()
                .with_transforms(vec![transform.clone()]),
        );
        let tile_load_wire = tile_load.encode(&[], &mut SerializationEncoder::new()).unwrap();
        assert_eq!(
            tile_load_wire,
            SerializedKernelOperation::TileLoad(TileLoadOperation::new(vec![2], BoundaryPolicy::Masked).unwrap()),
        );
        assert_eq!(
            serde_json::to_string(&tile_load_wire).unwrap(),
            r#"{"TileLoad":{"block_shape":[2],"boundary_policy":"Masked","requires_runtime_assertion":true}}"#,
        );

        let tile_store = KernelOperation::<NoKernelExtension>::from(
            TileStoreOperation::new(vec![2], BoundaryPolicy::InBounds)
                .unwrap()
                .with_transforms(vec![transform.clone()]),
        );
        assert_eq!(
            tile_store.encode(&[], &mut SerializationEncoder::new()),
            Ok(SerializedKernelOperation::TileStore(
                TileStoreOperation::new(vec![2], BoundaryPolicy::InBounds).unwrap(),
            )),
        );

        let window_mask =
            KernelOperation::<NoKernelExtension>::from(WindowMaskOperation::new().with_transforms(vec![transform]));
        assert!(matches!(
            window_mask.encode(&[], &mut SerializationEncoder::new()),
            Ok(SerializedKernelOperation::WindowMask(encoded)) if encoded.transforms().len() == 1,
        ));
    }

    #[test]
    fn test_kernel_operation_decode() {
        assert_eq!(
            KernelOperation::<NoKernelExtension>::decode(
                SerializedKernelOperation::MaskedAtomicAddUpdate,
                &[],
                &SerializationDecoder::new(Vec::new()),
            ),
            Ok(KernelOperation::MaskedAtomicAddUpdate(MaskedAtomicAddUpdateOperation::new())),
        );

        let tile_load = TileLoadOperation::new(vec![2], BoundaryPolicy::Masked).unwrap();
        assert_eq!(
            KernelOperation::<NoKernelExtension>::decode(
                SerializedKernelOperation::TileLoad(tile_load.clone()),
                &[],
                &SerializationDecoder::new(Vec::new()),
            ),
            Ok(KernelOperation::TileLoad(tile_load.clone())),
        );

        // Even an in-memory wire value carrying stale transforms clears them during decode.
        let transform = ArrayReferenceTransform::Index { axis: 0, index: ArrayReferenceTransformIndex::Static(1) };
        assert_eq!(
            KernelOperation::<NoKernelExtension>::decode(
                SerializedKernelOperation::TileLoad(tile_load.clone().with_transforms(vec![transform.clone()])),
                &[],
                &SerializationDecoder::new(Vec::new()),
            ),
            Ok(KernelOperation::TileLoad(tile_load)),
        );

        let tile_store = TileStoreOperation::new(vec![2], BoundaryPolicy::InBounds).unwrap();
        assert_eq!(
            KernelOperation::<NoKernelExtension>::decode(
                SerializedKernelOperation::TileStore(tile_store.clone().with_transforms(vec![transform.clone()])),
                &[],
                &SerializationDecoder::new(Vec::new()),
            ),
            Ok(KernelOperation::TileStore(tile_store)),
        );

        let window_mask = WindowMaskOperation::new().with_transforms(vec![transform]);
        assert_eq!(
            KernelOperation::<NoKernelExtension>::decode(
                SerializedKernelOperation::WindowMask(window_mask.clone()),
                &[],
                &SerializationDecoder::new(Vec::new()),
            ),
            Ok(KernelOperation::WindowMask(window_mask)),
        );

        // Deserialized tile operations whose block shapes exceed `MAX_DIMENSION_EXTENT` are rejected during decode.
        let oversized = MAX_DIMENSION_EXTENT + 1;
        let oversized_load_wire: SerializedKernelOperation = serde_json::from_value(serde_json::json!({
            "TileLoad": {
                "block_shape": [oversized],
                "boundary_policy": "Masked",
                "requires_runtime_assertion": true,
            },
        }))
        .unwrap();
        assert_eq!(
            KernelOperation::<NoKernelExtension>::decode(
                oversized_load_wire,
                &[],
                &SerializationDecoder::new(Vec::new()),
            ),
            Err(SerializationError::Program(ProgramError::Type(TypeError::invalid(format!(
                "`{TILE_LOAD_OPERATION_NAME}` block shape exceeds the canonical dimension width",
            ))))),
        );

        let oversized_store_wire: SerializedKernelOperation = serde_json::from_value(serde_json::json!({
            "TileStore": {
                "block_shape": [oversized],
                "boundary_policy": "InBounds",
                "requires_runtime_assertion": true,
            },
        }))
        .unwrap();
        assert_eq!(
            KernelOperation::<NoKernelExtension>::decode(
                oversized_store_wire,
                &[],
                &SerializationDecoder::new(Vec::new()),
            ),
            Err(SerializationError::Program(ProgramError::Type(TypeError::invalid(format!(
                "`{TILE_STORE_OPERATION_NAME}` block shape exceeds the canonical dimension width",
            ))))),
        );
    }

    #[test]
    fn test_kernel_operation_encode_operation_key() {
        let call = KernelCallOperation::new(Grid::new(vec![]).unwrap(), vec![]).unwrap();
        let nested_call = KernelOperation::<TestExtension>::Call(call);
        let call_key = nested_call.encode_operation_key(&[], &mut SemanticKeyEncoder::new()).unwrap();
        assert_eq!(
            serde_json::to_string(&call_key).unwrap(),
            r#"{"Call":{"grid":[],"parameters":[],"coordinates":[],"prefetch":[]}}"#,
        );

        let atomic_add = KernelOperation::<NoKernelExtension>::from(MaskedAtomicAddUpdateOperation::new());
        let wire = atomic_add.encode(&[], &mut SerializationEncoder::new()).unwrap();
        assert_eq!(
            atomic_add.encode_operation_key(&[], &mut SemanticKeyEncoder::new()),
            Ok(KernelOperationKey::Wire(wire)),
        );

        // Exact versioned byte encoding for extension payloads.
        let extension = KernelOperation::Extension(TestExtension::HiddenKey { key: 42, exact: true });
        let mut expected_extension_bytes = b"test.hidden_key_extension\0v1\0".to_vec();
        expected_extension_bytes.extend_from_slice(&42u32.to_le_bytes());
        assert_eq!(
            extension.encode_operation_key(&[], &mut SemanticKeyEncoder::new()),
            Ok(KernelOperationKey::Extension(expected_extension_bytes)),
        );

        let unkeyed = KernelOperation::Extension(TestExtension::HiddenKey { key: 42, exact: false });
        assert_eq!(
            unkeyed.encode_operation_key(&[], &mut SemanticKeyEncoder::new()),
            Err(SerializationError::Type(TypeError::invalid(
                "kernel extension `hidden_key_extension` has no exact semantic identity contract",
            ))),
        );

        // Dimension identities in extension payloads receive canonical indices in occurrence order, independent of
        // nominal names.
        let rows = DimensionVariable::new("rows", DimensionBounds::positive(Some(8)).unwrap());
        let columns = DimensionVariable::new("columns", DimensionBounds::positive(Some(16)).unwrap());
        let renamed_rows = DimensionVariable::new("m", DimensionBounds::positive(Some(8)).unwrap());
        let renamed_columns = DimensionVariable::new("n", DimensionBounds::positive(Some(16)).unwrap());

        let encode_sequence = |first: &DimensionVariable, second: &DimensionVariable| {
            let mut encoder = SemanticKeyEncoder::new();
            let first_key = KernelOperation::Extension(TestExtension::Dimension(first.clone()))
                .encode_operation_key(&[], &mut encoder)
                .unwrap();
            let second_key = KernelOperation::Extension(TestExtension::Dimension(second.clone()))
                .encode_operation_key(&[], &mut encoder)
                .unwrap();
            let repeated_first_key = KernelOperation::Extension(TestExtension::Dimension(first.clone()))
                .encode_operation_key(&[], &mut encoder)
                .unwrap();
            (first_key, second_key, repeated_first_key)
        };

        let expected_index_key = |index: usize| {
            let mut bytes = b"test.dimension\0v1\0".to_vec();
            bytes.extend_from_slice(&index.to_le_bytes());
            KernelOperationKey::Extension(bytes)
        };

        let (first_key, second_key, repeated_first_key) = encode_sequence(&rows, &columns);
        assert_eq!(first_key, expected_index_key(0));
        assert_eq!(second_key, expected_index_key(1));
        assert_eq!(repeated_first_key, expected_index_key(0));
        assert_eq!(encode_sequence(&renamed_rows, &renamed_columns), (first_key, second_key, repeated_first_key));
    }

    #[test]
    fn test_serialized_kernel_operation() {
        let wait = SerializedKernelOperation::Wait;
        assert_eq!(wait.clone(), SerializedKernelOperation::Wait);
        assert_ne!(wait, SerializedKernelOperation::AsyncCopy);
        assert_eq!(format!("{wait:?}"), "Wait");
        assert_eq!(serde_json::to_string(&wait).unwrap(), r#""Wait""#);
        assert_eq!(serde_json::from_str::<SerializedKernelOperation>(r#""Wait""#).unwrap(), wait);

        let tile_load =
            SerializedKernelOperation::TileLoad(TileLoadOperation::new(vec![4], BoundaryPolicy::Masked).unwrap());
        let tile_load_json = serde_json::to_string(&tile_load).unwrap();
        assert_eq!(
            tile_load_json,
            r#"{"TileLoad":{"block_shape":[4],"boundary_policy":"Masked","requires_runtime_assertion":true}}"#,
        );
        assert_eq!(serde_json::from_str::<SerializedKernelOperation>(&tile_load_json).unwrap(), tile_load);

        // Deserialization rejects unknown variants and unknown payload fields.
        assert!(
            serde_json::from_str::<SerializedKernelOperation>(r#"{"Extension":[1,2]}"#)
                .unwrap_err()
                .to_string()
                .starts_with("unknown variant `Extension`"),
        );
        assert!(
            serde_json::from_value::<SerializedKernelOperation>(serde_json::json!({
                "TileLoad": {
                    "block_shape": [4],
                    "boundary_policy": "Masked",
                    "requires_runtime_assertion": true,
                    "extra": 1,
                },
            }))
            .unwrap_err()
            .to_string()
            .starts_with("unknown field `extra`"),
        );
    }

    #[test]
    fn test_kernel_operation_key() {
        let wire = KernelOperationKey::Wire(SerializedKernelOperation::Wait);
        assert_eq!(wire.clone(), KernelOperationKey::Wire(SerializedKernelOperation::Wait));
        assert_eq!(format!("{wire:?}"), "Wire(Wait)");
        assert_eq!(serde_json::to_string(&wire).unwrap(), r#"{"Wire":"Wait"}"#);

        let scalar = ArrayIrType::Array(ArrayType::scalar(DataType::F32));
        let portable = KernelOperation::<NoKernelExtension>::from(ArrayOperation::Add(AddOperation::new()))
            .encode_operation_key(&[scalar.clone(), scalar], &mut SemanticKeyEncoder::new())
            .unwrap();
        assert_ne!(portable, wire);

        let call = KernelCallOperation::new(Grid::new(vec![]).unwrap(), vec![]).unwrap();
        let call_key = KernelOperationKey::Call(Box::new(call.encode_key(&mut SemanticKeyEncoder::new()).unwrap()));
        assert_eq!(
            serde_json::to_string(&call_key).unwrap(),
            r#"{"Call":{"grid":[],"parameters":[],"coordinates":[],"prefetch":[]}}"#,
        );

        let extension = KernelOperationKey::Extension(vec![1, 2, 3]);
        assert_eq!(extension.clone(), KernelOperationKey::Extension(vec![1, 2, 3]));
        assert_ne!(extension, KernelOperationKey::Extension(vec![1, 2, 4]));
        assert_eq!(format!("{extension:?}"), "Extension([1, 2, 3])");
        assert_eq!(serde_json::to_string(&extension).unwrap(), r#"{"Extension":[1,2,3]}"#);
    }

    #[test]
    fn test_admits_completion() {
        const PORTABLE_WAIT: bool = admits_completion(None, false, None, false);
        const PORTABLE_COMMITTED_WAIT: bool = admits_completion(None, true, None, false);
        const PORTABLE_COMMIT: bool = admits_completion(None, false, None, true);
        const PORTABLE_COMMITTED_COMMIT: bool = admits_completion(None, true, None, true);
        const {
            assert!(PORTABLE_WAIT);
            assert!(!PORTABLE_COMMITTED_WAIT);
            assert!(!PORTABLE_COMMIT);
            assert!(!PORTABLE_COMMITTED_COMMIT);
        }

        let default = KernelExtensionCompletionProtocol::default();
        let relaxed = KernelExtensionCompletionProtocol::new("mosaic_gpu.tmem");
        let strict = relaxed.with_required_commit();

        assert!(!admits_completion(None, false, Some(default), false));
        assert!(!admits_completion(None, false, Some(default), true));
        assert!(!admits_completion(Some(default), false, None, false));
        assert!(!admits_completion(Some(default), false, None, true));

        assert!(admits_completion(Some(relaxed), false, Some(relaxed), true));
        assert!(admits_completion(Some(relaxed), true, Some(relaxed), true));
        assert!(admits_completion(Some(relaxed), false, Some(relaxed), false));
        assert!(admits_completion(Some(relaxed), true, Some(relaxed), false));

        assert!(!admits_completion(Some(relaxed), false, Some(strict), false));
        assert!(!admits_completion(Some(relaxed), false, Some(default), false));
        assert!(admits_completion(Some(strict), false, Some(strict), true));
        assert!(!admits_completion(Some(strict), true, Some(strict), true));
        assert!(!admits_completion(Some(strict), false, Some(strict), false));
        assert!(admits_completion(Some(strict), true, Some(strict), false));
    }
}
