//! Kernel operation families over the canonical array, dimension, and reference universe.
//!
//! A kernel body is an ordinary [`Program`](ryft_core::Program) whose instructions are [`KernelOperation`]s. This
//! family embeds the portable [`ArrayIrOperation`] family without copying its primitive variants or redefining their
//! semantics, and adds the operations that this crate owns (i.e., [`KernelCallOperation`], [`ScratchOperation`],
//! [`TileLoadOperation`], [`TileStoreOperation`], [`AsyncCopyOperation`], [`WaitOperation`], [`MaskedLoadOperation`],
//! [`MaskedStoreOperation`], [`MaskedSwapOperation`], [`MaskedAtomicAddUpdateOperation`], and [`WindowMaskOperation`]).
//! Every variant uses [`ArrayIrType`] and retains the [`Effects`](ryft_core::Effects), reference identities, region
//! contracts, and diagnostics of its payload. [`KernelOperation`] identifies the previous value returned by
//! [`ReferenceSwapOperation`] and [`MaskedSwapOperation`] so that validation can classify swaps with unused results as
//! stores. Extension operations retain their declared reference accesses even if their results are unused.
//!
//! # Extensions
//!
//! Compilers supply a typed family of target-specific operations by implementing [`KernelExtension`]. Its
//! [`KernelExtensionMemorySemantics`] classification specifies when the reference accesses of an extension operation
//! complete, and its semantic key identifies the operation exactly. [`NoKernelExtension`] makes the extension branch
//! uninhabited for portable kernels, and [`KernelOperation::map_extension`] converts only the extension payload when a
//! kernel moves to another execution integration. Membership in an operation family alone is not target admission,
//! because kernel validation and compiler capability checks still determine which operations a particular kernel
//! may contain.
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
    ArrayReference, ArrayReferenceTransform, ArraySliceAxis, ArrayType, AssertOperation, BatchingError, CallOperation,
    CastOperation, CompareOperation, CompositeOperation, CompositeTransposeOperation, ConcatenateOperation,
    Concretizable, ConditionOperation, ConstantOperation, Context, CustomCallOperation, DataType,
    DimensionAddOperation, DimensionDivOperation, DimensionFromScalarOperation, DimensionMaxOperation,
    DimensionMinOperation, DimensionMulOperation, DimensionOperation, DimensionPowOperation, DimensionRemOperation,
    DimensionSizeOperation, DimensionSubOperation, DimensionToScalarOperation, DimensionType, DimensionValue,
    DimensionVariable, Domain, DynamicBroadcastOperation, DynamicReshapeOperation, DynamicSliceOperation,
    FillLikeOperation, InterpretableOperation, InterpretationDriver, IotaLikeOperation, IotaOperation,
    LiftedCustomRules, LinearCallOperation, MAX_DIMENSION_EXTENT, OneLikeOperation, OneOperation, Operation,
    OperationProjection, OperationProvider, PadOperation, ParallelAllGatherOperation, ParallelAllToAllOperation,
    ParallelBroadcastOperation, ParallelCastOperation, ParallelPermuteOperation, ParallelRaggedAllToAllOperation,
    ParallelSumScatterOperation, ParallelVaryOperation, PartialEvaluationContext, PartialEvaluationDriver,
    PartialEvaluationValue, PrintOperation, ProgramError, ReferenceAccessDescriptor, ReferenceAccessOperation,
    ReferenceAddUpdateOperation, ReferenceAtomicAddUpdateOperation, ReferenceDischargeContext,
    ReferenceDischargeDriver, ReferenceDischargePolicy, ReferenceDischargeValue, ReferenceDischargeableOperation,
    ReferenceFreezeOperation, ReferenceNewOperation, ReferenceReadOperation, ReferenceSwapOperation,
    ReferenceWriteOperation, RegionInterface, RematerializeOperation, RngBitGeneratorOperation, SaturatingSubOperation,
    ScanOperation, SelectOperation, SemanticKeyEncoder, SemanticKeyOperation, SerializedArrayIrOperation,
    ShardMapOperation, StopGradientOperation, TagOperation, TypeError, Typed, WhileOperation, ZeroLikeOperation,
    ZeroOperation,
};
use ryft_macros::Operation;

use crate::calls::{KernelCallOperation, KernelCallOperationKey};
use crate::indexing::{TILE_LOAD_OPERATION_NAME, TILE_STORE_OPERATION_NAME, TileLoadOperation, TileStoreOperation};
use crate::memory::{
    AsyncCopyOperation, MaskedAtomicAddUpdateOperation, MaskedLoadOperation, MaskedStoreOperation, MaskedSwapOperation,
    ScratchOperation, SerializedScratchOperation, WaitOperation, WindowMaskOperation,
};

/// Initialization and lifetime behavior not implied by ordinary reference effects. Access modes, aliases, and allocated
/// referents come exclusively from canonical operation effects and types. This descriptor specifies when those accesses
/// complete, and it does not declare an independent memory model.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum KernelExtensionMemorySemantics {
    /// All declared accesses complete synchronously, and reference views retain their canonical alias semantics.
    Synchronous,

    /// Suspends the only program of a launch until the other devices of its group have run their steps. The declared
    /// reads publish parameters, and the declared writes stand for the complete arrays that the group stores in the
    /// meantime. Refer to [`PeerKernel::exchange_points`](crate::PeerKernel::exchange_points) for the restrictions.
    Exchange,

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

    /// Observes a pending completion token of the declared protocol. The token and its writes remain pending until the
    /// wait. The compiler enforces hardware group counts and any additional commit ordering.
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
/// Use a name scoped to the compiler (e.g., `mosaic_gpu.tmem`) for its own protocol. Selecting [`Default`] explicitly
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
    /// Creates a protocol named `name` whose tokens may be committed any number of times, including none, before
    /// their wait.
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
    /// compiler from completing the tokens of another, which is why it starts with the namespace of the compiler that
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

/// A slice of a local allocation accessed by a [kernel extension](KernelExtension). The slice spans every axis except
/// one, along which it covers `size` consecutive elements. Its start can be fixed or selected at runtime by a scalar
/// input of the operation. All selections share the allocation's identity and lifetime.
///
/// For example, `KernelReferenceSlice::new(1, 4, 2).with_index(KernelSliceIndex { input: 2, stride: 4, count: 3 })`
/// selects columns `4..6`, `8..10` or `12..14` according to input 2. With the index unknown, [`Self::axes`] covers
/// columns `4..14`, including the gaps. A write initializes only the selected columns.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct KernelReferenceSlice {
    /// Axis along which the operation selects a slice.
    axis: usize,

    /// First selected coordinate when the index is zero or absent.
    start: usize,

    /// Number of consecutive coordinates in each slice.
    size: usize,

    /// Runtime index that offsets the start, or `None` for a fixed slice.
    index: Option<KernelSliceIndex>,
}

impl KernelReferenceSlice {
    /// Selects `size` consecutive elements starting at `start` along `axis`. [`Self::axes`] checks the bounds against
    /// the allocation.
    pub const fn new(axis: usize, start: usize, size: usize) -> Self {
        Self { axis, start, size, index: None }
    }

    /// Returns this slice with its start offset at runtime by the value of `index` times its stride.
    pub const fn with_index(self, index: KernelSliceIndex) -> Self {
        Self { index: Some(index), ..self }
    }

    /// Returns the axis along which the slice is selected.
    pub const fn axis(&self) -> usize {
        self.axis
    }

    /// Returns the start before adding the runtime offset.
    pub const fn start(&self) -> usize {
        self.start
    }

    /// Returns the number of consecutive elements selected along [`Self::axis`].
    pub const fn size(&self) -> usize {
        self.size
    }

    /// Returns the runtime index, or [`None`] for a fixed slice.
    pub const fn index(&self) -> Option<KernelSliceIndex> {
        self.index
    }

    /// Checks the index input of this operation, if any. [`Self::axes`] checks the value of the index.
    ///
    /// # Errors
    ///
    /// Returns a [`TypeError`] if the input is missing or is not a `U32` scalar.
    pub fn validate_index(&self, inputs: &[ArrayIrType]) -> Result<(), TypeError> {
        if let Some(KernelSliceIndex { input, .. }) = self.index {
            let valid = matches!(inputs.get(input), Some(ArrayIrType::Array(array)) if Self::is_index(array));
            if !valid {
                return Err(Self::invalid_index(input));
            }
        }
        Ok(())
    }

    /// Returns the selected coordinates on each axis of `root`. With [`None`], returns the smallest contiguous interval
    /// enclosing all possible selections on the sliced axis. Even for a known index, every selection must fit the
    /// allocation.
    ///
    /// # Errors
    ///
    /// Returns a [`TypeError`] for a dynamic shape, invalid axis, zero size or count, an unrepresentable
    /// or out-of-bounds selection, or an index supplied for a fixed slice.
    pub fn axes(&self, root: &ArrayType, index: Option<usize>) -> Result<Vec<ArraySliceAxis>, TypeError> {
        let mut axes = root
            .shape()
            .dimensions()
            .iter()
            .map(|dimension| dimension.value().map(|extent| ArraySliceAxis::new(0, extent, 1)))
            .collect::<Option<Vec<_>>>()
            .ok_or_else(|| TypeError::invalid("kernel reference slice requires a static shape"))?;
        let axis = axes.get_mut(self.axis).ok_or_else(|| {
            TypeError::invalid(format!("kernel reference slice axis {} is outside 0..{}", self.axis, root.rank()))
        })?;

        let (stride, count) = self.index.map_or((1, 1), |index| (index.stride, index.count));
        if self.size == 0 || count == 0 {
            return Err(TypeError::invalid("kernel reference slice size and count must be positive"));
        }
        if u32::try_from(count - 1).is_err() {
            return Err(TypeError::invalid("kernel reference slice index range exceeds `U32`"));
        }

        let end = (count - 1)
            .checked_mul(stride)
            .and_then(|offset| self.start.checked_add(offset))
            .and_then(|start| start.checked_add(self.size))
            .filter(|&end| end <= axis.size())
            .ok_or_else(|| {
                TypeError::invalid(format!("kernel reference slice exceeds axis {} of `{}`", self.axis, root))
            })?;

        *axis = if let Some(index) = index {
            if self.index.is_none() {
                return Err(TypeError::invalid("fixed kernel reference slice does not accept an index"));
            }
            if index >= count {
                return Err(TypeError::invalid(format!("kernel reference slice index {index} is outside 0..{count}")));
            }

            // Checking the last slice above also bounds the arithmetic for every earlier start.
            ArraySliceAxis::new(self.start + index * stride, self.size, 1)
        } else {
            ArraySliceAxis::new(self.start, end - self.start, 1)
        };

        Ok(axes)
    }

    /// Returns a view of the selected elements in `reference` using the operation's eager `inputs`. Deriving the view
    /// does not read the allocation.
    ///
    /// # Errors
    ///
    /// Returns a [`ProgramError`] if `reference` is a view, if the index cannot be read as a `U32` scalar,
    /// if [`Self::axes`] rejects the selection or if the reference cannot represent the slice.
    pub fn select(
        &self,
        reference: &ArrayReference<Array>,
        inputs: &[ArrayIrValue<Array>],
    ) -> Result<ArrayReference<Array>, ProgramError> {
        if !reference.path().is_root() {
            return Err(TypeError::invalid("kernel reference slice requires a whole allocation").into());
        }

        let index = if let Some(KernelSliceIndex { input, .. }) = self.index {
            match inputs.get(input) {
                Some(ArrayIrValue::Array(value)) if Self::is_index(&value.r#type()) => Some(value.concretize()?),
                _ => return Err(Self::invalid_index(input).into()),
            }
        } else {
            None
        };

        let axes = self.axes(reference.r#type().referent(), index)?;

        reference.with_transform(ArrayReferenceTransform::Slice { axes })
    }

    /// Checks the scalar type before concretization, which would also accept other integer types.
    fn is_index(array: &ArrayType) -> bool {
        array.rank() == 0 && array.data_type() == DataType::U32
    }

    /// Reports the same input requirement during verification and eager selection.
    fn invalid_index(input: usize) -> TypeError {
        TypeError::invalid(format!("kernel reference slice requires a `U32` scalar at input {input}"))
    }
}

/// Runtime index of a [`KernelReferenceSlice`]. The named fields keep the stride and the count apart, since a slice
/// with the two exchanged can still be valid.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct KernelSliceIndex {
    /// Position of the operation's input that supplies the index as a `U32` scalar.
    pub input: usize,

    /// Distance between consecutive starts. A zero stride reserves the same storage for every index (e.g., when reading
    /// different fields of a packed tile).
    pub stride: usize,

    /// Number of possible starts. The index must lie in `0..count`.
    pub count: usize,
}

/// Family of extra operations that a kernel body may use in addition to the portable ones. Every target shares the
/// portable operations of [`KernelOperation`]. A compiler can supply an extension family for instructions that the
/// portable operations cannot express, such as the tensor memory and tensor core instructions of recent NVIDIA GPUs.
/// The implementing type is typically an enum with one variant per instruction. A kernel body uses these operations
/// through [`KernelOperation::Extension`]. A kernel that only uses portable operations needs no implementation, because
/// [`NoKernelExtension`], which has no operations at all, is the default extension.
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
///   - [`read_condition_input`](Self::read_condition_input) can identify a Boolean input that decides whether an update
///     reads the previous value.
///   - [`reference_slice`](Self::reference_slice) can narrow an access to a range within a local allocation.
///   - [`replay_cost`](Self::replay_cost) bounds the work of interpreting the operation on the host, which
///     [`KernelDefinition::interpret_interleavings`](crate::KernelDefinition::interpret_interleavings) needs in order
///     to explore execution orders.
///
/// By default, the declared accesses apply in full. An operation that omits a required semantic key, memory contract
/// or replay bound is rejected by whatever needs that description. An extension whose kernels should also run in the
/// host interpreter additionally implements [`InterpretableOperation`].
///
/// An implementation states what its operations mean and is trusted to state it correctly. It does not state that a
/// particular device supports them, so a compiler must still validate the exact architecture, instruction capabilities,
/// and resource requirements before compiling an extension operation.
///
/// No function of this trait needs the `'static` bound. It is here for the host interpreter, which binds operations
/// through [`Context::bind`] together with [`AttachedRegions`](ryft_core::AttachedRegions) that are borrowed for an
/// arbitrary lifetime. The extension must outlive that lifetime, and the compiler cannot conclude that from the bounds
/// of [`Context::bind`] when the operation type is a [`KernelOperation`] over a generic extension. A `'static`
/// extension outlives every lifetime, and extensions are plain data that own their payload, so the bound costs
/// implementations nothing.
pub trait KernelExtension:
    'static + ReferenceAccessOperation<Type = ArrayIrType, Transform = ArrayReferenceTransform>
{
    /// Returns an exact, versioned encoding of this operation's semantic payload. The encoding must include an
    /// unambiguous owner namespace and schema version, every instruction mode and semantic option, and exact
    /// floating-point bits. It must not depend on diagnostic formatting or addresses. Inputs, results, regions, and
    /// their types are encoded by the enclosing kernel. An implementation encodes every type identity that it stores as
    /// the index that `identity` returns for it, and never by its nominal name. The enclosing kernel numbers the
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
    /// Returns a [`TypeError`] when this extension operation declares no initialization contract or cannot classify its
    /// memory semantics.
    fn memory_semantics(&self) -> Result<KernelExtensionMemorySemantics, TypeError> {
        Err(TypeError::invalid(format!("kernel extension `{}` has no initialization contract", self.name())))
    }

    /// Returns the index of the scalar Boolean input that controls all
    /// [`ReadWrite`](ryft_core::ReferenceAccessMode::ReadWrite) accesses of this operation. When the input is `false`,
    /// these accesses only write and the affected elements can be uninitialized. With the default [`None`], they always
    /// read the previous value.
    ///
    /// The condition affects only the read of the previous value. The operation still writes the selected elements
    /// and reserves them until completion. Other access modes retain their declared behavior.
    fn read_condition_input(&self) -> Option<usize> {
        None
    }

    /// Returns the part of reference input `input_index` that this operation accesses. The default [`None`] preserves
    /// the declared access. A slice requires an untransformed access to a whole local allocation. Releasing the
    /// allocation always consumes it in full.
    ///
    /// Encode the slice in [`Self::semantic_key`]. An interpreter can use [`KernelReferenceSlice::select`] to resolve
    /// it. The compiler must ensure that every runtime index lies in the declared range before use.
    fn reference_slice(&self, input_index: usize) -> Option<KernelReferenceSlice> {
        let _ = input_index;
        None
    }

    /// Returns an upper bound on the number of host replay steps that any binding of this operation takes, or [`None`]
    /// when no bound is known. A replay step is an operation binding or a region entry, as counted by
    /// [`KernelDefinition::interpret_with_options`](crate::KernelDefinition::interpret_with_options). The bound covers
    /// the binding of this operation and every binding and region entry that its interpretation rule performs through
    /// its interpretation driver, including those of the operations that it binds, so it is at least 1. It also covers
    /// a binding that fails after its rule bound further operations (e.g., to produce a diagnostic), because otherwise
    /// such an order would exhaust its planned budget and report a step limit instead of its own error. It must not
    /// depend on the inputs of the binding, because
    /// [`KernelDefinition::interpret_interleavings`](crate::KernelDefinition::interpret_interleavings) plans the replay
    /// cost of every order from it before any order runs. The default is [`None`], with which the explorer rejects the
    /// operation before exploration, because an interpretation rule may bind any number of further operations.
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

/// Kernel body operation with a canonical portable family and an extension family that a compiler owns.
///
/// The extension family must implement [`KernelExtension`], even for a single operation outside a
/// [`KernelDefinition`](crate::KernelDefinition). The default [`NoKernelExtension`] leaves [`Self::Extension`]
/// uninhabited. Use [`Self::Portable`] for ordinary [`ArrayIrOperation`]s.
///
/// Describing reference accesses alone does not make an operation family a kernel extension.
///
/// ```compile_fail,E0277
/// # use ryft_core::{ArrayIrType, ArrayReferenceTransform, ReferenceAccessOperation};
/// # use ryft_kernels::KernelOperation;
/// fn wrap<E>(operation: E) -> KernelOperation<E>
/// where
///     E: ReferenceAccessOperation<Type = ArrayIrType, Transform = ArrayReferenceTransform>,
/// {
///     KernelOperation::Extension(operation)
/// }
/// ```
///
/// All variants use [`ArrayIrType`] and retain their payload's effects, reference identities, region contracts, and
/// diagnostics. The extension has no implicit conversion into portable operations and no fallback interpretation.
/// Construct an extension explicitly with [`KernelOperation::Extension`]. Backend selection is not stored here.
///
/// `#[derive(Operation)]` implements the [`Operation`] contract, reference access layout, interpretation, partial
/// evaluation, payload projection, collective and lockstep contracts, guard provider, and payload conversions. The
/// `#[ryft(family)]` marker on [`Portable`](Self::Portable) declares a nested family of the same type universe, so that
/// payload projection and guard provision delegate through it.
///
/// Partial evaluation uses [`ArrayIrOperation::partially_evaluate_in_family`] for portable operations. Portable
/// [`CallOperation`]s stay whole and share their callees, and staged parents clear their function meshes.
/// [`KernelCallOperation`] specializes eligible scalar prefetch inputs and runs on the known side if all its inputs are
/// known. Target extensions and operations that require a kernel invocation remain residual, while direct memory
/// accesses follow the active reference placement.
///
/// Programs over this family without an extension can be differentiated in forward and reverse mode.
/// [`Call`](Self::Call) derives new kernels from the body of its kernel (refer to
/// [`differentiation`](crate::differentiation)). [`Composite`](Self::Composite) uses its own rules, which can call
/// kernels, so it is the way to supply the gradient of a kernel. Composites in [`Portable`](Self::Portable) cannot be
/// differentiated in such programs, because their rules only support array operations. A kernel body can contain
/// neither [`Composite`](Self::Composite) nor [`CompositeTranspose`](Self::CompositeTranspose), and neither of them can
/// be serialized.
///
/// Outer reference discharge passes [`Call`](Self::Call) through with pure outer value inputs and its local body
/// references intact, and rejects all other kernel operations outside their owning call.
///
/// Batching delegates [`Portable`](Self::Portable) to the array IR rules that support regions owned by this family.
/// [`Call`](Self::Call) batches its complete kernel, including the grid and block mappings. Operations inside a kernel
/// body and target extensions require that enclosing call.
// Keep `Portable` inline so that pattern matching across kernel passes and backends stays direct and allocation-free.
// This is what results in the need for `#[allow(clippy::large_enum_variant)]` here.
#[allow(clippy::large_enum_variant)]
#[derive(Clone, Debug, PartialEq, Eq, Hash, Operation)]
#[ryft(
    crate = "ryft_core",
    type(ArrayIrType),
    constant(ArrayIrValue<Array>),
    dispatch(access(ArrayReferenceTransform), partial_evaluation, batching),
)]
pub enum KernelOperation<Extension: KernelExtension = NoKernelExtension> {
    #[ryft(
        family,
        collective,
        lockstep,
        partial_evaluation = ArrayIrOperation::partially_evaluate_in_family,
        split_on_residual_demand = ArrayIrOperation::split_on_residual_demand_in_family,
        batching_error = Self::unsupported_portable_batch,
    )]
    Portable(ArrayIrOperation<Array>),
    Call(KernelCallOperation),
    #[ryft(batching_error = Self::requires_kernel_call)]
    Scratch(ScratchOperation),
    #[ryft(batching_error = Self::requires_kernel_call)]
    TileLoad(TileLoadOperation),
    #[ryft(batching_error = Self::requires_kernel_call)]
    TileStore(TileStoreOperation),
    #[ryft(batching_error = Self::requires_kernel_call)]
    AsyncCopy(AsyncCopyOperation),
    #[ryft(batching_error = Self::requires_kernel_call)]
    Wait(WaitOperation),
    #[ryft(batching_error = Self::requires_kernel_call)]
    MaskedLoad(MaskedLoadOperation),
    #[ryft(batching_error = Self::requires_kernel_call)]
    MaskedStore(MaskedStoreOperation),
    #[ryft(batching_error = Self::requires_kernel_call)]
    MaskedSwap(MaskedSwapOperation),
    #[ryft(batching_error = Self::requires_kernel_call)]
    MaskedAtomicAddUpdate(MaskedAtomicAddUpdateOperation),
    #[ryft(batching_error = Self::requires_kernel_call)]
    WindowMask(WindowMaskOperation),
    #[ryft(partial_evaluation = Self::residualize_extension, batching_error = Self::requires_kernel_call)]
    Extension(Extension),
    #[ryft(collective, composite, lockstep)]
    Composite(CompositeOperation<ArrayIrValue<Array>, KernelOperation<Extension>>),
    #[ryft(collective)]
    CompositeTranspose(CompositeTransposeOperation<ArrayIrValue<Array>, KernelOperation<Extension>>),
}

impl KernelOperation<NoKernelExtension> {
    /// Returns this portable operation unchanged in a family with the specified [`KernelExtension`].
    ///
    /// # Panics
    ///
    /// Panics if this operation is [`Self::Composite`] or [`Self::CompositeTranspose`], which
    /// [`Self::map_extension`] cannot convert. A kernel body never contains them.
    #[inline]
    pub fn with_extension<Extension: KernelExtension>(self) -> KernelOperation<Extension> {
        self.map_extension(|extension| match extension {}).unwrap()
    }
}

impl<Extension: KernelExtension> KernelOperation<Extension> {
    /// Converts this operation to another [`KernelExtension`] family. Calls `map` only for [`Self::Extension`] and
    /// preserves every other variant unchanged.
    ///
    /// # Errors
    ///
    /// Returns the [`ProgramError`] produced by `map` when this operation is [`Self::Extension`] and the conversion
    /// rejects its payload, or [`ProgramError::UnsupportedOperation`] when it is [`Self::Composite`] or
    /// [`Self::CompositeTranspose`], because their rules are programs with the original extension.
    #[inline]
    pub fn map_extension<Other: KernelExtension>(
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
            Self::Composite(_) | Self::CompositeTranspose(_) => {
                return Err(ProgramError::UnsupportedOperation {
                    message: format!("cannot convert the rules of `{}` to another kernel extension", self.name()),
                });
            }
        })
    }

    /// Returns whether this operation is a swap. A swap returns the previous value of the selected view as its only
    /// output and can omit the read when that value is unused. Extension operations retain their declared accesses even
    /// when their effects match those of a swap.
    #[inline]
    pub(crate) const fn is_swap(&self) -> bool {
        matches!(self, Self::Portable(ArrayIrOperation::ReferenceSwap(_)) | Self::MaskedSwap(_))
    }

    /// Returns whether a peer protocol suspends the body at this operation.
    #[inline]
    pub(crate) fn is_exchange(&self) -> bool {
        matches!(self, Self::Extension(extension)
            if matches!(extension.memory_semantics(), Ok(KernelExtensionMemorySemantics::Exchange)))
    }

    /// Keeps a target operation inside its owning kernel even when all inputs are known.
    fn residualize_extension<C: Context<Type = ArrayIrType, Operation = Self>, D: PartialEvaluationDriver<C>>(
        extension: &Extension,
        operation: &Self,
        context: &PartialEvaluationContext<C>,
        driver: &D,
        inputs: &[PartialEvaluationValue<C::Value>],
    ) -> Result<Vec<PartialEvaluationValue<C::Value>>, ProgramError> {
        let _ = extension;
        context.residualize(operation.clone(), driver.region_programs(), inputs)
    }

    /// Reports a portable operation whose batching rule cannot run in a kernel program.
    fn unsupported_portable_batch(&self) -> BatchingError {
        BatchingError::UnsupportedOperation {
            message: format!("batching `{}` in a kernel program is not supported", self.name()),
        }
    }

    /// Reports a kernel body operation batched without its enclosing call.
    fn requires_kernel_call(&self) -> BatchingError {
        BatchingError::UnsupportedOperation {
            message: format!("kernel operation `{}` must be batched through its complete kernel call", self.name()),
        }
    }
}

impl<Extension: KernelExtension, C, P> ReferenceDischargeableOperation<C, P> for KernelOperation<Extension>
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
        // The caller passes values into the kernel and gets values back. The kernel manages its own references, so we
        // reject reference inputs and rebuild the call with its body unchanged. Individual operations inside the body
        // must be handled by the kernel that owns them.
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

impl<Extension: KernelExtension> OperationProjection<ArrayType> for KernelOperation<Extension> {
    type Projected = ArrayOperation<Array>;
}

impl<Extension: KernelExtension> OperationProjection<DimensionType> for KernelOperation<Extension> {
    type Projected = DimensionOperation<DimensionValue>;
}

/// Implements an operation provider on [`KernelOperation`] by delegating to [`ArrayIrOperation`].
macro_rules! impl_operation_provider_for_kernel_operation {
    // Delegates provider selection and validation to the embedded array IR family and wraps the result in `Portable`.
    ($request:ty $(,)?) => {
        impl<Extension: KernelExtension> OperationProvider<ArrayIrType, $request> for KernelOperation<Extension> {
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

impl_operation_provider_for_kernel_operation!(ZeroOperation<ArrayIrType>);
impl_operation_provider_for_kernel_operation!(OneOperation<ArrayIrType>);
impl_operation_provider_for_kernel_operation!(AddOperation<ArrayIrType>);

/// Implements the lift of one canonical payload into the portable variant of the kernel operation family.
macro_rules! impl_from_for_kernel_operation {
    // Lifts the payload through its existing array IR conversion, which preserves its normalization.
    ($operation:ty $(,)?) => {
        impl<Extension: KernelExtension> From<$operation> for KernelOperation<Extension> {
            #[inline]
            fn from(operation: $operation) -> Self {
                Self::Portable(operation.into())
            }
        }
    };
}

impl_from_for_kernel_operation!(ZeroOperation<ArrayType>);
impl_from_for_kernel_operation!(ZeroLikeOperation<ArrayIrType>);
impl_from_for_kernel_operation!(OneOperation<ArrayType>);
impl_from_for_kernel_operation!(OneLikeOperation<ArrayIrType>);
impl_from_for_kernel_operation!(IotaOperation<ArrayType>);
impl_from_for_kernel_operation!(FillLikeOperation<ArrayIrType>);
impl_from_for_kernel_operation!(IotaLikeOperation<ArrayIrType>);
impl_from_for_kernel_operation!(ArrayOperation<Array>);
impl_from_for_kernel_operation!(AddOperation<ArrayType>);
impl_from_for_kernel_operation!(DimensionOperation<DimensionValue>);
impl_from_for_kernel_operation!(ConstantOperation<DimensionValue>);
impl_from_for_kernel_operation!(DimensionMaxOperation);
impl_from_for_kernel_operation!(DimensionMinOperation);
impl_from_for_kernel_operation!(DimensionAddOperation);
impl_from_for_kernel_operation!(DimensionSubOperation);
impl_from_for_kernel_operation!(SaturatingSubOperation<DimensionType>);
impl_from_for_kernel_operation!(DimensionMulOperation);
impl_from_for_kernel_operation!(DimensionDivOperation);
impl_from_for_kernel_operation!(DimensionRemOperation);
impl_from_for_kernel_operation!(DimensionPowOperation);
impl_from_for_kernel_operation!(DimensionSizeOperation);
impl_from_for_kernel_operation!(DimensionFromScalarOperation);
impl_from_for_kernel_operation!(DimensionToScalarOperation);
impl_from_for_kernel_operation!(ReferenceNewOperation<ArrayType, ArrayIrType>);
impl_from_for_kernel_operation!(ReferenceReadOperation<ArrayType, ArrayIrType, ArrayReferenceTransform>);
impl_from_for_kernel_operation!(ReferenceWriteOperation<ArrayType, ArrayIrType, ArrayReferenceTransform>);
impl_from_for_kernel_operation!(ReferenceSwapOperation<ArrayType, ArrayIrType, ArrayReferenceTransform>);
impl_from_for_kernel_operation!(ReferenceAddUpdateOperation<ArrayType, ArrayIrType, ArrayReferenceTransform>);
impl_from_for_kernel_operation!(ReferenceAtomicAddUpdateOperation<ArrayType, ArrayIrType, ArrayReferenceTransform>);
impl_from_for_kernel_operation!(ReferenceFreezeOperation<ArrayType, ArrayIrType>);
impl_from_for_kernel_operation!(ParallelVaryOperation);
impl_from_for_kernel_operation!(ParallelCastOperation);
impl_from_for_kernel_operation!(ParallelAllGatherOperation);
impl_from_for_kernel_operation!(ParallelSumScatterOperation);
impl_from_for_kernel_operation!(ParallelPermuteOperation);
impl_from_for_kernel_operation!(ParallelBroadcastOperation);
impl_from_for_kernel_operation!(ParallelAllToAllOperation);
impl_from_for_kernel_operation!(ParallelRaggedAllToAllOperation);
impl_from_for_kernel_operation!(CompareOperation<ArrayIrType>);
impl_from_for_kernel_operation!(SelectOperation<ArrayIrType>);
impl_from_for_kernel_operation!(DynamicReshapeOperation);
impl_from_for_kernel_operation!(DynamicBroadcastOperation);
impl_from_for_kernel_operation!(PadOperation<ArrayType>);
impl_from_for_kernel_operation!(PadOperation<ArrayIrType>);
impl_from_for_kernel_operation!(ConcatenateOperation<ArrayType>);
impl_from_for_kernel_operation!(ConcatenateOperation<ArrayIrType>);
impl_from_for_kernel_operation!(DynamicSliceOperation<ArrayIrType>);
impl_from_for_kernel_operation!(ShardMapOperation);
impl_from_for_kernel_operation!(ConditionOperation<ArrayIrType>);
impl_from_for_kernel_operation!(WhileOperation<ArrayIrType>);
impl_from_for_kernel_operation!(ScanOperation<ArrayIrType>);
impl_from_for_kernel_operation!(StopGradientOperation<ArrayIrType>);
impl_from_for_kernel_operation!(TagOperation<ArrayIrType>);
impl_from_for_kernel_operation!(RematerializeOperation<ArrayIrType>);
impl_from_for_kernel_operation!(LinearCallOperation<ArrayIrType>);
impl_from_for_kernel_operation!(CallOperation<ArrayIrType>);
impl_from_for_kernel_operation!(RngBitGeneratorOperation<ArrayIrType>);
impl_from_for_kernel_operation!(PrintOperation<ArrayIrType>);
impl_from_for_kernel_operation!(AssertOperation<ArrayIrType>);
impl_from_for_kernel_operation!(CastOperation<ArrayIrType>);
impl_from_for_kernel_operation!(CustomCallOperation);
impl_from_for_kernel_operation!(CompositeOperation<ArrayIrValue<Array>, ArrayIrOperation<Array>>);
impl_from_for_kernel_operation!(CompositeTransposeOperation<ArrayIrValue<Array>, ArrayIrOperation<Array>>);
impl_from_for_kernel_operation!(
    CompositeOperation<ArrayIrValue<Array>, ArrayIrOperation<Array>, LiftedCustomRules<Array, ArrayOperation<Array>>>,
);
impl_from_for_kernel_operation!(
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
            Self::Composite(_) | Self::CompositeTranspose(_) => {
                return Err(SerializationError::unsupported(format!("`{}` with kernel rules", self.name())));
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
            Self::Composite(_) | Self::CompositeTranspose(_) => {
                return Err(SerializationError::unsupported(format!("`{}` with kernel rules", self.name())));
            }
        })
    }
}

/// Checked wire representation of [`KernelOperation`] payloads.
// Keep `Portable` inline to mirror `KernelOperation` and avoid per-instruction heap allocation on decode. This is what
// results in the need for `#[allow(clippy::large_enum_variant)]` here.
#[allow(clippy::large_enum_variant)]
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub enum SerializedKernelOperation {
    Portable(SerializedArrayIrOperation),
    Scratch(SerializedScratchOperation),
    TileLoad(TileLoadOperation),
    TileStore(TileStoreOperation),
    AsyncCopy,
    Wait,
    MaskedLoad,
    MaskedStore,
    MaskedSwap,
    MaskedAtomicAddUpdate,
    WindowMask(WindowMaskOperation),
}

/// Semantic key record of [`KernelOperation`] payloads. A payload that has a wire record uses it as its key record,
/// portable operations use the key record of their own family, and the remaining variants cover the payloads that have
/// no wire record.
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

/// Returns whether a commit (i.e., `commit` is `true`) or wait (i.e., `commit` is `false`) may observe a pending token.
/// The `completion` protocol must match the `producer` protocol. When the protocol requires a commit, only a commit is
/// allowed before `committed` becomes `true`, and only a wait is allowed afterwards. [`None`] denotes the portable
/// [`AsyncCopyOperation`] and [`WaitOperation`] protocol, which allows only a wait on an uncommitted token.
#[inline]
pub(crate) fn is_completion_compatible(
    producer: Option<KernelExtensionCompletionProtocol>,
    committed: bool,
    completion: Option<KernelExtensionCompletionProtocol>,
    commit: bool,
) -> bool {
    match (producer, completion) {
        (None, None) => !committed && !commit,
        (Some(producer), Some(completion)) => {
            producer == completion && (!producer.requires_commit() || committed != commit)
        }
        _ => false,
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use std::borrow::Cow;
    use std::cell::Cell;
    use std::collections::HashMap;
    use std::fmt::Debug;
    use std::hash::Hash;
    use std::sync::Arc;

    use indoc::indoc;
    use pretty_assertions::assert_eq;

    use ryft_core::{
        ADD_OPERATION_NAME, Add, ArrayIrOperations, ArrayOperationKey, ArrayReferenceDischarge,
        ArrayReferenceTransformIndex, AssertionError, AttachedRegions, AxisIndexOperation, CALL_OPERATION_NAME,
        CONDITION_OPERATION_NAME, CollectiveAxes, CollectiveOperation, Compare, CompositeJvpRule, Condition,
        CustomRuleDefinition, CustomRuleRegistration, Device, DeviceMesh, Dimension, DimensionBounds, EagerContext,
        EffectClass, EffectClasses, Effects, EmptyRegionDriver, ErasedOperation, EverythingSavable, FlatProgram,
        GuardOperation, LockstepDeviceGrid, LockstepDomain, LockstepOperation, LogicalMesh, MeshAxis, MeshAxisType,
        Neg, NoReferenceTransform, NothingSavable, OperationFoldOutput, OperationPayloadProjection, PartialEvaluation,
        PartialEvaluationOutput, PartialValue, PartiallyEvaluatableOperation, PartitionedProgram, PlaceOperation,
        Program, RecursiveReferenceDischargeDriver, ReferenceAccessMode, ReferenceEffect, ReferencePlacement,
        ReferenceRead, ReferenceSwap, ReferenceType, ReferenceWrite, RegionDataFlow, RegionDriver, RegionRef,
        ResidualPolicyReference, Select, SerializedArrayOperation, Shape, ShardMapBoundary, Sharding, StagingContext,
        SubOperation, TracingContext, TypeIdentityRenaming, check_count, check_operation_partial_evaluation,
        check_operation_type_inference,
    };

    use crate::authoring::ParameterWindow;
    use crate::calls::{KERNEL_CALL_OPERATION_NAME, KernelDefinition, KernelTracer};
    use crate::grids::Grid;
    use crate::mappings::BoundaryPolicy;
    use crate::memory::{SCRATCH_OPERATION_NAME, WAIT_OPERATION_NAME};
    use crate::validation::KernelParameterAccess;

    use super::*;

    /// Wraps the same array IR payloads as [`KernelOperation::Portable`] to check dispatch through
    /// [`KernelOperation::Extension`] independently of the portable variant.
    #[derive(Clone, Debug, PartialEq, Eq, Hash, Operation)]
    #[ryft(
        crate = "ryft_core",
        type(ArrayIrType),
        constant(ArrayIrValue<Array>),
        dispatch(access(ArrayReferenceTransform)),
    )]
    pub(crate) enum ForwardingExtension {
        #[ryft(family)]
        ArrayIr(ArrayIrOperation<Array>),
    }

    impl KernelExtension for ForwardingExtension {}

    /// Models compiler operations with different interpretation, replay, and memory contracts. Variants without a
    /// semantic key or memory contract report the corresponding [`KernelExtension`] default error.
    #[derive(Clone, Debug, PartialEq, Eq, Hash)]
    pub(crate) enum TestExtension {
        /// Binds a [`SubOperation`] through the interpretation driver to subtract the input from itself. The driver
        /// must charge both bindings to the replay budget.
        Rebinding,

        /// Hides its payload from diagnostic rendering so that only the semantic key can distinguish two payloads.
        /// Unordered I/O keeps the operation in the simplified body even though it has no outputs.
        HiddenKey {
            /// Opaque numeric payload omitted from diagnostic rendering.
            key: u32,

            /// Whether [`KernelExtension::semantic_key`] encodes `key` into a versioned semantic key.
            exact: bool,
        },

        /// Encodes a dimension identity by its canonical occurrence index. Unordered I/O keeps the operation in the
        /// simplified body even though it has no inputs or outputs.
        Dimension(DimensionVariable),

        /// Creates one uninitialized local reference allocation with the given referent.
        Allocate(ArrayType),

        /// Allocates a reference while claiming synchronous memory semantics.
        MisclassifiedAllocation,

        /// Completes synchronously without accessing references. Unordered I/O keeps it in the simplified body.
        Synchronous,

        /// Declares a synchronous copy between two reference views. Reversing the input order lets the verifier check
        /// that the write cannot initialize an aliased source read by the same instruction.
        CopyInto {
            /// Whether input 0 is the source and input 1 is the destination. Otherwise the roles are reversed.
            source_first: bool,

            /// Static reference transforms applied to each input, indexed by input position.
            transforms: [Vec<ArrayReferenceTransform>; 2],
        },

        /// Suspends the body after publishing the first `publish` references. The group writes the remaining ones.
        Exchange {
            /// Number of leading inputs that other devices can read.
            publish: usize,

            /// Number of trailing inputs that hold new arrays when the body resumes.
            receive: usize,
        },

        /// Reserves two sources and a destination and allocates a completion token. The interpreter copies the first
        /// source into the destination immediately, but the reservation hides this write until the matching wait.
        Update {
            /// Whether exactly one commit must precede the wait. Otherwise the token follows
            /// [`KernelExtensionCompletionProtocol::default`].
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
                Self::Exchange { .. } => "test_exchange",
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
                Self::Synchronous | Self::CopyInto { .. } | Self::Exchange { .. } => vec![],
                Self::Update { .. } => {
                    vec![ArrayIrType::Reference(ReferenceType::new(ArrayType::scalar(DataType::Token)))]
                }
                Self::Commit { .. } | Self::Wait { .. } | Self::Release => vec![],
            })
        }

        fn effects(&self) -> Cow<'_, Effects> {
            let declarations = match self {
                Self::Rebinding => return Cow::Borrowed(Effects::empty()),
                Self::HiddenKey { .. } | Self::Dimension(_) | Self::Synchronous => {
                    return Cow::Owned(Effects::explicit(EffectClasses::single(EffectClass::UnorderedIo)));
                }
                Self::Allocate(_) | Self::MisclassifiedAllocation => {
                    vec![ReferenceEffect::Allocate { output_index: 0 }]
                }
                Self::CopyInto { source_first, .. } => {
                    let source = usize::from(!*source_first);
                    vec![
                        ReferenceEffect::Access { input_index: source, mode: ReferenceAccessMode::Read },
                        ReferenceEffect::Access { input_index: 1 - source, mode: ReferenceAccessMode::Write },
                    ]
                }
                Self::Exchange { publish, receive } => (0..publish + receive)
                    .map(|input_index| {
                        let read = input_index < *publish;
                        let mode = if read { ReferenceAccessMode::Read } else { ReferenceAccessMode::Write };
                        ReferenceEffect::Access { input_index, mode }
                    })
                    .collect(),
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
                Self::Exchange { publish, receive } => publish + receive,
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
                Self::Exchange { .. } | Self::Commit { .. } => Ok(vec![]),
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
                Self::Exchange { .. } => KernelExtensionMemorySemantics::Exchange,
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
                // Count the extension itself and the `sub` operation that it binds.
                Self::Rebinding => Some(2),
                _ => None,
            }
        }
    }

    /// Minimal extension relying on the defaults of [`KernelExtension`].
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

    /// Drives residual splits through the attached programs. Inlining a region would lose its boundary during replay.
    struct ResidualDemandDriver<'o> {
        /// Attached regions of the operation under test.
        regions: &'o [FlatProgram<TracingContext<ArrayIrValue<Array>, KernelOperation>>],
    }

    impl RegionDriver<ArrayIrValue<Array>, KernelOperation> for ResidualDemandDriver<'_> {
        fn regions<'r>(&'r self) -> impl Iterator<Item = RegionRef<'r, ArrayIrValue<Array>, KernelOperation>>
        where
            ArrayIrValue<Array>: 'r,
            KernelOperation: 'r,
        {
            self.regions.iter().map(Program::entry_region_ref)
        }
    }

    impl PartialEvaluationDriver<TracingContext<ArrayIrValue<Array>, KernelOperation>> for ResidualDemandDriver<'_> {
        fn partially_evaluate_region(
            &self,
            context: &PartialEvaluationContext<TracingContext<ArrayIrValue<Array>, KernelOperation>>,
            index: usize,
            inputs: Vec<PartialEvaluationValue<KernelTracer>>,
        ) -> Result<Vec<PartialEvaluationValue<KernelTracer>>, ProgramError> {
            let _ = (context, index, inputs);
            panic!("residual demand splitting must not inline a region")
        }

        fn partially_evaluate_program(
            &self,
            context: &PartialEvaluationContext<TracingContext<ArrayIrValue<Array>, KernelOperation>>,
            region: RegionRef<'_, ArrayIrValue<Array>, KernelOperation>,
            knowledge: &[PartialValue<KernelTracer>],
        ) -> Result<PartialEvaluation<TracingContext<ArrayIrValue<Array>, KernelOperation>>, ProgramError> {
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

    /// Checks the bounds of the uninhabited [`NoKernelExtension`] without constructing an instance.
    fn assert_portable_extension<C, E>()
    where
        C: Domain<Type = ArrayIrType>,
        E: Copy + Debug + Display + Eq + Hash + KernelExtension + InterpretableOperation<C>,
    {
    }

    /// Checks that kernel tracers support every capability in [`ArrayIrOperations`].
    fn assert_array_ir_operations<V: ArrayIrOperations>() {}

    /// Checks the two member families that kernel tracers use for array and dimension operations.
    fn assert_kernel_projections<O>()
    where
        O: OperationProjection<ArrayType, Projected = ArrayOperation<Array>>
            + OperationProjection<DimensionType, Projected = DimensionOperation<DimensionValue>>,
    {
    }

    /// Branches with the same dynamic input. The first returns it unchanged and the second returns a fixed vector.
    fn condition_branch_interfaces() -> [RegionInterface<ArrayIrType>; 2] {
        let extent = DimensionVariable::new("extent", DimensionBounds::positive(Some(8)).unwrap());
        let dynamic = ArrayIrType::Array(ArrayType::new(DataType::F64, Shape::new(vec![Dimension::Dynamic(extent)])));
        let fixed = ArrayIrType::Array(ArrayType::new_static(DataType::F64, [3]));
        [
            RegionInterface::new(vec![dynamic.clone()], vec![dynamic.clone()], EffectClasses::NONE),
            RegionInterface::new(vec![dynamic], vec![fixed], EffectClasses::NONE),
        ]
    }

    /// Copies a scalar between local references so that outer discharge must keep both accesses inside the call.
    fn scalar_copy_definition() -> KernelDefinition {
        let scalar = ArrayType::scalar(DataType::F32);
        let call = KernelCallOperation::from_windows(
            Grid::empty(),
            vec![
                (scalar.clone(), KernelParameterAccess::ReadOnly, ParameterWindow::WholeArray),
                (scalar, KernelParameterAccess::WriteOnly, ParameterWindow::WholeArray),
            ],
            vec![],
        )
        .unwrap();
        KernelDefinition::trace(call, |(references, _)| references[1].write(&references[0].read()?)).unwrap()
    }

    /// Expected result of discharging the scalar copy in either enclosing operation family.
    const DISCHARGED_SCALAR_COPY: &str = indoc! {"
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
        in (%1)"};

    /// Wraps a region computing `2 * x + y` in `operation`. With only `x` known, the region has both foldable and
    /// residual work.
    fn mixed_input_program(
        operation: KernelOperation,
    ) -> FlatProgram<EagerContext<ArrayIrValue<Array>, KernelOperation>> {
        let scalar = ArrayIrType::Array(ArrayType::scalar(DataType::F32));
        let (_, body) = TracingContext::<ArrayIrValue<Array>, KernelOperation>::trace(
            |inputs: Vec<KernelTracer>| {
                let doubled = inputs[0].add(&inputs[0])?;
                Ok(vec![doubled.add(&inputs[1])?])
            },
            vec![scalar.clone(), scalar.clone()],
        )
        .unwrap();

        let (_, program) = TracingContext::<ArrayIrValue<Array>, KernelOperation>::trace(
            |inputs: Vec<KernelTracer>| inputs[0].context().bind(operation, vec![body], &inputs),
            vec![scalar.clone(), scalar],
        )
        .unwrap();
        program
    }

    /// Applies a masked write followed by a tile read to the same live reference. The caller can observe the reference
    /// before and after replay to distinguish immediate effects from staged effects.
    fn evaluate_reference_accesses(
        placement: ReferencePlacement,
    ) -> (ArrayReference<Array>, PartialEvaluation<EagerContext<ArrayIrValue<Array>, KernelOperation>>) {
        let context = PartialEvaluationContext::new(EagerContext::<ArrayIrValue<Array>, KernelOperation>::new())
            .with_reference_placement(placement);
        let reference = ArrayReference::new(Array::vector(vec![1i32, 2]).unwrap());
        let source = PartialEvaluationValue::known_input(ArrayIrValue::Reference(reference.clone()));
        let store = KernelOperation::MaskedStore(MaskedStoreOperation::new());
        let values = PartialEvaluationValue::known_input(ArrayIrValue::Array(Array::vector(vec![3i32, 4]).unwrap()));
        let mask = PartialEvaluationValue::known_input(ArrayIrValue::Array(Array::vector(vec![false, true]).unwrap()));
        store.partially_evaluate(&context, &EmptyRegionDriver, &[source.clone(), values, mask]).unwrap();

        let load = KernelOperation::TileLoad(TileLoadOperation::new(vec![2], BoundaryPolicy::Masked).unwrap());
        let start = PartialEvaluationValue::known_input(ArrayIrValue::Dimension(DimensionValue::constant(0).unwrap()));
        let fill = PartialEvaluationValue::known_input(ArrayIrValue::Array(Array::scalar(-1i32).unwrap()));
        let outputs = load.partially_evaluate(&context, &EmptyRegionDriver, &[source, start, fill]).unwrap();
        (reference, context.into_evaluation(outputs).unwrap())
    }

    /// Each payload costs two records, one for each block axis or one for the slice and one for its axis.
    fn two_record_operations() -> [(KernelOperation, SerializedKernelOperation); 3] {
        let load = TileLoadOperation::new(vec![2, 3], BoundaryPolicy::Masked).unwrap();
        let store = TileStoreOperation::new(vec![2, 3], BoundaryPolicy::InBounds).unwrap();
        let mask = WindowMaskOperation::new()
            .with_transforms(vec![ArrayReferenceTransform::Slice { axes: vec![ArraySliceAxis::new(0, 1, 1)] }]);
        [
            (KernelOperation::TileLoad(load.clone()), SerializedKernelOperation::TileLoad(load)),
            (KernelOperation::TileStore(store.clone()), SerializedKernelOperation::TileStore(store)),
            (KernelOperation::WindowMask(mask.clone()), SerializedKernelOperation::WindowMask(mask)),
        ]
    }

    /// Pairs each kernel memory operation with the wire record that also serves as its semantic key. The enclosing
    /// instruction owns reference access transforms. A [`WindowMaskOperation`] carries its own transforms because they
    /// select the elements of the mask.
    fn kernel_memory_operation_records() -> [(KernelOperation, SerializedKernelOperation); 10] {
        let scratch = ScratchOperation::new(ArrayType::new_static(DataType::F32, [4]), 16).unwrap();
        let scratch_record = scratch.encode(&mut SerializationEncoder::new()).unwrap();
        let load = TileLoadOperation::new(vec![2], BoundaryPolicy::Masked).unwrap();
        let store = TileStoreOperation::new(vec![2], BoundaryPolicy::InBounds).unwrap();
        let mask = WindowMaskOperation::new().with_transforms(vec![ArrayReferenceTransform::Index {
            axis: 0,
            index: ArrayReferenceTransformIndex::Static(1),
        }]);
        [
            (KernelOperation::Scratch(scratch), SerializedKernelOperation::Scratch(scratch_record)),
            (KernelOperation::TileLoad(load.clone()), SerializedKernelOperation::TileLoad(load)),
            (KernelOperation::TileStore(store.clone()), SerializedKernelOperation::TileStore(store)),
            (KernelOperation::AsyncCopy(AsyncCopyOperation::new()), SerializedKernelOperation::AsyncCopy),
            (KernelOperation::Wait(WaitOperation::new()), SerializedKernelOperation::Wait),
            (KernelOperation::MaskedLoad(MaskedLoadOperation::new()), SerializedKernelOperation::MaskedLoad),
            (KernelOperation::MaskedStore(MaskedStoreOperation::new()), SerializedKernelOperation::MaskedStore),
            (KernelOperation::MaskedSwap(MaskedSwapOperation::new()), SerializedKernelOperation::MaskedSwap),
            (
                KernelOperation::MaskedAtomicAddUpdate(MaskedAtomicAddUpdateOperation::new()),
                SerializedKernelOperation::MaskedAtomicAddUpdate,
            ),
            (KernelOperation::WindowMask(mask.clone()), SerializedKernelOperation::WindowMask(mask)),
        ]
    }

    /// Encodes two distinct dimension identities and then the first identity again in one key.
    fn dimension_extension_keys(row_name: &str, column_name: &str) -> [KernelOperationKey; 3] {
        let rows = DimensionVariable::new(row_name, DimensionBounds::positive(Some(8)).unwrap());
        let columns = DimensionVariable::new(column_name, DimensionBounds::positive(Some(16)).unwrap());
        let mut encoder = SemanticKeyEncoder::new();
        [rows.clone(), columns, rows].map(|variable| {
            KernelOperation::Extension(TestExtension::Dimension(variable))
                .encode_operation_key(&[], &mut encoder)
                .unwrap()
        })
    }

    #[test]
    fn test_kernel_extension_memory_semantics_debug_equality_and_hash() {
        let synchronous = KernelExtensionMemorySemantics::Synchronous;
        let allocation = KernelExtensionMemorySemantics::Allocation { output_index: 0 };
        let other_allocation = KernelExtensionMemorySemantics::Allocation { output_index: 1 };
        let protocol = KernelExtensionCompletionProtocol::new("test.memory");
        let asynchronous = KernelExtensionMemorySemantics::Asynchronous { completion_output_index: 0, protocol };
        let commit = KernelExtensionMemorySemantics::Commit { completion_input_index: 0, protocol };
        let wait = KernelExtensionMemorySemantics::Wait { completion_input_index: 0, protocol };
        let release = KernelExtensionMemorySemantics::Release { input_index: 0 };
        let exchange = KernelExtensionMemorySemantics::Exchange;

        assert_eq!(
            format!("{asynchronous:?}"),
            "Asynchronous { completion_output_index: 0, protocol: KernelExtensionCompletionProtocol { \
             name: \"test.memory\", requires_commit: false } }",
        );

        let copied = allocation;
        assert_eq!(copied, allocation);
        assert_ne!(synchronous, allocation);
        assert_ne!(allocation, other_allocation);
        assert_ne!(commit, wait);
        assert_ne!(
            wait,
            KernelExtensionMemorySemantics::Wait {
                completion_input_index: 0,
                protocol: protocol.with_required_commit(),
            },
        );

        let semantics = HashMap::from([
            (synchronous, 0),
            (allocation, 1),
            (asynchronous, 2),
            (commit, 3),
            (wait, 4),
            (release, 5),
            (exchange, 6),
        ]);
        assert_eq!(semantics.get(&synchronous), Some(&0));
        assert_eq!(semantics.get(&allocation), Some(&1));
        assert_eq!(semantics.get(&other_allocation), None);
        assert_eq!(semantics.get(&asynchronous), Some(&2));
        assert_eq!(semantics.get(&commit), Some(&3));
        assert_eq!(semantics.get(&wait), Some(&4));
        assert_eq!(semantics.get(&release), Some(&5));
        assert_eq!(semantics.get(&exchange), Some(&6));
    }

    #[test]
    fn test_kernel_extension_completion_protocol() {
        let relaxed = KernelExtensionCompletionProtocol::new("mosaic_gpu.tmem");
        let strict = relaxed.with_required_commit();
        let default = KernelExtensionCompletionProtocol::default();
        assert_eq!(
            format!("{relaxed:?}"),
            "KernelExtensionCompletionProtocol { name: \"mosaic_gpu.tmem\", requires_commit: false }",
        );

        // The commit requirement participates in identity even when two protocols display the same name.
        assert_eq!(relaxed, KernelExtensionCompletionProtocol::new("mosaic_gpu.tmem"));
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
        assert_eq!(PROTOCOL, KernelExtensionCompletionProtocol { name: "mosaic_gpu.tmem", requires_commit: false });
    }

    #[test]
    fn test_kernel_extension_completion_protocol_with_required_commit() {
        const RELAXED: KernelExtensionCompletionProtocol = KernelExtensionCompletionProtocol::new("mosaic_gpu.tmem");
        const STRICT: KernelExtensionCompletionProtocol = RELAXED.with_required_commit();
        assert_eq!(STRICT, KernelExtensionCompletionProtocol { requires_commit: true, ..RELAXED });
        assert_eq!(STRICT.with_required_commit(), STRICT);
    }

    #[test]
    fn test_kernel_extension_completion_protocol_name() {
        const CUSTOM: &str = KernelExtensionCompletionProtocol::new("mosaic_gpu.tmem").name();
        assert_eq!(CUSTOM, "mosaic_gpu.tmem");
        assert_eq!(KernelExtensionCompletionProtocol::default().name(), "extension");
    }

    #[test]
    fn test_kernel_extension_completion_protocol_requires_commit() {
        const {
            let protocol = KernelExtensionCompletionProtocol::new("mosaic_gpu.tmem");
            assert!(!protocol.requires_commit());
            assert!(protocol.with_required_commit().requires_commit());
        }
    }

    #[test]
    fn test_kernel_extension_completion_protocol_default() {
        assert_eq!(KernelExtensionCompletionProtocol::default(), KernelExtensionCompletionProtocol::new("extension"));
    }

    #[test]
    fn test_kernel_extension_completion_protocol_display() {
        // The displayed name identifies the compiler even when the commit requirement changes.
        let protocol = KernelExtensionCompletionProtocol::new("mosaic_gpu.tmem");
        assert_eq!(protocol.to_string(), "mosaic_gpu.tmem");
        assert_eq!(protocol.with_required_commit().to_string(), "mosaic_gpu.tmem");
        assert_eq!(KernelExtensionCompletionProtocol::default().to_string(), "extension");
    }

    #[test]
    fn test_kernel_reference_slice_new() {
        const SLICE: KernelReferenceSlice = KernelReferenceSlice::new(1, 4, 2);
        assert_eq!((SLICE.axis(), SLICE.start(), SLICE.size(), SLICE.index()), (1, 4, 2, None));
    }

    #[test]
    fn test_kernel_reference_slice_with_index() {
        let fixed = KernelReferenceSlice::new(1, 4, 2);
        let indexed = fixed.with_index(KernelSliceIndex { input: 2, stride: 4, count: 3 });
        assert_eq!((indexed.axis(), indexed.start(), indexed.size()), (1, 4, 2));
        assert_eq!(indexed.index(), Some(KernelSliceIndex { input: 2, stride: 4, count: 3 }));
        assert_eq!(
            indexed.with_index(KernelSliceIndex { input: 0, stride: 2, count: 4 }),
            fixed.with_index(KernelSliceIndex { input: 0, stride: 2, count: 4 })
        );
    }

    #[test]
    fn test_kernel_reference_slice_validate_index() {
        let fixed = KernelReferenceSlice::new(1, 4, 2);
        let indexed = fixed.with_index(KernelSliceIndex { input: 0, stride: 4, count: 3 });
        assert_eq!(fixed.validate_index(&[]), Ok(()));
        assert_eq!(indexed.validate_index(&[ArrayIrType::Array(ArrayType::scalar(DataType::U32))]), Ok(()));

        let error = Err(TypeError::invalid("kernel reference slice requires a `U32` scalar at input 0"));
        assert_eq!(indexed.validate_index(&[]), error);
        assert_eq!(indexed.validate_index(&[ArrayIrType::Array(ArrayType::scalar(DataType::I32))]), error);
        assert_eq!(indexed.validate_index(&[ArrayIrType::Array(ArrayType::new_static(DataType::U32, [1]))]), error);
    }

    #[test]
    fn test_kernel_reference_slice_axes() {
        let root = ArrayType::new_static(DataType::F32, [8, 14]);
        let fixed = KernelReferenceSlice::new(1, 4, 2);
        let indexed = fixed.with_index(KernelSliceIndex { input: 2, stride: 4, count: 3 });
        let rows = ArraySliceAxis::new(0, 8, 1);
        assert_eq!(fixed.axes(&root, None), Ok(vec![rows, ArraySliceAxis::new(4, 2, 1)]));
        assert_eq!(indexed.axes(&root, Some(2)), Ok(vec![rows, ArraySliceAxis::new(12, 2, 1)]));

        // A reservation with an unknown index includes the gaps between the possible starts.
        assert_eq!(indexed.axes(&root, None), Ok(vec![rows, ArraySliceAxis::new(4, 10, 1)]));
        assert_eq!(
            indexed.axes(&root, Some(3)),
            Err(TypeError::invalid("kernel reference slice index 3 is outside 0..3")),
        );
        assert_eq!(
            fixed.axes(&root, Some(0)),
            Err(TypeError::invalid("fixed kernel reference slice does not accept an index")),
        );
    }

    #[test]
    fn test_kernel_reference_slice_axes_bounds() {
        let extent = DimensionVariable::new("extent", DimensionBounds::positive(Some(8)).unwrap());
        let dynamic = ArrayType::new(DataType::F32, Shape::new(vec![Dimension::Dynamic(extent)]));
        let root = ArrayType::new_static(DataType::F32, [8]);
        let fixed = KernelReferenceSlice::new(0, 1, 2);
        assert_eq!(
            fixed.axes(&dynamic, None),
            Err(TypeError::invalid("kernel reference slice requires a static shape")),
        );
        assert_eq!(
            KernelReferenceSlice::new(1, 0, 1).axes(&root, None),
            Err(TypeError::invalid("kernel reference slice axis 1 is outside 0..1")),
        );

        let empty = Err(TypeError::invalid("kernel reference slice size and count must be positive"));
        assert_eq!(KernelReferenceSlice::new(0, 1, 0).axes(&root, None), empty);
        assert_eq!(
            fixed.with_index(KernelSliceIndex { input: 0, stride: 0, count: 2 }).axes(&root, None),
            fixed.axes(&root, None)
        );
        assert_eq!(fixed.with_index(KernelSliceIndex { input: 0, stride: 2, count: 0 }).axes(&root, None), empty);

        // A valid first selection cannot hide an invalid last one, even when the index is known.
        let outside = Err(TypeError::invalid("kernel reference slice exceeds axis 0 of `f32[8]`"));
        assert_eq!(fixed.with_index(KernelSliceIndex { input: 0, stride: 3, count: 3 }).axes(&root, Some(0)), outside);
        assert_eq!(
            fixed.with_index(KernelSliceIndex { input: 0, stride: usize::MAX, count: 3 }).axes(&root, None),
            outside
        );
        assert_eq!(
            fixed.with_index(KernelSliceIndex { input: 0, stride: usize::MAX, count: 2 }).axes(&root, None),
            outside
        );
        assert_eq!(KernelReferenceSlice::new(0, usize::MAX, 1).axes(&root, None), outside);

        if let Some(count) = (u32::MAX as usize).checked_add(2) {
            assert_eq!(
                fixed.with_index(KernelSliceIndex { input: 0, stride: 1, count }).axes(&root, None),
                Err(TypeError::invalid("kernel reference slice index range exceeds `U32`")),
            );
        }
    }

    #[test]
    fn test_kernel_reference_slice_select() {
        let root = ArrayReference::new(Array::vector(vec![1i32, 2, 3, 4]).unwrap());
        let indexed = KernelReferenceSlice::new(0, 0, 2).with_index(KernelSliceIndex { input: 1, stride: 2, count: 2 });
        let mut inputs = [ArrayIrValue::Reference(root.clone()), ArrayIrValue::Array(Array::scalar(1u32).unwrap())];
        let view = indexed.select(&root, &inputs).unwrap();
        assert_eq!(view.id(), root.id());
        assert_eq!(view.read(), Ok(Array::vector(vec![3i32, 4]).unwrap()));

        inputs[1] = ArrayIrValue::Array(Array::scalar(2u32).unwrap());
        assert_eq!(
            indexed.select(&root, &inputs),
            Err(ProgramError::Type(TypeError::invalid("kernel reference slice index 2 is outside 0..2"))),
        );
        assert_eq!(
            indexed.select(&root, &[]),
            Err(ProgramError::Type(TypeError::invalid("kernel reference slice requires a `U32` scalar at input 1"))),
        );
        assert_eq!(
            KernelReferenceSlice::new(0, 0, 1).select(&view, &[]),
            Err(ProgramError::Type(TypeError::invalid("kernel reference slice requires a whole allocation"))),
        );
    }

    #[test]
    fn test_kernel_extension_semantic_key() {
        assert_eq!(
            DefaultExtension.semantic_key(&mut |_| panic!("an unsupported extension must not assign identities")),
            Err(TypeError::invalid("kernel extension `default_extension` has no exact semantic identity contract")),
        );
    }

    #[test]
    fn test_kernel_extension_memory_semantics() {
        assert_eq!(
            DefaultExtension.memory_semantics(),
            Err(TypeError::invalid("kernel extension `default_extension` has no initialization contract")),
        );
    }

    #[test]
    fn test_kernel_extension_read_condition_input() {
        assert_eq!(DefaultExtension.read_condition_input(), None);
    }

    #[test]
    fn test_kernel_extension_reference_slice() {
        assert_eq!(DefaultExtension.reference_slice(0), None);
    }

    #[test]
    fn test_kernel_extension_replay_cost() {
        assert_eq!(DefaultExtension.replay_cost(), None);
    }

    #[test]
    fn test_no_kernel_extension() {
        assert_portable_extension::<EagerContext<ArrayIrValue<Array>, KernelOperation>, NoKernelExtension>();
        assert_eq!(size_of::<NoKernelExtension>(), 0);
    }

    #[test]
    fn test_kernel_operation() {
        assert_array_ir_operations::<KernelTracer>();

        let add = ArrayIrOperation::<Array>::from(ArrayOperation::Add(AddOperation::new()));
        let portable = KernelOperation::Portable(add.clone());
        let extension = KernelOperation::Extension(ForwardingExtension::ArrayIr(add));
        assert_eq!(portable.name(), ADD_OPERATION_NAME);
        assert_eq!(portable.to_string(), "add");
        assert_eq!(portable.region_slots(), &[]);

        // The same payload has distinct identities in the portable and extension variants.
        assert_eq!(portable, portable.clone());
        assert_ne!(portable, extension);

        // Both keys contain only an immutable `AddOperation`. Clippy sees the locks in other operation variants.
        #[allow(clippy::mutable_key_type)]
        let operations = HashMap::from([(portable.clone(), "portable"), (extension.clone(), "extension")]);
        assert_eq!(operations.get(&portable), Some(&"portable"));
        assert_eq!(operations.get(&extension), Some(&"extension"));

        let wait: KernelOperation = WaitOperation::new().into();
        assert_eq!(format!("{wait:?}"), "Wait(WaitOperation)");
        assert_eq!(wait.to_string(), WAIT_OPERATION_NAME);
    }

    #[test]
    fn test_kernel_operation_with_extension() {
        let portable: KernelOperation = ArrayOperation::Add(AddOperation::new()).into();
        assert_eq!(
            portable.with_extension::<TestExtension>(),
            KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::Add(AddOperation::new()))),
        );

        let store = TileStoreOperation::new(vec![2], BoundaryPolicy::Masked).unwrap();
        assert_eq!(
            KernelOperation::TileStore(store.clone()).with_extension::<TestExtension>(),
            KernelOperation::TileStore(store),
        );
    }

    #[test]
    fn test_kernel_operation_map_extension() {
        // Change the payload so that silently forwarding it would fail the test.
        let extension = KernelOperation::Extension(TestExtension::HiddenKey { key: 7, exact: true });
        assert_eq!(
            extension.clone().map_extension(|payload| {
                assert_eq!(payload, TestExtension::HiddenKey { key: 7, exact: true });
                Ok(TestExtension::Synchronous)
            }),
            Ok(KernelOperation::Extension(TestExtension::Synchronous)),
        );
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
    fn test_kernel_operation_map_extension_preserves_non_extension_payloads() {
        let portable = KernelOperation::from(AddOperation::<ArrayType>::new());
        let call = KernelOperation::Call(scalar_copy_definition().operation().clone());
        for operation in [portable, call]
            .into_iter()
            .chain(kernel_memory_operation_records().map(|(operation, _)| operation))
        {
            let extended = operation.clone().with_extension::<TestExtension>();
            assert_eq!(extended.map_extension(|_| panic!("unexpected extension")), Ok(operation));
        }
    }

    #[test]
    fn test_kernel_operation_map_extension_composite() {
        let rules =
            CustomRuleRegistration::new(CustomRuleDefinition::<ArrayIrValue<Array>, KernelOperation>::new("square"));
        let composite = KernelOperation::from(CompositeOperation::new(rules.reference()));
        assert_eq!(
            composite.map_extension::<TestExtension>(|extension| match extension {}),
            Err(ProgramError::UnsupportedOperation {
                message: "cannot convert the rules of `composite` to another kernel extension".to_owned(),
            }),
        );
    }

    #[test]
    fn test_kernel_operation_is_swap() {
        let swap = ArrayIrOperation::<Array>::from(ReferenceSwapOperation::new());
        let portable_swap: KernelOperation = swap.clone().into();
        let read: KernelOperation = ReferenceReadOperation::new().into();
        let masked_swap = KernelOperation::<NoKernelExtension>::from(MaskedSwapOperation::new());
        let tile_store = KernelOperation::<NoKernelExtension>::from(
            TileStoreOperation::new(vec![2], BoundaryPolicy::Masked).unwrap(),
        );
        let atomic_add = KernelOperation::<NoKernelExtension>::from(MaskedAtomicAddUpdateOperation::new());

        assert!(portable_swap.is_swap());
        assert!(!read.is_swap());
        assert!(masked_swap.is_swap());
        assert!(!tile_store.is_swap());
        assert!(!atomic_add.is_swap());

        // Wrapping the same swap in an extension preserves its effects. Only the portable variant lets the verifier
        // omit the read when the previous value is unused.
        let extension = KernelOperation::Extension(ForwardingExtension::ArrayIr(swap));
        let effects = Effects::new(
            EffectClasses::NONE,
            vec![ReferenceEffect::Access { input_index: 0, mode: ReferenceAccessMode::ReadWrite }],
        )
        .unwrap();

        assert_eq!(portable_swap.effects().as_ref(), &effects);
        assert_eq!(extension.effects().as_ref(), &effects);
        assert!(!extension.is_swap());
    }

    #[test]
    fn test_kernel_operation_defined_type_identities() {
        // The call defines a fresh identity for an extent introduced by its callee.
        let rows = DimensionType::new("rows", DimensionBounds::non_negative(Some(4)).unwrap());
        let call = CallOperation::new(0).with_callee_type_signature(&[], &[ArrayIrType::Dimension(rows)]).unwrap();
        let identities = call.defined_type_identities();
        assert_eq!(identities.len(), 1);

        let portable: KernelOperation = call.clone().into();
        assert_eq!(portable.defined_type_identities(), identities);

        let extension = KernelOperation::Extension(ForwardingExtension::ArrayIr(ArrayIrOperation::Call(call.clone())));
        assert_eq!(extension.defined_type_identities(), identities);

        let add: KernelOperation = AddOperation::<ArrayType>::new().into();
        assert!(add.defined_type_identities().is_empty());
    }

    #[test]
    fn test_kernel_operation_validate_region_interfaces() {
        let operation: KernelOperation = ConditionOperation::<ArrayIrType>::new().into();
        let interfaces = condition_branch_interfaces();
        assert_eq!(operation.validate_region_interfaces(&interfaces), Ok(()));

        // Branch inputs must agree before refinement by the actual inputs.
        let [identity, _] = interfaces;
        let fixed = ArrayIrType::Array(ArrayType::new_static(DataType::F64, [3]));
        let fixed_identity = RegionInterface::new(vec![fixed.clone()], vec![fixed], EffectClasses::NONE);

        assert_eq!(
            operation.validate_region_interfaces(&[identity, fixed_identity]),
            Err(ProgramError::Type(TypeError::invalid(format!(
                "`{CONDITION_OPERATION_NAME}` branch input type signature mismatch: expected [f64[extent]] \
                 but got [f64[3]]",
            )))),
        );
    }

    #[test]
    fn test_kernel_operation_type_inference() {
        let vector = ArrayType::new_static(DataType::F32, [2]);
        let array = ArrayIrType::Array(vector.clone());
        let scalar = ArrayIrType::Array(ArrayType::scalar(DataType::F32));

        check_operation_type_inference!(
            operation = KernelOperation::<NoKernelExtension>::from(AddOperation::<ArrayType>::new()),
            cases = [{ input_types = [array.clone(), array.clone()], output_types = [array.clone()] }],
        );

        // Indexing the reference removes the only axis before the read.
        let transform = ArrayReferenceTransform::Index { axis: 0, index: ArrayReferenceTransformIndex::Static(1) };
        let read: KernelOperation = ReferenceReadOperation::new().with_transforms(vec![transform]).into();

        check_operation_type_inference!(
            operation = read,
            cases = [{ input_types = [ArrayIrType::Reference(ReferenceType::new(vector))], output_types = [scalar] }],
        );

        check_operation_type_inference!(
            operation = KernelOperation::Extension(TestExtension::Rebinding),
            cases = [
                { input_types = [array.clone()], output_types = [array] },
                { input_types = [], error = "expected 1 input but got 0" },
            ],
        );
    }

    #[test]
    fn test_kernel_operation_type_inference_condition() {
        let condition: KernelOperation = ConditionOperation::<ArrayIrType>::new().into();
        let interfaces = condition_branch_interfaces();
        let predicate = ArrayIrType::Array(ArrayType::scalar(DataType::Boolean));
        let three = ArrayIrType::Array(ArrayType::new_static(DataType::F64, [3]));
        let four = ArrayIrType::Array(ArrayType::new_static(DataType::F64, [4]));

        // The identity and constant branches agree precisely when the input refines `extent` to three.
        assert_eq!(condition.infer_output_types(&[predicate.clone(), three.clone()], &interfaces), Ok(vec![three]));
        assert_eq!(
            condition.infer_output_types(&[predicate, four], &interfaces),
            Err(TypeError::invalid(format!(
                "`{CONDITION_OPERATION_NAME}` branch output type signature mismatch: expected [f64[4]] \
                 but got [f64[3]]",
            ))),
        );
    }

    #[test]
    fn test_kernel_operation_fold() {
        // Multiplication by a dimension proven to be one forwards the other input.
        let rows = DimensionType::new("rows", DimensionBounds::non_negative(Some(8)).unwrap());
        let one = DimensionType::new("one", DimensionBounds::new(1, Some(2)).unwrap());
        let operation: KernelOperation = DimensionMulOperation::new(&rows, &one).unwrap().into();
        let input_types = [ArrayIrType::Dimension(rows), ArrayIrType::Dimension(one)];
        assert_eq!(operation.fold(&input_types, &[]), Ok(Some(vec![OperationFoldOutput::Input(0)])));

        let addition: KernelOperation = AddOperation::<ArrayType>::new().into();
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
        let portable = KernelOperation::<NoKernelExtension>::Portable(recurrent.clone());
        let KernelOperation::Portable(payload) = &portable else { unreachable!() };

        assert!(matches!(
            (portable.region_data_flow(), payload.region_data_flow()),
            (RegionDataFlow::Custom(forwarded), RegionDataFlow::Custom(expected)) if std::ptr::eq(forwarded, expected),
        ));

        let extension = KernelOperation::Extension(ForwardingExtension::ArrayIr(recurrent));
        let KernelOperation::Extension(ForwardingExtension::ArrayIr(payload)) = &extension else { unreachable!() };
        assert!(matches!(
            (extension.region_data_flow(), payload.region_data_flow()),
            (RegionDataFlow::Custom(forwarded), RegionDataFlow::Custom(expected)) if std::ptr::eq(forwarded, expected),
        ));
    }

    #[test]
    fn test_kernel_operation_defers_reference_discharge() {
        // A retained rule can be traced after discharge. Attached rule regions are already visible to it.
        let rules = CustomRuleRegistration::new(
            CustomRuleDefinition::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new("retained"),
        );
        let retained = CompositeOperation::new(rules.reference());
        let portable: KernelOperation = retained.clone().into();
        assert!(portable.defers_reference_discharge());

        let extension = KernelOperation::Extension(ForwardingExtension::ArrayIr(ArrayIrOperation::Composite(retained)));
        assert!(extension.defers_reference_discharge());

        let attached: KernelOperation = KernelOperation::Portable(ArrayIrOperation::Composite(
            CompositeOperation::from_rule_regions(CompositeJvpRule::Absent, false),
        ));
        assert!(!attached.defers_reference_discharge());
    }

    #[test]
    fn test_kernel_operation_effects() {
        let read: KernelOperation = ReferenceReadOperation::new().into();
        assert_eq!(
            read.effects().as_ref(),
            &Effects::new(
                EffectClasses::NONE,
                vec![ReferenceEffect::Access { input_index: 0, mode: ReferenceAccessMode::Read }],
            )
            .unwrap(),
        );

        let wait: KernelOperation = WaitOperation::new().into();
        assert_eq!(wait.effects(), WaitOperation::new().effects());

        let extension = KernelOperation::Extension(TestExtension::Synchronous);
        assert_eq!(extension.effects().as_ref(), &Effects::explicit(EffectClasses::single(EffectClass::UnorderedIo)));
    }

    #[test]
    fn test_kernel_operation_rename_type_identities() {
        let bounds = DimensionBounds::positive(Some(8)).unwrap();
        let rows = DimensionVariable::new("rows", bounds);
        let columns = DimensionVariable::new("columns", bounds);
        let mut renaming = TypeIdentityRenaming::new();
        renaming.insert(rows.clone(), columns.clone()).unwrap();

        let extension = KernelOperation::Extension(TestExtension::Dimension(rows));
        assert_eq!(
            extension.rename_type_identities(&renaming),
            Ok(KernelOperation::Extension(TestExtension::Dimension(columns))),
        );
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
        let transforms = std::slice::from_ref(&transform);
        let read: KernelOperation = ReferenceReadOperation::new().with_transforms(transforms.to_vec()).into();
        assert_eq!(read.reference_access_descriptor(0), Some(ReferenceAccessDescriptor::new(transforms, 1..1)));
        assert_eq!(read.reference_access_descriptor(1), None);

        let store: KernelOperation = TileStoreOperation::new(vec![2], BoundaryPolicy::Masked)
            .unwrap()
            .with_transforms(transforms.to_vec())
            .into();
        assert_eq!(store.reference_access_descriptor(0), Some(ReferenceAccessDescriptor::new(transforms, 3..3)));
        assert_eq!(store.reference_access_descriptor(1), None);

        let update: KernelOperation = MaskedAtomicAddUpdateOperation::new().with_transforms(transforms.to_vec()).into();
        assert_eq!(update.reference_access_descriptor(0), Some(ReferenceAccessDescriptor::new(transforms, 3..3)));
        assert_eq!(update.reference_access_descriptor(1), None);

        // The extension uses a different path for each reference input.
        let copy = KernelOperation::Extension(TestExtension::CopyInto {
            source_first: true,
            transforms: [vec![], transforms.to_vec()],
        });
        assert_eq!(copy.reference_access_descriptor(0), Some(ReferenceAccessDescriptor::new(&[], 2..2)));
        assert_eq!(copy.reference_access_descriptor(1), Some(ReferenceAccessDescriptor::new(transforms, 2..2)));
        assert_eq!(copy.reference_access_descriptor(2), None);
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
        let vector = ArrayIrType::Array(ArrayType::new_static(DataType::F32, [2]));
        let (output_types, program) = TracingContext::<ArrayIrValue<Array>, KernelOperation>::trace(
            |inputs: Vec<KernelTracer>| Ok(vec![inputs[0].add(&inputs[1])?]),
            vec![vector.clone(), vector.clone()],
        )
        .unwrap();

        assert_eq!(output_types, vec![vector]);
        assert_eq!(
            program.to_string(),
            indoc! {"
                lambda %0:f32[2], %1:f32[2] .
                let %2:f32[2] = add %0 %1
                in (%2)"},
        );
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
        // The `#[kernel]` macro lowers `if` expressions to `condition`. Tracing visits each branch once, and
        // interpretation selects one of the resulting regions for each predicate.
        let true_calls = Cell::new(0);
        let false_calls = Cell::new(0);
        let (_, program) = TracingContext::<ArrayIrValue<Array>, KernelOperation>::trace(
            |inputs: Vec<KernelTracer>| {
                inputs[0].condition(
                    |inputs| {
                        true_calls.set(true_calls.get() + 1);
                        Ok(vec![inputs[0].add(&inputs[0])?])
                    },
                    |inputs| {
                        false_calls.set(false_calls.get() + 1);
                        Ok(vec![inputs[0].neg()?])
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

        let value = ArrayIrValue::Array(Array::scalar(3i64).unwrap());
        assert_eq!(
            program.interpret(vec![ArrayIrValue::Array(Array::scalar(true).unwrap()), value.clone()]),
            Ok(vec![ArrayIrValue::Array(Array::scalar(6i64).unwrap())]),
        );
        assert_eq!(
            program.interpret(vec![ArrayIrValue::Array(Array::scalar(false).unwrap()), value]),
            Ok(vec![ArrayIrValue::Array(Array::scalar(-3i64).unwrap())]),
        );
    }

    #[test]
    fn test_kernel_operation_interpretation_extension() {
        let context = EagerContext::<ArrayIrValue<Array>, KernelOperation<TestExtension>>::new();

        // The eager driver must also interpret the subtraction bound by the extension.
        let rebinding = KernelOperation::Extension(TestExtension::Rebinding);
        let input = ArrayIrValue::Array(Array::scalar(3i32).unwrap());
        assert_eq!(
            context.bind(rebinding, vec![], &[input]),
            Ok(vec![ArrayIrValue::Array(Array::scalar(0i32).unwrap())]),
        );

        let unavailable = KernelOperation::Extension(TestExtension::Synchronous);
        assert_eq!(unavailable.to_string(), "test_synchronous");
        assert_eq!(
            context.bind(unavailable, vec![], &[]),
            Err(ProgramError::MalformedProgram("test extension `test_synchronous` has no interpreter".to_owned())),
        );
    }

    #[test]
    fn test_kernel_operation_partial_evaluation() {
        let left = Array::scalar(2i32).unwrap();
        let right = Array::scalar(3i32).unwrap();
        let sum = Array::scalar(5i32).unwrap();

        check_operation_partial_evaluation!(
            backend = (ArrayIrValue<Array>, KernelOperation),
            operation = AddOperation::<ArrayType>::new(),
            cases = [
                {
                    inputs = [(@known, left.clone()), (@known, right.clone())],
                    outputs = [(@known, sum.clone())],
                    residual_instructions = 0,
                },
                {
                    inputs = [
                        (@known, left),
                        (@unknown(type = ArrayType::scalar(DataType::I32).into(), replay = right)),
                    ],
                    outputs = [(@residual, sum)],
                    residual_instructions = 1,
                },
            ],
        );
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
    fn test_kernel_operation_partial_evaluation_dynamic_broadcast() {
        // A known extent proves the broadcast is an identity even though the array remains unknown.
        let input = ArrayIrValue::Array(Array::vector(vec![1i32, 2, 3]).unwrap());
        let extent = ArrayIrValue::Dimension(DimensionValue::constant(3).unwrap());

        check_operation_partial_evaluation!(
            backend = (ArrayIrValue<Array>, KernelOperation),
            operation = DynamicBroadcastOperation::new(vec![0]),
            cases = [{
                inputs = [(@unknown(type = input.r#type().into_owned(), replay = input.clone())), (@known, extent)],
                outputs = [(@residual, input)],
                residual_instructions = 0,
            }],
        );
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
                        Ok(vec![inputs[0].neg()?])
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

        // Only the selected branch is inlined. The assertion in the other branch must not run.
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

        // Selecting the other branch must execute its ordered assertion.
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
    fn test_kernel_operation_partial_evaluation_rematerialize() {
        // Saving nothing forces the residual body to recompute the doubled first input.
        let operation = RematerializeOperation::<ArrayIrType>::new(ResidualPolicyReference::new(NothingSavable));
        let program = mixed_input_program(operation.into());
        let evaluation = program
            .partially_evaluate(&[
                PartialValue::Known(ArrayIrValue::Array(Array::scalar(3.0f32).unwrap())),
                PartialValue::Unknown(ArrayType::scalar(DataType::F32).into()),
            ])
            .unwrap();

        assert_eq!(
            evaluation.program().to_string(),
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
            evaluation.interpret(&EagerContext::new(), &[ArrayIrValue::Array(Array::scalar(4.0f32).unwrap())]),
            Ok(vec![ArrayIrValue::Array(Array::scalar(10.0f32).unwrap())]),
        );
    }

    #[test]
    fn test_kernel_operation_partial_evaluation_call() {
        let call = CallOperation::<ArrayIrType>::new(0);
        let program = mixed_input_program(call.clone().into());
        let left = ArrayIrValue::Array(Array::scalar(3.0f32).unwrap());
        let right = ArrayIrValue::Array(Array::scalar(4.0f32).unwrap());
        let sum = ArrayIrValue::Array(Array::scalar(10.0f32).unwrap());
        let scalar = right.r#type().into_owned();

        let folded = program
            .partially_evaluate(&[PartialValue::Known(left.clone()), PartialValue::Known(right.clone())])
            .unwrap();

        assert_eq!(folded.outputs(), &[PartialEvaluationOutput::Known(sum.clone())]);
        assert_eq!(
            folded.program().to_string(),
            indoc! {"
                lambda  .
                in ()"},
        );

        // With a single unknown input the entire call stays residual, sharing the original callee.
        let inputs = [PartialValue::Known(left), PartialValue::Unknown(scalar.clone())];
        let evaluation = program.partially_evaluate(&inputs).unwrap();
        let expected = indoc! {"
            lambda %0:f32[], %1:f32[] .
            let %2:f32[] = call %1 %0 [
                callee={
                    lambda %0:f32[], %1:f32[] .
                    let %2:f32[] = add %0 %0
                        %3:f32[] = add %2 %1
                    in (%3)
                },
            ]
            in (%2)"};
        let residual = evaluation.program();
        assert_eq!(residual.to_string(), expected);
        assert_eq!(evaluation.interpret(&EagerContext::new(), &[right]), Ok(vec![sum]));

        let callee = program.region_ref(program.instructions()[0].regions()[0]).unwrap().to_shared_program();
        let replay = residual.region_ref(residual.instructions()[0].regions()[0]).unwrap();
        assert!(Arc::ptr_eq(replay.interned_callee().unwrap(), &callee));

        // The function mesh is absent from the rendering. Only a staged parent clears it for the caller's mesh.
        let mesh = DeviceMesh::new(LogicalMesh::single_device(), vec![Device::new(0, 0)]).unwrap();
        let meshed = mixed_input_program(call.with_function_mesh(&mesh).into());
        let eager = meshed.partially_evaluate(&inputs).unwrap();
        assert_eq!(eager.program().to_string(), expected);
        let KernelOperation::Portable(ArrayIrOperation::Call(eager_call)) =
            eager.program().instructions()[0].operation()
        else {
            panic!("expected a portable call");
        };
        assert_eq!(eager_call.function_mesh(), Some(&mesh));

        let parent = TracingContext::<ArrayIrValue<Array>, KernelOperation>::new();
        let staged = meshed
            .partially_evaluate_in_context(
                &parent,
                &[PartialValue::Known(parent.input(scalar.clone())), PartialValue::Unknown(scalar)],
            )
            .unwrap();

        assert_eq!(staged.program().to_string(), expected);
        let KernelOperation::Portable(ArrayIrOperation::Call(staged_call)) =
            staged.program().instructions()[0].operation()
        else {
            panic!("expected a portable call");
        };
        assert_eq!(staged_call.function_mesh(), None);
    }

    #[test]
    fn test_kernel_operation_partial_evaluation_missing_callee() {
        let context = PartialEvaluationContext::new(EagerContext::<ArrayIrValue<Array>, KernelOperation>::new());
        let call = KernelOperation::Portable(ArrayIrOperation::Call(CallOperation::new(0)));
        assert_eq!(
            call.partially_evaluate(&context, &EmptyRegionDriver, &[]).unwrap_err(),
            ProgramError::MalformedProgram(format!(
                "operation `{CALL_OPERATION_NAME}` declares 1 region slots but 0 regions were attached",
            )),
        );

        // A failure retained by the context takes precedence over a subsequent call's missing callee.
        let predicate = context.lift(ArrayIrValue::Array(Array::scalar(false).unwrap())).unwrap();
        let outputs = context.bind(AssertOperation::<ArrayIrType>::new("earlier"), vec![], &[predicate]).unwrap();
        assert!(outputs.is_empty());

        let error = call.partially_evaluate(&context, &EmptyRegionDriver, &[]).unwrap_err();
        assert_eq!(
            error.downcast_custom::<AssertionError>(),
            Some(&AssertionError::Failed { message: "earlier".to_owned(), observations: vec![] }),
        );
    }

    #[test]
    fn test_kernel_operation_partial_evaluation_invalid_guard() {
        let context = PartialEvaluationContext::new(EagerContext::<ArrayIrValue<Array>, KernelOperation>::new());
        let guard = KernelOperation::Portable(ArrayIrOperation::Guard(GuardOperation::new(
            "entry",
            vec![ArrayType::scalar(DataType::I32).into()],
        )));

        assert_eq!(
            guard.partially_evaluate(&context, &EmptyRegionDriver, &[]).unwrap_err(),
            ProgramError::Type(TypeError::invalid("expected 1 input but got 0")),
        );
    }

    #[test]
    fn test_kernel_operation_partial_evaluation_composite() {
        let scalar = ArrayIrType::Array(ArrayType::scalar(DataType::F32));
        let (_, primal) = TracingContext::<ArrayIrValue<Array>, KernelOperation>::trace(
            |inputs: Vec<KernelTracer>| Ok(vec![inputs[0].add(&inputs[0])?]),
            vec![scalar.clone()],
        )
        .unwrap();

        let composite = CompositeOperation::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::from_rule_regions(
            CompositeJvpRule::Derived,
            false,
        );
        let (_, program) = TracingContext::<ArrayIrValue<Array>, KernelOperation>::trace(
            |inputs: Vec<KernelTracer>| inputs[0].context().bind(composite, vec![primal], &inputs),
            vec![scalar.clone()],
        )
        .unwrap();

        let input = ArrayIrValue::Array(Array::scalar(5.0f32).unwrap());
        let expected = ArrayIrValue::Array(Array::scalar(10.0f32).unwrap());
        let folded = program.partially_evaluate(&[PartialValue::Known(input.clone())]).unwrap();
        assert_eq!(folded.outputs(), &[PartialEvaluationOutput::Known(expected.clone())]);
        assert_eq!(
            folded.program().to_string(),
            indoc! {"
                lambda  .
                in ()"},
        );

        // The residual composite retains both its derived forward rule and the shared primal region.
        let evaluation = program.partially_evaluate(&[PartialValue::Unknown(scalar)]).unwrap();
        let residual = evaluation.program();
        assert_eq!(
            residual.to_string(),
            indoc! {"
                lambda %0:f32[] .
                let %1:f32[] = composite [jvp_from_primal=true] %0 [
                    primal={
                        lambda %0:f32[] .
                        let %1:f32[] = add %0 %0
                        in (%1)
                    },
                ]
                in (%1)"},
        );

        let primal = program.region_ref(program.instructions()[0].regions()[0]).unwrap().to_shared_program();
        let replay = residual.region_ref(residual.instructions()[0].regions()[0]).unwrap();
        assert!(Arc::ptr_eq(replay.interned_callee().unwrap(), &primal));
        assert_eq!(evaluation.interpret(&EagerContext::new(), &[input]), Ok(vec![expected]));
    }

    #[test]
    fn test_kernel_operation_partial_evaluation_requires_kernel_invocation() {
        // A known source reference can be read eagerly, but its window mask depends on the kernel invocation. Keep the
        // copy, its wait, and the extension allocation and release in the same residual program.
        let context =
            PartialEvaluationContext::new(EagerContext::<ArrayIrValue<Array>, KernelOperation<TestExtension>>::new());
        assert_eq!(context.reference_placement(), ReferencePlacement::Execute);

        let vector = ArrayType::new_static(DataType::I32, [2]);
        let live_source = ArrayReference::new(Array::vector(vec![1i32, 2]).unwrap());
        let source = PartialEvaluationValue::known_input(ArrayIrValue::Reference(live_source));
        let scratch = KernelOperation::Scratch(ScratchOperation::new(vector.clone(), 16).unwrap())
            .partially_evaluate(&context, &EmptyRegionDriver, &[])
            .unwrap();
        let mask = KernelOperation::WindowMask(WindowMaskOperation::new())
            .partially_evaluate(&context, &EmptyRegionDriver, std::slice::from_ref(&source))
            .unwrap();
        let token = KernelOperation::AsyncCopy(AsyncCopyOperation::new())
            .partially_evaluate(&context, &EmptyRegionDriver, &[source, scratch[0].clone()])
            .unwrap();
        KernelOperation::Wait(WaitOperation::new())
            .partially_evaluate(&context, &EmptyRegionDriver, &token)
            .unwrap();
        let allocated = KernelOperation::Extension(TestExtension::Allocate(vector))
            .partially_evaluate(&context, &EmptyRegionDriver, &[])
            .unwrap();
        KernelOperation::Extension(TestExtension::Release)
            .partially_evaluate(&context, &EmptyRegionDriver, &allocated)
            .unwrap();
        let evaluation = context.into_evaluation(mask).unwrap();

        assert_eq!(evaluation.known_reference_inputs().collect::<Vec<_>>(), vec![0]);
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
        let expected = Array::vector(vec![1i32, 4]).unwrap();
        let (reference, executed) = evaluate_reference_accesses(ReferencePlacement::Execute);
        assert_eq!(reference.read(), Ok(expected.clone()));
        assert_eq!(executed.outputs(), &[PartialEvaluationOutput::Known(ArrayIrValue::Array(expected.clone()))]);
        assert_eq!(
            executed.program().to_string(),
            indoc! {"
                lambda  .
                in ()"},
        );

        let (reference, staged) = evaluate_reference_accesses(ReferencePlacement::Stage);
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
    fn test_kernel_operation_partial_evaluation_known_extension() {
        // This extension is pure and has an eager interpretation, so only its family rule prevents folding.
        let context =
            PartialEvaluationContext::new(EagerContext::<ArrayIrValue<Array>, KernelOperation<TestExtension>>::new());
        let input = PartialEvaluationValue::known_input(ArrayIrValue::Array(Array::scalar(3i32).unwrap()));
        let outputs = KernelOperation::Extension(TestExtension::Rebinding)
            .partially_evaluate(&context, &EmptyRegionDriver, &[input])
            .unwrap();
        let evaluation = context.into_evaluation(outputs).unwrap();

        assert_eq!(evaluation.outputs(), &[PartialEvaluationOutput::Unknown(0)]);
        assert_eq!(
            evaluation.program().to_string(),
            indoc! {"
                lambda %0:i32[] .
                let %1:i32[] = test_rebinding %0
                in (%1)"},
        );
    }

    #[test]
    fn test_kernel_operation_split_on_residual_demand() {
        let parent = TracingContext::<ArrayIrValue<Array>, KernelOperation>::new();
        let context = PartialEvaluationContext::new(parent.clone())
            .with_residual_policy(&ResidualPolicyReference::new(NothingSavable));
        let scalar = ArrayIrType::Array(ArrayType::scalar(DataType::F32));
        let known_input = PartialEvaluationValue::known_input(parent.input(scalar.clone()));

        // A regionless operation has no interior values to save.
        let add: KernelOperation = KernelOperation::from(ArrayOperation::Add(AddOperation::new()));
        assert!(matches!(
            add.split_on_residual_demand(
                &context,
                &EmptyRegionDriver,
                &[known_input.clone(), known_input.clone()],
                &[true],
            ),
            Ok(None),
        ));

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
        assert!(matches!(
            call.split_on_residual_demand(
                &saving,
                &ResidualDemandDriver { regions: &[callee] },
                std::slice::from_ref(&known_input),
                &[true],
            ),
            Ok(None),
        ));
    }

    #[test]
    fn test_kernel_operation_split_on_residual_demand_condition() {
        // A symbolic predicate keeps both branches in the residual condition.
        let parent = TracingContext::<ArrayIrValue<Array>, KernelOperation>::new();
        let context = PartialEvaluationContext::new(parent.clone())
            .with_residual_policy(&ResidualPolicyReference::new(NothingSavable));
        let scalar = ArrayIrType::Array(ArrayType::scalar(DataType::F32));
        let known_input = PartialEvaluationValue::known_input(parent.input(scalar.clone()));

        let (_, double) = TracingContext::<ArrayIrValue<Array>, KernelOperation>::trace(
            |inputs: Vec<KernelTracer>| Ok(vec![inputs[0].add(&inputs[0])?]),
            vec![scalar.clone()],
        )
        .unwrap();
        let (_, negate) = TracingContext::<ArrayIrValue<Array>, KernelOperation>::trace(
            |inputs: Vec<KernelTracer>| Ok(vec![inputs[0].neg()?]),
            vec![scalar.clone()],
        )
        .unwrap();

        let predicate = PartialEvaluationValue::known_input(parent.input(ArrayType::scalar(DataType::Boolean).into()));
        let condition: KernelOperation = KernelOperation::from(ConditionOperation::<ArrayIrType>::new());
        let split = condition
            .split_on_residual_demand(
                &context,
                &ResidualDemandDriver { regions: &[double, negate] },
                &[predicate, known_input],
                &[true],
            )
            .unwrap()
            .unwrap();

        assert_eq!(split.known_outputs().len(), 1);
        assert_eq!(split.known_outputs()[0].r#type().as_ref(), &scalar);

        let (_, replayed) = split.into_parts();
        let evaluation = context.into_evaluation(replayed).unwrap();
        assert_eq!(
            evaluation.program().to_string(),
            indoc! {"
                lambda %0:bool[], %1:f32[] .
                let %2:f32[] = condition %0 %1 [
                    true={
                        lambda %0:f32[] .
                        let %1:f32[] = add %0 %0
                        in (%1)
                    },
                    false={
                        lambda %0:f32[] .
                        let %1:f32[] = neg %0
                        in (%1)
                    },
                ]
                in (%2)"},
        );
    }

    #[test]
    fn test_kernel_operation_split_on_residual_demand_scan() {
        // Both scan outputs are known, but only the stack is demanded for replay.
        let parent = TracingContext::<ArrayIrValue<Array>, KernelOperation>::new();
        let scalar = ArrayIrType::Array(ArrayType::scalar(DataType::F32));
        let (_, body) = TracingContext::<ArrayIrValue<Array>, KernelOperation>::trace(
            |inputs: Vec<KernelTracer>| Ok(vec![inputs[1].clone(), inputs[1].add(&inputs[1])?]),
            vec![ArrayType::scalar(DataType::I64).into(), scalar.clone()],
        )
        .unwrap();

        let context = PartialEvaluationContext::new(parent.clone())
            .with_residual_policy(&ResidualPolicyReference::new(NothingSavable));
        let carry = PartialEvaluationValue::known_input(parent.input(scalar.clone()));
        let scan: KernelOperation = KernelOperation::from(ScanOperation::<ArrayIrType>::new(1, 2usize));
        let split = scan
            .split_on_residual_demand(&context, &ResidualDemandDriver { regions: &[body] }, &[carry], &[false, true])
            .unwrap()
            .unwrap();

        assert_eq!(split.known_outputs().len(), 2);
        assert_eq!(split.known_outputs()[0].r#type().as_ref(), &scalar);

        let stack = ArrayIrType::Array(ArrayType::new_static(DataType::F32, [2]));
        assert_eq!(split.known_outputs()[1].r#type().as_ref(), &stack);

        let (_, replayed) = split.into_parts();
        let evaluation = context.into_evaluation(replayed).unwrap();
        assert_eq!(
            evaluation.program().to_string(),
            indoc! {"
                lambda %0:f32[] .
                let %1:f32[], %2:f32[2] = scan [carry_count=1, iteration_count=2, reverse=false] %0 [
                    body={
                        lambda %0:i64[], %1:f32[] .
                        let %2:f32[] = add %1 %1
                        in (%1, %2)
                    },
                ]
                in (%2)"},
        );
    }

    #[test]
    fn test_kernel_operation_projected_payload() {
        // Projection reaches both direct and nested portable payloads. Extension payloads stay opaque.
        let wait = KernelOperation::<NoKernelExtension>::from(WaitOperation);
        let add = KernelOperation::<NoKernelExtension>::from(ArrayOperation::Add(AddOperation::new()));
        let payload = ArrayIrOperation::from(ArrayOperation::Add(AddOperation::new()));
        let extension = KernelOperation::Extension(ForwardingExtension::ArrayIr(payload));

        assert_eq!(wait.projected_payload::<WaitOperation>(), Some(&WaitOperation));
        assert_eq!(wait.projected_payload::<AddOperation<ArrayType>>(), None);
        assert_eq!(add.projected_payload::<AddOperation<ArrayType>>(), Some(&AddOperation::new()));
        assert_eq!(add.projected_payload::<WaitOperation>(), None);
        assert_eq!(extension.projected_payload::<AddOperation<ArrayType>>(), None);
    }

    #[test]
    fn test_kernel_operation_from_payload() {
        let wait = KernelOperation::<NoKernelExtension>::from_payload(ErasedOperation::new(WaitOperation)).unwrap();
        assert_eq!(wait, KernelOperation::Wait(WaitOperation));

        let add = ErasedOperation::new(AddOperation::<ArrayType>::new());
        assert_eq!(
            KernelOperation::<NoKernelExtension>::from_payload(add).unwrap(),
            KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::Add(AddOperation::new()))),
        );

        // A typed conversion exists for this tag, but the family stores only array tags. The caller gets the original
        // payload back when construction by exact type fails.
        let tag = TagOperation::<ArrayIrType>::new("unsupported");
        let payload =
            KernelOperation::<NoKernelExtension>::from_payload(ErasedOperation::new(tag.clone())).unwrap_err();
        assert_eq!(payload.downcast::<TagOperation<ArrayIrType>>().unwrap(), tag);
    }

    #[test]
    fn test_kernel_operation_axes() {
        // Only the portable family exposes collective axes, even when the extension holds the same payload.
        let index = ArrayOperation::<Array>::AxisIndex(AxisIndexOperation::new("x".to_owned()));
        let portable: KernelOperation = index.clone().into();
        assert_eq!(portable.axes().as_ref(), &CollectiveAxes::from("x"));

        let extension = KernelOperation::Extension(ForwardingExtension::ArrayIr(index.into()));
        assert_eq!(extension.axes().as_ref(), &CollectiveAxes::default());

        let wait: KernelOperation = WaitOperation.into();
        assert_eq!(wait.axes().as_ref(), &CollectiveAxes::default());
    }

    #[test]
    fn test_kernel_operation_interpret_in_lockstep() {
        let mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Manual).unwrap()]).unwrap();
        let boundary = ShardMapBoundary::new(mesh, vec![], vec![], vec!["x".to_owned()])
            .unwrap()
            .with_check_manual_variation(false);
        let grid = LockstepDeviceGrid::new(vec![("x".to_owned(), 2)]).unwrap();

        let context = LockstepDomain::<KernelOperation>::new(grid, vec![boundary]);
        let index = ArrayOperation::<Array>::AxisIndex(AxisIndexOperation::new("x".to_owned()));
        let portable: KernelOperation = index.clone().into();
        let outputs = portable.interpret_in_lockstep(&context, &EmptyRegionDriver, &[]).unwrap().unwrap();
        assert_eq!(outputs.len(), 1);
        assert_eq!(
            outputs[0].values(),
            &[ArrayIrValue::Array(Array::scalar(0u64).unwrap()), ArrayIrValue::Array(Array::scalar(1u64).unwrap())],
        );

        let extension = KernelOperation::Extension(ForwardingExtension::ArrayIr(index.into()));
        assert!(extension.interpret_in_lockstep(&context, &EmptyRegionDriver, &[]).is_none());
    }

    #[test]
    fn test_kernel_operation_discharge_references() {
        let definition = scalar_copy_definition();
        let operation: KernelOperation = definition.operation().clone().into();
        let body = [Arc::new(definition.body().clone())];
        let attached = AttachedRegions::Callees(&body);
        let driver = RecursiveReferenceDischargeDriver::new(&attached, None);

        // Outer discharge preserves the call's local reads and writes and returns ordinary values.
        let (output_types, program) = TracingContext::<ArrayIrValue<Array>, KernelOperation>::trace(
            |inputs: Vec<KernelTracer>| {
                let discharge =
                    ReferenceDischargeContext::<_, ArrayReferenceDischarge>::new(inputs[0].context().clone());
                let outputs = operation.discharge_references(
                    &discharge,
                    &driver,
                    &[ReferenceDischargeValue::Value(inputs[0].clone())],
                )?;
                outputs
                    .iter()
                    .map(|output| output.try_as_value("discharged kernel output").cloned())
                    .collect::<Result<Vec<_>, _>>()
            },
            definition.operation().input_types(),
        )
        .unwrap();

        assert_eq!(output_types, vec![ArrayIrType::Array(ArrayType::scalar(DataType::F32))]);
        assert_eq!(program.to_string(), DISCHARGED_SCALAR_COPY);
    }

    #[test]
    fn test_kernel_operation_discharge_references_rejects_body_operations() {
        let outer = TracingContext::<ArrayIrValue<Array>, KernelOperation<TestExtension>>::new();
        let discharge = ReferenceDischargeContext::<_, ArrayReferenceDischarge>::new(outer);
        let scratch = ScratchOperation::new(ArrayType::scalar(DataType::F32), 16).unwrap();
        let load = TileLoadOperation::new(vec![2], BoundaryPolicy::Masked).unwrap();

        // Only a kernel call owns its references. A standalone operation cannot discharge them in the caller.
        for (operation, name) in [
            (KernelOperation::from(AddOperation::<ArrayType>::new()), ADD_OPERATION_NAME),
            (KernelOperation::Scratch(scratch), SCRATCH_OPERATION_NAME),
            (KernelOperation::TileLoad(load), TILE_LOAD_OPERATION_NAME),
            (KernelOperation::Wait(WaitOperation), WAIT_OPERATION_NAME),
            (KernelOperation::Extension(TestExtension::Synchronous), "test_synchronous"),
        ] {
            assert_eq!(
                operation.discharge_references(&discharge, &EmptyRegionDriver, &[]),
                Err(ProgramError::MalformedProgram(format!(
                    "kernel operation `{name}` requires owner reference discharge",
                ))),
            );
        }
    }

    #[test]
    fn test_kernel_operation_discharge_references_invalid_call() {
        let definition = scalar_copy_definition();
        let operation: KernelOperation = definition.operation().clone().into();
        let outer = TracingContext::<ArrayIrValue<Array>, KernelOperation>::new();
        let discharge = ReferenceDischargeContext::<_, ArrayReferenceDischarge>::new(outer.clone());
        let scalar = ArrayType::scalar(DataType::F32);

        let input = outer.input(scalar.clone().into());
        assert_eq!(
            operation.discharge_references(
                &discharge,
                &EmptyRegionDriver,
                &[ReferenceDischargeValue::Value(input.clone())],
            ),
            Err(ProgramError::MalformedProgram(format!(
                "operation `{KERNEL_CALL_OPERATION_NAME}` declares 1 region slots but 0 regions were attached",
            ))),
        );

        // A valid body still cannot accept a reference across the value-only call boundary.
        let body = [Arc::new(definition.body().clone())];
        let attached = AttachedRegions::Callees(&body);
        let driver = RecursiveReferenceDischargeDriver::new(&attached, None);
        let reference = discharge.bind_discharged(ReferenceType::new(scalar), input).unwrap();
        let expected = format!(
            "reference discharge expected a value input 0 of `{KERNEL_CALL_OPERATION_NAME}` but received {reference}",
        );

        assert_eq!(
            operation.discharge_references(&discharge, &driver, &[ReferenceDischargeValue::from(reference)]),
            Err(ProgramError::MalformedProgram(expected)),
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

        let definition = scalar_copy_definition();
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
                outputs
                    .iter()
                    .map(|output| output.try_as_value("discharged kernel output").cloned())
                    .collect::<Result<Vec<_>, _>>()
            },
            definition.operation().input_types(),
        )
        .unwrap();

        assert_eq!(output_types, vec![ArrayIrType::Array(ArrayType::scalar(DataType::F32))]);
        assert_eq!(program.to_string(), DISCHARGED_SCALAR_COPY);
    }

    #[test]
    fn test_kernel_operation_projection() {
        assert_kernel_projections::<KernelOperation>();
        assert_kernel_projections::<KernelOperation<TestExtension>>();

        let array = ArrayOperation::Add(AddOperation::new());
        assert_eq!(
            KernelOperation::<NoKernelExtension>::from(array.clone()),
            KernelOperation::Portable(ArrayIrOperation::Array(array)),
        );

        let bounds = DimensionBounds::positive(Some(9)).unwrap();
        let left = DimensionType::new("left", bounds);
        let right = DimensionType::new("right", bounds);
        let sum = DimensionAddOperation::new(&left, &right).unwrap();
        let dimension = DimensionOperation::Add(sum.clone());
        let expected = KernelOperation::Portable(ArrayIrOperation::Dimension(dimension.clone()));
        assert_eq!(KernelOperation::<NoKernelExtension>::from(dimension), expected);
        assert_eq!(KernelOperation::<NoKernelExtension>::from(sum), expected);
    }

    #[test]
    fn test_kernel_operation_provide() {
        let scalar = ArrayType::scalar(DataType::F32);
        let scalar_ir = ArrayIrType::Array(scalar.clone());
        let dimension = ArrayIrType::Dimension(DimensionType::from(Dimension::Static(2)));

        // Materialization depends on the requested type even though there are no inputs.
        assert_eq!(
            KernelOperation::<NoKernelExtension>::provide(ZeroOperation::new(scalar_ir.clone()), &[]),
            Ok(KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::Zero(ZeroOperation::new(
                scalar.clone(),
            ))))),
        );
        assert_eq!(
            KernelOperation::<NoKernelExtension>::provide(ZeroOperation::new(dimension.clone()), &[]),
            Err(ProgramError::Type(TypeError::invalid("cannot materialize a zero for a first-class dimension type"))),
        );

        assert_eq!(
            KernelOperation::<NoKernelExtension>::provide(OneOperation::new(scalar_ir.clone()), &[]),
            Ok(KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::One(OneOperation::new(scalar))))),
        );
        assert_eq!(
            KernelOperation::<NoKernelExtension>::provide(OneOperation::new(dimension.clone()), &[]),
            Err(ProgramError::Type(TypeError::invalid("cannot materialize a one for a first-class dimension type"))),
        );

        // Addition selects the array member using both input types.
        assert_eq!(
            KernelOperation::<NoKernelExtension>::provide(
                AddOperation::<ArrayIrType>::new(),
                &[&scalar_ir, &scalar_ir],
            ),
            Ok(KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::Add(AddOperation::new())))),
        );
        assert_eq!(
            KernelOperation::<NoKernelExtension>::provide(
                AddOperation::<ArrayIrType>::new(),
                &[&dimension, &scalar_ir],
            ),
            Err(ProgramError::Type(TypeError::invalid(format!(
                "`{ADD_OPERATION_NAME}` input 0 must be an array but got type `dimension<2>`",
            )))),
        );
    }

    #[test]
    fn test_kernel_operation_provide_guard() {
        let extent = DimensionVariable::new("n", DimensionBounds::positive(Some(8)).unwrap());
        let declared = ArrayIrType::Array(ArrayType::new(DataType::F32, Shape::new(vec![Dimension::Dynamic(extent)])));
        let actual = ArrayIrType::Array(ArrayType::new_static(DataType::F32, [4]));
        let guard = GuardOperation::new("entry", vec![declared]);

        assert_eq!(
            KernelOperation::<NoKernelExtension>::provide(guard.clone(), &[&actual]),
            Ok(KernelOperation::Portable(ArrayIrOperation::Guard(guard.clone()))),
        );
        assert_eq!(
            KernelOperation::<NoKernelExtension>::provide(guard, &[]),
            Err(ProgramError::InvalidInputCount { expected: 1, actual: 0 }),
        );
    }

    #[test]
    fn test_kernel_operation_from() {
        // These conversions select the array member even for payloads parameterized by `ArrayIrType`.
        assert_eq!(
            KernelOperation::<NoKernelExtension>::from(AddOperation::<ArrayType>::new()),
            KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::Add(AddOperation::new()))),
        );
        assert_eq!(
            KernelOperation::<NoKernelExtension>::from(ParallelVaryOperation::new("x".to_owned())),
            KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::ParallelVary(
                ParallelVaryOperation::new("x".to_owned()),
            ))),
        );
        assert_eq!(
            KernelOperation::<NoKernelExtension>::from(StopGradientOperation::<ArrayIrType>::new()),
            KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::StopGradient(
                StopGradientOperation::new(),
            ))),
        );
        assert_eq!(
            KernelOperation::<NoKernelExtension>::from(TagOperation::<ArrayIrType>::new("tile")),
            KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::Tag(TagOperation::new("tile")))),
        );
        assert_eq!(
            KernelOperation::<NoKernelExtension>::from(PrintOperation::<ArrayIrType>::new("debug")),
            KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::Print(PrintOperation::new("debug")))),
        );

        // Operations that need the full array IR family keep their original payload.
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
    fn test_kernel_operation_from_zero() {
        // A dynamic extent needs an explicit size input that the array member cannot represent.
        let scalar = ZeroOperation::new(ArrayType::scalar(DataType::F32));
        assert_eq!(
            KernelOperation::<NoKernelExtension>::from(scalar.clone()),
            KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::Zero(scalar))),
        );

        let rows = DimensionVariable::new("rows", DimensionBounds::positive(Some(8)).unwrap());
        let dynamic = ZeroOperation::new(ArrayType::new(DataType::F32, Shape::new(vec![Dimension::Dynamic(rows)])));
        assert_eq!(
            KernelOperation::<NoKernelExtension>::from(dynamic.clone()),
            KernelOperation::Portable(ArrayIrOperation::Zero(dynamic)),
        );
    }

    #[test]
    fn test_kernel_operation_from_shard_map() {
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
    }

    #[test]
    fn test_kernel_operation_staging_compare_and_select() {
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
    fn test_kernel_operation_staging_references() {
        let r#type = ArrayIrType::Reference(ReferenceType::new(ArrayType::scalar(DataType::I32)));
        let (_, program) = TracingContext::<ArrayIrValue<Array>, KernelOperation>::trace(
            |inputs: Vec<KernelTracer>| {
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

        // The staged instruction retains the exact portable payload needed by reference transforms.
        let swap = program.instructions()[1].operation();
        assert_eq!(
            swap.projected_payload::<ReferenceSwapOperation<ArrayType, ArrayIrType, ArrayReferenceTransform>>(),
            Some(&ReferenceSwapOperation::new()),
        );
    }

    #[test]
    fn test_kernel_operation_encode() {
        let scalar = ArrayIrType::Array(ArrayType::scalar(DataType::F32));
        let add: KernelOperation = AddOperation::<ArrayType>::new().into();
        assert_eq!(
            add.encode(&[scalar.clone(), scalar], &mut SerializationEncoder::new()),
            Ok(SerializedKernelOperation::Portable(SerializedArrayIrOperation::Array(SerializedArrayOperation::Add))),
        );

        for (operation, record) in kernel_memory_operation_records() {
            assert_eq!(operation.encode(&[], &mut SerializationEncoder::new()), Ok(record));
        }
    }

    #[test]
    fn test_kernel_operation_encode_rejects_nested_calls_and_extensions() {
        let call = KernelCallOperation::new(Grid::empty(), vec![]).unwrap();
        assert_eq!(
            KernelOperation::<NoKernelExtension>::Call(call).encode(&[], &mut SerializationEncoder::new()),
            Err(SerializationError::unsupported(format!("nested `{KERNEL_CALL_OPERATION_NAME}`"))),
        );

        // Even an extension with an exact semantic key has no portable wire representation.
        let extension = KernelOperation::Extension(TestExtension::HiddenKey { key: 42, exact: true });
        assert_eq!(
            extension.encode(&[], &mut SerializationEncoder::new()),
            Err(SerializationError::unsupported("kernel extension `hidden_key_extension`")),
        );
    }

    #[test]
    fn test_kernel_operation_encode_composite() {
        let rules =
            CustomRuleRegistration::new(CustomRuleDefinition::<ArrayIrValue<Array>, KernelOperation>::new("square"));
        let composite = KernelOperation::from(CompositeOperation::new(rules.reference()));
        assert_eq!(
            composite.encode(&[], &mut SerializationEncoder::new()).map(|_| ()),
            Err(SerializationError::unsupported("`composite` with kernel rules")),
        );
        assert_eq!(
            composite.encode_operation_key(&[], &mut SemanticKeyEncoder::new()).map(|_| ()),
            Err(SerializationError::unsupported("`composite` with kernel rules")),
        );
    }

    #[test]
    fn test_kernel_operation_encode_tile_transforms() {
        // The instruction records tile access paths separately from the operation payload.
        let transform = ArrayReferenceTransform::Index { axis: 0, index: ArrayReferenceTransformIndex::Static(1) };
        let load = TileLoadOperation::new(vec![2], BoundaryPolicy::Masked).unwrap();
        let store = TileStoreOperation::new(vec![2], BoundaryPolicy::InBounds).unwrap();
        let viewed_load =
            KernelOperation::<NoKernelExtension>::TileLoad(load.clone().with_transforms(vec![transform.clone()]));
        let viewed_store =
            KernelOperation::<NoKernelExtension>::TileStore(store.clone().with_transforms(vec![transform]));

        assert_eq!(
            viewed_load.encode(&[], &mut SerializationEncoder::new()),
            Ok(SerializedKernelOperation::TileLoad(load)),
        );
        assert_eq!(
            viewed_store.encode(&[], &mut SerializationEncoder::new()),
            Ok(SerializedKernelOperation::TileStore(store)),
        );
    }

    #[test]
    fn test_kernel_operation_encode_record_budget() {
        for (operation, record) in two_record_operations() {
            assert_eq!(operation.encode(&[], &mut SerializationEncoder::new().with_maximum_records(2)), Ok(record));
            assert_eq!(
                operation.encode(&[], &mut SerializationEncoder::new().with_maximum_records(1)),
                Err(SerializationError::unsupported("record count exceeding 1")),
            );
        }
    }

    #[test]
    fn test_kernel_operation_decode() {
        let decoder = SerializationDecoder::new(Vec::new());
        let scalar = ArrayIrType::Array(ArrayType::scalar(DataType::F32));
        let add = SerializedKernelOperation::Portable(SerializedArrayIrOperation::Array(SerializedArrayOperation::Add));
        assert_eq!(
            KernelOperation::<NoKernelExtension>::decode(add, &[scalar.clone(), scalar], &decoder),
            Ok(KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::Add(AddOperation::new())))),
        );

        for (operation, record) in kernel_memory_operation_records() {
            assert_eq!(KernelOperation::decode(record, &[], &decoder), Ok(operation));
        }
    }

    #[test]
    fn test_kernel_operation_decode_tile_transforms() {
        // A wire record constructed in memory can still contain stale access transforms.
        let decoder = SerializationDecoder::new(Vec::new());
        let transform = ArrayReferenceTransform::Index { axis: 0, index: ArrayReferenceTransformIndex::Static(1) };
        let load = TileLoadOperation::new(vec![2], BoundaryPolicy::Masked).unwrap();
        let store = TileStoreOperation::new(vec![2], BoundaryPolicy::InBounds).unwrap();
        let viewed_load = SerializedKernelOperation::TileLoad(load.clone().with_transforms(vec![transform.clone()]));
        let viewed_store = SerializedKernelOperation::TileStore(store.clone().with_transforms(vec![transform]));

        assert_eq!(
            KernelOperation::<NoKernelExtension>::decode(viewed_load, &[], &decoder),
            Ok(KernelOperation::TileLoad(load)),
        );
        assert_eq!(
            KernelOperation::<NoKernelExtension>::decode(viewed_store, &[], &decoder),
            Ok(KernelOperation::TileStore(store)),
        );
    }

    #[test]
    fn test_kernel_operation_decode_record_budget() {
        for (operation, record) in two_record_operations() {
            let decoder = SerializationDecoder::new(Vec::new()).with_maximum_records(2);
            assert_eq!(KernelOperation::decode(record.clone(), &[], &decoder), Ok(operation));

            let decoder = SerializationDecoder::new(Vec::new()).with_maximum_records(1);
            assert_eq!(
                KernelOperation::<NoKernelExtension>::decode(record, &[], &decoder),
                Err(SerializationError::invalid("record count exceeds 1")),
            );
        }
    }

    #[test]
    fn test_kernel_operation_decode_rejects_oversized_tiles() {
        // A 32-bit host cannot represent an extent above the canonical limit.
        let Some(oversized) = MAX_DIMENSION_EXTENT.checked_add(1) else { return };
        for (variant, policy, name) in
            [("TileLoad", "Masked", TILE_LOAD_OPERATION_NAME), ("TileStore", "InBounds", TILE_STORE_OPERATION_NAME)]
        {
            let record = serde_json::from_value(serde_json::json!({
                (variant): {
                    "block_shape": [oversized],
                    "boundary_policy": policy,
                    "requires_runtime_assertion": true,
                },
            }))
            .unwrap();

            assert_eq!(
                KernelOperation::<NoKernelExtension>::decode(record, &[], &SerializationDecoder::new(Vec::new())),
                Err(SerializationError::Program(ProgramError::Type(TypeError::invalid(format!(
                    "`{name}` block shape exceeds the canonical dimension width",
                ))))),
            );
        }
    }

    #[test]
    fn test_kernel_operation_encode_operation_key() {
        let scalar = ArrayIrType::Array(ArrayType::scalar(DataType::F32));
        let add: KernelOperation = AddOperation::<ArrayType>::new().into();
        assert_eq!(
            add.encode_operation_key(&[scalar.clone(), scalar], &mut SemanticKeyEncoder::new()),
            Ok(KernelOperationKey::Portable(ArrayIrOperationKey::Array(ArrayOperationKey::Wire(
                SerializedArrayOperation::Add,
            )))),
        );

        let call = KernelCallOperation::new(Grid::empty(), vec![]).unwrap();
        let key = call.encode_key(&mut SemanticKeyEncoder::new()).unwrap();
        assert_eq!(
            KernelOperation::<NoKernelExtension>::Call(call).encode_operation_key(&[], &mut SemanticKeyEncoder::new()),
            Ok(KernelOperationKey::Call(Box::new(key))),
        );

        for (operation, record) in kernel_memory_operation_records() {
            assert_eq!(
                operation.encode_operation_key(&[], &mut SemanticKeyEncoder::new()),
                Ok(KernelOperationKey::Wire(record)),
            );
        }
    }

    #[test]
    fn test_kernel_operation_encode_operation_key_extension() {
        let extension = KernelOperation::Extension(TestExtension::HiddenKey { key: 42, exact: true });
        let mut bytes = b"test.hidden_key_extension\0v1\0".to_vec();
        bytes.extend_from_slice(&42u32.to_le_bytes());
        assert_eq!(
            extension.encode_operation_key(&[], &mut SemanticKeyEncoder::new()),
            Ok(KernelOperationKey::Extension(bytes)),
        );

        let unkeyed = KernelOperation::Extension(TestExtension::HiddenKey { key: 42, exact: false });
        assert_eq!(
            unkeyed.encode_operation_key(&[], &mut SemanticKeyEncoder::new()),
            Err(SerializationError::Type(TypeError::invalid(
                "kernel extension `hidden_key_extension` has no exact semantic identity contract",
            ))),
        );
    }

    #[test]
    fn test_kernel_operation_encode_operation_key_extension_identities() {
        // The same identity reuses its first index across operations. Renaming either identity leaves the keys intact.
        let expected = [0usize, 1, 0].map(|index| {
            let mut bytes = b"test.dimension\0v1\0".to_vec();
            bytes.extend_from_slice(&index.to_le_bytes());
            KernelOperationKey::Extension(bytes)
        });
        assert_eq!(dimension_extension_keys("rows", "columns"), expected);
        assert_eq!(dimension_extension_keys("m", "n"), expected);
    }

    #[test]
    fn test_serialized_kernel_operation() {
        let wait = SerializedKernelOperation::Wait;
        assert_eq!(wait.clone(), SerializedKernelOperation::Wait);
        assert_ne!(wait, SerializedKernelOperation::AsyncCopy);
        assert_eq!(format!("{wait:?}"), "Wait");

        let load = TileLoadOperation::new(vec![4], BoundaryPolicy::Masked).unwrap();
        for (record, json) in [
            (
                SerializedKernelOperation::TileLoad(load),
                r#"{"TileLoad":{"block_shape":[4],"boundary_policy":"Masked","requires_runtime_assertion":true}}"#,
            ),
            (wait, r#""Wait""#),
            (SerializedKernelOperation::MaskedAtomicAddUpdate, r#""MaskedAtomicAddUpdate""#),
        ] {
            assert_eq!(serde_json::to_string(&record).unwrap(), json);
            assert_eq!(serde_json::from_str::<SerializedKernelOperation>(json).unwrap(), record);
        }
    }

    #[test]
    fn test_serialized_kernel_operation_rejects_unknown_variants_and_fields() {
        // Serde appends the list of allowed variants or fields to each diagnostic.
        let unknown_variant = serde_json::from_str::<SerializedKernelOperation>(r#"{"Extension":[1,2]}"#).unwrap_err();
        assert!(unknown_variant.to_string().starts_with("unknown variant `Extension`"));

        let unknown_field = serde_json::from_value::<SerializedKernelOperation>(serde_json::json!({
            "TileLoad": {
                "block_shape": [4],
                "boundary_policy": "Masked",
                "requires_runtime_assertion": true,
                "extra": 1,
            },
        }))
        .unwrap_err();

        assert!(unknown_field.to_string().starts_with("unknown field `extra`"));
    }

    #[test]
    fn test_kernel_operation_key() {
        let wire = KernelOperationKey::Wire(SerializedKernelOperation::Wait);
        assert_eq!(wire.clone(), KernelOperationKey::Wire(SerializedKernelOperation::Wait));
        assert_eq!(format!("{wire:?}"), "Wire(Wait)");
        assert_eq!(serde_json::to_string(&wire).unwrap(), r#"{"Wire":"Wait"}"#);

        let portable = KernelOperationKey::Portable(ArrayIrOperationKey::Array(ArrayOperationKey::Wire(
            SerializedArrayOperation::Add,
        )));
        assert_ne!(portable, wire);
        assert_eq!(serde_json::to_string(&portable).unwrap(), r#"{"Portable":{"Array":{"Wire":"Add"}}}"#);

        let call = KernelCallOperation::new(Grid::empty(), vec![]).unwrap();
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
    fn test_is_completion_compatible() {
        // A portable copy has exactly one completion, a portable wait without any preceding commit.
        assert!(is_completion_compatible(None, false, None, false));
        assert!(!is_completion_compatible(None, true, None, false));
        assert!(!is_completion_compatible(None, false, None, true));
        assert!(!is_completion_compatible(None, true, None, true));

        let default = KernelExtensionCompletionProtocol::default();
        let relaxed = KernelExtensionCompletionProtocol::new("mosaic_gpu.tmem");
        let strict = relaxed.with_required_commit();

        // The default extension protocol is distinct from the portable protocol in both directions.
        assert!(!is_completion_compatible(None, false, Some(default), false));
        assert!(!is_completion_compatible(None, false, Some(default), true));
        assert!(!is_completion_compatible(Some(default), false, None, false));
        assert!(!is_completion_compatible(Some(default), false, None, true));

        // A relaxed protocol permits any number of commits before a wait, including zero.
        assert!(is_completion_compatible(Some(relaxed), false, Some(relaxed), true));
        assert!(is_completion_compatible(Some(relaxed), true, Some(relaxed), true));
        assert!(is_completion_compatible(Some(relaxed), false, Some(relaxed), false));
        assert!(is_completion_compatible(Some(relaxed), true, Some(relaxed), false));

        // A legal action still requires matching names and commit requirements.
        assert!(!is_completion_compatible(Some(relaxed), false, Some(strict), false));
        assert!(!is_completion_compatible(Some(strict), false, Some(relaxed), true));
        assert!(!is_completion_compatible(Some(relaxed), false, Some(default), false));

        // A strict protocol permits one commit followed by one wait.
        assert!(is_completion_compatible(Some(strict), false, Some(strict), true));
        assert!(!is_completion_compatible(Some(strict), true, Some(strict), true));
        assert!(!is_completion_compatible(Some(strict), false, Some(strict), false));
        assert!(is_completion_compatible(Some(strict), true, Some(strict), false));
    }
}
