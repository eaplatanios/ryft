//! XLA backend operation family and the StableHLO lowering of its operations. [`Operation`] is the universe of staged
//! operations that the XLA backend owns. It flattens the core array operation payloads of [`ArrayIrOperation`],
//! including the call of a staged program (i.e., [`call`](CallOperation)), into one family, together with backend
//! operations such as portable kernel instructions, so that the regions of higher-order instructions can contain
//! backend operations. Each submodule implements [`LowerableOperation`] for one group of operations, and this module
//! also provides the elementwise operand normalization and the result accuracy conversion that those lowerings share.

use ryft_core::macros::check_count;
use ryft_core::{
    AbsOperation, Accuracy as CoreAccuracy, AddOperation, AndOperation, ArgMaxOperation, ArgMinOperation, Array,
    ArrayIrOperation, ArrayOperation, ArrayReferenceTransform, ArrayType, AssertOperation, Atan2Operation,
    AxisIndexOperation, BroadcastLikeOperation, BroadcastOperation, CallOperation, CastOperation, CeilOperation,
    CholeskyOperation, ClampOperation, CompareOperation, ComplexOperation, CompositeConversion, CompositeOperation,
    CompositeTransposeOperation, ConcatenateOperation, ConditionOperation, ConjugateOperation, ConstantOperation,
    ConstrainShardingOperation, ConvertElementTypeOperation, CosOperation, CountLeadingZerosOperation,
    CumulativeOperation, CustomCallOperation, DataType, Dimension, DimensionAddOperation, DimensionDivOperation,
    DimensionFromScalarOperation, DimensionMaxOperation, DimensionMinOperation, DimensionMulOperation,
    DimensionOperation, DimensionPowOperation, DimensionRemOperation, DimensionSizeOperation, DimensionSubOperation,
    DimensionToScalarOperation, DimensionType, DimensionValue, DivOperation, DotOperation, DropoutOperation,
    DynamicBroadcastOperation, DynamicReshapeOperation, DynamicSliceOperation, DynamicUpdateSliceOperation,
    ErfOperation, ExpM1Operation, ExpOperation, FillLikeOperation, FloorOperation, GatherOperation, GuardOperation,
    HermitianEigendecompositionOperation, ImaginaryOperation, IotaLikeOperation, IotaOperation, LiftedCustomRules,
    LinearCallOperation, Ln1pOperation, LogAddExpOperation, LogOperation, LogisticOperation, MaxOperation,
    MinOperation, MulOperation, NegOperation, NotOperation, OneLikeOperation, OneOperation, Operation as CoreOperation,
    OperationProvider, OrOperation, PadOperation, ParallelAllGatherOperation, ParallelAllToAllOperation,
    ParallelBroadcastOperation, ParallelCastOperation, ParallelPermuteOperation, ParallelRaggedAllToAllOperation,
    ParallelReduceOperation, ParallelSumScatterOperation, ParallelVaryOperation, PlaceOperation, PowOperation,
    PrintOperation, ProgramError, QrOperation, RaggedDotOperation, RealOperation, ReduceOperation,
    ReducePrecisionOperation, ReductionKind, ReferenceAccessDescriptor, ReferenceAccessOperation,
    ReferenceAddUpdateOperation, ReferenceAtomicAddUpdateOperation, ReferenceFreezeOperation, ReferenceNewOperation,
    ReferenceReadOperation, ReferenceSwapOperation, ReferenceWriteOperation, RemOperation, RematerializeOperation,
    ReshapeOperation, ReshardOperation, RngBitGeneratorOperation, RoundOperation, RsqrtOperation,
    SaturatingSubOperation, ScaledDotOperation, ScanOperation, ScatterMode, ScatterOperation, ScatterReductionKind,
    SelectOperation, ShardMapOperation, Sharding, ShardingDimension, ShiftOperation, SignOperation, SinOperation,
    SingularValueDecompositionOperation, SliceOperation, SortOperation, SqrtOperation, StopGradientOperation,
    SubOperation, TagOperation, TanOperation, TanhOperation, TransferToMemoryOperation, TransposeOperation,
    TriangularSolveOperation, UnavailableCustomRules, UpdateSliceOperation, Value, ValueProjection, WhileOperation,
    XorOperation, ZeroLikeOperation, ZeroOperation,
};
use ryft_mlir::dialects::stable_hlo::Accuracy;
use ryft_mlir::dialects::{stable_hlo, tensor};
use ryft_mlir::{
    Block, BlockRef, Context as MlirContext, Location, LocationRef, Operation as MlirOperation, TensorTypeRef,
    Type as MlirType, Value as MlirValue, ValueRef,
};

use crate::lowering::types::ArrayTypeLoweringExtension;
use crate::operations::manipulation::conversions::lower_bf16_to_f64;
use crate::{
    ArrayTypeExtension, Constant, DimensionExtension, Error, KernelOperation, LowerableOperation, LoweringContext,
    LoweringError, MemberLowerableOperation, ProgramLoweringOperation, Type, ValueRefExtension, lower_i64_vector,
    lower_index_constant,
};

pub mod arithmetic;
pub mod assertions;
pub mod attention;
pub mod bit_manipulation;
pub mod calls;
pub mod collectives;
pub mod comparisons;
pub mod complex;
pub mod composites;
pub mod constants;
pub mod control_flow;
pub mod cumulative;
pub mod custom_call;
pub mod debugging;
pub mod differentiation;
pub mod dimensions;
pub mod dot;
pub mod exponential;
pub mod extrema;
pub mod linear_algebra;
pub mod logical;
pub mod manipulation;
pub mod quantization;
pub mod random;
pub mod reductions;
pub mod references;
pub mod rounding;
pub mod sharding;
pub mod sorting;
pub mod special;
pub mod tagging;
pub mod trigonometric;

pub use calls::{EXPORTED_CALL_OPERATION_NAME, ExportedCallOperation};
pub use comparisons::ComparisonDirectionLoweringExtension;
pub use custom_call::custom_call_layout;
pub use debugging::{
    PRINT_CUSTOM_CALL_TARGET, PRINT_LABEL_ATTRIBUTE, PrintCapture, PrintSink, ensure_print_handler_is_registered,
};

/// Ordinary universe of staged operations that the XLA backend owns. This enum flattens the core array operation
/// payloads directly into the operation family that the backend owns. Higher-order instructions attach their nested
/// computations as regions of the containing XLA program, so those regions can contain any operation of this family,
/// including the core operations [`call`](CallOperation) and [`shard_map`](ShardMapOperation), which this crate lowers
/// and applies eagerly. The [`CoreOperation`](ryft_core::Operation) contract, the interpretation and partial evaluation
/// dispatchers, the forward mode and transposition dispatchers, the projections onto the member operation families, and
/// the payload conversions are all derived. The variant classes mirror [`ArrayIrOperation`] exactly for the payloads
/// the two families share, so both dispatchers report identical semantics for every shared member and mixed payload.
/// Only the surfaces that the backend owns stay handwritten, namely the normalizing conversions that select between a
/// member and a mixed carrier, the providers of zeros and residual zeros, the canonical view as a core operation that
/// lowering uses, and the MLIR lowering dispatch.
#[derive(Clone, Debug, ryft_macros::Operation)]
#[ryft(
    crate = "ryft_core",
    type(Type),
    constant(Payload),
    members(ArrayType, structural(DimensionType)),
    dispatch(identity, discharge, partial_evaluation, batching, differentiation, transposition)
)]
pub enum Operation<Payload = Constant>
where
    Payload: Value<Type = Type> + ValueProjection<ArrayType, Projected: Value<Type = ArrayType>>,
{
    /// Mixed zero constructor whose explicit first-class dimension inputs provide its dynamic output extents. This
    /// variant cannot be represented by the homogeneous array member because its signature crosses member kinds, since
    /// it consumes dimension members and produces an array member.
    #[ryft(mixed(structural), skip_from)]
    Zero(ZeroOperation<ArrayType>),

    /// Mixed one constructor whose explicit inputs provide its dynamic output extents.
    #[ryft(mixed(structural), skip_from)]
    DynamicOne(OneOperation<ArrayType>),

    /// Mixed iota constructor whose explicit inputs provide its dynamic output extents.
    #[ryft(mixed(structural), skip_from)]
    DynamicIota(IotaOperation<ArrayType>),

    /// Homogeneous array operation. Member zero constructors are promoted to their mixed array IR carrier when an array
    /// operation is lifted into this family.
    #[ryft(
        projected(ArrayType),
        collective,
        lockstep,
        skip_from,
        partial_evaluation = ArrayOperation::partially_evaluate_member
    )]
    Array(ArrayOperation<<Payload as ValueProjection<ArrayType>>::Projected>),

    /// Homogeneous first-class dimension operation.
    #[ryft(projected(DimensionType, structural))]
    Dimension(DimensionOperation<DimensionValue>),

    /// Reads an array extent as a first-class dimension.
    DimensionSize(DimensionSizeOperation),

    /// Converts scalar array data into a checked first-class dimension.
    DimensionFromScalar(DimensionFromScalarOperation),

    /// Converts a first-class dimension into scalar array data.
    DimensionToScalar(DimensionToScalarOperation),

    /// Unresolved allocation of a reference to a whole array, retained until reference discharge.
    ReferenceNew(ReferenceNewOperation<ArrayType, Type>),

    /// Unresolved read through an optional folded transform path retained until reference discharge.
    ReferenceRead(ReferenceReadOperation<ArrayType, Type, ArrayReferenceTransform>),

    /// Unresolved replacement that only writes, through an optional folded transform path, retained until reference
    /// discharge.
    ReferenceWrite(ReferenceWriteOperation<ArrayType, Type, ArrayReferenceTransform>),

    /// Unresolved replacement through an optional folded transform path retained until reference discharge.
    ReferenceSwap(ReferenceSwapOperation<ArrayType, Type, ArrayReferenceTransform>),

    /// Unresolved additive update through an optional folded transform path retained until reference discharge.
    ReferenceAddUpdate(ReferenceAddUpdateOperation<ArrayType, Type, ArrayReferenceTransform>),

    /// Unresolved atomic additive update retained until sequential reference discharge or a supporting kernel lowering.
    ReferenceAtomicAddUpdate(ReferenceAtomicAddUpdateOperation<ArrayType, Type, ArrayReferenceTransform>),

    /// Unresolved consuming freeze of a reference to a whole array, retained until reference discharge.
    ReferenceFreeze(ReferenceFreezeOperation<ArrayType, Type>),

    /// Gathers values with one explicit extent per output axis.
    #[ryft(mixed, collective, lockstep)]
    ParallelAllGather(ParallelAllGatherOperation),

    /// Scatters values with one explicit extent per output axis.
    #[ryft(mixed, collective, lockstep)]
    ParallelSumScatter(ParallelSumScatterOperation),

    /// Exchanges values with one explicit extent per output axis.
    #[ryft(mixed, collective, lockstep)]
    ParallelAllToAll(ParallelAllToAllOperation),

    /// Exchanges slices of variable length along the leading axis through an XLA FFI custom call.
    #[ryft(mixed, collective, lockstep)]
    ParallelRaggedAllToAll(ParallelRaggedAllToAllOperation),

    /// Mixed comparison of two dimensions producing Boolean array data.
    Compare(CompareOperation<Type>),

    /// Reshapes an array using explicit dimension inputs.
    Reshape(DynamicReshapeOperation),

    /// Broadcasts an array using explicit dimension inputs.
    Broadcast(DynamicBroadcastOperation),

    /// Pads an array with explicit output extents.
    Pad(PadOperation<Type>),

    /// Concatenates arrays with an explicit output extent.
    Concatenate(ConcatenateOperation<Type>),

    /// Slices an array using first-class start and size dimensions.
    DynamicSlice(DynamicSliceOperation<Type>),

    /// Core `shard_map` operation, i.e., a [`ShardMapOperation`], which lowering emits as a Shardy
    /// `sdy.manual_computation` through its dedicated path rather than through the core array IR lowering.
    ShardMap(Box<ShardMapOperation>),

    /// Condition owned by the backend, whose attached branch regions can contain XLA operations.
    #[ryft(lockstep)]
    Condition(ConditionOperation<Type>),

    /// Loop owned by the backend, whose attached condition and body regions can contain XLA operations.
    #[ryft(lockstep)]
    While(WhileOperation<Type>),

    /// Scan owned by the backend, whose attached body region can contain XLA operations.
    #[ryft(lockstep)]
    Scan(ScanOperation<Type>),

    /// Rematerialized call owned by the backend, whose body can contain XLA operations.
    #[ryft(lockstep)]
    Rematerialize(RematerializeOperation<Type>),

    /// Call owned by differentiation to an explicitly transposable linear map with ordinary trailing residual inputs,
    /// which lowers by inlining its forward region.
    #[ryft(lockstep)]
    LinearCall(LinearCallOperation<Type>),

    /// Call to a flat staged program, which this crate lowers and applies eagerly (refer to `operations::calls`).
    Call(CallOperation<Type>),

    /// Call of an exported function, whose lowering imports the module of that function into the module of the caller
    /// (refer to [`ExportedCallOperation`]).
    ExportedCall(ExportedCallOperation),

    /// Generates random bits with explicit dynamic output extents.
    RngBitGenerator(RngBitGeneratorOperation<Type>),

    /// Ordered assertion with optional scalar diagnostic inputs.
    Assert(AssertOperation<Type>),

    /// Runtime check of the identity relationships of an entry that the actual input types do not prove, which returns
    /// its inputs narrowed by the facts that those relationships prove.
    Guard(GuardOperation<Type>),

    /// Conversion of a value to a compatible array or first-class dimension type.
    Cast(CastOperation<Type>),

    /// Calls a foreign kernel with explicit dynamic output extents.
    #[ryft(mixed)]
    CustomCall(CustomCallOperation),

    /// Composite call owned by the backend, whose primal region can contain XLA operations, with either attached rule
    /// regions that can contain XLA operations or retained rules registered in this family, which are traced lazily.
    /// Its retained rules can communicate along mesh axes that no instruction of the call names, which the call reports
    /// as hidden axes, so this variant delegates the collective metadata of the family to it.
    #[ryft(collective, composite, lockstep)]
    Composite(CompositeOperation<Payload, Operation<Payload>>),

    /// Reverse mode carrier of a [`Composite`](Self::Composite) call, which transposition replaces with the call's
    /// backward rule.
    #[ryft(collective)]
    CompositeTranspose(CompositeTransposeOperation<Payload, Operation<Payload>>),

    /// Composite call whose retained rules are registered in the [`ArrayOperation`] member family, promoted from its
    /// member payload. Its derivative rules are specialized by the member definition and converted into this family
    /// as [`LiftedCustomRules`]. Conversions never produce such a call with attached rules, which follow their
    /// call into the [`Composite`](Self::Composite) variant instead.
    #[ryft(collective, composite, lockstep)]
    LiftedComposite(
        CompositeOperation<
            Payload,
            Operation<Payload>,
            LiftedCustomRules<
                <Payload as ValueProjection<ArrayType>>::Projected,
                ArrayOperation<<Payload as ValueProjection<ArrayType>>::Projected>,
            >,
        >,
    ),

    /// Reverse mode carrier of a [`LiftedComposite`](Self::LiftedComposite) call, whose backward rule is specialized by
    /// the member definition and converted into this family.
    #[ryft(collective)]
    LiftedCompositeTranspose(
        CompositeTransposeOperation<
            Payload,
            Operation<Payload>,
            LiftedCustomRules<
                <Payload as ValueProjection<ArrayType>>::Projected,
                ArrayOperation<<Payload as ValueProjection<ArrayType>>::Projected>,
            >,
        >,
    ),

    /// Portable kernel instruction whose actual body remains attached until explicit XLA compiler selection.
    Kernel(KernelOperation),
}

impl Operation {
    /// Validates that this operation can consume a dimension that is derived from runtime data (i.e., one that
    /// `dimension_from_scalar` produces, or that dimension arithmetic derives from such a dimension). A value with
    /// such a dimension is bounded dynamic, so an operation can consume it only if its lowering keeps the physical
    /// padding of that value unobservable. Compilation admits a program that derives dimensions from data only if
    /// every operation that consumes one passes this validation. The exhaustive matches require explicit padding
    /// rules for new operations, reduction kinds, and scatter combiners.
    ///
    /// # Errors
    ///
    /// Returns [`ProgramError::UnsupportedOperation`], which names this operation and the reason, when this
    /// operation cannot consume such a dimension.
    pub(crate) fn validate_data_derived_dimension_use(&self) -> Result<(), Error> {
        match self {
            // StableHLO propagates the logical dynamic dimensions of these operations without inspecting physical
            // padding positions.
            Self::Zero(_)
            | Self::DynamicOne(_)
            | Self::DynamicIota(_)
            | Self::Dimension(_)
            | Self::DimensionSize(_)
            | Self::DimensionFromScalar(_)
            | Self::DimensionToScalar(_)
            | Self::ParallelAllGather(_)
            | Self::ParallelSumScatter(_)
            | Self::ParallelAllToAll(_)
            | Self::Compare(_)
            | Self::Reshape(_)
            | Self::Broadcast(_)
            | Self::Pad(_)
            | Self::Concatenate(_)
            | Self::DynamicSlice(_)
            | Self::Condition(_)
            | Self::While(_)
            | Self::Scan(_)
            | Self::Rematerialize(_)
            | Self::LinearCall(_)
            | Self::Call(_)
            | Self::Assert(_)
            | Self::Composite(_)
            | Self::CompositeTranspose(_)
            | Self::LiftedComposite(_)
            | Self::LiftedCompositeTranspose(_) => Ok(()),
            Self::Array(
                ArrayOperation::Zero(_)
                | ArrayOperation::ZeroLike(_)
                | ArrayOperation::One(_)
                | ArrayOperation::OneLike(_)
                | ArrayOperation::Constant(_)
                | ArrayOperation::Iota(_)
                | ArrayOperation::FillLike(_)
                | ArrayOperation::IotaLike(_)
                | ArrayOperation::Min(_)
                | ArrayOperation::Max(_)
                | ArrayOperation::Clamp(_)
                | ArrayOperation::Sign(_)
                | ArrayOperation::Neg(_)
                | ArrayOperation::Abs(_)
                | ArrayOperation::Add(_)
                | ArrayOperation::Sub(_)
                | ArrayOperation::SaturatingSub(_)
                | ArrayOperation::Mul(_)
                | ArrayOperation::Div(_)
                | ArrayOperation::Rem(_)
                | ArrayOperation::Pow(_)
                | ArrayOperation::Sqrt(_)
                | ArrayOperation::Rsqrt(_)
                | ArrayOperation::Sin(_)
                | ArrayOperation::Cos(_)
                | ArrayOperation::Tan(_)
                | ArrayOperation::Tanh(_)
                | ArrayOperation::Atan2(_)
                | ArrayOperation::Exp(_)
                | ArrayOperation::ExpM1(_)
                | ArrayOperation::Log(_)
                | ArrayOperation::Ln1p(_)
                | ArrayOperation::LogAddExp(_)
                | ArrayOperation::Logistic(_)
                | ArrayOperation::Erf(_)
                | ArrayOperation::Floor(_)
                | ArrayOperation::Ceil(_)
                | ArrayOperation::Round(_)
                | ArrayOperation::Not(_)
                | ArrayOperation::And(_)
                | ArrayOperation::Or(_)
                | ArrayOperation::Xor(_)
                | ArrayOperation::Shift(_)
                | ArrayOperation::CountLeadingZeros(_)
                | ArrayOperation::Complex(_)
                | ArrayOperation::Real(_)
                | ArrayOperation::Imaginary(_)
                | ArrayOperation::Conjugate(_)
                | ArrayOperation::AxisIndex(_)
                | ArrayOperation::ParallelReduce(_)
                | ArrayOperation::ParallelVary(_)
                | ArrayOperation::ParallelCast(_)
                | ArrayOperation::ParallelAllGather(_)
                | ArrayOperation::ParallelSumScatter(_)
                | ArrayOperation::ParallelPermute(_)
                | ArrayOperation::ParallelBroadcast(_)
                | ArrayOperation::ParallelAllToAll(_)
                | ArrayOperation::Compare(_)
                | ArrayOperation::Select(_)
                | ArrayOperation::Transpose(_)
                | ArrayOperation::Reverse(_)
                | ArrayOperation::Reshape(_)
                | ArrayOperation::Broadcast(_)
                | ArrayOperation::BroadcastLike(_)
                | ArrayOperation::Pad(_)
                | ArrayOperation::Concatenate(_)
                | ArrayOperation::Gather(_)
                | ArrayOperation::Slice(_)
                | ArrayOperation::UpdateSlice(_)
                | ArrayOperation::DynamicSlice(_)
                | ArrayOperation::DynamicUpdateSlice(_)
                | ArrayOperation::ConvertElementType(_)
                | ArrayOperation::ReducePrecision(_)
                | ArrayOperation::TransferToMemory(_)
                | ArrayOperation::Place(_)
                | ArrayOperation::Reshard(_)
                | ArrayOperation::ConstrainSharding(_)
                | ArrayOperation::Condition(_)
                | ArrayOperation::While(_)
                | ArrayOperation::Scan(_)
                | ArrayOperation::StopGradient(_)
                | ArrayOperation::Tag(_)
                | ArrayOperation::Rematerialize(_)
                | ArrayOperation::LinearCall(_)
                | ArrayOperation::Assert(_)
                | ArrayOperation::Composite(_)
                | ArrayOperation::CompositeTranspose(_),
            ) => {
                // These array operations also keep physical padding unobservable.
                Ok(())
            }
            Self::Array(ArrayOperation::Reduce(operation)) => match operation.kind() {
                ReductionKind::Sum
                | ReductionKind::Product
                | ReductionKind::Max
                | ReductionKind::Min
                | ReductionKind::Any
                | ReductionKind::All => {
                    // XLA masks the padding positions with the identity of the reduction.
                    Ok(())
                }
                ReductionKind::Mean => {
                    Err("mean over a dynamically sized reduction axis is not supported by the XLA lowering")
                }
                ReductionKind::LogSumExp => {
                    // A log-sum-exp `reduce` expands into maximum and summation reductions over the same axes.
                    // XLA masks the input of each reduction with its identity, so padding in the shifted
                    // exponentials cannot affect the sum. The rank-2 case in `data_derived_padding_fixture`
                    // exercises the expansion with the data-derived extent on the kept axis.
                    Ok(())
                }
            },
            Self::Array(ArrayOperation::ArgMax(_) | ArrayOperation::ArgMin(_)) => {
                // XLA pads every input of the variadic reduction that these lower to with that input's own initial
                // value along a dynamic reduced axis (i.e., the extremum identity paired with index zero), which never
                // beats a live element and ties only when every live element equals the identity, where index zero is
                // correct. Dynamic axes that are not reduced pass through. `data_derived_padding_fixture` executes both
                // configurations.
                Ok(())
            }
            Self::Array(ArrayOperation::Cumulative(_)) => {
                // A prefix scan mixes positions only along its scanned axis, and type inference already requires that
                // axis to be static, so a data-derived extent can only sit on an axis the scan treats elementwise. That
                // reasoning is the same for every combining operator, and the prefix sum in
                // `data_derived_padding_fixture` executes this arm with the data-derived extent on the unscanned axis.
                Ok(())
            }
            Self::Array(ArrayOperation::Sort(_)) => {
                // XLA masks padding positions with a sentinel chosen for the sort direction.
                Ok(())
            }
            Self::Array(ArrayOperation::Dot(_)) => {
                // The bounded dynamic legalizer of XLA pads the contraction positions with zeros.
                Ok(())
            }
            Self::Array(ArrayOperation::RaggedDot(_)) => {
                Err("group-size metadata may describe positions in bounded physical padding")
            }
            Self::Array(ArrayOperation::ScaledDot(_)) => {
                // The lowering pads the inputs to their bounds with masks and restores the runtime extents afterwards.
                Ok(())
            }
            Self::Array(
                ArrayOperation::TriangularSolve(_)
                | ArrayOperation::Cholesky(_)
                | ArrayOperation::Qr(_)
                | ArrayOperation::HermitianEigendecomposition(_)
                | ArrayOperation::SingularValueDecomposition(_),
            ) => {
                // Type inference rejects dynamic extents, so no input of these operations has physical padding.
                Ok(())
            }
            Self::Array(ArrayOperation::ParallelRaggedAllToAll(_)) => {
                Err("ragged collective metadata may address physical padding positions")
            }
            Self::Array(ArrayOperation::Scatter(operation))
                if operation.kind() == ScatterReductionKind::Add
                    && operation.mode() == ScatterMode::PromiseInBounds
                    && operation.unique_indices()
                    && operation.dimensions().update_window_dimensions().is_empty() =>
            {
                // Runtime-sized slice pullbacks use unique, in-bounds point updates. XLA masks inactive update
                // positions, and the compiled slice pullback fixture checks non-maximum and empty logical extents
                // on CPU and CUDA. Other window shapes, modes, and combiners retain their independent admission
                // requirements.
                Ok(())
            }
            Self::Array(ArrayOperation::Scatter(operation)) => {
                // Other scatter configurations need execution evidence for their combiner's padding behavior.
                match operation.kind() {
                    ScatterReductionKind::Overwrite => {
                        Err("overwrite-scatter padding semantics have not been verified for data-derived dimensions")
                    }
                    ScatterReductionKind::Add => {
                        Err("add-scatter padding semantics have not been verified for data-derived dimensions")
                    }
                    ScatterReductionKind::Mul => {
                        Err("multiply-scatter padding semantics have not been verified for data-derived dimensions")
                    }
                    ScatterReductionKind::Min => {
                        Err("minimum-scatter padding semantics have not been verified for data-derived dimensions")
                    }
                    ScatterReductionKind::Max => {
                        Err("maximum-scatter padding semantics have not been verified for data-derived dimensions")
                    }
                }
            }
            Self::Array(ArrayOperation::RngBitGenerator(_)) => {
                Err("random generation advances state according to physical rather than logical element count")
            }
            Self::Array(ArrayOperation::Dropout(_)) => {
                Err("dropout masks are drawn according to physical rather than logical extents")
            }
            Self::Array(ArrayOperation::Print(_)) => Err("print exposes the physical representation of its input"),
            Self::Array(ArrayOperation::Guard(_) | ArrayOperation::Cast(_)) => {
                // Entry guards and `cast`s narrow or widen bounded dynamic values explicitly. The physical buffer
                // is sliced or padded, and every axis that stays dynamic gets its logical size back.
                Ok(())
            }
            Self::Array(ArrayOperation::CustomCall(_)) => Err("custom-call physical-padding semantics are opaque"),
            Self::ReferenceNew(_)
            | Self::ReferenceRead(_)
            | Self::ReferenceWrite(_)
            | Self::ReferenceSwap(_)
            | Self::ReferenceAddUpdate(_)
            | Self::ReferenceAtomicAddUpdate(_)
            | Self::ReferenceFreeze(_) => Err("references must be discharged before bounded dynamic XLA validation"),
            Self::ParallelRaggedAllToAll(_) => Err("ragged collective metadata may address physical padding positions"),
            Self::ShardMap(_) => {
                Err("shard-map lowering requires Shardy, which does not support bounded dynamic tensors")
            }
            Self::ExportedCall(_) => {
                // An exported call passes each bounded dynamic input with its padding set to zeros, as executions of
                // the exported function receive it, and with its logical extents, which the exported module applies
                // before it computes anything.
                Ok(())
            }
            Self::RngBitGenerator(_) => {
                Err("random generation advances state according to physical rather than logical element count")
            }
            Self::Guard(_) | Self::Cast(_) => {
                // Entry guards and `cast`s narrow or widen bounded dynamic values explicitly (refer to the array arms).
                Ok(())
            }
            Self::CustomCall(_) => Err("custom-call physical-padding semantics are opaque"),
            Self::Kernel(_) => Err("kernel calls must be selected before bounded dynamic XLA validation"),
        }
        .map_err(|reason| {
            let operation_name = self.name();
            ProgramError::UnsupportedOperation {
                message: format!(
                    "operation `{operation_name}` cannot consume data-derived dimensions during XLA lowering \
                     because {reason}",
                ),
            }
            .into()
        })
    }
}

impl<Payload> ReferenceAccessOperation for Operation<Payload>
where
    Payload: Value<Type = Type> + ValueProjection<ArrayType, Projected: Value<Type = ArrayType>>,
{
    type Transform = ArrayReferenceTransform;

    fn base_input_count(&self) -> usize {
        match self {
            Self::ReferenceRead(operation) => operation.base_input_count(),
            Self::ReferenceWrite(operation) => operation.base_input_count(),
            Self::ReferenceSwap(operation) => operation.base_input_count(),
            Self::ReferenceAddUpdate(operation) => operation.base_input_count(),
            Self::ReferenceAtomicAddUpdate(operation) => operation.base_input_count(),
            Self::ReferenceFreeze(_) => 1,
            Self::Kernel(operation) => operation.operation().base_input_count(),
            _ => 0,
        }
    }

    fn reference_access_descriptor(
        &self,
        input_index: usize,
    ) -> Option<ReferenceAccessDescriptor<'_, Self::Transform>> {
        match self {
            Self::ReferenceRead(operation) => operation.reference_access_descriptor(input_index),
            Self::ReferenceWrite(operation) => operation.reference_access_descriptor(input_index),
            Self::ReferenceSwap(operation) => operation.reference_access_descriptor(input_index),
            Self::ReferenceAddUpdate(operation) => operation.reference_access_descriptor(input_index),
            Self::ReferenceAtomicAddUpdate(operation) => operation.reference_access_descriptor(input_index),
            Self::ReferenceFreeze(_) if input_index == 0 => Some(ReferenceAccessDescriptor::new(&[], 1..1)),
            Self::Kernel(operation) => operation.operation().reference_access_descriptor(input_index),
            _ => None,
        }
    }

    fn with_reference_access_transforms(
        &self,
        input_index: usize,
        transforms: Vec<Self::Transform>,
    ) -> Result<Self, ProgramError> {
        match self {
            Self::ReferenceRead(operation) => {
                operation.with_reference_access_transforms(input_index, transforms).map(Self::ReferenceRead)
            }
            Self::ReferenceWrite(operation) => {
                operation.with_reference_access_transforms(input_index, transforms).map(Self::ReferenceWrite)
            }
            Self::ReferenceSwap(operation) => {
                operation.with_reference_access_transforms(input_index, transforms).map(Self::ReferenceSwap)
            }
            Self::ReferenceAddUpdate(operation) => {
                operation.with_reference_access_transforms(input_index, transforms).map(Self::ReferenceAddUpdate)
            }
            Self::ReferenceAtomicAddUpdate(operation) => operation
                .with_reference_access_transforms(input_index, transforms)
                .map(Self::ReferenceAtomicAddUpdate),
            Self::Kernel(operation) => operation
                .operation()
                .with_reference_access_transforms(input_index, transforms)
                .map(|operation| Self::Kernel(operation.into())),
            _ if self.reference_access_descriptor(input_index).is_some() && transforms.is_empty() => Ok(self.clone()),
            _ => Err(ProgramError::UnsupportedOperation {
                message: format!("`{}` cannot replace the reference transforms at input {}", self.name(), input_index),
            }),
        }
    }
}

impl LowerableOperation for Operation {
    fn lower<'b, 'c: 'b, 't: 'c, O: ProgramLoweringOperation>(
        &self,
        context: &mut LoweringContext<'b, 'c, 't, O>,
        input_values: &[ValueRef<'b, 'c, 't>],
        input_types: &[Type],
        output_types: &[Type],
    ) -> Result<Vec<ValueRef<'b, 'c, 't>>, Error> {
        /// Projects the input and output types to the payload's native types and lowers it
        /// with the original MLIR values.
        fn lower_projected_operation<'b, 'c: 'b, 't: 'c, P: LowerableOperation, O: ProgramLoweringOperation>(
            context: &mut LoweringContext<'b, 'c, 't, O>,
            operation: &P,
            input_values: &[ValueRef<'b, 'c, 't>],
            input_types: &[Type],
            output_types: &[Type],
        ) -> Result<Vec<ValueRef<'b, 'c, 't>>, Error>
        where
            for<'o> &'o P::Type: TryFrom<&'o Type, Error: Into<ProgramError>>,
        {
            let input_types = input_types
                .iter()
                .map(|r#type| <&P::Type>::try_from(r#type).cloned().map_err(Into::<ProgramError>::into))
                .collect::<Result<Vec<_>, ProgramError>>()?;
            let output_types = output_types
                .iter()
                .map(|r#type| <&P::Type>::try_from(r#type).cloned().map_err(Into::<ProgramError>::into))
                .collect::<Result<Vec<_>, ProgramError>>()?;
            operation.lower(context, input_values, input_types.as_slice(), output_types.as_slice())
        }

        // Every variant, including the projected array operations, has its local output placement validated here
        // exactly once. A nested `shard_map` instead validates its boundary shardings against the enclosing manual
        // axes itself, reporting the more specific `ShardMapError::ShardingNamesEnclosingManualAxis`.
        if !matches!(self, Self::ShardMap(_)) {
            // Manual dimension ownership belongs to region boundaries. Local collectives may change manual variation.
            // Reject bound manual axes on local output types because sharding constraint lowering would strip them.
            // Only array outputs carry placement.
            let bound_manual_axes = context.bound_manual_axes();
            let assigns_bound_manual_axis = output_types.iter().any(|output_type| {
                let sharding = match output_type {
                    Type::Array(output_type) => output_type.sharding(),
                    Type::Dimension(_) | Type::Reference(_) => None,
                };
                sharding.into_iter().flat_map(Sharding::dimensions).any(|dimension| match dimension {
                    ShardingDimension::Replicated | ShardingDimension::Unconstrained => false,
                    ShardingDimension::Sharded(axes) => axes.iter().any(|axis| bound_manual_axes.contains(axis)),
                })
            });
            if assigns_bound_manual_axis {
                let operation_name = self.name();
                return Err(ProgramError::UnsupportedOperation {
                    message: format!(
                        "`{operation_name}` cannot assign bound manual mesh axes to local output dimensions",
                    ),
                }
                .into());
            }
        }

        match self {
            Self::Zero(operation) => operation.lower_in_parent(context, input_values, input_types, output_types),
            Self::DynamicOne(operation) => operation.lower_in_parent(context, input_values, input_types, output_types),
            Self::DynamicIota(operation) => operation.lower_in_parent(context, input_values, input_types, output_types),
            Self::Array(operation) => {
                lower_projected_operation(context, operation, input_values, input_types, output_types)
            }
            Self::Dimension(operation) => {
                lower_projected_operation(context, operation, input_values, input_types, output_types)
            }
            Self::DimensionSize(operation) => operation.lower(context, input_values, input_types, output_types),
            Self::DimensionFromScalar(operation) => operation.lower(context, input_values, input_types, output_types),
            Self::DimensionToScalar(operation) => operation.lower(context, input_values, input_types, output_types),
            Self::ReferenceNew(operation) => operation.lower(context, input_values, input_types, output_types),
            Self::ReferenceRead(operation) => operation.lower(context, input_values, input_types, output_types),
            Self::ReferenceWrite(operation) => operation.lower(context, input_values, input_types, output_types),
            Self::ReferenceSwap(operation) => operation.lower(context, input_values, input_types, output_types),
            Self::ReferenceAddUpdate(operation) => operation.lower(context, input_values, input_types, output_types),
            Self::ReferenceAtomicAddUpdate(operation) => {
                operation.lower(context, input_values, input_types, output_types)
            }
            Self::ReferenceFreeze(operation) => operation.lower(context, input_values, input_types, output_types),
            Self::ParallelAllGather(operation) => {
                operation.lower_in_parent(context, input_values, input_types, output_types)
            }
            Self::ParallelSumScatter(operation) => {
                operation.lower_in_parent(context, input_values, input_types, output_types)
            }
            Self::ParallelAllToAll(operation) => {
                operation.lower_in_parent(context, input_values, input_types, output_types)
            }
            Self::ParallelRaggedAllToAll(operation) => {
                operation.lower_in_parent(context, input_values, input_types, output_types)
            }
            Self::Compare(operation) => operation.lower(context, input_values, input_types, output_types),
            Self::Reshape(operation) => operation.lower(context, input_values, input_types, output_types),
            Self::Broadcast(operation) => operation.lower(context, input_values, input_types, output_types),
            Self::Pad(operation) => operation.lower(context, input_values, input_types, output_types),
            Self::Concatenate(operation) => operation.lower(context, input_values, input_types, output_types),
            Self::DynamicSlice(operation) => operation.lower(context, input_values, input_types, output_types),
            Self::ShardMap(operation) => operation.lower(context, input_values, input_types, output_types),
            Self::Condition(operation) => operation.lower(context, input_values, input_types, output_types),
            Self::While(operation) => operation.lower(context, input_values, input_types, output_types),
            Self::Scan(operation) => operation.lower(context, input_values, input_types, output_types),
            Self::Rematerialize(operation) => operation.lower(context, input_values, input_types, output_types),
            Self::LinearCall(operation) => operation.lower(context, input_values, input_types, output_types),
            Self::Call(operation) => operation.lower(context, input_values, input_types, output_types),
            Self::ExportedCall(operation) => operation.lower(context, input_values, input_types, output_types),
            Self::RngBitGenerator(operation) => operation.lower(context, input_values, input_types, output_types),
            Self::Assert(operation) => operation.lower(context, input_values, input_types, output_types),
            Self::Guard(operation) => operation.lower(context, input_values, input_types, output_types),
            Self::Cast(operation) => operation.lower(context, input_values, input_types, output_types),
            Self::CustomCall(operation) => operation.lower_in_parent(context, input_values, input_types, output_types),
            Self::Composite(operation) => operation.lower(context, input_values, input_types, output_types),
            Self::CompositeTranspose(operation) => operation.lower(context, input_values, input_types, output_types),
            Self::LiftedComposite(operation) => operation.lower(context, input_values, input_types, output_types),
            Self::LiftedCompositeTranspose(operation) => {
                operation.lower(context, input_values, input_types, output_types)
            }
            Self::Kernel(operation) => operation.lower(context, input_values, input_types, output_types),
        }
    }
}

impl<Payload> OperationProvider<Type, ZeroOperation<Type>> for Operation<Payload>
where
    Payload: Value<Type = Type> + ValueProjection<ArrayType, Projected: Value<Type = ArrayType>>,
{
    type Operation = Self;

    #[inline]
    fn provide(request: ZeroOperation<Type>, input_types: &[&Type]) -> Result<Self, ProgramError> {
        Ok(ArrayIrOperation::<Payload::Projected>::provide(request, input_types)?.into())
    }
}

impl<Payload> OperationProvider<Type, OneOperation<Type>> for Operation<Payload>
where
    Payload: Value<Type = Type> + ValueProjection<ArrayType, Projected: Value<Type = ArrayType>>,
{
    type Operation = Self;

    #[inline]
    fn provide(request: OneOperation<Type>, input_types: &[&Type]) -> Result<Self, ProgramError> {
        Ok(ArrayIrOperation::<Payload::Projected>::provide(request, input_types)?.into())
    }
}

impl<Payload> OperationProvider<Type, AddOperation<Type>> for Operation<Payload>
where
    Payload: Value<Type = Type> + ValueProjection<ArrayType, Projected: Value<Type = ArrayType>>,
{
    type Operation = Self;

    #[inline]
    fn provide(request: AddOperation<Type>, input_types: &[&Type]) -> Result<Self, ProgramError> {
        // Generic cotangent addition requests the dense array member without adding a second Add conversion.
        Ok(ArrayIrOperation::<Payload::Projected>::provide(request, input_types)?.into())
    }
}

impl<Payload> From<ArrayOperation<Payload::Projected>> for Operation<Payload>
where
    Payload: Value<Type = Type> + ValueProjection<ArrayType, Projected: Value<Type = ArrayType>>,
{
    #[inline]
    fn from(operation: ArrayOperation<Payload::Projected>) -> Self {
        // Delegating to the array IR family's conversion keeps constructor normalization and member control flow
        // promotion identical across both families. `Condition`, `While`, and `Scan` must become array IR carriers
        // because the projected `Array` variant cannot own array IR regions.
        ArrayIrOperation::<Payload::Projected>::from(operation).into()
    }
}

impl<Payload> From<ArrayIrOperation<Payload::Projected>> for Operation<Payload>
where
    Payload: Value<Type = Type> + ValueProjection<ArrayType, Projected: Value<Type = ArrayType>>,
{
    fn from(operation: ArrayIrOperation<Payload::Projected>) -> Self {
        match operation {
            ArrayIrOperation::Zero(operation) => Self::Zero(operation),
            ArrayIrOperation::One(operation) => Self::DynamicOne(operation),
            ArrayIrOperation::Iota(operation) => Self::DynamicIota(operation),
            ArrayIrOperation::Array(operation) => Self::Array(operation),
            ArrayIrOperation::Dimension(operation) => Self::Dimension(operation),
            ArrayIrOperation::DimensionSize(operation) => Self::DimensionSize(operation),
            ArrayIrOperation::DimensionFromScalar(operation) => Self::DimensionFromScalar(operation),
            ArrayIrOperation::DimensionToScalar(operation) => Self::DimensionToScalar(operation),
            ArrayIrOperation::ReferenceNew(operation) => Self::ReferenceNew(operation),
            ArrayIrOperation::ReferenceRead(operation) => Self::ReferenceRead(operation),
            ArrayIrOperation::ReferenceWrite(operation) => Self::ReferenceWrite(operation),
            ArrayIrOperation::ReferenceSwap(operation) => Self::ReferenceSwap(operation),
            ArrayIrOperation::ReferenceAddUpdate(operation) => Self::ReferenceAddUpdate(operation),
            ArrayIrOperation::ReferenceAtomicAddUpdate(operation) => Self::ReferenceAtomicAddUpdate(operation),
            ArrayIrOperation::ReferenceFreeze(operation) => Self::ReferenceFreeze(operation),
            ArrayIrOperation::ParallelAllGather(operation) => Self::ParallelAllGather(operation),
            ArrayIrOperation::ParallelSumScatter(operation) => Self::ParallelSumScatter(operation),
            ArrayIrOperation::ParallelAllToAll(operation) => Self::ParallelAllToAll(operation),
            ArrayIrOperation::ParallelRaggedAllToAll(operation) => Self::ParallelRaggedAllToAll(operation),
            ArrayIrOperation::Compare(operation) => Self::Compare(operation),
            ArrayIrOperation::Reshape(operation) => Self::Reshape(operation),
            ArrayIrOperation::Broadcast(operation) => Self::Broadcast(operation),
            ArrayIrOperation::Pad(operation) => Self::Pad(operation),
            ArrayIrOperation::Concatenate(operation) => Self::Concatenate(operation),
            ArrayIrOperation::DynamicSlice(operation) => Self::DynamicSlice(operation),
            ArrayIrOperation::ShardMap(operation) => Self::from(operation),
            ArrayIrOperation::Condition(operation) => Self::Condition(operation),
            ArrayIrOperation::While(operation) => Self::While(operation),
            ArrayIrOperation::Scan(operation) => Self::Scan(operation),
            ArrayIrOperation::Rematerialize(operation) => Self::Rematerialize(operation),
            ArrayIrOperation::LinearCall(operation) => Self::LinearCall(operation),
            ArrayIrOperation::Call(operation) => Self::Call(operation),
            ArrayIrOperation::RngBitGenerator(operation) => Self::RngBitGenerator(operation),
            ArrayIrOperation::Assert(operation) => Self::Assert(operation),
            ArrayIrOperation::Guard(operation) => Self::Guard(operation),
            ArrayIrOperation::Cast(operation) => Self::Cast(operation),
            ArrayIrOperation::CustomCall(operation) => Self::CustomCall(operation),
            ArrayIrOperation::Composite(operation) => {
                // Composite calls and carriers with attached rules follow their regions into the native variants.
                // Converted member calls keep their member definition. Calls registered in the array IR family itself
                // cannot follow their program, because constants of this family cannot represent array IR values, so
                // their rules become unavailable while their primal still executes.
                match operation
                    .into_family(|rules| LiftedCustomRules::Unavailable(UnavailableCustomRules::from_source(&rules)))
                {
                    CompositeConversion::Attached(operation) => Self::Composite(operation),
                    CompositeConversion::Retained(operation) => Self::LiftedComposite(operation),
                }
            }
            ArrayIrOperation::CompositeTranspose(operation) => match operation
                .into_family(|rules| LiftedCustomRules::Unavailable(UnavailableCustomRules::from_source(&rules)))
            {
                CompositeConversion::Attached(operation) => Self::CompositeTranspose(operation),
                CompositeConversion::Retained(operation) => Self::LiftedCompositeTranspose(operation),
            },
            ArrayIrOperation::LiftedComposite(operation) => match operation.into_family(|rules| rules) {
                CompositeConversion::Attached(operation) => Self::Composite(operation),
                CompositeConversion::Retained(operation) => Self::LiftedComposite(operation),
            },
            ArrayIrOperation::LiftedCompositeTranspose(operation) => match operation.into_family(|rules| rules) {
                CompositeConversion::Attached(operation) => Self::CompositeTranspose(operation),
                CompositeConversion::Retained(operation) => Self::LiftedCompositeTranspose(operation),
            },
        }
    }
}

impl<Payload> From<ConstantOperation<DimensionValue>> for Operation<Payload>
where
    Payload: Value<Type = Type> + ValueProjection<ArrayType, Projected: Value<Type = ArrayType>>,
{
    #[inline]
    fn from(operation: ConstantOperation<DimensionValue>) -> Self {
        // Dimension constants additionally lift directly, so that generic staging code (e.g., `ExactShape::dimensions`)
        // can bound only `From<ConstantOperation<DimensionValue>>` without naming this family's dimension member.
        Self::Dimension(DimensionOperation::Constant(operation))
    }
}

macro_rules! impl_from_for_array_ir_operation {
    // Generates the conversion of an operation into this family through its conversion into the array IR family,
    // which keeps the choice of carrier identical in both families.
    ($operation:ty) => {
        impl<Payload> From<$operation> for Operation<Payload>
        where
            Payload: Value<Type = Type> + ValueProjection<ArrayType, Projected: Value<Type = ArrayType>>,
        {
            #[inline]
            fn from(operation: $operation) -> Self {
                ArrayIrOperation::<Payload::Projected>::from(operation).into()
            }
        }
    };
}

// The derive macro cannot generate these conversions directly. They are the canonical constructors, whose lift selects
// between the homogeneous member carrier and the mixed carrier with dimension inputs, and the homogeneous array payload
// forms of mixed operations, whose canonical array IR payload has a promoted type.
impl_from_for_array_ir_operation!(ZeroLikeOperation<Type>);
impl_from_for_array_ir_operation!(OneLikeOperation<Type>);
impl_from_for_array_ir_operation!(FillLikeOperation<Type>);
impl_from_for_array_ir_operation!(IotaLikeOperation<Type>);
impl_from_for_array_ir_operation!(ZeroOperation<ArrayType>);
impl_from_for_array_ir_operation!(OneOperation<ArrayType>);
impl_from_for_array_ir_operation!(IotaOperation<ArrayType>);
impl_from_for_array_ir_operation!(ConcatenateOperation<ArrayType>);
impl_from_for_array_ir_operation!(PadOperation<ArrayType>);

// Every first-class dimension arithmetic operation lifts directly, mirroring the array IR family, so that generic
// staging code can bound conversions such as `From<DimensionMulOperation>` without naming this family's dimension
// member.
impl_from_for_array_ir_operation!(DimensionAddOperation);
impl_from_for_array_ir_operation!(DimensionSubOperation);
impl_from_for_array_ir_operation!(SaturatingSubOperation<DimensionType>);
impl_from_for_array_ir_operation!(DimensionMulOperation);
impl_from_for_array_ir_operation!(DimensionPowOperation);
impl_from_for_array_ir_operation!(DimensionDivOperation);
impl_from_for_array_ir_operation!(DimensionRemOperation);
impl_from_for_array_ir_operation!(DimensionMinOperation);
impl_from_for_array_ir_operation!(DimensionMaxOperation);

// Array IR operations whose generic capabilities bind them through any context lift into the array member exactly as
// they do in the core array IR family.
impl_from_for_array_ir_operation!(SelectOperation<Type>);
impl_from_for_array_ir_operation!(StopGradientOperation<Type>);
impl_from_for_array_ir_operation!(TagOperation<Type>);
impl_from_for_array_ir_operation!(PrintOperation<Type>);

macro_rules! impl_from_for_array_operation {
    // Generates the conversions of homogeneous array operations through the canonical projected member family.
    ($operation:ty) => {
        impl<Payload> From<$operation> for Operation<Payload>
        where
            Payload: Value<Type = Type> + ValueProjection<ArrayType, Projected: Value<Type = ArrayType>>,
        {
            #[inline]
            fn from(operation: $operation) -> Self {
                ArrayOperation::<Payload::Projected>::from(operation).into()
            }
        }
    };
}

impl_from_for_array_operation!(ZeroLikeOperation<ArrayType>);
impl_from_for_array_operation!(OneLikeOperation<ArrayType>);
impl_from_for_array_operation!(ConstantOperation<Array>);
impl_from_for_array_operation!(FillLikeOperation<ArrayType>);
impl_from_for_array_operation!(IotaLikeOperation<ArrayType>);
impl_from_for_array_operation!(MinOperation<ArrayType>);
impl_from_for_array_operation!(MaxOperation<ArrayType>);
impl_from_for_array_operation!(ClampOperation<ArrayType>);
impl_from_for_array_operation!(SignOperation<ArrayType>);
impl_from_for_array_operation!(NegOperation<ArrayType>);
impl_from_for_array_operation!(AbsOperation<ArrayType>);
impl_from_for_array_operation!(AddOperation<ArrayType>);
impl_from_for_array_operation!(SubOperation<ArrayType>);
impl_from_for_array_operation!(SaturatingSubOperation<ArrayType>);
impl_from_for_array_operation!(MulOperation<ArrayType>);
impl_from_for_array_operation!(DivOperation<ArrayType>);
impl_from_for_array_operation!(RemOperation<ArrayType>);
impl_from_for_array_operation!(PowOperation<ArrayType>);
impl_from_for_array_operation!(SqrtOperation<ArrayType>);
impl_from_for_array_operation!(RsqrtOperation<ArrayType>);
impl_from_for_array_operation!(SinOperation<ArrayType>);
impl_from_for_array_operation!(CosOperation<ArrayType>);
impl_from_for_array_operation!(TanOperation<ArrayType>);
impl_from_for_array_operation!(TanhOperation<ArrayType>);
impl_from_for_array_operation!(Atan2Operation<ArrayType>);
impl_from_for_array_operation!(ExpOperation<ArrayType>);
impl_from_for_array_operation!(ExpM1Operation<ArrayType>);
impl_from_for_array_operation!(LogOperation<ArrayType>);
impl_from_for_array_operation!(Ln1pOperation<ArrayType>);
impl_from_for_array_operation!(LogAddExpOperation<ArrayType>);
impl_from_for_array_operation!(LogisticOperation<ArrayType>);
impl_from_for_array_operation!(ErfOperation<ArrayType>);
impl_from_for_array_operation!(FloorOperation<ArrayType>);
impl_from_for_array_operation!(CeilOperation<ArrayType>);
impl_from_for_array_operation!(RoundOperation<ArrayType>);
impl_from_for_array_operation!(NotOperation<ArrayType>);
impl_from_for_array_operation!(AndOperation<ArrayType>);
impl_from_for_array_operation!(OrOperation<ArrayType>);
impl_from_for_array_operation!(XorOperation<ArrayType>);
impl_from_for_array_operation!(ShiftOperation<ArrayType>);
impl_from_for_array_operation!(CountLeadingZerosOperation<ArrayType>);
impl_from_for_array_operation!(ComplexOperation<ArrayType>);
impl_from_for_array_operation!(RealOperation<ArrayType>);
impl_from_for_array_operation!(ImaginaryOperation<ArrayType>);
impl_from_for_array_operation!(ConjugateOperation<ArrayType>);
impl_from_for_array_operation!(ReduceOperation);
impl_from_for_array_operation!(ArgMaxOperation);
impl_from_for_array_operation!(ArgMinOperation);
impl_from_for_array_operation!(CumulativeOperation);
impl_from_for_array_operation!(SortOperation);
impl_from_for_array_operation!(DotOperation);
impl_from_for_array_operation!(RaggedDotOperation);
impl_from_for_array_operation!(ScaledDotOperation);
impl_from_for_array_operation!(TriangularSolveOperation);
impl_from_for_array_operation!(CholeskyOperation);
impl_from_for_array_operation!(QrOperation);
impl_from_for_array_operation!(HermitianEigendecompositionOperation);
impl_from_for_array_operation!(SingularValueDecompositionOperation);
impl_from_for_array_operation!(AxisIndexOperation);
impl_from_for_array_operation!(ParallelReduceOperation);
impl_from_for_array_operation!(ParallelVaryOperation);
impl_from_for_array_operation!(ParallelCastOperation);
impl_from_for_array_operation!(ParallelPermuteOperation);
impl_from_for_array_operation!(ParallelBroadcastOperation);
impl_from_for_array_operation!(SelectOperation<ArrayType>);
impl_from_for_array_operation!(TransposeOperation);
impl_from_for_array_operation!(ReshapeOperation);
impl_from_for_array_operation!(BroadcastOperation);
impl_from_for_array_operation!(BroadcastLikeOperation);
impl_from_for_array_operation!(GatherOperation);
impl_from_for_array_operation!(ScatterOperation);
impl_from_for_array_operation!(SliceOperation);
impl_from_for_array_operation!(UpdateSliceOperation);
impl_from_for_array_operation!(DynamicSliceOperation);
impl_from_for_array_operation!(DynamicUpdateSliceOperation);
impl_from_for_array_operation!(ConvertElementTypeOperation<ArrayType>);
impl_from_for_array_operation!(ReducePrecisionOperation<ArrayType>);
impl_from_for_array_operation!(TransferToMemoryOperation);
impl_from_for_array_operation!(PlaceOperation);
impl_from_for_array_operation!(ReshardOperation);
impl_from_for_array_operation!(ConstrainShardingOperation);
impl_from_for_array_operation!(StopGradientOperation<ArrayType>);
impl_from_for_array_operation!(TagOperation<ArrayType>);
impl_from_for_array_operation!(DropoutOperation);
impl_from_for_array_operation!(PrintOperation<ArrayType>);
impl_from_for_array_operation!(AssertOperation<ArrayType>);
impl_from_for_array_operation!(GuardOperation<ArrayType>);
impl_from_for_array_operation!(CastOperation<ArrayType>);

impl<V: Value<Type = ArrayType>> LowerableOperation for ArrayOperation<V>
where
    Self: CoreOperation<Type = ArrayType>,
{
    fn lower<'b, 'c: 'b, 't: 'c, O: ProgramLoweringOperation>(
        &self,
        context: &mut LoweringContext<'b, 'c, 't, O>,
        input_values: &[ValueRef<'b, 'c, 't>],
        input_types: &[Self::Type],
        output_types: &[Self::Type],
    ) -> Result<Vec<ValueRef<'b, 'c, 't>>, Error> {
        // `Operation::lower` validates local output placement for every variant, including this projected one.
        // Downstream families that embed `ArrayOperation` must also reject outputs that shard a local dimension
        // over a bound manual mesh axis.
        match self {
            Self::Zero(operation) => operation.lower(context, input_values, input_types, output_types),
            Self::ZeroLike(operation) => operation.lower(context, input_values, input_types, output_types),
            Self::One(operation) => operation.lower(context, input_values, input_types, output_types),
            Self::OneLike(operation) => operation.lower(context, input_values, input_types, output_types),
            Self::Constant(operation) => operation.lower(context, input_values, input_types, output_types),
            Self::Iota(operation) => operation.lower(context, input_values, input_types, output_types),
            Self::FillLike(operation) => operation.lower(context, input_values, input_types, output_types),
            Self::IotaLike(operation) => operation.lower(context, input_values, input_types, output_types),
            Self::Min(operation) => operation.lower(context, input_values, input_types, output_types),
            Self::Max(operation) => operation.lower(context, input_values, input_types, output_types),
            Self::Clamp(operation) => operation.lower(context, input_values, input_types, output_types),
            Self::Sign(operation) => operation.lower(context, input_values, input_types, output_types),
            Self::Neg(operation) => operation.lower(context, input_values, input_types, output_types),
            Self::Abs(operation) => operation.lower(context, input_values, input_types, output_types),
            Self::Add(operation) => operation.lower(context, input_values, input_types, output_types),
            Self::Sub(operation) => operation.lower(context, input_values, input_types, output_types),
            Self::SaturatingSub(operation) => operation.lower(context, input_values, input_types, output_types),
            Self::Mul(operation) => operation.lower(context, input_values, input_types, output_types),
            Self::Div(operation) => operation.lower(context, input_values, input_types, output_types),
            Self::Rem(operation) => operation.lower(context, input_values, input_types, output_types),
            Self::Pow(operation) => operation.lower(context, input_values, input_types, output_types),
            Self::Sqrt(operation) => operation.lower(context, input_values, input_types, output_types),
            Self::Rsqrt(operation) => operation.lower(context, input_values, input_types, output_types),
            Self::Sin(operation) => operation.lower(context, input_values, input_types, output_types),
            Self::Cos(operation) => operation.lower(context, input_values, input_types, output_types),
            Self::Tan(operation) => operation.lower(context, input_values, input_types, output_types),
            Self::Tanh(operation) => operation.lower(context, input_values, input_types, output_types),
            Self::Atan2(operation) => operation.lower(context, input_values, input_types, output_types),
            Self::Exp(operation) => operation.lower(context, input_values, input_types, output_types),
            Self::ExpM1(operation) => operation.lower(context, input_values, input_types, output_types),
            Self::Log(operation) => operation.lower(context, input_values, input_types, output_types),
            Self::Ln1p(operation) => operation.lower(context, input_values, input_types, output_types),
            Self::LogAddExp(operation) => operation.lower(context, input_values, input_types, output_types),
            Self::Logistic(operation) => operation.lower(context, input_values, input_types, output_types),
            Self::Erf(operation) => operation.lower(context, input_values, input_types, output_types),
            Self::Floor(operation) => operation.lower(context, input_values, input_types, output_types),
            Self::Ceil(operation) => operation.lower(context, input_values, input_types, output_types),
            Self::Round(operation) => operation.lower(context, input_values, input_types, output_types),
            Self::Not(operation) => operation.lower(context, input_values, input_types, output_types),
            Self::And(operation) => operation.lower(context, input_values, input_types, output_types),
            Self::Or(operation) => operation.lower(context, input_values, input_types, output_types),
            Self::Xor(operation) => operation.lower(context, input_values, input_types, output_types),
            Self::Shift(operation) => operation.lower(context, input_values, input_types, output_types),
            Self::CountLeadingZeros(operation) => operation.lower(context, input_values, input_types, output_types),
            Self::Complex(operation) => operation.lower(context, input_values, input_types, output_types),
            Self::Real(operation) => operation.lower(context, input_values, input_types, output_types),
            Self::Imaginary(operation) => operation.lower(context, input_values, input_types, output_types),
            Self::Conjugate(operation) => operation.lower(context, input_values, input_types, output_types),
            Self::Reduce(operation) => operation.lower(context, input_values, input_types, output_types),
            Self::ArgMax(operation) => operation.lower(context, input_values, input_types, output_types),
            Self::ArgMin(operation) => operation.lower(context, input_values, input_types, output_types),
            Self::Cumulative(operation) => operation.lower(context, input_values, input_types, output_types),
            Self::Sort(operation) => operation.lower(context, input_values, input_types, output_types),
            Self::Dot(operation) => operation.lower(context, input_values, input_types, output_types),
            Self::RaggedDot(operation) => operation.lower(context, input_values, input_types, output_types),
            Self::ScaledDot(operation) => operation.lower(context, input_values, input_types, output_types),
            Self::TriangularSolve(operation) => operation.lower(context, input_values, input_types, output_types),
            Self::Cholesky(operation) => operation.lower(context, input_values, input_types, output_types),
            Self::Qr(operation) => operation.lower(context, input_values, input_types, output_types),
            Self::HermitianEigendecomposition(operation) => {
                operation.lower(context, input_values, input_types, output_types)
            }
            Self::SingularValueDecomposition(operation) => {
                operation.lower(context, input_values, input_types, output_types)
            }
            Self::AxisIndex(operation) => operation.lower(context, input_values, input_types, output_types),
            Self::ParallelReduce(operation) => operation.lower(context, input_values, input_types, output_types),
            Self::ParallelVary(operation) => operation.lower(context, input_values, input_types, output_types),
            Self::ParallelCast(operation) => operation.lower(context, input_values, input_types, output_types),
            Self::ParallelAllGather(operation) => operation.lower(context, input_values, input_types, output_types),
            Self::ParallelSumScatter(operation) => operation.lower(context, input_values, input_types, output_types),
            Self::ParallelPermute(operation) => operation.lower(context, input_values, input_types, output_types),
            Self::ParallelBroadcast(operation) => operation.lower(context, input_values, input_types, output_types),
            Self::ParallelAllToAll(operation) => operation.lower(context, input_values, input_types, output_types),
            Self::ParallelRaggedAllToAll(operation) => {
                operation.lower(context, input_values, input_types, output_types)
            }
            Self::Compare(operation) => operation.lower(context, input_values, input_types, output_types),
            Self::Select(operation) => operation.lower(context, input_values, input_types, output_types),
            Self::Transpose(operation) => operation.lower(context, input_values, input_types, output_types),
            Self::Reverse(operation) => operation.lower(context, input_values, input_types, output_types),
            Self::Reshape(operation) => operation.lower(context, input_values, input_types, output_types),
            Self::Broadcast(operation) => operation.lower(context, input_values, input_types, output_types),
            Self::BroadcastLike(operation) => operation.lower(context, input_values, input_types, output_types),
            Self::Pad(operation) => operation.lower(context, input_values, input_types, output_types),
            Self::Concatenate(operation) => operation.lower(context, input_values, input_types, output_types),
            Self::Gather(operation) => operation.lower(context, input_values, input_types, output_types),
            Self::Scatter(operation) => operation.lower(context, input_values, input_types, output_types),
            Self::Slice(operation) => operation.lower(context, input_values, input_types, output_types),
            Self::UpdateSlice(operation) => operation.lower(context, input_values, input_types, output_types),
            Self::DynamicSlice(operation) => operation.lower(context, input_values, input_types, output_types),
            Self::DynamicUpdateSlice(operation) => operation.lower(context, input_values, input_types, output_types),
            Self::ConvertElementType(operation) => operation.lower(context, input_values, input_types, output_types),
            Self::ReducePrecision(operation) => operation.lower(context, input_values, input_types, output_types),
            Self::TransferToMemory(operation) => operation.lower(context, input_values, input_types, output_types),
            Self::Place(operation) => operation.lower(context, input_values, input_types, output_types),
            Self::Reshard(operation) => operation.lower(context, input_values, input_types, output_types),
            Self::ConstrainSharding(operation) => operation.lower(context, input_values, input_types, output_types),
            Self::Condition(operation) => operation.lower(context, input_values, input_types, output_types),
            Self::While(operation) => operation.lower(context, input_values, input_types, output_types),
            Self::Scan(operation) => operation.lower(context, input_values, input_types, output_types),
            Self::StopGradient(operation) => operation.lower(context, input_values, input_types, output_types),
            Self::Tag(operation) => operation.lower(context, input_values, input_types, output_types),
            Self::Rematerialize(operation) => operation.lower(context, input_values, input_types, output_types),
            Self::LinearCall(operation) => operation.lower(context, input_values, input_types, output_types),
            Self::RngBitGenerator(operation) => operation.lower(context, input_values, input_types, output_types),
            Self::Dropout(operation) => operation.lower(context, input_values, input_types, output_types),
            Self::Print(operation) => operation.lower(context, input_values, input_types, output_types),
            Self::Assert(operation) => operation.lower(context, input_values, input_types, output_types),
            Self::Guard(operation) => operation.lower(context, input_values, input_types, output_types),
            Self::Cast(operation) => operation.lower(context, input_values, input_types, output_types),
            Self::CustomCall(operation) => operation.lower(context, input_values, input_types, output_types),
            Self::Composite(operation) => operation.lower(context, input_values, input_types, output_types),
            Self::CompositeTranspose(operation) => operation.lower(context, input_values, input_types, output_types),
        }
    }
}

impl LowerableOperation for DimensionOperation<DimensionValue> {
    fn lower<'b, 'c: 'b, 't: 'c, O: ProgramLoweringOperation>(
        &self,
        context: &mut LoweringContext<'b, 'c, 't, O>,
        input_values: &[ValueRef<'b, 'c, 't>],
        input_types: &[DimensionType],
        output_types: &[DimensionType],
    ) -> Result<Vec<ValueRef<'b, 'c, 't>>, Error> {
        match self {
            Self::Constant(operation) => operation.lower(context, input_values, input_types, output_types),
            Self::Max(operation) => operation.lower(context, input_values, input_types, output_types),
            Self::Min(operation) => operation.lower(context, input_values, input_types, output_types),
            Self::Add(operation) => operation.lower(context, input_values, input_types, output_types),
            Self::Sub(operation) => operation.lower(context, input_values, input_types, output_types),
            Self::SaturatingSub(operation) => operation.lower(context, input_values, input_types, output_types),
            Self::Mul(operation) => operation.lower(context, input_values, input_types, output_types),
            Self::Div(operation) => operation.lower(context, input_values, input_types, output_types),
            Self::Rem(operation) => operation.lower(context, input_values, input_types, output_types),
            Self::Pow(operation) => operation.lower(context, input_values, input_types, output_types),
        }
    }
}

/// Lowering of a [`CoreAccuracy`] to StableHLO.
pub(crate) trait AccuracyLoweringExtension {
    /// Returns the StableHLO result accuracy that requests the provided [`Accuracy`](CoreAccuracy) from the backend.
    fn lower(self) -> Accuracy;
}

impl AccuracyLoweringExtension for CoreAccuracy {
    fn lower(self) -> Accuracy {
        match self {
            CoreAccuracy::Default => Accuracy::Default,
            CoreAccuracy::Highest => Accuracy::Highest,
            CoreAccuracy::Tolerance(tolerance) => Accuracy::Tolerance {
                absolute_tolerance: tolerance.absolute(),
                relative_tolerance: tolerance.relative(),
                units_of_least_precision: tolerance.units_of_least_precision(),
            },
        }
    }
}

/// Converts and broadcasts one implicitly compatible elementwise operand to the exact StableHLO result tensor type.
pub(crate) fn normalize_elementwise_input<'b, 'c: 'b, 't: 'c, B, L>(
    input: ValueRef<'b, 'c, 't>,
    output_type: &ArrayType,
    block: &mut B,
    mlir_context: &'c MlirContext<'t>,
    location: L,
) -> Result<ValueRef<'b, 'c, 't>, Error>
where
    B: Block<'b, 'c, 't>,
    L: Copy + Location<'c, 't>,
{
    let input_type = input.r#type()?;
    let input_tensor_type = input_type.cast::<TensorTypeRef>().ok_or_else(|| {
        Error::Lowering(LoweringError::UnsupportedOperation {
            operation: "elementwise input".to_string(),
            reason: format!("elementwise operand has non-tensor MLIR type `{input_type}`"),
        })
    })?;

    let output_tensor_type = output_type.lower(mlir_context, location)?;
    let output_element_type = output_tensor_type.element_type()?;

    let mut input = input;
    if input_tensor_type.element_type()? != output_element_type {
        let dimensions = input_tensor_type.dimensions().collect::<Vec<_>>();
        let converted_type =
            mlir_context.tensor_type(output_element_type, &dimensions, input_tensor_type.encoding()?, location)?;
        let converted = block.append_operation(stable_hlo::convert(input, converted_type, location)?)?;
        input = converted.result(0)?.as_ref();
    }

    if input_tensor_type.dimensions().ne(output_tensor_type.dimensions()) {
        let output_rank = output_tensor_type.rank();
        let input_rank = input_tensor_type.rank();
        let first_dimension = output_rank.checked_sub(input_rank).ok_or_else(|| {
            Error::Lowering(LoweringError::UnsupportedOperation {
                operation: "elementwise input".to_string(),
                reason: format!("cannot broadcast rank-{input_rank} elementwise operand to rank-{output_rank} output"),
            })
        })?;
        let dimensions = (first_dimension..output_rank).collect::<Vec<_>>();
        let broadcast = block.append_operation(stable_hlo::broadcast(
            input,
            output_tensor_type,
            dimensions.as_slice(),
            location,
        )?)?;
        input = broadcast.result(0)?.as_ref();
    }

    Ok(input)
}

/// Converts and broadcasts each input to its target type. All target types share the inferred output shape. For bounded
/// dynamic dimensions, each expanded input broadcasts at physical capacity before recovering the logical extents. For
/// unbounded dimensions, StableHLO takes an explicit shape built from the inputs' runtime extents.
fn normalize_elementwise_inputs<'b, 'c: 'b, 't: 'c, B, L, const N: usize>(
    operation: &str,
    mut inputs: [ValueRef<'b, 'c, 't>; N],
    input_types: &[ArrayType],
    target_types: [&ArrayType; N],
    block: &mut B,
    mlir_context: &'c MlirContext<'t>,
    location: L,
) -> Result<[ValueRef<'b, 'c, 't>; N], Error>
where
    B: Block<'b, 'c, 't>,
    L: Copy + Location<'c, 't>,
{
    check_count!("input", input_types, N, ProgramError);
    let output_shape = target_types[0].shape();
    let has_unbounded_axis = output_shape
        .dimensions()
        .iter()
        .any(|dimension| matches!(dimension, Dimension::Dynamic(variable) if variable.bounds().upper().is_none()));

    let mut sources = Vec::new();
    if target_types[0].static_shape().is_none() && input_types.iter().any(|input| input.shape() != output_shape) {
        // In a cross broadcast of [rows, 1] and [1, columns], different operands supply the two extents.
        for (output_axis, dimension) in output_shape.dimensions().iter().enumerate() {
            if matches!(dimension, Dimension::Static(_)) {
                sources.push((inputs[0], 0));
                continue;
            }

            let source = input_types.iter().zip(inputs).find_map(|(input_type, input)| {
                let offset = output_shape.rank().checked_sub(input_type.rank())?;
                let input_axis = output_axis.checked_sub(offset)?;
                (input_type.shape().dimensions().get(input_axis) == Some(dimension)).then_some((input, input_axis))
            });

            sources.push(source.ok_or_else(|| {
                Error::Lowering(LoweringError::UnsupportedOperation {
                    operation: operation.to_owned(),
                    reason: format!("cannot recover `{operation}` output axis {output_axis} extent from its inputs"),
                })
            })?);
        }
    }

    // An unbounded shape has no physical allocation at which to broadcast. All expanding operands share the same
    // shape vector, so read each runtime extent once, including extents contributed by different operands.
    let runtime_shape = if has_unbounded_axis && !sources.is_empty() {
        let extents = output_shape
            .dimensions()
            .iter()
            .zip(&sources)
            .map(|(dimension, &(source, axis))| match dimension {
                Dimension::Static(extent) => lower_index_constant(*extent, block, location),
                Dimension::Dynamic(_) => source.widen_dimension_to_i64(axis, &mut block.as_ref(), location.as_ref()),
            })
            .collect::<Result<Vec<_>, Error>>()?;
        Some(lower_i64_vector(&extents, block, location)?)
    } else {
        None
    };

    for ((input, input_type), target_type) in inputs.iter_mut().zip(input_types).zip(target_types) {
        if input_type.data_type() == DataType::BF16 && matches!(target_type.data_type(), DataType::F64 | DataType::C128)
        {
            // Native widening can flush the smallest `BF16` values before they reach a real or complex `F64` component.
            *input = lower_bf16_to_f64(*input, input_type, &mut block.as_ref(), mlir_context, location.as_ref())?;
        }

        if sources.is_empty() || input_type.shape() == output_shape {
            *input = normalize_elementwise_input(*input, target_type, block, mlir_context, location)?;
            continue;
        }

        let offset = output_shape.rank().checked_sub(input_type.rank()).ok_or_else(|| {
            Error::Lowering(LoweringError::UnsupportedOperation {
                operation: operation.to_owned(),
                reason: format!(
                    "cannot broadcast rank-{} `{}` input to rank-{} output",
                    input_type.rank(),
                    operation,
                    output_shape.rank(),
                ),
            })
        })?;

        let axes = (offset..output_shape.rank()).collect::<Vec<_>>();
        let converted_type = input_type.clone().with_data_type(target_type.data_type());
        let converted = normalize_elementwise_input(*input, &converted_type, block, mlir_context, location)?;

        if let Some(shape) = runtime_shape {
            let broadcast = block
                .append_operation(stable_hlo::dynamic_broadcast(converted, shape, &axes, None, None, location)?)?;
            let result = broadcast.result(0)?.as_ref();

            // The dynamic broadcast infers a fully dynamic result. Refine its static axes and any finite bounds.
            let expected_type = target_type.lower(mlir_context, location)?;
            *input = if result.r#type()? == expected_type.as_ref() {
                result
            } else {
                block.append_operation(tensor::cast(result, expected_type, location)?)?.result(0)?.as_ref()
            };

            continue;
        }

        // A scalar broadcast to a bounded axis produces the allocation size. Broadcast the physical storage, then
        // restore the logical extents from the operands that supplied them. Right-aligned broadcasting reads padding
        // only outside the logical output, so the operation can expose the input capacity without filling it.
        let physical_input =
            converted_type.lower_physical_storage(converted, &mut block.as_ref(), mlir_context, location.as_ref())?;
        let physical_type = target_type.physical_bound_type()?;
        let broadcast = block.append_operation(stable_hlo::broadcast(
            physical_input,
            physical_type.lower(mlir_context, location)?,
            &axes,
            location,
        )?)?;

        let result = physical_type.lower_layout_constraint(
            broadcast.result(0)?.as_ref(),
            &mut block.as_ref(),
            location.as_ref(),
        )?;

        *input = target_type.restore_dynamic_dimensions(
            result,
            &sources,
            &mut block.as_ref(),
            mlir_context,
            location.as_ref(),
        )?;
    }

    Ok(inputs)
}

/// Normalizes both operands of one implicitly broadcasting binary elementwise operation to its exact result type.
pub(crate) fn normalize_binary_elementwise_inputs<'b, 'c: 'b, 't: 'c, B, L>(
    input_values: &[ValueRef<'b, 'c, 't>],
    input_types: &[ArrayType],
    output_types: &[ArrayType],
    block: &mut B,
    mlir_context: &'c MlirContext<'t>,
    location: L,
) -> Result<[ValueRef<'b, 'c, 't>; 2], Error>
where
    B: Block<'b, 'c, 't>,
    L: Copy + Location<'c, 't>,
{
    check_count!("input", input_values, 2, ProgramError);
    check_count!("output", output_types, 1, ProgramError);
    let [left, mut right] = normalize_elementwise_inputs(
        "elementwise",
        [input_values[0], input_values[1]],
        input_types,
        [&output_types[0]; 2],
        block,
        mlir_context,
        location,
    )?;

    // Equal shapes share their dynamic extents, but XLA can lose that identity across region boundaries. Give both
    // inputs the same runtime size so XLA need not check for singleton broadcasting or copy the result on every loop
    // iteration. Actual broadcasts already recover their extents from the inputs above.
    if left != right && input_types[0].shape() == input_types[1].shape() {
        for (axis, dimension) in output_types[0].shape().dimensions().iter().enumerate() {
            if dimension.stable_hlo_dynamic_bound().is_some_and(|bound| i32::try_from(bound).is_ok()) {
                let size = block.append_operation(stable_hlo::get_dimension_size(left, axis, location)?)?;
                let aligned = block.append_operation(stable_hlo::set_dimension_size(
                    right,
                    size.result(0)?.as_ref(),
                    right.r#type()?,
                    axis,
                    location,
                )?)?;
                right = aligned.result(0)?.as_ref();
            }
        }
    }

    Ok([left, right])
}

/// Decodes a signed subnormal as a fraction of the smallest normal value without floating-point arithmetic on the
/// subnormal input. Setting its exponent bits to those of one yields ±(1 + fraction). Applying the sign after the
/// subtraction also preserves a negative zero.
fn lower_subnormal_fraction<'b, 'c: 'b, 't: 'c>(
    bits: ValueRef<'b, 'c, 't>,
    one_bits: ValueRef<'b, 'c, 't>,
    one: ValueRef<'b, 'c, 't>,
    part_tensor: TensorTypeRef<'c, 't>,
    block: &mut BlockRef<'b, 'c, 't>,
    location: LocationRef<'c, 't>,
) -> Result<ValueRef<'b, 'c, 't>, Error> {
    let shifted = block.append_operation(stable_hlo::or(bits, one_bits, location)?)?.result(0)?.as_ref();
    let shifted = block
        .append_operation(stable_hlo::bitcast_convert(shifted, part_tensor, location)?)?
        .result(0)?
        .as_ref();
    let sign = block.append_operation(stable_hlo::sign(shifted, location)?)?.result(0)?.as_ref();
    let magnitude = block.append_operation(stable_hlo::abs(shifted, location)?)?.result(0)?.as_ref();
    let fraction = block.append_operation(stable_hlo::subtract(magnitude, one, location)?)?.result(0)?.as_ref();
    Ok(block.append_operation(stable_hlo::multiply(fraction, sign, location)?)?.result(0)?.as_ref())
}

/// Converts the inputs of an implicitly promoting elementwise operation whose promotion to `promoted` differs from a
/// plain `stablehlo.convert`, so that the promotion agrees with an explicit element type conversion. An integer input
/// of a floating-point operation rounds once to `promoted`, including when that type evaluates in a wider carrier, and
/// a signed one-bit input recovers its set bit as `-1` from the predicate carrier before it widens. Every other input
/// is returned as it is, for [`normalize_binary_elementwise_inputs`] to convert.
fn lower_promoted_inputs<'b, 'c: 'b, 't: 'c, O: ProgramLoweringOperation, const N: usize>(
    context: &mut LoweringContext<'b, 'c, 't, O>,
    mut inputs: [ValueRef<'b, 'c, 't>; N],
    input_types: &[ArrayType],
    promoted: DataType,
) -> Result<[ValueRef<'b, 'c, 't>; N], Error> {
    check_count!("input", input_types, N, ProgramError);
    for (input, input_type) in inputs.iter_mut().zip(input_types) {
        let data_type = input_type.data_type();
        if data_type.is_integer() && promoted.is_floating_point() {
            *input = ConvertElementTypeOperation::new(promoted, false).lower(
                context,
                &[*input],
                std::slice::from_ref(input_type),
                &[input_type.clone().with_data_type(promoted)],
            )?[0];
        } else if data_type == DataType::I1 && promoted != DataType::I1 {
            *input = input.widen_i1_to_i8(&mut context.block(), context.location())?;
        }
    }
    Ok(inputs)
}

/// Broadcasts a scalar to the shape of an exemplar of the same element type, preserving its runtime extents.
fn broadcast_scalar_like<'b, 'c: 'b, 't: 'c>(
    scalar: ValueRef<'b, 'c, 't>,
    exemplar: ValueRef<'b, 'c, 't>,
    exemplar_type: &ArrayType,
    block: &mut BlockRef<'b, 'c, 't>,
    location: LocationRef<'c, 't>,
) -> Result<ValueRef<'b, 'c, 't>, Error> {
    let inputs = [ArrayType::scalar(exemplar_type.data_type()), exemplar_type.clone()];
    let [broadcast, _] = normalize_binary_elementwise_inputs(
        &[scalar, exemplar],
        &inputs,
        std::slice::from_ref(exemplar_type),
        block,
        block.context(),
        location,
    )?;
    Ok(broadcast)
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use half::bf16;
    use indoc::indoc;
    use pretty_assertions::assert_eq;

    use ryft_core::{
        Abs, Accuracy, AddOperation, AndOperation, Array as CoreArray, ArrayIrBatch, ArrayIrBatchingPolicy,
        ArrayIrOperation, ArrayIrOperations, ArrayIrValue, ArrayOperation, ArrayOperations, ArrayReferenceTransform,
        ArrayReferenceTransformIndex, ArrayType, Assert, AssertOperation, Atan2, Atan2Operation,
        AttentionConfiguration, AttentionImplementation, AttentionInputs, BatchableOperation, BatchingContext,
        CaptureReference, CapturingContext, Compare, CompareOperation, ComparisonDirection, CompositeJvpRule,
        CompositeOperation, CompositeTransposeOperation, Concatenate, ConditionOperation, Context, Cos, CumulativeKind,
        CustomRuleDefinition, CustomRuleRegistration, DROPOUT_OPERATION_NAME, DataType, Device, DeviceMesh,
        DifferentiableType, Differentiate, DifferentiationError, Dimension, DimensionBounds, DimensionDivOperation,
        DimensionFromScalarOperation, DimensionOperation, DimensionOperations, DimensionType, DimensionValue,
        DimensionVariable, DivOperation, DomainTracingContext, DotDimensionNumbers, DotsSavable,
        DynamicBroadcastOperation, EffectClass, EffectClasses, EmptyRegionDriver, ErasedOperation, Exp,
        ExternalReferenceBinding, FactorKind, FlatProgram, LiftedCustomRules, Log, LogicalMesh, MaybeZero, Memory,
        MeshAxis, MeshAxisType, Operation as CoreOperation, OperationPayloadProjection, OrOperation,
        PRINT_OPERATION_NAME, ParallelReduce, PartialValue, Placeholder, Pow, ProgramBuilder as CoreProgramBuilder,
        ProgramError, ProjectedContext, RAGGED_DOT_OPERATION_NAME, REDUCE_OPERATION_NAME, REFERENCE_NEW_OPERATION_NAME,
        RNG_BIT_GENERATOR_OPERATION_NAME, RaggedDotDimensionNumbers, RandomAlgorithm, ReductionKind,
        ReferenceAddUpdateOperation, ReferenceAtomicAddUpdateOperation, ReferenceDischargeResult,
        ReferenceDischargeTarget, ReferenceFreezeOperation, ReferenceNewOperation, ReferenceReadOperation,
        ReferenceSource, ReferenceSwapOperation, ReferenceType, ReferenceWriteOperation, Rem,
        RematerializationOptimizationBarrier, RematerializeOperation, ResidualPolicyReference, ResidualZeroProvider,
        Rsqrt, SCATTER_OPERATION_NAME, ScanOperation, ScatterDimensionNumbers, SelectOperation, Shape, ShardMapOptions,
        Sign, Sin, SinOperation, SortDirection, Sqrt, StagingContext, StaticShape, TagOperation, Tanh, Tolerance,
        Tracer as CoreTracer, TracingContext, TransferToMemoryOperation, TriangleKind, TriangularSolveOptions,
        TypeError, Typed, TypedProgram, UnreducedKind, ValueProjection, ValueResolution, WhileOperation, XorOperation,
        ZeroOperation, differentiable_dot_product_attention, rematerialize, shard_map,
    };
    use ryft_mlir::Region as MlirRegion;
    use ryft_mlir::dialects::func;
    use ryft_pjrt::{BufferType, Client, ExecutionDeviceInputs, ExecutionInput, Program as PjrtProgram};

    #[cfg(feature = "cuda-13")]
    use ryft_pjrt::{ClientOptions, GpuClientOptions, GpuMemoryAllocator, GpuPlatform};

    use crate::lowering::contexts::ProgramLoweringContext;
    use crate::lowering::tests::{
        MixedValue, ProgramBuilder as PlainProgramBuilder, UnreducedApplication, UnreducedInput, dynamic_dimension,
        execute_mixed_program, lower_replicated_shard_map_body, lower_unreduced_application, lowered_unary_module,
        static_sharded_array_type, test_manual_mesh, test_vector_type, unproject_plain_program,
    };
    use crate::operations::assertions::ensure_assertion_handler_is_registered;
    use crate::sessions::tests::{
        boolean_scalar, boolean_vector, domain_mesh, f32_scalar, f64_vector, read_booleans, read_first_shard,
        replicated_scalar_type,
    };
    use crate::tests::{
        cpu_client, execution_client, replicated_array, test_compilation_options, values_from_bytes, values_to_bytes,
        vector_type,
    };
    use crate::{
        Array, ArrayConstant, ArrayTracer, CompilationOptions, CompiledProgram, Constant, ExecutionArguments, FromPjrt,
        LoweringOptions, ProgramLoweringExtension, Session, TracedProgram, Tracer, Type, trace_with_context,
    };

    #[cfg(feature = "cuda-13")]
    use crate::Platform;

    use super::*;

    /// Four-device mesh with the manual axes `x` and `y`. Other test modules call it with this infallible signature, so
    /// failures unwrap.
    pub(super) fn manual_mesh_2x2() -> LogicalMesh {
        LogicalMesh::new(vec![
            MeshAxis::new("x", 2, MeshAxisType::Manual).unwrap(),
            MeshAxis::new("y", 2, MeshAxisType::Manual).unwrap(),
        ])
        .unwrap()
    }

    /// Compiles `module` for `N` CPU devices, executes it with one `f32` buffer per device for every `(local_shape,
    /// device_inputs)` entry of `inputs`, holding `device_inputs[device]`, and returns the elements of the first output
    /// of every device. Other test modules call it with this infallible signature, so failures unwrap.
    pub(super) fn execute_inputs_on_cpu_devices<const N: usize>(
        module: String,
        inputs: &[(&[u64], [&[f32]; N])],
    ) -> Vec<Vec<f32>> {
        let client = cpu_client(N);
        ensure_assertion_handler_is_registered(client).unwrap();
        let executable = client
            .compile(&PjrtProgram::Mlir { bytecode: module.into_bytes() }, &test_compilation_options(client, Some(N)))
            .unwrap();
        let inputs = executable
            .addressable_devices()
            .unwrap()
            .into_iter()
            .enumerate()
            .map(|(index, device)| {
                inputs
                    .iter()
                    .map(|(local_shape, device_inputs)| {
                        let bytes = values_to_bytes(device_inputs[index]);
                        let buffer = client
                            .buffer(bytes.as_slice(), BufferType::F32, *local_shape, None, device.clone(), None)
                            .unwrap();
                        ExecutionInput { buffer: Arc::new(buffer), donatable: false }
                    })
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>();
        executable
            .execute(
                inputs.iter().map(|inputs| ExecutionDeviceInputs { inputs, ..Default::default() }).collect(),
                Vec::new(),
                0,
                None,
                None,
                None,
                None,
                &[],
            )
            .unwrap()
            .block_until_ready()
            .unwrap()
            .into_iter()
            .map(|output| values_from_bytes::<f32>(&output.outputs[0].copy_to_host(None).unwrap().r#await().unwrap()))
            .collect()
    }

    /// Executes `local.parallel_reduce(kind, "x")` inside a `shard_map` over the manual axis `"x"` of four CPU devices,
    /// on the global vector of `4 · shard_size` elements of `data_type` whose device shards hold the raw `shards`, and
    /// returns the raw bytes of every device's output shard in device order.
    pub(super) fn execute_parallel_reduce_on_cpu(
        kind: ReductionKind,
        data_type: DataType,
        buffer_type: BufferType,
        shard_size: usize,
        shards: [Vec<u8>; 4],
    ) -> Result<Vec<Vec<u8>>, Error> {
        let client = cpu_client(4);
        let session = Session::builder().client(client).build()?;
        let devices = client.addressable_devices()?;
        let mesh = test_manual_mesh("x", 4);
        let device_mesh =
            DeviceMesh::new(mesh.clone(), devices.iter().map(Device::from_pjrt).collect::<Result<Vec<_>, _>>()?)?;
        let sharding = Sharding::new(mesh.clone(), vec![ShardingDimension::sharded(["x"])])?;
        let traced: TracedProgram<ArrayType, ArrayType> = trace_with_context(
            |_, x: ArrayTracer| {
                Ok(shard_map(
                    |local_x: ArrayTracer| local_x.parallel_reduce(kind, "x"),
                    x,
                    mesh.clone(),
                    sharding.clone(),
                    sharding.clone(),
                    ShardMapOptions::new(),
                )?)
            },
            ArrayType::new_static(data_type, [4 * shard_size]),
        )?;
        let program =
            PjrtProgram::Mlir { bytecode: traced.to_rendered_mlir("main", &LoweringOptions::new())?.into_bytes() };
        let executable = client.compile(&program, &test_compilation_options(client, Some(4)))?;
        let buffers = devices
            .iter()
            .zip(shards)
            .map(|(device, shard)| {
                client.buffer(shard.as_slice(), buffer_type, [shard_size as u64], None, device.clone(), None)
            })
            .collect::<Result<Vec<_>, _>>()?;
        let input = Array::from_addressable_buffers(
            &session,
            static_sharded_array_type(data_type, &[4 * shard_size], sharding),
            device_mesh,
            None,
            buffers,
        )?;
        let device_ids =
            executable.addressable_devices()?.iter().map(|device| device.id()).collect::<Result<Vec<_>, _>>()?;
        let arguments = ExecutionArguments::from_arrays(vec![input], &device_ids)?;
        executable
            .execute(arguments.as_execution_device_inputs(), Vec::new(), 0, None, Some(file!()), None, None, &[])?
            .block_until_ready()?
            .into_iter()
            .map(|output| Ok(output.outputs[0].copy_to_host(None)?.r#await()?))
            .collect()
    }

    /// Reads the first addressable shard of `array` as `bfloat16` values converted to `f32`.
    fn read_bf16s(client: &Client<'_>, array: &Array) -> Vec<f32> {
        read_first_shard::<u16>(client, array)
            .into_iter()
            .map(|bits| bf16::from_bits(bits).to_f32())
            .collect()
    }

    /// Executes `compiled`, which is the compilation of `program`, on a scalar input of `size_type` that holds `size`,
    /// and returns its outputs. Each output is first checked to have the shape, the data type, and the exact bytes of
    /// the corresponding output of the eager interpretation of `program`, which runs at the exact types of its inputs
    /// and so never pads.
    fn execute_like_eager(
        session: &Session,
        client: &Client<'_>,
        program: &FlatProgram<Session>,
        compiled: &CompiledProgram,
        size_type: &ArrayType,
        mesh: &DeviceMesh,
        size: i64,
    ) -> Vec<Array> {
        let size = size.to_ne_bytes();
        let input = Array::from_host_buffer(session, size_type.clone(), mesh.clone(), None, size.as_slice()).unwrap();
        let eager = program.interpret_in_context(session, vec![crate::Value::Array(input.clone())]).unwrap();
        let compiled = session.execute_using_arrays(compiled, vec![input]).unwrap();
        assert_eq!(compiled.len(), eager.len());
        for (compiled, eager) in compiled.iter().zip(eager) {
            let crate::Value::Array(eager) = eager else { panic!("the fixture returns only arrays") };
            assert_eq!(compiled.shape(), eager.shape());
            assert_eq!(compiled.data_type(), eager.data_type());
            assert_eq!(read_first_shard::<u8>(client, compiled), read_first_shard::<u8>(client, &eager));
        }
        compiled
    }

    /// Builds the bounded dynamic padding fixture, whose outputs distinguish the identities of every admitted reduction
    /// kind, shared by the CPU and CUDA execution tests.
    fn data_derived_padding_fixture(size_type: ArrayType, extent: DimensionVariable) -> FlatProgram<Session> {
        let dynamic_type = ArrayType::new(DataType::F32, Shape::new(vec![Dimension::Dynamic(extent.clone())]));
        let index_type = dynamic_type.clone().with_data_type(DataType::U64);
        let matrix_type =
            ArrayType::new(DataType::F32, Shape::new(vec![Dimension::Dynamic(extent.clone()), Dimension::Static(4)]));

        // The iota and its negation make physical suffix positions numerically distinguishable from every admitted live
        // prefix. This catches both reduction identities and the opposite sentinels needed by ascending and descending
        // sort. The boolean reductions cover their own false and true identities, and dot covers a contraction padded
        // with zeros.
        let mut builder = CoreProgramBuilder::<Constant, Operation>::new();
        let size = builder.add_input(size_type.into());
        let dimension = builder
            .add_instruction(DimensionFromScalarOperation::new(extent.into()), Vec::new(), vec![size], None)
            .unwrap()[0];
        let iota = builder
            .add_instruction(IotaOperation::new(dynamic_type.clone(), 0).unwrap(), Vec::new(), vec![dimension], None)
            .unwrap()[0];
        let indices = builder
            .add_instruction(IotaOperation::new(index_type, 0).unwrap(), Vec::new(), vec![dimension], None)
            .unwrap()[0];
        let negative = builder.add_instruction(NegOperation::new(), Vec::new(), vec![iota], None).unwrap()[0];
        let sorted_ascending = builder
            .add_instruction(SortOperation::new(0, SortDirection::Ascending), Vec::new(), vec![negative], None)
            .unwrap()[0];
        let sorted_descending = builder
            .add_instruction(SortOperation::new(0, SortDirection::Descending), Vec::new(), vec![iota], None)
            .unwrap()[0];
        let argmin_indices = builder
            .add_instruction(SortOperation::new(0, SortDirection::Ascending), Vec::new(), vec![negative, indices], None)
            .unwrap()[1];
        let argmax_indices = builder
            .add_instruction(SortOperation::new(0, SortDirection::Descending), Vec::new(), vec![iota, indices], None)
            .unwrap()[1];
        let sum = builder
            .add_instruction(ReduceOperation::new(vec![0], ReductionKind::Sum), Vec::new(), vec![iota], None)
            .unwrap()[0];
        // Shift the iota to non-zero factors so including physical padding changes the product.
        let ones =
            builder.add_instruction(OneOperation::new(dynamic_type), Vec::new(), vec![dimension], None).unwrap()[0];
        let factors = builder.add_instruction(AddOperation::new(), Vec::new(), vec![iota, ones], None).unwrap()[0];
        let product = builder
            .add_instruction(ReduceOperation::new(vec![0], ReductionKind::Product), Vec::new(), vec![factors], None)
            .unwrap()[0];
        let maximum = builder
            .add_instruction(ReduceOperation::new(vec![0], ReductionKind::Max), Vec::new(), vec![iota], None)
            .unwrap()[0];
        let minimum = builder
            .add_instruction(ReduceOperation::new(vec![0], ReductionKind::Min), Vec::new(), vec![negative], None)
            .unwrap()[0];
        let any_input = builder
            .add_instruction(
                ArrayOperation::Compare(CompareOperation::<ArrayType>::new(ComparisonDirection::LessThan)),
                Vec::new(),
                vec![negative, iota],
                None,
            )
            .unwrap()[0];
        let any = builder
            .add_instruction(ReduceOperation::new(vec![0], ReductionKind::Any), Vec::new(), vec![any_input], None)
            .unwrap()[0];
        let all_input = builder
            .add_instruction(
                ArrayOperation::Compare(CompareOperation::<ArrayType>::new(ComparisonDirection::GreaterThanOrEqual)),
                Vec::new(),
                vec![iota, negative],
                None,
            )
            .unwrap()[0];
        let all = builder
            .add_instruction(ReduceOperation::new(vec![0], ReductionKind::All), Vec::new(), vec![all_input], None)
            .unwrap()[0];
        let dot = builder
            .add_instruction(
                DotOperation::new(DotDimensionNumbers::inner_product()),
                Vec::new(),
                vec![iota, iota],
                None,
            )
            .unwrap()[0];

        // The rank-2 `i + j` matrix carries the data-derived extent on an axis that neither the reduction nor the scan
        // touches, which is the configuration that those two operations are admitted in. A log-sum-exp `reduce`
        // consumes the static axis and still produces a dynamically shaped output, and the prefix scan consumes the
        // static axis while every row it emits keeps the dynamic extent.
        let rows = builder
            .add_instruction(IotaOperation::new(matrix_type.clone(), 0).unwrap(), Vec::new(), vec![dimension], None)
            .unwrap()[0];
        let columns = builder
            .add_instruction(IotaOperation::new(matrix_type, 1).unwrap(), Vec::new(), vec![dimension], None)
            .unwrap()[0];
        let matrix = builder.add_instruction(AddOperation::new(), Vec::new(), vec![rows, columns], None).unwrap()[0];
        let log_sum_exp = builder
            .add_instruction(ReduceOperation::new(vec![1], ReductionKind::LogSumExp), Vec::new(), vec![matrix], None)
            .unwrap()[0];
        let cumulative_sum = builder
            .add_instruction(CumulativeOperation::new(1, CumulativeKind::Sum), Vec::new(), vec![matrix], None)
            .unwrap()[0];

        // Index reductions over the data-derived axis would select a physical suffix position if its padding were not
        // masked, because the suffix positions of the increasing iota are larger than every live position and those of
        // its negation are smaller. The matrix covers both a reduced data-derived axis and a data-derived axis that the
        // reduction keeps.
        let argmax = builder
            .add_instruction(ArgMaxOperation::new(0, DataType::I32), Vec::new(), vec![iota], None)
            .unwrap()[0];
        let argmin = builder
            .add_instruction(ArgMinOperation::new(0, DataType::I32), Vec::new(), vec![negative], None)
            .unwrap()[0];
        let row_argmax = builder
            .add_instruction(ArgMaxOperation::new(1, DataType::I32), Vec::new(), vec![matrix], None)
            .unwrap()[0];
        let column_argmax = builder
            .add_instruction(ArgMaxOperation::new(0, DataType::I32), Vec::new(), vec![matrix], None)
            .unwrap()[0];
        builder
            .build::<Vec<Constant>, Vec<Constant>>(
                vec![
                    sorted_ascending,
                    sorted_descending,
                    argmin_indices,
                    argmax_indices,
                    sum,
                    maximum,
                    minimum,
                    any,
                    all,
                    dot,
                    log_sum_exp,
                    cumulative_sum,
                    product,
                    argmax,
                    argmin,
                    row_argmax,
                    column_argmax,
                ],
                vec![Placeholder],
                vec![Placeholder; 17],
            )
            .unwrap()
    }

    /// Builds the bounded dynamic scaled dot and attention proof fixture. The attention values vary along the key and
    /// value sequence axis, so including any physical suffix position changes every valid output row. Attention is
    /// staged by the training function with the provided implementation, whose reverse mode differentiation calls the
    /// forward attention definition with its residual and the backward attention definition.
    fn data_derived_scaled_dot_attention_fixture(
        size_type: ArrayType,
        extent: DimensionVariable,
        scaled_element_type: DataType,
        scaled_scale_type: DataType,
        attention_implementation: AttentionImplementation,
    ) -> FlatProgram<Session> {
        /// Binds `operation` to `inputs` in the context of `value` and returns its only output.
        fn bind<O: Into<Operation>>(value: &Tracer, operation: O, inputs: &[Tracer]) -> Tracer {
            value.domain().bind(operation, Vec::<FlatProgram<Session>>::new(), inputs).unwrap().remove(0)
        }

        let scaled_block_size = match scaled_element_type {
            DataType::F8E4M3FN | DataType::F8E5M2 => 32,
            _ => 16,
        };
        let attention_batch = DimensionVariable::new("attention_batch", extent.bounds());
        let scaled_lhs_type = ArrayType::new(
            scaled_element_type,
            Shape::new(vec![Dimension::Dynamic(extent.clone()), Dimension::Static(scaled_block_size)]),
        );
        let scaled_lhs_scale_type = ArrayType::new(
            scaled_scale_type,
            Shape::new(vec![Dimension::Dynamic(extent.clone()), Dimension::Static(1)]),
        );
        let scaled_rhs_type = ArrayType::new(
            scaled_element_type,
            Shape::new(vec![Dimension::Static(1), Dimension::Static(scaled_block_size)]),
        );
        let scaled_rhs_scale_type =
            ArrayType::new(scaled_scale_type, Shape::new(vec![Dimension::Static(1), Dimension::Static(1)]));
        let attention_type = ArrayType::new(
            DataType::BF16,
            Shape::new(vec![
                Dimension::Dynamic(attention_batch.clone()),
                Dimension::Dynamic(extent.clone()),
                Dimension::Static(1),
                Dimension::Static(8),
            ]),
        );
        let attention = differentiable_dot_product_attention::<Session>(
            AttentionConfiguration::new().with_scale(1.0).with_implementation(attention_implementation),
        );
        let (_, program) = DomainTracingContext::<Session>::trace(
            |inputs: Vec<Tracer>| {
                let size = &inputs[0];
                let dimension =
                    bind(size, DimensionFromScalarOperation::new(extent.clone().into()), std::slice::from_ref(size));
                let batch_dimension = bind(
                    size,
                    DimensionFromScalarOperation::new(attention_batch.clone().into()),
                    std::slice::from_ref(size),
                );

                // The runtime row extent of `scaled_dot` is not contracted. Both dynamic element and scale inputs share
                // it, while the static right-hand side input fixes one output column and the static block shape fixes
                // `k` to the block size of the element type (i.e., 32 for `FP8` elements and 16 otherwise).
                let scaled_lhs =
                    bind(size, OneOperation::new(scaled_lhs_type.clone()), std::slice::from_ref(&dimension));
                let scaled_lhs_scales =
                    bind(size, OneOperation::new(scaled_lhs_scale_type.clone()), std::slice::from_ref(&dimension));
                let scaled_rhs = bind(size, OneOperation::new(scaled_rhs_type.clone()), &[]);
                let scaled_rhs_scales = bind(size, OneOperation::new(scaled_rhs_scale_type.clone()), &[]);
                let scaled_dot = bind(
                    size,
                    ScaledDotOperation::new(
                        DotDimensionNumbers::new(vec![1], vec![1], Vec::new(), Vec::new()),
                        DataType::F32,
                        true,
                        true,
                    ),
                    &[scaled_lhs, scaled_rhs, scaled_lhs_scales, scaled_rhs_scales],
                );

                // Equal query and key scores make the live attention softmax uniform, while values equal their
                // sequence index. Explicit lengths of `extent - 1` exercise the supported contract of restricting the
                // extent further. Visible query rows return the mean `(extent - 2) / 2`, while the final logical row
                // and all physical suffix positions stay zero. The backward pass has exact `dQ = 0`,
                // `dK[j] = 8 * (j - mean)`, and `dV = 1` on visible rows and zeros elsewhere.
                let extents = [batch_dimension.clone(), dimension.clone()];
                let query = bind(size, OneOperation::new(attention_type.clone()), &extents);
                let key = bind(size, OneOperation::new(attention_type.clone()), &extents);
                let value = bind(size, IotaOperation::new(attention_type.clone(), 1).unwrap(), &extents);
                let output_cotangent = bind(size, OneOperation::new(attention_type.clone()), &extents);
                let logical_length = bind(size, DimensionToScalarOperation, std::slice::from_ref(&dimension));
                let logical_length =
                    bind(size, ConvertElementTypeOperation::<ArrayType>::new(DataType::I32, false), &[logical_length]);
                let one = CoreArray::from_elements(ArrayType::scalar(DataType::I32), &[1i32]).unwrap();
                let one = bind(size, ConstantOperation::new(one), &[]);
                let length = bind(size, SubOperation::new(), &[logical_length, one]);
                let lengths =
                    bind(size, DynamicBroadcastOperation::new(Vec::new()), &[length, batch_dimension.clone()]);
                let inputs = AttentionInputs {
                    query_sequence_lengths: Some(lengths.clone()),
                    key_value_sequence_lengths: Some(lengths),
                    ..AttentionInputs::new(query, key, value)
                };
                let (output, pullback) = size.domain().differentiate_at(inputs).vjp(|inputs| attention.call(inputs))?;
                let cotangents = pullback.apply_materialized(output_cotangent)?;
                Ok(vec![scaled_dot, output, cotangents.query, cotangents.key, cotangents.value])
            },
            vec![Type::from(size_type)],
        )
        .unwrap();
        program.into_flat_program()
    }

    /// Operation of [`UnreducedRow`], which [`lower_unreduced_application`] applies to values with and without
    /// reduction state.
    #[derive(Clone, Copy, Debug)]
    enum UnreducedOperation {
        Neg,
        Add,
        Sub,
        Mul,
        Div,
        Max,
        Min,
        Clamp,
        Abs,
        Exp,
        ConvertToF64,
        Reduce(ReductionKind),
        ArgMax,
        Reshape,
        Transpose,
        Slice,
        Reverse,
        Concatenate,
        Select,
        Pad,
        CumulativeSum,
        CumulativeMax,
        Compare,
        Not,
    }

    /// Inputs of [`UnreducedRow`], each over the mesh axis `x` of size two. Values "with the kind" are unreduced over
    /// `x` with the kind of the row, and the other values are replicated, with equal contributions of both devices.
    #[derive(Clone, Copy, Debug)]
    enum UnreducedInputs {
        /// One `f32` vector with the kind.
        Vector,

        /// Two `f32` vectors with the kind.
        Vectors,

        /// Three `f32` vectors with the kind.
        ThreeVectors,

        /// An `f32` vector and an `f32` scalar, both with the kind.
        VectorAndScalar,

        /// An `f32` vector and an `f64` vector, both with the kind.
        VectorAndF64Vector,

        /// An `f32` vector with the kind and an `f32` vector that is reduced over `x`.
        VectorAndReduced,

        /// An `f32` vector with the kind and a replicated `f32` vector.
        VectorAndReplicated,

        /// A replicated Boolean vector and two `f32` vectors with the kind.
        ConditionAndVectors,

        /// A Boolean vector with the kind.
        BooleanVector,
    }

    impl UnreducedInputs {
        /// Returns these inputs, unreduced with `kind`.
        fn inputs(self, kind: UnreducedKind) -> Vec<UnreducedInput> {
            let vector = || {
                UnreducedInput::new(DataType::F32, &[4], Some(kind), [&[1f32, 5.0, -0.0, 0.5], &[3f32, -1.0, 4.0, 0.0]])
            };
            let other = || {
                UnreducedInput::new(
                    DataType::F32,
                    &[4],
                    Some(kind),
                    [&[2f32, -3.0, 0.0, 7.0], &[0.5f32, 6.0, -2.0, 1.0]],
                )
            };
            let replicated = [2f32, 4.0, -1.0, 0.5];
            match self {
                Self::Vector => vec![vector()],
                Self::Vectors => vec![vector(), other()],
                Self::ThreeVectors => vec![
                    vector(),
                    other(),
                    UnreducedInput::new(
                        DataType::F32,
                        &[4],
                        Some(kind),
                        [&[4f32, 0.0, 2.0, -1.0], &[1f32, 2.0, 3.0, 4.0]],
                    ),
                ],
                Self::VectorAndScalar => {
                    vec![vector(), UnreducedInput::new(DataType::F32, &[], Some(kind), [&[1.5f32], &[-2f32]])]
                }
                Self::VectorAndF64Vector => vec![
                    vector(),
                    UnreducedInput::new(
                        DataType::F64,
                        &[4],
                        Some(kind),
                        [&[2f64, -3.0, 0.0, 7.0], &[0.5f64, 6.0, -2.0, 1.0]],
                    ),
                ],
                Self::VectorAndReduced => {
                    vec![vector(), UnreducedInput::new(DataType::F32, &[4], None, [&replicated, &replicated]).reduced()]
                }
                Self::VectorAndReplicated => {
                    vec![vector(), UnreducedInput::new(DataType::F32, &[4], None, [&replicated, &replicated])]
                }
                Self::ConditionAndVectors => vec![
                    UnreducedInput::new(DataType::Boolean, &[4], None, [&[true, false, false, true]; 2]),
                    vector(),
                    other(),
                ],
                Self::BooleanVector => vec![UnreducedInput::new(
                    DataType::Boolean,
                    &[4],
                    Some(kind),
                    [&[true, false, true, false], &[false, false, true, true]],
                )],
            }
        }
    }

    /// Row of the tests of the lowering of operations over unreduced values.
    #[derive(Clone, Copy, Debug)]
    struct UnreducedRow(UnreducedOperation, UnreducedInputs);

    impl UnreducedApplication for UnreducedRow {
        fn apply<V: ArrayOperations>(&self, inputs: &[V]) -> Result<V, ProgramError> {
            match self.0 {
                UnreducedOperation::Neg => ryft_core::Neg::neg(&inputs[0]),
                UnreducedOperation::Add => ryft_core::Add::add(&inputs[0], &inputs[1]),
                UnreducedOperation::Sub => ryft_core::Sub::sub(&inputs[0], &inputs[1]),
                UnreducedOperation::Mul => ryft_core::Mul::mul(&inputs[0], &inputs[1]),
                UnreducedOperation::Div => ryft_core::Div::div(&inputs[0], &inputs[1]),
                UnreducedOperation::Max => inputs[0].maximum(&inputs[1]),
                UnreducedOperation::Min => inputs[0].minimum(&inputs[1]),
                UnreducedOperation::Clamp => inputs[0].clamp(&inputs[1], &inputs[2]),
                UnreducedOperation::Abs => inputs[0].abs(),
                UnreducedOperation::Exp => inputs[0].exp(),
                UnreducedOperation::ConvertToF64 => inputs[0].convert_element_type(DataType::F64),
                UnreducedOperation::Reduce(kind) => inputs[0].reduce(&[0], kind),
                UnreducedOperation::ArgMax => inputs[0].argmax(0),
                UnreducedOperation::Reshape => inputs[0].reshape([2, 2]),
                UnreducedOperation::Transpose => inputs[0].reshape([2, 2])?.transpose(vec![1, 0]),
                UnreducedOperation::Slice => inputs[0].slice(&[1], &[3], &[1]),
                UnreducedOperation::Reverse => inputs[0].reverse([0]),
                UnreducedOperation::Concatenate => <V as Concatenate>::concatenate([&inputs[0], &inputs[1]], 0),
                UnreducedOperation::Select => inputs[0].select(&inputs[1], &inputs[2]),
                UnreducedOperation::Pad => inputs[0].pad(&inputs[1], &[1], &[2], &[0]),
                UnreducedOperation::CumulativeSum => inputs[0].cumulative_sum(0),
                UnreducedOperation::CumulativeMax => inputs[0].cumulative_max(0),
                UnreducedOperation::Compare => inputs[0].compare(&inputs[1], ComparisonDirection::LessThan),
                UnreducedOperation::Not => inputs[0].not(),
            }
        }
    }

    #[test]
    fn test_operation_values_satisfy_the_core_capability_bundles() {
        // Each bundle is satisfied exactly when every one of its member capabilities is, so instantiating these
        // functions is a compile-time assertion that the XLA value families expose the complete value-level surface
        // of the operation families they pair with.
        fn requires_array_operations<V: ArrayOperations>() {}
        fn requires_array_ir_operations<V: ArrayIrOperations>() {}
        fn requires_dimension_operations<V: DimensionOperations>() {}

        requires_array_operations::<Array>();
        requires_array_operations::<ArrayTracer>();
        requires_array_operations::<crate::Value>();
        requires_array_ir_operations::<crate::Value>();
        requires_dimension_operations::<crate::Dimension>();
        requires_array_operations::<Tracer>();
        requires_array_ir_operations::<Tracer>();
        requires_array_ir_operations::<CoreTracer<TracingContext<Constant, Operation>>>();
    }

    #[test]
    fn test_operation_from_payload() {
        // Array payloads are reached through the projected array member in both directions, including tags, while
        // native payloads construct their own variants.
        let add = ErasedOperation::new(AddOperation::<ArrayType>::new());
        let add = Operation::<Constant>::from_payload(add).unwrap();
        assert!(matches!(add, Operation::Array(ArrayOperation::Add(_))));
        assert!(add.projected_payload::<AddOperation<ArrayType>>().is_some());
        let reference = ErasedOperation::new(ReferenceNewOperation::<ArrayType, Type>::new());
        let reference = Operation::<Constant>::from_payload(reference).unwrap();
        assert!(matches!(reference, Operation::ReferenceNew(_)));
        assert!(reference.projected_payload::<ReferenceNewOperation<ArrayType, Type>>().is_some());
        assert!(reference.projected_payload::<AddOperation<ArrayType>>().is_none());
        let tag = ErasedOperation::new(TagOperation::<ArrayType>::new("residual"));
        let tag = Operation::<Constant>::from_payload(tag).unwrap();
        assert_eq!(TagOperation::<Type>::key_of(&tag), Some("residual"));
    }

    #[test]
    fn test_operation_partial_evaluation_dimension_assertion_proofs() {
        // A predicate that a shared dimension identity proves folds to a constant, so asserting it stages nothing,
        // while a predicate that the identity disproves still stages its ordered assertion. Partial evaluation folds a
        // staged proved assertion away together with its effect.
        let dimension_type = DimensionType::new("extent", DimensionBounds::unbounded());
        let context = TracingContext::<Constant, Operation>::new();
        let dimension = context.input(dimension_type.clone().into());
        let dimension = ValueProjection::<DimensionType>::into_projected(dimension).unwrap();
        let predicate = dimension.equal(&dimension).unwrap();
        assert!(matches!(context.resolve(&predicate), ValueResolution::Constant(Constant::Boolean(true))));
        predicate.assert("identity must agree", &[]).unwrap();
        let predicate = dimension.not_equal(&dimension).unwrap();
        predicate.assert("identity must differ", &[]).unwrap();
        assert!(matches!(
            context.builder().borrow().instructions(),
            [instruction] if matches!(
                instruction.operation(),
                Operation::Assert(operation) if operation.message() == "identity must differ",
            ),
        ));

        let context = TracingContext::<Constant, Operation>::new();
        let mut builder = CoreProgramBuilder::<Constant, Operation>::new();
        let dimension = builder.add_input(dimension_type.clone().into());
        let predicate = builder
            .add_instruction(
                CompareOperation::<Type>::new(ComparisonDirection::Equal),
                vec![],
                vec![dimension, dimension],
                None,
            )
            .unwrap()[0];
        builder
            .add_instruction(AssertOperation::<Type>::new("identity must agree"), vec![], vec![predicate], None)
            .unwrap();
        let program = builder.build::<Vec<Constant>, Vec<Constant>>(vec![], vec![Placeholder], vec![]).unwrap();
        assert_eq!(program.effects().classes(), EffectClasses::single(EffectClass::OrderedAssertion));
        let evaluation = program
            .partially_evaluate_in_context(&context, &[PartialValue::Unknown(dimension_type.into())])
            .unwrap();
        assert_eq!(evaluation.program().effects().classes(), EffectClasses::NONE);
        assert!(evaluation.program().instructions().is_empty());
        assert!(context.builder().borrow().instructions().is_empty());
    }

    #[test]
    fn test_operation_batch_dimension_member() {
        // The first-class dimension member family has no batching rules of its own, so the derived dispatcher binds a
        // checked dimension division once in the parent trace under the replicated dimension policy. The staged
        // division keeps its replicated inputs and its ordered assertion that the divisor is non-zero.
        let dividend_type = DimensionType::new("dividend", DimensionBounds::new(0, Some(9)).unwrap());
        let divisor_type = DimensionType::new("divisor", DimensionBounds::new(0, Some(5)).unwrap());
        let (_, program) = TracingContext::<Constant, Operation>::trace(
            |inputs: Vec<CoreTracer<TracingContext<Constant, Operation>>>| {
                let parent = inputs[0].context();
                let extent = parent.constant(Constant::Dimension(DimensionValue::constant(3).unwrap()));
                let context = BatchingContext::<_, ArrayIrBatchingPolicy>::new(parent.clone(), extent);
                let operation = Operation::from(DimensionOperation::Div(DimensionDivOperation::new(
                    &dividend_type,
                    &divisor_type,
                )?));
                let outputs = operation.batch(
                    &context,
                    &EmptyRegionDriver,
                    &[ArrayIrBatch::replicated(inputs[0].clone()), ArrayIrBatch::replicated(inputs[1].clone())],
                )?;
                assert!(outputs.iter().all(|output| output.batch_axis().is_replicated()));
                Ok::<_, ProgramError>(outputs.into_iter().map(ArrayIrBatch::into_value).collect::<Vec<_>>())
            },
            vec![Type::Dimension(dividend_type.clone()), Type::Dimension(divisor_type.clone())],
        )
        .unwrap();
        assert_eq!(
            program.to_string(),
            indoc! {"
                lambda %0:dimension<dividend ∈ [0, 9)>, %1:dimension<divisor ∈ [0, 5)> .
                let %2:dimension<3> = const 3
                    %3:dimension<dividend / divisor ∈ [0, 9)> = dimension_div [requires_runtime_assertion=true] %0 %1
                in (%3)"},
        );
        assert_eq!(program.effects().classes(), EffectClasses::single(EffectClass::OrderedAssertion));
    }

    #[test]
    fn test_operation_discharge_references() {
        // The backend operation family participates in reference discharge through its generated `discharge`
        // dispatcher, so a flat backend program rewrites into explicit immutable state with its external root
        // entering at its own boundary position and publishing its final state as one hidden output.
        let scalar_type = ArrayType::scalar(DataType::F32);
        let mut builder = CoreProgramBuilder::<Constant, Operation>::new();
        let external = builder.add_input(Type::Reference(ReferenceType::new(scalar_type.clone())));
        let initial = builder.add_input(Type::Array(scalar_type.clone()));
        let update = builder.add_input(Type::Array(scalar_type));
        let root = builder
            .add_instruction(Operation::ReferenceNew(ReferenceNewOperation::new()), Vec::new(), vec![initial], None)
            .unwrap()[0];
        builder
            .add_instruction(
                Operation::ReferenceAddUpdate(ReferenceAddUpdateOperation::new()),
                Vec::new(),
                vec![root, update],
                None,
            )
            .unwrap();
        let local = builder
            .add_instruction(Operation::ReferenceFreeze(ReferenceFreezeOperation::new()), Vec::new(), vec![root], None)
            .unwrap()[0];
        let previous = builder
            .add_instruction(
                Operation::ReferenceSwap(ReferenceSwapOperation::new()),
                Vec::new(),
                vec![external, local],
                None,
            )
            .unwrap()[0];
        let source: FlatProgram<Session> =
            builder.build(vec![previous], vec![Placeholder; 3], vec![Placeholder]).unwrap();

        let discharged = source.discharge_references(0).unwrap();

        // The one external root is written, so it enters as state at its own boundary position and publishes its
        // final state as the single hidden output after the public prefix, while the local root's allocation,
        // accumulation, and consumption become ordinary array SSA.
        assert_eq!(discharged.output_count(), 1);
        assert_eq!(
            discharged.external_reference_bindings(),
            &[ExternalReferenceBinding::new(ReferenceSource::Input { index: 0 }, Some(1))],
        );
        assert_eq!(
            discharged.program().to_string(),
            indoc! {"
                lambda %0:f32[], %1:f32[], %2:f32[] .
                let %3:f32[] = add %1 %2
                in (%0, %3)"},
        );
    }

    #[test]
    fn test_operation_discharge_references_scan_reference_captures() {
        let reference_type = ReferenceType::new(vector_type());
        let mut body_builder = CoreProgramBuilder::<Constant, Operation>::new();
        body_builder.add_input(ArrayType::scalar(DataType::I64).into());
        let body_carry = body_builder.add_input(vector_type().into());
        let reference =
            body_builder.add_constant(Constant::Captured(CaptureReference::new(0, reference_type.clone().into())));
        let value = body_builder
            .add_instruction(ReferenceReadOperation::new(), Vec::new(), vec![reference], None)
            .unwrap()[0];
        let body = body_builder
            .build::<Vec<Constant>, Vec<Constant>>(vec![body_carry, value], vec![Placeholder; 2], vec![Placeholder; 2])
            .unwrap();

        let mut builder = CoreProgramBuilder::<Constant, Operation>::new();
        let body = builder.import_region(body.entry_region_ref());
        builder.add_input(reference_type.into());
        let carry = builder.add_input(vector_type().into());
        let operation = ScanOperation::new(1, 3).with_reverse(true).with_unroll(3).unwrap();
        let outputs =
            builder.add_instruction(Operation::Scan(operation), vec![body], vec![carry], None).unwrap().to_vec();
        let program = builder
            .build::<Vec<Constant>, Vec<Constant>>(outputs, vec![Placeholder; 2], vec![Placeholder; 2])
            .unwrap();

        let targets = program.reference_discharge_targets(1).unwrap();
        assert_eq!(targets, vec![ReferenceDischargeTarget::External(ReferenceSource::Capture { index: 0 })]);

        // The partial discharge entry point that handles captures resolves the body's capture constant even when its
        // allocation is preserved. The scan retains its reference access and gains a carry of reference type that binds
        // the rebuilt body's capture without turning it into state.
        let preserved = program.clone().partially_discharge_references_in_capture_lifted_program(1, &[], &[]).unwrap();
        assert!(preserved.external_reference_bindings().is_empty());
        assert!(preserved.program().entry_region_ref().contains_references_in_closure());
        let Operation::Scan(scan) = preserved.program().entry_region_ref().instructions()[0].operation() else {
            panic!("expected a partially discharged scan operation");
        };
        assert_eq!(scan.carry_count(), 2);

        // Selecting the captured allocation through the partial entry point agrees exactly with full discharge that
        // handles captures. Threading its state widens the carry list while preserving the scan's direction and unroll
        // factor.
        let selected = ReferenceDischargeResult::try_from(
            program
                .clone()
                .partially_discharge_references_in_capture_lifted_program(1, targets.as_slice(), &[])
                .unwrap(),
        )
        .unwrap();
        let discharged = program.discharge_references_in_capture_lifted_program(1).unwrap();
        assert_eq!(selected.program().to_string(), discharged.program().to_string());
        assert_eq!(selected.external_reference_bindings(), discharged.external_reference_bindings());
        assert_eq!(discharged.output_count(), 2);
        assert_eq!(discharged.external_reference_bindings().len(), 1);
        assert_eq!(discharged.external_reference_bindings()[0].source(), ReferenceSource::Capture { index: 0 });
        assert!(!discharged.external_reference_bindings()[0].is_mutated());
        let Operation::Scan(scan) = discharged.program().entry_region_ref().instructions()[0].operation() else {
            panic!("expected a discharged scan operation");
        };
        assert_eq!(scan.carry_count(), 2);
        assert_eq!(scan.unroll(), 3);
        assert!(scan.reverse());
    }

    #[test]
    fn test_operation_validate_data_derived_dimension_use() {
        // An operation whose lowering keeps padding unobservable passes, and one that does not is rejected with an
        // error that names it and the reason. Every reference operation shares one collapsed match arm, so one
        // representative pins that arm.
        assert_eq!(Operation::from(AddOperation::<ArrayType>::new()).validate_data_derived_dimension_use(), Ok(()));
        assert_eq!(
            Operation::ReferenceNew(ReferenceNewOperation::new()).validate_data_derived_dimension_use(),
            Err(Error::from(ProgramError::UnsupportedOperation {
                message: format!(
                    "operation `{REFERENCE_NEW_OPERATION_NAME}` cannot consume data-derived dimensions during XLA \
                     lowering because references must be discharged before bounded dynamic XLA validation",
                ),
            })),
        );

        for kind in [
            ReductionKind::Sum,
            ReductionKind::Product,
            ReductionKind::LogSumExp,
            ReductionKind::Max,
            ReductionKind::Min,
            ReductionKind::Any,
            ReductionKind::All,
        ] {
            let reduction = Operation::from(ReduceOperation::new(vec![0], kind));
            assert_eq!(reduction.validate_data_derived_dimension_use(), Ok(()), "{kind:?}");
        }
        assert_eq!(
            Operation::from(ReduceOperation::new(vec![0], ReductionKind::Mean)).validate_data_derived_dimension_use(),
            Err(Error::from(ProgramError::UnsupportedOperation {
                message: format!(
                    "operation `{REDUCE_OPERATION_NAME}` cannot consume data-derived dimensions during XLA lowering \
                     because mean over a dynamically sized reduction axis is not supported by the XLA lowering",
                ),
            })),
        );
        for operation in [
            Operation::from(ArgMaxOperation::new(0, DataType::I32)),
            Operation::from(ArgMinOperation::new(0, DataType::I32)),
        ] {
            assert_eq!(operation.validate_data_derived_dimension_use(), Ok(()));
        }
        let scatter_dimensions = ScatterDimensionNumbers::new(Vec::new(), vec![0], vec![0]);
        for (kind, combiner) in [
            (ScatterReductionKind::Overwrite, "overwrite"),
            (ScatterReductionKind::Add, "add"),
            (ScatterReductionKind::Mul, "multiply"),
            (ScatterReductionKind::Min, "minimum"),
            (ScatterReductionKind::Max, "maximum"),
        ] {
            let scatter = Operation::from(ScatterOperation::new(scatter_dimensions.clone(), kind));
            assert_eq!(
                scatter.validate_data_derived_dimension_use(),
                Err(Error::from(ProgramError::UnsupportedOperation {
                    message: format!(
                        "operation `{SCATTER_OPERATION_NAME}` cannot consume data-derived dimensions during XLA \
                         lowering because {combiner}-scatter padding semantics have not been verified for data-derived \
                         dimensions",
                    ),
                })),
            );
        }

        // Unique in-bounds point updates that add are the runtime-sized slice pullback, which XLA masks. Dropping any
        // one of these guards falls back to the add rejection.
        let add_rejection = Err(Error::from(ProgramError::UnsupportedOperation {
            message: format!(
                "operation `{SCATTER_OPERATION_NAME}` cannot consume data-derived dimensions during XLA lowering \
                 because add-scatter padding semantics have not been verified for data-derived dimensions",
            ),
        }));
        let point_updates = ScatterOperation::new(scatter_dimensions.clone(), ScatterReductionKind::Add)
            .with_mode(ScatterMode::PromiseInBounds)
            .with_unique_indices(true);
        assert_eq!(Operation::from(point_updates.clone()).validate_data_derived_dimension_use(), Ok(()));
        assert_eq!(
            Operation::from(point_updates.clone().with_unique_indices(false)).validate_data_derived_dimension_use(),
            add_rejection,
        );
        let window_updates = ScatterOperation::new(
            ScatterDimensionNumbers::new(vec![0], Vec::new(), vec![0]),
            ScatterReductionKind::Add,
        )
        .with_mode(ScatterMode::PromiseInBounds)
        .with_unique_indices(true);
        assert_eq!(Operation::from(window_updates).validate_data_derived_dimension_use(), add_rejection);

        assert_eq!(
            Operation::from(SortOperation::new(0, SortDirection::Ascending)).validate_data_derived_dimension_use(),
            Ok(()),
        );
        assert_eq!(
            Operation::from(DotOperation::new(DotDimensionNumbers::inner_product()))
                .validate_data_derived_dimension_use(),
            Ok(()),
        );
        assert_eq!(
            Operation::from(RaggedDotOperation::new(RaggedDotDimensionNumbers::matmul()))
                .validate_data_derived_dimension_use(),
            Err(Error::from(ProgramError::UnsupportedOperation {
                message: format!(
                    "operation `{RAGGED_DOT_OPERATION_NAME}` cannot consume data-derived dimensions during XLA \
                     lowering because group-size metadata may describe positions in bounded physical padding",
                ),
            })),
        );
        assert_eq!(
            Operation::from(ScaledDotOperation::new(
                DotDimensionNumbers::new(vec![1], vec![1], Vec::new(), Vec::new()),
                DataType::F32,
                true,
                true,
            ))
            .validate_data_derived_dimension_use(),
            Ok(()),
        );
        assert_eq!(
            Operation::from(TriangularSolveOperation::new(TriangularSolveOptions::new(TriangleKind::Lower)))
                .validate_data_derived_dimension_use(),
            Ok(()),
        );
        assert_eq!(Operation::from(CholeskyOperation).validate_data_derived_dimension_use(), Ok(()));
        assert_eq!(
            Operation::from(QrOperation::new(FactorKind::Reduced)).validate_data_derived_dimension_use(),
            Ok(()),
        );
        assert_eq!(
            Operation::from(HermitianEigendecompositionOperation::new(true)).validate_data_derived_dimension_use(),
            Ok(()),
        );
        assert_eq!(
            Operation::from(SingularValueDecompositionOperation::new(None)).validate_data_derived_dimension_use(),
            Ok(()),
        );
        assert_eq!(
            Operation::Array(ArrayOperation::RngBitGenerator(RngBitGeneratorOperation::new(
                RandomAlgorithm::ThreeFry,
                ArrayType::new_static(DataType::U32, [2]),
            )))
            .validate_data_derived_dimension_use(),
            Err(Error::from(ProgramError::UnsupportedOperation {
                message: format!(
                    "operation `{RNG_BIT_GENERATOR_OPERATION_NAME}` cannot consume data-derived dimensions during XLA \
                     lowering because random generation advances state according to physical rather than logical \
                     element count",
                ),
            })),
        );
        assert_eq!(
            Operation::from(DropoutOperation::new(0.5, Vec::<usize>::new())).validate_data_derived_dimension_use(),
            Err(Error::from(ProgramError::UnsupportedOperation {
                message: format!(
                    "operation `{DROPOUT_OPERATION_NAME}` cannot consume data-derived dimensions during XLA lowering \
                     because dropout masks are drawn according to physical rather than logical extents",
                ),
            })),
        );
        assert_eq!(
            Operation::from(PrintOperation::<ArrayType>::new("value")).validate_data_derived_dimension_use(),
            Err(Error::from(ProgramError::UnsupportedOperation {
                message: format!(
                    "operation `{PRINT_OPERATION_NAME}` cannot consume data-derived dimensions during XLA lowering \
                     because print exposes the physical representation of its input",
                ),
            })),
        );
        let cast_type = ArrayType::new_static(DataType::F32, [2]);
        assert_eq!(
            Operation::from(CastOperation::<ArrayType>::unchecked(cast_type.clone(), vec![cast_type]).unwrap())
                .validate_data_derived_dimension_use(),
            Ok(()),
        );

        // The prefix scans own their own arm rather than sharing the collapsed shape-preserving one, because their
        // admission rests on type inference keeping the scanned axis static.
        for kind in [
            CumulativeKind::Sum,
            CumulativeKind::Product,
            CumulativeKind::Max,
            CumulativeKind::Min,
            CumulativeKind::LogSumExp,
        ] {
            assert_eq!(
                Operation::from(CumulativeOperation::new(0, kind)).validate_data_derived_dimension_use(),
                Ok(()),
                "{kind:?}",
            );
        }
    }

    #[test]
    fn test_operation_validate_data_derived_dimension_use_admitted_operations_hide_padding() {
        // Every output of the fixture is produced by operations that the validation passes. The compiled program
        // pads each bounded dynamic value to its bound, so an output that equals the eager one byte for byte shows
        // that the padding is unobservable.
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap().with_device_mesh(mesh.clone());
        let size_type = replicated_scalar_type(&mesh, DataType::I64);
        let extent = DimensionVariable::new("extent", DimensionBounds::new(1, Some(5)).unwrap());
        let program = data_derived_padding_fixture(size_type.clone(), extent);

        let lowered = session.lower_program(&program, 0, &CompilationOptions::new(mesh.clone())).unwrap();
        let compiled = session.compile_program(&lowered).unwrap();
        let execute = |size: i64| execute_like_eager(&session, client, &program, &compiled, &size_type, &mesh, size);

        let small = execute(2);
        assert_eq!(small[0].shape(), StaticShape::new(vec![2]));
        assert_eq!(read_first_shard::<f32>(client, &small[0]), vec![-1.0, 0.0]);
        assert_eq!(read_first_shard::<f32>(client, &small[1]), vec![1.0, 0.0]);
        assert_eq!(read_first_shard::<u64>(client, &small[2]), vec![1, 0]);
        assert_eq!(read_first_shard::<u64>(client, &small[3]), vec![1, 0]);
        assert_eq!(read_first_shard::<f32>(client, &small[4]), vec![1.0]);
        assert_eq!(read_first_shard::<f32>(client, &small[5]), vec![1.0]);
        assert_eq!(read_first_shard::<f32>(client, &small[6]), vec![-1.0]);
        assert_eq!(read_booleans(client, &small[7]), vec![true]);
        assert_eq!(read_booleans(client, &small[8]), vec![true]);
        assert_eq!(read_first_shard::<f32>(client, &small[9]), vec![1.0]);
        assert_eq!(read_first_shard::<f32>(client, &small[12]), vec![2.0]);
        assert_eq!(read_first_shard::<i32>(client, &small[13]), vec![1]);
        assert_eq!(read_first_shard::<i32>(client, &small[14]), vec![1]);
        assert_eq!(read_first_shard::<i32>(client, &small[15]), vec![3, 3]);
        assert_eq!(read_first_shard::<i32>(client, &small[16]), vec![1, 1, 1, 1]);

        // Row `i` of the `i + j` matrix reduces to `i + ln(1 + e + e² + e³)`, so exactly the live rows appear and a
        // physical suffix row would show up as an extra element. The tolerance is here because the expansion runs
        // `exp` and `log`, not because the masking is approximate, and the byte comparison against the reference
        // kernel inside `execute` is exact.
        assert_eq!(small[10].shape(), StaticShape::new(vec![2]));
        let log_sum_exp = read_first_shard::<f32>(client, &small[10]);
        assert!((log_sum_exp[0] - 3.440_189_7).abs() < 1e-4, "{log_sum_exp:?}");
        assert!((log_sum_exp[1] - 4.440_19).abs() < 1e-4, "{log_sum_exp:?}");

        // The prefix scan runs along the static axis, so row `i` accumulates `[i, 2i + 1, 3i + 3, 4i + 6]` while the
        // data-derived extent rides through on the rows it never mixes.
        assert_eq!(small[11].shape(), StaticShape::new(vec![2, 4]));
        assert_eq!(read_first_shard::<f32>(client, &small[11]), vec![0.0, 1.0, 3.0, 6.0, 1.0, 3.0, 6.0, 10.0]);

        // With a single live position, every physical suffix position of the data-derived axis is padding, which index
        // reductions must still never select.
        let single = execute(1);
        assert_eq!(read_first_shard::<i32>(client, &single[13]), vec![0]);
        assert_eq!(read_first_shard::<i32>(client, &single[14]), vec![0]);
        assert_eq!(read_first_shard::<i32>(client, &single[15]), vec![3]);
        assert_eq!(read_first_shard::<i32>(client, &single[16]), vec![0, 0, 0, 0]);

        let at_bound = execute(4);
        assert_eq!(at_bound[0].shape(), StaticShape::new(vec![4]));
        assert_eq!(read_first_shard::<f32>(client, &at_bound[0]), vec![-3.0, -2.0, -1.0, 0.0]);
        assert_eq!(read_first_shard::<f32>(client, &at_bound[1]), vec![3.0, 2.0, 1.0, 0.0]);
        assert_eq!(read_first_shard::<u64>(client, &at_bound[2]), vec![3, 2, 1, 0]);
        assert_eq!(read_first_shard::<u64>(client, &at_bound[3]), vec![3, 2, 1, 0]);
        assert_eq!(read_first_shard::<f32>(client, &at_bound[4]), vec![6.0]);
        assert_eq!(read_first_shard::<f32>(client, &at_bound[5]), vec![3.0]);
        assert_eq!(read_first_shard::<f32>(client, &at_bound[6]), vec![-3.0]);
        assert_eq!(read_booleans(client, &at_bound[7]), vec![true]);
        assert_eq!(read_booleans(client, &at_bound[8]), vec![true]);
        assert_eq!(read_first_shard::<f32>(client, &at_bound[9]), vec![14.0]);
        assert_eq!(read_first_shard::<f32>(client, &at_bound[12]), vec![24.0]);
        assert_eq!(read_first_shard::<i32>(client, &at_bound[13]), vec![3]);
        assert_eq!(read_first_shard::<i32>(client, &at_bound[14]), vec![3]);
        assert_eq!(read_first_shard::<i32>(client, &at_bound[15]), vec![3, 3, 3, 3]);
        assert_eq!(read_first_shard::<i32>(client, &at_bound[16]), vec![3, 3, 3, 3]);

        // At the bound the reduction and the scan grow by exactly the two extra live rows, which is what rules out a
        // padded row silently participating at the smaller size.
        assert_eq!(at_bound[10].shape(), StaticShape::new(vec![4]));
        let log_sum_exp = read_first_shard::<f32>(client, &at_bound[10]);
        assert!((log_sum_exp[0] - 3.440_189_7).abs() < 1e-4, "{log_sum_exp:?}");
        assert!((log_sum_exp[1] - 4.440_19).abs() < 1e-4, "{log_sum_exp:?}");
        assert!((log_sum_exp[2] - 5.440_19).abs() < 1e-4, "{log_sum_exp:?}");
        assert!((log_sum_exp[3] - 6.440_19).abs() < 1e-4, "{log_sum_exp:?}");
        assert_eq!(at_bound[11].shape(), StaticShape::new(vec![4, 4]));
        assert_eq!(
            read_first_shard::<f32>(client, &at_bound[11]),
            vec![0.0, 1.0, 3.0, 6.0, 1.0, 3.0, 6.0, 10.0, 2.0, 5.0, 9.0, 14.0, 3.0, 7.0, 12.0, 18.0],
        );
    }

    #[test]
    fn test_operation_validate_data_derived_dimension_use_admitted_scaled_dot_and_attention_hide_padding() {
        let client = cpu_client(1);
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap().with_device_mesh(mesh.clone());
        let size_type = replicated_scalar_type(&mesh, DataType::I64);
        let extent = DimensionVariable::new("extent", DimensionBounds::new(1, Some(5)).unwrap());
        let program = data_derived_scaled_dot_attention_fixture(
            size_type.clone(),
            extent,
            DataType::F32,
            DataType::F32,
            AttentionImplementation::Automatic,
        );
        let lowered = session.lower_program(&program, 0, &CompilationOptions::new(mesh.clone())).unwrap();
        assert_eq!(lowered.stable_hlo().matches("stablehlo.composite \"xla.scaled_dot\"").count(), 1);
        assert_eq!(lowered.stable_hlo().matches("__cudnn$fmha").count(), 0);
        let compiled = session.compile_program(&lowered).unwrap();
        let execute = |size: i64| execute_like_eager(&session, client, &program, &compiled, &size_type, &mesh, size);

        let small = execute(2);
        assert_eq!(small[0].shape(), StaticShape::new(vec![2, 1]));
        assert_eq!(read_first_shard::<f32>(client, &small[0]), vec![16.0; 2]);
        assert_eq!(small[1].shape(), StaticShape::new(vec![2, 2, 1, 8]));
        assert_eq!(read_bf16s(client, &small[1]), vec![0.0; 32]);
        assert_eq!(read_bf16s(client, &small[2]), vec![0.0; 32]);
        assert_eq!(read_bf16s(client, &small[3]), vec![0.0; 32]);
        assert_eq!(
            read_bf16s(client, &small[4]),
            [1.0, 0.0].into_iter().cycle().take(4).flat_map(|value| [value; 8]).collect::<Vec<_>>(),
        );

        let at_bound = execute(4);
        assert_eq!(at_bound[0].shape(), StaticShape::new(vec![4, 1]));
        assert_eq!(read_first_shard::<f32>(client, &at_bound[0]), vec![16.0; 4]);
        assert_eq!(at_bound[1].shape(), StaticShape::new(vec![4, 4, 1, 8]));
        assert_eq!(
            read_bf16s(client, &at_bound[1]),
            [1.0, 1.0, 1.0, 0.0].into_iter().cycle().take(16).flat_map(|value| [value; 8]).collect::<Vec<_>>(),
        );
        assert_eq!(read_bf16s(client, &at_bound[2]), vec![0.0; 128]);
        // Three visible keys have equal scores and values 0, 1, 2. Each query contributes `dS[j] = (1 / 3) * 8 * (j -
        // 1)`, so summing three visible queries gives `dK[j] = 8 * (j - 1)` and `dV[j] = 3 * (1 / 3) = 1`. The rounded
        // `BF16` residual must not rescale these probabilities.
        assert_eq!(
            read_bf16s(client, &at_bound[3]),
            [-8.0, 0.0, 8.0, 0.0].into_iter().cycle().take(16).flat_map(|value| [value; 8]).collect::<Vec<_>>(),
        );
        assert_eq!(
            read_bf16s(client, &at_bound[4]),
            [1.0, 1.0, 1.0, 0.0].into_iter().cycle().take(16).flat_map(|value| [value; 8]).collect::<Vec<_>>(),
        );
    }

    #[test]
    fn test_operation_validate_data_derived_dimension_use_rejects_eager_fused_attention() {
        // Eager execution replays the attention calls of the bounded dynamic program at the exact types of their
        // inputs, so a program that explicitly requests the fused kernels reports that it cannot use them instead of
        // silently computing the portable result.
        let client = cpu_client(1);
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap().with_device_mesh(mesh.clone());
        let size_type = replicated_scalar_type(&mesh, DataType::I64);
        let extent = DimensionVariable::new("extent", DimensionBounds::new(1, Some(5)).unwrap());
        let fused = data_derived_scaled_dot_attention_fixture(
            size_type.clone(),
            extent,
            DataType::F32,
            DataType::F32,
            AttentionImplementation::Fused,
        );
        let input = Array::from_host_buffer(&session, size_type, mesh, None, 2i64.to_ne_bytes().as_slice()).unwrap();
        let error = fused.interpret_in_context(&session, vec![crate::Value::Array(input)]).unwrap_err();
        assert!(matches!(
            error,
            ProgramError::UnsupportedOperation { message }
                if message == "cannot lower `ryft.dot_product_attention`: the fused attention implementation is \
                    unavailable because the target platform is not CUDA",
        ));
    }

    #[cfg(feature = "cuda-13")]
    #[test]
    fn test_operation_validate_data_derived_dimension_use_admitted_operations_hide_padding_on_cuda() {
        let client = Platform::Cuda
            .client(Some(ClientOptions::GPU(GpuClientOptions {
                platform: Some(GpuPlatform::CUDA),
                allocator: GpuMemoryAllocator::CudaAsync { memory_fraction_to_preallocate: None },
                ..Default::default()
            })))
            .unwrap();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap().with_device_mesh(mesh.clone());
        let size_type = replicated_scalar_type(&mesh, DataType::I64);
        let extent = DimensionVariable::new("extent", DimensionBounds::new(1, Some(5)).unwrap());
        let program = data_derived_padding_fixture(size_type.clone(), extent);
        let lowered = session.lower_program(&program, 0, &CompilationOptions::new(mesh.clone())).unwrap();
        let compiled = session.compile_program(&lowered).unwrap();
        let execute = |size: i64| {
            let input =
                Array::from_host_buffer(&session, size_type.clone(), mesh.clone(), None, size.to_ne_bytes().as_slice())
                    .unwrap();
            session.execute_using_arrays(&compiled, vec![input]).unwrap()
        };

        let small = execute(2);
        assert_eq!(read_first_shard::<f32>(client, &small[0]), vec![-1.0, 0.0]);
        assert_eq!(read_first_shard::<f32>(client, &small[1]), vec![1.0, 0.0]);
        assert_eq!(read_first_shard::<u64>(client, &small[2]), vec![1, 0]);
        assert_eq!(read_first_shard::<u64>(client, &small[3]), vec![1, 0]);
        assert_eq!(read_first_shard::<f32>(client, &small[4]), vec![1.0]);
        assert_eq!(read_first_shard::<f32>(client, &small[5]), vec![1.0]);
        assert_eq!(read_first_shard::<f32>(client, &small[6]), vec![-1.0]);
        assert_eq!(read_booleans(client, &small[7]), vec![true]);
        assert_eq!(read_booleans(client, &small[8]), vec![true]);
        assert_eq!(read_first_shard::<f32>(client, &small[9]), vec![1.0]);
        assert_eq!(read_first_shard::<f32>(client, &small[12]), vec![2.0]);
        assert_eq!(read_first_shard::<i32>(client, &small[13]), vec![1]);
        assert_eq!(read_first_shard::<i32>(client, &small[14]), vec![1]);
        assert_eq!(read_first_shard::<i32>(client, &small[15]), vec![3, 3]);
        assert_eq!(read_first_shard::<i32>(client, &small[16]), vec![1, 1, 1, 1]);

        let at_bound = execute(4);
        assert_eq!(read_first_shard::<f32>(client, &at_bound[0]), vec![-3.0, -2.0, -1.0, 0.0]);
        assert_eq!(read_first_shard::<f32>(client, &at_bound[1]), vec![3.0, 2.0, 1.0, 0.0]);
        assert_eq!(read_first_shard::<u64>(client, &at_bound[2]), vec![3, 2, 1, 0]);
        assert_eq!(read_first_shard::<u64>(client, &at_bound[3]), vec![3, 2, 1, 0]);
        assert_eq!(read_first_shard::<f32>(client, &at_bound[4]), vec![6.0]);
        assert_eq!(read_first_shard::<f32>(client, &at_bound[5]), vec![3.0]);
        assert_eq!(read_first_shard::<f32>(client, &at_bound[6]), vec![-3.0]);
        assert_eq!(read_booleans(client, &at_bound[7]), vec![true]);
        assert_eq!(read_booleans(client, &at_bound[8]), vec![true]);
        assert_eq!(read_first_shard::<f32>(client, &at_bound[9]), vec![14.0]);
        assert_eq!(read_first_shard::<f32>(client, &at_bound[12]), vec![24.0]);
        assert_eq!(read_first_shard::<i32>(client, &at_bound[13]), vec![3]);
        assert_eq!(read_first_shard::<i32>(client, &at_bound[14]), vec![3]);
        assert_eq!(read_first_shard::<i32>(client, &at_bound[15]), vec![3, 3, 3, 3]);
        assert_eq!(read_first_shard::<i32>(client, &at_bound[16]), vec![3, 3, 3, 3]);
    }

    #[cfg(feature = "cuda-13")]
    #[test]
    fn test_operation_validate_data_derived_dimension_use_admitted_fused_attention_hide_padding_on_cuda() {
        let client = Platform::Cuda
            .client(Some(ClientOptions::GPU(GpuClientOptions {
                platform: Some(GpuPlatform::CUDA),
                allocator: GpuMemoryAllocator::CudaAsync { memory_fraction_to_preallocate: None },
                ..Default::default()
            })))
            .unwrap();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap().with_device_mesh(mesh.clone());
        for (scaled_element_type, scaled_scale_type) in [
            (DataType::F4E2M1FN, DataType::F8E4M3FN),
            (DataType::F8E4M3FN, DataType::F8E8M0FNU),
            (DataType::F8E5M2, DataType::F8E8M0FNU),
        ] {
            let scaled_dot_value = match scaled_element_type {
                DataType::F8E4M3FN | DataType::F8E5M2 => 32.0,
                _ => 16.0,
            };
            let size_type = replicated_scalar_type(&mesh, DataType::I64);
            let extent = DimensionVariable::new("extent", DimensionBounds::new(1, Some(5)).unwrap());
            let program = data_derived_scaled_dot_attention_fixture(
                size_type.clone(),
                extent,
                scaled_element_type,
                scaled_scale_type,
                AttentionImplementation::Fused,
            );
            let lowered = session.lower_program(&program, 0, &CompilationOptions::new(mesh.clone())).unwrap();
            // cuDNN accepts the `NVFP4` and `f8e4m3fn` `MXFP8` pairs, which lower to the block-scaled-dot custom call,
            // but not `f8e5m2` on both sides, which keeps the composite.
            let uses_custom_call = scaled_element_type != DataType::F8E5M2;
            assert_eq!(lowered.stable_hlo().contains("stablehlo.custom_call @__op$block_scaled_dot"), uses_custom_call);
            assert_eq!(lowered.stable_hlo().contains("stablehlo.composite \"xla.scaled_dot\""), !uses_custom_call);
            assert!(lowered.stable_hlo().contains("__cudnn$fmhaSoftmax"));
            assert!(lowered.stable_hlo().contains("__cudnn$fmhaSoftmaxBackward"));
            let compiled = session.compile_program(&lowered).unwrap();
            let execute = |size: i64| {
                let input = Array::from_host_buffer(
                    &session,
                    size_type.clone(),
                    mesh.clone(),
                    None,
                    size.to_ne_bytes().as_slice(),
                )
                .unwrap();
                session.execute_using_arrays(&compiled, vec![input]).unwrap()
            };

            let small = execute(2);
            assert_eq!(small[0].shape(), StaticShape::new(vec![2, 1]));
            assert_eq!(read_first_shard::<f32>(client, &small[0]), vec![scaled_dot_value; 2]);
            assert_eq!(small[1].shape(), StaticShape::new(vec![2, 2, 1, 8]));
            assert_eq!(read_bf16s(client, &small[1]), vec![0.0; 32]);
            assert_eq!(read_bf16s(client, &small[2]), vec![0.0; 32]);
            assert_eq!(read_bf16s(client, &small[3]), vec![0.0; 32]);
            assert_eq!(
                read_bf16s(client, &small[4]),
                [1.0, 0.0].into_iter().cycle().take(4).flat_map(|value| [value; 8]).collect::<Vec<_>>(),
            );

            let at_bound = execute(4);
            assert_eq!(at_bound[0].shape(), StaticShape::new(vec![4, 1]));
            assert_eq!(read_first_shard::<f32>(client, &at_bound[0]), vec![scaled_dot_value; 4]);
            assert_eq!(at_bound[1].shape(), StaticShape::new(vec![4, 4, 1, 8]));
            assert_eq!(
                read_bf16s(client, &at_bound[1]),
                [1.0, 1.0, 1.0, 0.0].into_iter().cycle().take(16).flat_map(|value| [value; 8]).collect::<Vec<_>>(),
            );
            assert_eq!(read_bf16s(client, &at_bound[2]), vec![0.0; 128]);
            let actual_query_gradient = read_bf16s(client, &at_bound[3]);
            let expected_query_gradient =
                [-8.0, 0.0, 8.0, 0.0].into_iter().cycle().take(16).flat_map(|value| [value; 8]).collect::<Vec<_>>();
            // cuDNN's fused `BF16` backward-attention kernel is not bit-identical to the unfused reference composition,
            // so compare its gradients with an explicit reduced-precision tolerance.
            actual_query_gradient.iter().zip(&expected_query_gradient).for_each(|(actual, expected)| {
                assert!((actual - expected).abs() <= 0.25, "expected {expected} within 0.25, but found {actual}");
            });
            let actual_value_gradient = read_bf16s(client, &at_bound[4]);
            let expected_value_gradient =
                [1.0, 1.0, 1.0, 0.0].into_iter().cycle().take(16).flat_map(|value| [value; 8]).collect::<Vec<_>>();
            actual_value_gradient.iter().zip(&expected_value_gradient).for_each(|(actual, expected)| {
                assert!((actual - expected).abs() <= 0.25, "expected {expected} within 0.25, but found {actual}");
            });

            let zero = Array::from_host_buffer(&session, size_type, mesh.clone(), None, 0i64.to_ne_bytes().as_slice())
                .unwrap();
            let error = session.execute_using_arrays(&compiled, vec![zero]).unwrap_err();
            assert!(
                error.to_string().contains(
                    "`dimension_from_scalar` failed: input dimension `extent` = 0 is outside its declared bounds [1, 5)"
                ),
                "{error}",
            );
        }
    }

    #[test]
    fn test_operation_base_input_count() {
        // Reference operations count the inputs that precede their dynamic transform indices, `reference_freeze` reads
        // only its reference, and every other operation has no reference inputs.
        let transform = ArrayReferenceTransform::Index { axis: 0, index: ArrayReferenceTransformIndex::Dynamic };
        let read = Operation::<Constant>::ReferenceRead(ReferenceReadOperation::new().with_transforms(vec![transform]));
        assert_eq!(read.base_input_count(), 1);
        assert_eq!(Operation::<Constant>::ReferenceFreeze(ReferenceFreezeOperation::new()).base_input_count(), 1);
        assert_eq!(Operation::<Constant>::from(AddOperation::<ArrayType>::new()).base_input_count(), 0);
    }

    #[test]
    fn test_operation_reference_access_descriptor() {
        let transform = ArrayReferenceTransform::Index { axis: 0, index: ArrayReferenceTransformIndex::Dynamic };
        let operation = Operation::<Constant>::ReferenceRead(
            ReferenceReadOperation::new().with_transforms(vec![transform.clone()]),
        );
        let descriptor = operation.reference_access_descriptor(0).unwrap();
        assert_eq!(descriptor.transforms(), &[transform]);
        assert_eq!(descriptor.bindings(), 1..2);
        assert_eq!(operation.reference_access_descriptor(1), None);
        let root = ReferenceType::new(ArrayType::new_static(DataType::F32, [3, 2])).into();
        let index = ArrayType::scalar(DataType::I64).into();
        assert_eq!(
            operation.infer_output_types(&[root, index], &[]),
            Ok(vec![ArrayType::new_static(DataType::F32, [2]).into()]),
        );

        // The handwritten `reference_freeze` arm accesses its reference without transforms, and operations that read
        // no reference have no descriptor.
        let freeze = Operation::<Constant>::ReferenceFreeze(ReferenceFreezeOperation::new());
        let descriptor = freeze.reference_access_descriptor(0).unwrap();
        assert_eq!(descriptor.transforms(), &[]);
        assert_eq!(descriptor.bindings(), 1..1);
        assert_eq!(freeze.reference_access_descriptor(1), None);
        assert_eq!(Operation::<Constant>::from(AddOperation::<ArrayType>::new()).reference_access_descriptor(0), None);
    }

    #[test]
    fn test_operation_with_reference_access_transforms() {
        // Reference operations replace the transforms of their payload. An operation without transforms accepts only
        // an empty replacement at an input that it accesses as a reference, and rejects every other replacement.
        let transform = ArrayReferenceTransform::Index { axis: 0, index: ArrayReferenceTransformIndex::Dynamic };
        let read = Operation::<Constant>::ReferenceRead(ReferenceReadOperation::new())
            .with_reference_access_transforms(0, vec![transform.clone()])
            .unwrap();
        assert_eq!(read.reference_access_descriptor(0).unwrap().transforms(), std::slice::from_ref(&transform));
        let freeze = Operation::<Constant>::ReferenceFreeze(ReferenceFreezeOperation::new());
        assert!(matches!(freeze.with_reference_access_transforms(0, Vec::new()), Ok(Operation::ReferenceFreeze(_))));
        assert!(matches!(
            freeze.with_reference_access_transforms(0, vec![transform]),
            Err(ProgramError::UnsupportedOperation { message })
                if message == "`reference_freeze` cannot replace the reference transforms at input 0",
        ));
        let add = Operation::<Constant>::from(AddOperation::<ArrayType>::new());
        assert!(matches!(
            add.with_reference_access_transforms(0, Vec::new()),
            Err(ProgramError::UnsupportedOperation { message })
                if message == "`add` cannot replace the reference transforms at input 0",
        ));
    }

    #[test]
    fn test_operation_lower() -> Result<(), Error> {
        // The projected array and dimension members lower with the types of their own universes, and dimensions keep
        // their scalar `i64` representation.
        let context = MlirContext::new();
        let location = context.unknown_location().as_ref();
        let module = context.module(location)?;
        let array_type = ArrayType::scalar(DataType::I64);
        let rows_type = DimensionType::new("rows", DimensionBounds::new(0, Some(9))?);
        let columns_type = DimensionType::new("columns", DimensionBounds::new(0, Some(5))?);
        let tensor_type = array_type.lower(&context, location)?;
        let block = context.block(&[(tensor_type, location); 3]);
        let array = block.argument(0)?.as_ref();
        let rows = block.argument(1)?.as_ref();
        let columns = block.argument(2)?.as_ref();
        let mut lowering_context: LoweringContext =
            LoweringContext::new(ProgramLoweringContext::new(), block.as_ref(), location);
        let negation = Operation::Array(ArrayOperation::Neg(NegOperation::new()));
        let array_types = [Type::Array(array_type)];
        let negated = negation.lower(&mut lowering_context, &[array], &array_types, &array_types)?;
        assert_eq!(negated.len(), 1);
        let addition =
            Operation::Dimension(DimensionOperation::Add(DimensionAddOperation::new(&rows_type, &columns_type)?));
        let dimension_types = [Type::Dimension(rows_type), Type::Dimension(columns_type)];
        let sum_types = addition.infer_output_types(&dimension_types, &[])?;
        let sum = addition.lower(&mut lowering_context, &[rows, columns], &dimension_types, &sum_types)?;
        assert_eq!(sum.len(), 1);
        block.as_ref().append_operation(func::r#return(&[negated[0], sum[0]], location)?)?;
        let mut region = context.region();
        region.append_block(block)?;
        let attributes = func::FuncAttributes {
            arguments: vec![tensor_type.into(); 3],
            results: vec![tensor_type.into(); 2],
            ..Default::default()
        };
        module.body()?.append_operation(func::func("main", attributes, region, location)?)?;
        assert_eq!(
            module.to_string(),
            indoc! {"
                module {
                  func.func @main(%arg0: tensor<i64>, %arg1: tensor<i64>, %arg2: tensor<i64>) -> \
                      (tensor<i64>, tensor<i64>) {
                    %0 = stablehlo.negate %arg0 : tensor<i64>
                    %1 = stablehlo.add %arg1, %arg2 : tensor<i64>
                    return %0, %1 : tensor<i64>, tensor<i64>
                  }
                }
            "},
        );
        Ok(())
    }

    #[test]
    fn test_operation_lower_rejects_wrong_member_input_and_output_types() {
        // Both descriptors lower to `tensor<i64>`. The array payload requires an array at each end of its boundary.
        let context = MlirContext::new();
        let location = context.unknown_location().as_ref();
        let array = ArrayType::scalar(DataType::I64);
        let block = context.block(&[(array.lower(&context, location).unwrap(), location)]);
        let input_values = [block.argument(0).unwrap().as_ref()];
        let mut lowering_context: LoweringContext =
            LoweringContext::new(ProgramLoweringContext::new(), block.as_ref(), location);
        let operation = Operation::Array(ArrayOperation::Neg(NegOperation::new()));
        let array_types = [Type::Array(array)];
        let dimension_types = [Type::Dimension(DimensionType::from(Dimension::Static(1)))];
        let expected = Error::from(ProgramError::Type(TypeError::Invalid {
            message: "expected array type but got dimension type".to_string(),
        }));
        for (input_types, output_types) in [(&dimension_types, &array_types), (&array_types, &dimension_types)] {
            assert_eq!(
                operation.lower(&mut lowering_context, &input_values, input_types, output_types).unwrap_err(),
                expected,
            );
        }
    }

    #[test]
    fn test_operation_lower_rejects_bound_manual_placement_on_array_ir_cast() {
        // Exercise the native array IR cast variant. The cast shards a local dimension over `x`, whose placement
        // belongs to the enclosing `shard_map` boundary.
        let vector_type = test_vector_type(4);
        let explicit_mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Explicit).unwrap()]).unwrap();
        let explicit_type = vector_type
            .clone()
            .with_sharding(Sharding::new(explicit_mesh, vec![ShardingDimension::sharded(["x"])]).unwrap())
            .unwrap();
        let cast = |output_type: &ArrayType, input_type: &ArrayType| {
            Operation::Cast(
                CastOperation::unchecked(output_type.clone().into(), vec![input_type.clone().into()]).unwrap(),
            )
        };
        let mut builder = CoreProgramBuilder::<Constant, Operation>::new();
        let input = builder.add_input(vector_type.clone().into());
        let placed =
            builder.add_instruction(cast(&explicit_type, &vector_type), Vec::new(), vec![input], None).unwrap()[0];
        let output =
            builder.add_instruction(cast(&vector_type, &explicit_type), Vec::new(), vec![placed], None).unwrap()[0];
        let body = builder
            .build::<Vec<Constant>, Vec<Constant>>(vec![output], vec![Placeholder], vec![Placeholder])
            .unwrap();
        assert_eq!(
            lower_replicated_shard_map_body(body, 2),
            Err(Error::from(ProgramError::UnsupportedOperation {
                message: "`cast` cannot assign bound manual mesh axes to local output dimensions".to_string(),
            })),
        );
    }

    #[test]
    fn test_operation_lower_unreduced_values() {
        // Every operation that accepts unreduced inputs, with every kind of pending reduction, at the top level of a
        // compiled function, in the body of a `scan`, and in a called function, executes on each device what the same
        // operation computes for the contribution of that device. The core type rules reject the other combinations.
        let rows = [
            UnreducedRow(UnreducedOperation::Neg, UnreducedInputs::Vector),
            UnreducedRow(UnreducedOperation::Add, UnreducedInputs::Vectors),
            UnreducedRow(UnreducedOperation::Add, UnreducedInputs::VectorAndScalar),
            UnreducedRow(UnreducedOperation::Add, UnreducedInputs::VectorAndF64Vector),
            UnreducedRow(UnreducedOperation::Add, UnreducedInputs::VectorAndReplicated),
            UnreducedRow(UnreducedOperation::Sub, UnreducedInputs::Vectors),
            UnreducedRow(UnreducedOperation::Mul, UnreducedInputs::VectorAndReduced),
            UnreducedRow(UnreducedOperation::Mul, UnreducedInputs::Vectors),
            UnreducedRow(UnreducedOperation::Div, UnreducedInputs::VectorAndReduced),
            UnreducedRow(UnreducedOperation::Max, UnreducedInputs::Vectors),
            UnreducedRow(UnreducedOperation::Max, UnreducedInputs::VectorAndScalar),
            UnreducedRow(UnreducedOperation::Max, UnreducedInputs::VectorAndF64Vector),
            UnreducedRow(UnreducedOperation::Min, UnreducedInputs::Vectors),
            UnreducedRow(UnreducedOperation::Min, UnreducedInputs::VectorAndScalar),
            UnreducedRow(UnreducedOperation::Min, UnreducedInputs::VectorAndF64Vector),
            UnreducedRow(UnreducedOperation::Clamp, UnreducedInputs::ThreeVectors),
            UnreducedRow(UnreducedOperation::Abs, UnreducedInputs::Vector),
            UnreducedRow(UnreducedOperation::Exp, UnreducedInputs::Vector),
            UnreducedRow(UnreducedOperation::ConvertToF64, UnreducedInputs::Vector),
            UnreducedRow(UnreducedOperation::Reduce(ReductionKind::Sum), UnreducedInputs::Vector),
            UnreducedRow(UnreducedOperation::Reduce(ReductionKind::Mean), UnreducedInputs::Vector),
            UnreducedRow(UnreducedOperation::Reduce(ReductionKind::Max), UnreducedInputs::Vector),
            UnreducedRow(UnreducedOperation::Reduce(ReductionKind::Min), UnreducedInputs::Vector),
            UnreducedRow(UnreducedOperation::Reduce(ReductionKind::Product), UnreducedInputs::Vector),
            UnreducedRow(UnreducedOperation::ArgMax, UnreducedInputs::Vector),
            UnreducedRow(UnreducedOperation::Reshape, UnreducedInputs::Vector),
            UnreducedRow(UnreducedOperation::Transpose, UnreducedInputs::Vector),
            UnreducedRow(UnreducedOperation::Slice, UnreducedInputs::Vector),
            UnreducedRow(UnreducedOperation::Reverse, UnreducedInputs::Vector),
            UnreducedRow(UnreducedOperation::Concatenate, UnreducedInputs::VectorAndReplicated),
            UnreducedRow(UnreducedOperation::Select, UnreducedInputs::ConditionAndVectors),
            UnreducedRow(UnreducedOperation::Pad, UnreducedInputs::VectorAndScalar),
            UnreducedRow(UnreducedOperation::CumulativeSum, UnreducedInputs::Vector),
            UnreducedRow(UnreducedOperation::CumulativeMax, UnreducedInputs::Vector),
            UnreducedRow(UnreducedOperation::Compare, UnreducedInputs::Vectors),
            UnreducedRow(UnreducedOperation::Not, UnreducedInputs::BooleanVector),
        ];
        let mut outcomes = Vec::new();
        for row in rows {
            for kind in [UnreducedKind::Sum, UnreducedKind::Max, UnreducedKind::Min] {
                let outcome = match lower_unreduced_application(&row, &row.1.inputs(kind)) {
                    Ok(lowering) => {
                        let (_, outcomes, expected_outcomes) = lowering.into_parts();
                        if outcomes == expected_outcomes {
                            "lowered".to_string()
                        } else {
                            format!("{outcomes}\n  expected {expected_outcomes}")
                        }
                    }
                    Err(error) => error.lines().next().unwrap_or_default().to_string(),
                };
                outcomes.push(format!("{:?} of {:?} with {kind}: {outcome}\n", row.0, row.1));
            }
        }
        assert_eq!(
            outcomes.concat(),
            indoc! {"
                Neg of Vector with sum: lowered
                Neg of Vector with max: `neg` supports only unreduced inputs of kind `sum` but got kind `max`
                Neg of Vector with min: `neg` supports only unreduced inputs of kind `sum` but got kind `min`
                Add of Vectors with sum: lowered
                Add of Vectors with max: `add` supports only unreduced inputs of kind `sum` but got kind `max`
                Add of Vectors with min: `add` supports only unreduced inputs of kind `sum` but got kind `min`
                Add of VectorAndScalar with sum: lowered
                Add of VectorAndScalar with max: `add` supports only unreduced inputs of kind `sum` but got kind `max`
                Add of VectorAndScalar with min: `add` supports only unreduced inputs of kind `sum` but got kind `min`
                Add of VectorAndF64Vector with sum: lowered
                Add of VectorAndF64Vector with max: `add` supports only unreduced inputs of kind `sum` \
                    but got kind `max`
                Add of VectorAndF64Vector with min: `add` supports only unreduced inputs of kind `sum` \
                    but got kind `min`
                Add of VectorAndReplicated with sum: `add` inputs must be unreduced over the same axes
                Add of VectorAndReplicated with max: `add` inputs must be unreduced over the same axes
                Add of VectorAndReplicated with min: `add` inputs must be unreduced over the same axes
                Sub of Vectors with sum: lowered
                Sub of Vectors with max: `sub` supports only unreduced inputs of kind `sum` but got kind `max`
                Sub of Vectors with min: `sub` supports only unreduced inputs of kind `sum` but got kind `min`
                Mul of VectorAndReduced with sum: lowered
                Mul of VectorAndReduced with max: `mul` supports only unreduced inputs of kind `sum` but got kind `max`
                Mul of VectorAndReduced with min: `mul` supports only unreduced inputs of kind `sum` but got kind `min`
                Mul of Vectors with sum: `mul` cannot multiply inputs that are unreduced over the same mesh axis
                Mul of Vectors with max: `mul` supports only unreduced inputs of kind `sum` but got kind `max`
                Mul of Vectors with min: `mul` supports only unreduced inputs of kind `sum` but got kind `min`
                Div of VectorAndReduced with sum: lowered
                Div of VectorAndReduced with max: `div` supports only unreduced inputs of kind `sum` but got kind `max`
                Div of VectorAndReduced with min: `div` supports only unreduced inputs of kind `sum` but got kind `min`
                Max of Vectors with sum: `max` supports only unreduced inputs of kind `max` but got kind `sum`
                Max of Vectors with max: lowered
                Max of Vectors with min: `max` supports only unreduced inputs of kind `max` but got kind `min`
                Max of VectorAndScalar with sum: `max` supports only unreduced inputs of kind `max` but got kind `sum`
                Max of VectorAndScalar with max: lowered
                Max of VectorAndScalar with min: `max` supports only unreduced inputs of kind `max` but got kind `min`
                Max of VectorAndF64Vector with sum: `max` supports only unreduced inputs of kind `max` \
                    but got kind `sum`
                Max of VectorAndF64Vector with max: lowered
                Max of VectorAndF64Vector with min: `max` supports only unreduced inputs of kind `max` \
                    but got kind `min`
                Min of Vectors with sum: `min` supports only unreduced inputs of kind `min` but got kind `sum`
                Min of Vectors with max: `min` supports only unreduced inputs of kind `min` but got kind `max`
                Min of Vectors with min: lowered
                Min of VectorAndScalar with sum: `min` supports only unreduced inputs of kind `min` but got kind `sum`
                Min of VectorAndScalar with max: `min` supports only unreduced inputs of kind `min` but got kind `max`
                Min of VectorAndScalar with min: lowered
                Min of VectorAndF64Vector with sum: `min` supports only unreduced inputs of kind `min` \
                    but got kind `sum`
                Min of VectorAndF64Vector with max: `min` supports only unreduced inputs of kind `min` \
                    but got kind `max`
                Min of VectorAndF64Vector with min: lowered
                Clamp of ThreeVectors with sum: `clamp` does not support unreduced inputs
                Clamp of ThreeVectors with max: `clamp` does not support unreduced inputs
                Clamp of ThreeVectors with min: `clamp` does not support unreduced inputs
                Abs of Vector with sum: `abs` does not support unreduced inputs
                Abs of Vector with max: `abs` does not support unreduced inputs
                Abs of Vector with min: `abs` does not support unreduced inputs
                Exp of Vector with sum: `exp` does not support unreduced inputs
                Exp of Vector with max: `exp` does not support unreduced inputs
                Exp of Vector with min: `exp` does not support unreduced inputs
                ConvertToF64 of Vector with sum: lowered
                ConvertToF64 of Vector with max: lowered
                ConvertToF64 of Vector with min: lowered
                Reduce(Sum) of Vector with sum: lowered
                Reduce(Sum) of Vector with max: `reduce` with kind `sum` supports only unreduced inputs of kind `sum` \
                    but got kind `max`
                Reduce(Sum) of Vector with min: `reduce` with kind `sum` supports only unreduced inputs of kind `sum` \
                    but got kind `min`
                Reduce(Mean) of Vector with sum: lowered
                Reduce(Mean) of Vector with max: `reduce` with kind `mean` \
                    supports only unreduced inputs of kind `sum` but got kind `max`
                Reduce(Mean) of Vector with min: `reduce` with kind `mean` \
                    supports only unreduced inputs of kind `sum` but got kind `min`
                Reduce(Max) of Vector with sum: `reduce` with kind `max` supports only unreduced inputs of kind `max` \
                    but got kind `sum`
                Reduce(Max) of Vector with max: lowered
                Reduce(Max) of Vector with min: `reduce` with kind `max` supports only unreduced inputs of kind `max` \
                    but got kind `min`
                Reduce(Min) of Vector with sum: `reduce` with kind `min` supports only unreduced inputs of kind `min` \
                    but got kind `sum`
                Reduce(Min) of Vector with max: `reduce` with kind `min` supports only unreduced inputs of kind `min` \
                    but got kind `max`
                Reduce(Min) of Vector with min: lowered
                Reduce(Product) of Vector with sum: `reduce` with kind `product` \
                    cannot reduce inputs with unreduced axes
                Reduce(Product) of Vector with max: `reduce` with kind `product` \
                    cannot reduce inputs with unreduced axes
                Reduce(Product) of Vector with min: `reduce` with kind `product` \
                    cannot reduce inputs with unreduced axes
                ArgMax of Vector with sum: `argmax` cannot reduce inputs with unreduced axes
                ArgMax of Vector with max: `argmax` cannot reduce inputs with unreduced axes
                ArgMax of Vector with min: `argmax` cannot reduce inputs with unreduced axes
                Reshape of Vector with sum: lowered
                Reshape of Vector with max: lowered
                Reshape of Vector with min: lowered
                Transpose of Vector with sum: lowered
                Transpose of Vector with max: lowered
                Transpose of Vector with min: lowered
                Slice of Vector with sum: lowered
                Slice of Vector with max: lowered
                Slice of Vector with min: lowered
                Reverse of Vector with sum: lowered
                Reverse of Vector with max: lowered
                Reverse of Vector with min: lowered
                Concatenate of VectorAndReplicated with sum: lowered
                Concatenate of VectorAndReplicated with max: lowered
                Concatenate of VectorAndReplicated with min: lowered
                Select of ConditionAndVectors with sum: lowered
                Select of ConditionAndVectors with max: lowered
                Select of ConditionAndVectors with min: lowered
                Pad of VectorAndScalar with sum: lowered
                Pad of VectorAndScalar with max: `pad` supports only unreduced inputs of kind `sum` but got kind `max`
                Pad of VectorAndScalar with min: `pad` supports only unreduced inputs of kind `sum` but got kind `min`
                CumulativeSum of Vector with sum: lowered
                CumulativeSum of Vector with max: `cumulative` supports only unreduced inputs of kind `sum` \
                    but got kind `max`
                CumulativeSum of Vector with min: `cumulative` supports only unreduced inputs of kind `sum` \
                    but got kind `min`
                CumulativeMax of Vector with sum: `cumulative` with kind `max` cannot scan inputs with unreduced axes
                CumulativeMax of Vector with max: `cumulative` with kind `max` cannot scan inputs with unreduced axes
                CumulativeMax of Vector with min: `cumulative` with kind `max` cannot scan inputs with unreduced axes
                Compare of Vectors with sum: `compare` does not support unreduced inputs
                Compare of Vectors with max: `compare` does not support unreduced inputs
                Compare of Vectors with min: `compare` does not support unreduced inputs
                Not of BooleanVector with sum: lowered
                Not of BooleanVector with max: lowered
                Not of BooleanVector with min: lowered
            "},
        );
    }

    #[test]
    fn test_operation_provide_transfer_to_memory() {
        // The XLA family provides memory transfers through its projected array member.
        let destination = Memory::Host { pinned: true };
        let input_type = Type::Array(ArrayType::new_static(DataType::F32, [2]));
        let operation =
            Operation::<Constant>::provide(TransferToMemoryOperation::new(destination), &[&input_type]).unwrap();
        assert!(matches!(
            &operation,
            Operation::Array(ArrayOperation::TransferToMemory(operation)) if operation.destination() == destination,
        ));
        assert_eq!(operation.to_string(), "transfer_to_memory [destination=Host[Pinned]]");
        assert_eq!(
            Operation::<Constant>::provide(TransferToMemoryOperation::new(destination), &[]).unwrap_err(),
            ProgramError::InvalidInputCount { expected: 1, actual: 0 },
        );
    }

    #[test]
    fn test_operation_provide_zero() {
        // An array zero is the array member operation, while a first-class dimension has no zero value.
        let array_type = Type::Array(ArrayType::new_static(DataType::F32, [2]));
        let operation = Operation::<Constant>::provide(ZeroOperation::new(array_type), &[]).unwrap();
        assert!(matches!(&operation, Operation::Array(ArrayOperation::Zero(_))));
        assert_eq!(operation.to_string(), "zero [type=f32[2]]");
        let dimension_type = Type::Dimension(DimensionType::from(Dimension::Static(2)));
        assert!(matches!(
            Operation::<Constant>::provide(ZeroOperation::new(dimension_type), &[]),
            Err(ProgramError::Type(TypeError::Invalid { message }))
                if message == "cannot materialize a zero for a first-class dimension type",
        ));
    }

    #[test]
    fn test_operation_provide_one() {
        let array_type = Type::Array(ArrayType::new_static(DataType::F32, [2]));
        let operation = Operation::<Constant>::provide(OneOperation::new(array_type), &[]).unwrap();
        assert!(matches!(&operation, Operation::Array(ArrayOperation::One(_))));
        assert_eq!(operation.to_string(), "one [type=f32[2]]");
    }

    #[test]
    fn test_operation_provide_add() {
        // Cotangent addition requests the dense array member, which adds arrays only.
        let array_type = Type::Array(ArrayType::new_static(DataType::F32, [2]));
        let operation = Operation::<Constant>::provide(AddOperation::new(), &[&array_type, &array_type]).unwrap();
        assert!(matches!(&operation, Operation::Array(ArrayOperation::Add(_))));
        let dimension_type = Type::Dimension(DimensionType::from(Dimension::Static(2)));
        assert!(matches!(
            Operation::<Constant>::provide(AddOperation::new(), &[&dimension_type, &array_type]),
            Err(ProgramError::Type(TypeError::Invalid { message }))
                if message == "`add` input 0 must be an array but got type `dimension<2>`",
        ));
    }

    #[test]
    fn test_operation_from_array_operation() {
        // Member operations land in the projected array member, except that a dynamically shaped zero takes its
        // extents as inputs through the native dynamic zero.
        let add: Operation<Constant> = ArrayOperation::<ArrayConstant>::Add(AddOperation::new()).into();
        assert!(matches!(add, Operation::Array(ArrayOperation::Add(_))));
        let extent = DimensionVariable::new("extent", DimensionBounds::new(1, Some(5)).unwrap());
        let zero: Operation<Constant> = ArrayOperation::Zero(ZeroOperation::new(ArrayType::new(
            DataType::F32,
            Shape::new(vec![Dimension::Dynamic(extent)]),
        )))
        .into();
        assert!(matches!(zero, Operation::Zero(_)));

        // Member control flow must also promote to the array IR carriers when it enters through the member family
        // conversion, because the projected `Array` variant cannot own array IR regions, so landing there would make
        // the staged regions unprojectable.
        let condition: Operation<Constant> =
            ArrayOperation::<ArrayConstant>::Condition(ConditionOperation::new()).into();
        assert!(matches!(condition, Operation::Condition(_)));
        let r#while: Operation<Constant> =
            ArrayOperation::<ArrayConstant>::While(WhileOperation::new().with_iteration_bound(3).unwrap()).into();
        assert!(matches!(r#while, Operation::While(operation) if operation.iteration_bound() == Some(3)));
        let scan: Operation<Constant> =
            ArrayOperation::<ArrayConstant>::Scan(ScanOperation::new(2, 5).with_reverse(true)).into();
        assert!(matches!(
            scan,
            Operation::Scan(operation)
                if operation.carry_count() == 2
                    && operation.iteration_count() == &Dimension::Static(5)
                    && operation.reverse()
        ));
    }

    #[test]
    fn test_operation_from_array_ir_operation() {
        let array: Operation<Constant> =
            ArrayIrOperation::<ArrayConstant>::Array(ArrayOperation::Add(AddOperation::new())).into();
        assert!(matches!(&array, Operation::Array(ArrayOperation::Add(_))));

        let new: Operation<Constant> =
            ArrayIrOperation::<ArrayConstant>::ReferenceNew(ReferenceNewOperation::new()).into();
        assert!(matches!(&new, Operation::ReferenceNew(_)));

        let read: Operation<Constant> =
            ArrayIrOperation::<ArrayConstant>::ReferenceRead(ReferenceReadOperation::new()).into();
        assert!(matches!(&read, Operation::ReferenceRead(_)));

        let write: Operation<Constant> =
            ArrayIrOperation::<ArrayConstant>::ReferenceWrite(ReferenceWriteOperation::new()).into();
        assert!(matches!(&write, Operation::ReferenceWrite(_)));

        let swap: Operation<Constant> =
            ArrayIrOperation::<ArrayConstant>::ReferenceSwap(ReferenceSwapOperation::new()).into();
        assert!(matches!(&swap, Operation::ReferenceSwap(_)));

        let add_update: Operation<Constant> =
            ArrayIrOperation::<ArrayConstant>::ReferenceAddUpdate(ReferenceAddUpdateOperation::new()).into();
        assert!(matches!(&add_update, Operation::ReferenceAddUpdate(_)));

        let atomic_update: Operation<Constant> =
            ArrayIrOperation::<ArrayConstant>::ReferenceAtomicAddUpdate(ReferenceAtomicAddUpdateOperation::new())
                .into();
        assert!(matches!(&atomic_update, Operation::ReferenceAtomicAddUpdate(_)));

        let freeze: Operation<Constant> =
            ArrayIrOperation::<ArrayConstant>::ReferenceFreeze(ReferenceFreezeOperation::new()).into();
        assert!(matches!(&freeze, Operation::ReferenceFreeze(_)));
    }

    #[test]
    fn test_operation_from_array_ir_operation_control_flow() {
        let condition: Operation<Constant> =
            ArrayIrOperation::<ArrayConstant>::Condition(ConditionOperation::new()).into();
        assert!(matches!(condition, Operation::Condition(_)));
        assert_eq!(condition.region_slots(), ConditionOperation::<Type>::new().region_slots());

        let r#while: Operation<Constant> =
            ArrayIrOperation::<ArrayConstant>::While(WhileOperation::new().with_iteration_bound(3).unwrap()).into();
        assert!(matches!(r#while, Operation::While(operation) if operation.iteration_bound() == Some(3)));

        let scan: Operation<Constant> =
            ArrayIrOperation::<ArrayConstant>::Scan(ScanOperation::new(2, 5).with_reverse(true)).into();
        assert!(matches!(
            scan,
            Operation::Scan(operation)
                if operation.carry_count() == 2
                    && operation.iteration_count() == &Dimension::Static(5)
                    && operation.reverse()
        ));
    }

    #[test]
    fn test_operation_from_array_ir_operation_preserves_composite_and_rematerialize_metadata() {
        // These payloads are promoted by move rather than reconstructed, so their complete stored surface must survive,
        // including the rule layout and the non-differentiated input split of composite calls, and the policy and
        // flags of rematerialized calls. The promoted carrier must also keep contributing the payload's own operation
        // name and region slots, because the attached regions are matched against those slots by name.
        for (jvp_rule, has_vjp_rule, non_differentiated_count) in [
            (CompositeJvpRule::Explicit, false, 2),
            (CompositeJvpRule::Absent, true, 3),
            (CompositeJvpRule::Derived, true, 1),
        ] {
            let composite = CompositeOperation::from_rule_regions(jvp_rule, has_vjp_rule)
                .with_non_differentiated_count(non_differentiated_count)
                .unwrap();
            let promoted: Operation<Constant> = ArrayIrOperation::<ArrayConstant>::Composite(composite.clone()).into();
            assert!(matches!(
                &promoted,
                Operation::Composite(operation)
                    if operation.rules().is_none()
                        && operation.jvp_rule() == jvp_rule
                        && operation.has_vjp_rule() == has_vjp_rule
                        && operation.non_differentiated_count() == non_differentiated_count,
            ));
            assert_eq!(promoted.name(), composite.name());
            assert_eq!(promoted.region_slots(), composite.region_slots());

            // A call with attached rules that reaches this family from the array member family follows its regions
            // into the native variant as well.
            let promoted: Operation<Constant> = ArrayOperation::<ArrayConstant>::Composite(
                CompositeOperation::from_rule_regions(jvp_rule, has_vjp_rule),
            )
            .into();
            assert!(matches!(
                &promoted,
                Operation::Composite(operation)
                    if operation.rules().is_none()
                        && operation.jvp_rule() == jvp_rule
                        && operation.has_vjp_rule() == has_vjp_rule,
            ));
        }

        // A carrier with an attached backward rule keeps its tangent interface and follows its region into the native
        // carrier variant.
        let tangent_type = Type::Array(ArrayType::scalar(DataType::F32));
        let carrier = CompositeTransposeOperation::from_backward_region(
            1,
            vec![tangent_type.clone()],
            vec![tangent_type.clone()],
        );
        let promoted: Operation<Constant> = ArrayIrOperation::<ArrayConstant>::CompositeTranspose(carrier).into();
        assert!(matches!(
            &promoted,
            Operation::CompositeTranspose(operation)
                if operation.rules().is_none()
                    && operation.leading_input_count() == 1
                    && operation.input_tangent_types() == std::slice::from_ref(&tangent_type)
                    && operation.output_tangent_types() == std::slice::from_ref(&tangent_type),
        ));

        let rematerialize = RematerializeOperation::<Type>::new(ResidualPolicyReference::new(DotsSavable))
            .with_optimization_barrier(RematerializationOptimizationBarrier::None)
            .with_differentiated(true);
        let promoted: Operation<Constant> =
            ArrayIrOperation::<ArrayConstant>::Rematerialize(rematerialize.clone()).into();
        assert!(matches!(&promoted, Operation::Rematerialize(operation) if operation == &rematerialize));
        assert_eq!(promoted.name(), rematerialize.name());
        assert_eq!(promoted.region_slots(), rematerialize.region_slots());
    }

    #[test]
    fn test_operation_from_array_ir_operation_retained_composite_rules() {
        // Converted member calls and carriers keep their member definition, which specializes their rules for this
        // family on demand.
        let scalar_type = ArrayType::scalar(DataType::F32);
        let member = CustomRuleRegistration::new(
            CustomRuleDefinition::<ArrayConstant, ArrayOperation<ArrayConstant>>::new("member"),
        );
        let promoted: Operation<Constant> =
            ArrayOperation::<ArrayConstant>::Composite(CompositeOperation::new(member.reference())).into();
        assert!(matches!(
            &promoted,
            Operation::LiftedComposite(operation)
                if operation.rules() == Some(&LiftedCustomRules::Member(member.reference())),
        ));
        assert_eq!(promoted.to_string(), "composite [name=\"member\"]");
        let promoted: Operation<Constant> =
            ArrayOperation::<ArrayConstant>::CompositeTranspose(CompositeTransposeOperation::new(
                member.reference(),
                0,
                vec![scalar_type.clone()],
                vec![scalar_type.clone()],
            ))
            .into();
        assert!(matches!(&promoted, Operation::LiftedCompositeTranspose(_)));

        // Calls registered in the array IR family itself cannot follow their program, because constants of this family
        // cannot represent array IR values. Their primal still executes, but their explicit rules are unavailable.
        let array_ir = CustomRuleRegistration::new(
            CustomRuleDefinition::<ArrayIrValue<ArrayConstant>, ArrayIrOperation<ArrayConstant>>::new("array_ir")
                .with_jvp(|primals, tangents| Ok((primals.to_vec(), tangents.to_vec()))),
        );
        let promoted: Operation<Constant> =
            ArrayIrOperation::<ArrayConstant>::Composite(CompositeOperation::new(array_ir.reference())).into();
        assert!(matches!(
            &promoted,
            Operation::LiftedComposite(operation)
                if matches!(operation.rules(), Some(LiftedCustomRules::Unavailable(_))),
        ));
        let mut primal = CoreProgramBuilder::<Constant, Operation>::new();
        let input = primal.add_input(scalar_type.clone().into());
        let primal = primal
            .build::<Vec<Constant>, Vec<Constant>>(vec![input], vec![Placeholder], vec![Placeholder])
            .unwrap();
        let mut builder = CoreProgramBuilder::<Constant, Operation>::new();
        let primal = builder.import_program(primal);
        let input = builder.add_input(scalar_type.into());
        let output = builder.add_instruction(promoted, vec![primal], vec![input], None).unwrap()[0];
        let program = builder
            .build::<Vec<Constant>, Vec<Constant>>(vec![output], vec![Placeholder], vec![Placeholder])
            .unwrap();
        assert!(matches!(
            program.jvp(),
            Err(DifferentiationError::Program(ProgramError::UnsupportedOperation { message }))
                if message == "`composite` `array_ir` was converted from a family whose values its current family \
                               cannot represent, so its derivative rules are unavailable",
        ));
    }

    #[test]
    fn test_operation_from_constant_operation() {
        // Dimension constants lift directly into the dimension member.
        let constant: Operation<Constant> = ConstantOperation::new(DimensionValue::constant(3).unwrap()).into();
        assert!(matches!(constant, Operation::Dimension(DimensionOperation::Constant(_))));
        assert_eq!(constant.to_string(), "constant [value=3]");
    }

    #[test]
    fn test_rematerialize_rejects_captures_registered_in_its_body() {
        // This guards an unowned capture reference rather than a legitimate closed-over array, which enters the body as
        // a session constant through `ThroughSession` instead. The rematerialized body is traced through a fresh root
        // context whose capture table is discarded, so a body that registers a capture is rejected at trace time
        // rather than leaving a reference that a later scope owning captures would resolve against an unrelated value.
        // Refer to `TracingContext::trace_with_named_axes` for the full rationale.
        let scalar_type = Type::from(ArrayType::scalar(DataType::F32));
        let captured_value = Constant::Captured(CaptureReference::new(0, scalar_type.clone()));
        let function = rematerialize(move |x: Tracer| -> Result<Tracer, ProgramError> {
            let context = x.context().clone();
            let reference = context.capture(captured_value.clone())?;
            let captured = StagingContext::constant(&context, reference);
            let mut outputs = context.bind(AddOperation::new(), Vec::new(), &[x, captured])?;
            Ok(outputs.remove(0))
        });
        let root = DomainTracingContext::<Session>::new();
        let input = root.input(scalar_type);
        let result = function.call(input);
        assert!(matches!(result, Err(ProgramError::DiscardedCaptures { count: 1 })));
    }

    #[test]
    fn test_operation_materialize_zero_from_residual_sources_widened_source() {
        let extent = DimensionVariable::new("extent", DimensionBounds::new(1, Some(5)).unwrap());
        let primal_type = ArrayType::new(DataType::F8E8M0FNU, Shape::new(vec![Dimension::Dynamic(extent.clone())]));
        let tangent_type = primal_type.tangent().unwrap();
        let context = TracingContext::<Constant, Operation>::new();
        let primal = context.input(Type::Array(primal_type));

        // The shared array IR blanket implementation captures the named extent even when the source's element
        // representation differs from the dynamic tangent zero's. The XLA family uses the same identity-directed rule
        // as the core family.
        let zero = Operation::<Constant>::materialize_zero_from_residual_sources(
            &context,
            MaybeZero::Zero(Type::Array(tangent_type.clone())),
            std::slice::from_ref(&primal),
        )
        .unwrap();
        assert_eq!(zero.r#type().as_ref(), &Type::Array(tangent_type));
        let program = context
            .builder()
            .borrow()
            .clone()
            .build::<Vec<Constant>, Vec<Constant>>(vec![zero.atom_id().unwrap()], vec![Placeholder], vec![Placeholder])
            .unwrap();
        assert_eq!(
            program.to_string(),
            indoc! {"
                lambda %0:f8e8m0fnu[extent] .
                let %1:dimension<extent ∈ [1, 5)> = dimension_size [axis=0] %0
                    %2:f32[extent] = zero [type=f32[extent]] %1
                in (%2)"},
        );
    }

    #[test]
    fn test_operation_materialize_zero_from_residual_sources_several_sources() {
        let rows = DimensionVariable::new("rows", DimensionBounds::new(1, Some(5)).unwrap());
        let columns = DimensionVariable::new("columns", DimensionBounds::new(1, Some(7)).unwrap());
        let zero_type = ArrayType::new(
            DataType::F32,
            Shape::new(vec![Dimension::Dynamic(rows.clone()), Dimension::Dynamic(columns.clone())]),
        );
        let context = TracingContext::<Constant, Operation>::new();
        let sources = [
            context.input(Type::Array(ArrayType::new(DataType::F64, Shape::new(vec![Dimension::Static(3)])))),
            context.input(Type::Array(ArrayType::new(DataType::F8E8M0FNU, Shape::new(vec![Dimension::Dynamic(rows)])))),
            context.input(Type::Dimension(DimensionType::from(columns))),
        ];

        // No single source has the zero's type, so its shape is assembled per declared residual. The statically shaped
        // candidate names neither identity and is skipped without staging anything, the dynamic array supplies the row
        // extent through a `dimension_size` read, and the first-class dimension supplies the column extent as itself.
        // The shared array IR implementation emits XLA operations directly for the selected sources.
        let zero = Operation::<Constant>::materialize_zero_from_residual_sources(
            &context,
            MaybeZero::Zero(Type::Array(zero_type.clone())),
            &sources,
        )
        .unwrap();
        assert_eq!(zero.r#type().as_ref(), &Type::Array(zero_type));
        let program = context
            .builder()
            .borrow()
            .clone()
            .build::<Vec<Constant>, Vec<Constant>>(
                vec![zero.atom_id().unwrap()],
                vec![Placeholder; 3],
                vec![Placeholder],
            )
            .unwrap();
        assert_eq!(
            program.to_string(),
            indoc! {"
                lambda %0:f64[3], %1:f8e8m0fnu[rows], %2:dimension<columns ∈ [1, 7)> .
                let %3:dimension<rows ∈ [1, 5)> = dimension_size [axis=0] %1
                    %4:f32[rows, columns] = zero [type=f32[rows, columns]] %3 %2
                in (%4)"},
        );
    }

    #[test]
    fn test_operation_splice_program_freshens_internal_identities() {
        let extent = DimensionVariable::new("extent", DimensionBounds::new(1, Some(9)).unwrap());
        let extent_type = DimensionType::from(extent.clone());
        let output_type = ArrayType::new(DataType::F32, Shape::new(vec![Dimension::Dynamic(extent.clone())]));
        let scalar_type = ArrayType::scalar(DataType::F32);

        let branch = || {
            let mut builder = CoreProgramBuilder::<Constant, Operation>::new();
            let extent = builder.add_input(extent_type.clone().into());
            let scalar = builder.add_input(scalar_type.clone().into());
            let output = builder
                .add_instruction(DynamicBroadcastOperation::new(Vec::new()), Vec::new(), vec![scalar, extent], None)
                .unwrap()[0];
            builder
                .build::<Vec<Constant>, Vec<Constant>>(vec![output], vec![Placeholder, Placeholder], vec![Placeholder])
                .unwrap()
        };

        let integer_type = ArrayType::scalar(DataType::I32);
        let predicate_type = ArrayType::scalar(DataType::Boolean);
        let mut source_builder = CoreProgramBuilder::<Constant, Operation>::new();
        let true_region = source_builder.import_region(branch().entry_region_ref());
        let false_region = source_builder.import_region(branch().entry_region_ref());
        let integer = source_builder.add_input(integer_type.clone().into());
        let predicate = source_builder.add_input(predicate_type.clone().into());
        let scalar = source_builder.add_input(scalar_type.clone().into());
        let gateway = source_builder
            .add_instruction(DimensionFromScalarOperation::new(extent.into()), Vec::new(), vec![integer], None)
            .unwrap()[0];
        let output = source_builder
            .add_instruction(
                Operation::Condition(ConditionOperation::new()),
                vec![true_region, false_region],
                vec![predicate, gateway, scalar],
                None,
            )
            .unwrap()[0];
        let source = source_builder
            .build::<Vec<Constant>, Vec<Constant>>(
                vec![output],
                vec![Placeholder, Placeholder, Placeholder],
                vec![Placeholder],
            )
            .unwrap();
        assert_eq!(source.output_types(), vec![Type::Array(output_type)]);
        assert_eq!(source.type_identity_signature().input_identities(), &[]);
        assert_eq!(
            source.type_identity_signature().internal_identities(),
            std::slice::from_ref(extent_type.variable().unwrap())
        );

        let mut destination = CoreProgramBuilder::<Constant, Operation>::new();
        let integer = destination.add_input(integer_type.into());
        let predicate = destination.add_input(predicate_type.into());
        let scalar = destination.add_input(scalar_type.into());
        let first = destination.splice_program(&source, &[integer, predicate, scalar]).unwrap()[0];
        let second = destination.splice_program(&source, &[integer, predicate, scalar]).unwrap()[0];

        let [first_gateway, first_condition, second_gateway, second_condition] = destination.instructions() else {
            panic!("expected two spliced `dimension_from_scalar` and `condition` instruction pairs");
        };
        assert_eq!(first_condition.inputs(), &[predicate, first_gateway.outputs()[0], scalar]);
        assert_eq!(second_condition.inputs(), &[predicate, second_gateway.outputs()[0], scalar]);
        assert_eq!(first_condition.outputs(), &[first]);
        assert_eq!(second_condition.outputs(), &[second]);
        assert_eq!(first_condition.regions().len(), 2);
        assert_eq!(second_condition.regions().len(), 2);

        let first_type = destination.atoms()[first_gateway.outputs()[0].index()].r#type().into_owned();
        let second_type = destination.atoms()[second_gateway.outputs()[0].index()].r#type().into_owned();
        let first_dimension = <&DimensionType>::try_from(&first_type).unwrap();
        let second_dimension = <&DimensionType>::try_from(&second_type).unwrap();
        assert_ne!(first_dimension.variable(), second_dimension.variable());
        assert_eq!(first_dimension.bounds(), second_dimension.bounds());
        for (condition, dimension) in [(first_condition, first_dimension), (second_condition, second_dimension)] {
            for region in condition.regions() {
                let interface = destination.region_ref(*region).unwrap().interface();
                assert_eq!(interface.input_types()[0], Type::Dimension(dimension.clone()));
                let output = <&ArrayType>::try_from(&interface.output_types()[0]).unwrap();
                assert_eq!(output.shape().dimensions(), &[dimension.dimension().clone()]);
            }
        }

        let destination = destination
            .build::<Vec<Constant>, Vec<Constant>>(
                vec![first, second],
                vec![Placeholder, Placeholder, Placeholder],
                vec![Placeholder, Placeholder],
            )
            .unwrap();
        let signature = destination.type_identity_signature();
        assert_eq!(signature.input_identities(), &[]);
        assert_eq!(
            signature.internal_identities(),
            &[first_dimension.variable().unwrap().clone(), second_dimension.variable().unwrap().clone()],
        );
    }

    #[test]
    fn test_array_operation_lower_matches_reference_backend() -> Result<(), Error> {
        let client = execution_client();
        let session = Session::builder().client(client).build()?;
        let mesh = domain_mesh(client, "x", 1);
        let left_values = [0.5f32, 1.25, 2.0, 3.75];
        let right_values = [4.0f32, 0.25, -1.5, 2.5];
        let left = replicated_array(&session, &mesh, DataType::F32, &[4], &values_to_bytes(&left_values));
        let right = replicated_array(&session, &mesh, DataType::F32, &[4], &values_to_bytes(&right_values));
        let reference_left = CoreArray::vector(left_values.to_vec())?;
        let reference_right = CoreArray::vector(right_values.to_vec())?;

        // Each of these operations lowers to a single StableHLO operation, so agreement with the reference backend
        // pins the operation that the lowering selects. The absolute value and the sign of finite inputs are exact in
        // both backends.
        assert_eq!(right.abs()?.copy_to_host()?.elements::<f32>()?, reference_right.abs()?.elements::<f32>()?);
        assert_eq!(right.sign()?.copy_to_host()?.elements::<f32>()?, reference_right.sign()?.elements::<f32>()?);

        // Both backends compute in `f32` and may round transcendental functions differently in the last unit of
        // precision, so these results are compared within a relative tolerance.
        let cases = [
            ("sin", left.sin()?, reference_left.sin()?),
            ("cos", left.cos()?, reference_left.cos()?),
            ("tanh", left.tanh()?, reference_left.tanh()?),
            ("exp", left.exp()?, reference_left.exp()?),
            ("log", left.log()?, reference_left.log()?),
            ("sqrt", left.sqrt()?, reference_left.sqrt()?),
            ("rsqrt", left.rsqrt()?, reference_left.rsqrt()?),
            ("atan2", left.atan2(&right)?, reference_left.atan2(&reference_right)?),
            ("pow", left.pow(&right)?, reference_left.pow(&reference_right)?),
            ("rem", left.rem(&right)?, reference_left.rem(&reference_right)?),
        ];
        for (name, output, reference) in cases {
            let values = output.copy_to_host()?.elements::<f32>()?;
            let expected = reference.elements::<f32>()?;
            assert_eq!(values.len(), expected.len(), "`{name}`");
            for (&value, &expected) in values.iter().zip(&expected) {
                assert!(
                    (value - expected).abs() <= 1e-5 * expected.abs().max(1.0),
                    "`{name}` computed {value} but the reference backend computed {expected}",
                );
            }
        }
        Ok(())
    }

    #[test]
    fn test_accuracy_lower() -> Result<(), Error> {
        // The default accuracy keeps the default StableHLO result accuracy, while other accuracies request theirs.
        assert_eq!(
            lowered_unary_module(ArrayOperation::Sin(SinOperation::new()), DataType::F32, vec![2])?,
            indoc! {r#"
                module {
                  func.func @main(%arg0: tensor<2xf32>) -> tensor<2xf32> {
                    %0 = stablehlo.sine %arg0 : tensor<2xf32>
                    %cst = stablehlo.constant dense<1.17549435E-38> : tensor<f32>
                    %1 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f32>) -> tensor<2xf32>
                    %2 = stablehlo.abs %arg0 : tensor<2xf32>
                    %3 = stablehlo.compare LT, %2, %1, FLOAT : (tensor<2xf32>, tensor<2xf32>) -> tensor<2xi1>
                    %4 = stablehlo.select %3, %arg0, %0 : tensor<2xi1>, tensor<2xf32>
                    return %4 : tensor<2xf32>
                  }
                }
            "#},
        );
        assert_eq!(
            lowered_unary_module(
                ArrayOperation::Tanh(TanhOperation::new().with_accuracy(Accuracy::Highest)),
                DataType::F32,
                vec![2],
            )?,
            indoc! {"
                module {
                  func.func @main(%arg0: tensor<2xf32>) -> tensor<2xf32> {
                    %0 = stablehlo.tanh %arg0 {result_accuracy = \
                        #stablehlo.result_accuracy<mode = #stablehlo.result_accuracy_mode<HIGHEST>>} : tensor<2xf32>
                    return %0 : tensor<2xf32>
                  }
                }
            "},
        );
        let tolerance = Tolerance::new(1e-6, 0.0, 2)?;
        assert_eq!(
            lowered_unary_module(
                ArrayOperation::Exp(ExpOperation::new().with_accuracy(Accuracy::Tolerance(tolerance))),
                DataType::F16,
                vec![2],
            )?,
            indoc! {"
                module {
                  func.func @main(%arg0: tensor<2xf16>) -> tensor<2xf16> {
                    %0 = stablehlo.exponential %arg0 {result_accuracy = \
                        #stablehlo.result_accuracy<atol = 9.9999999999999995E-7, ulps = 2, mode = \
                        #stablehlo.result_accuracy_mode<TOLERANCE>>} : tensor<2xf16>
                    return %0 : tensor<2xf16>
                  }
                }
            "},
        );
        Ok(())
    }

    #[test]
    fn test_accuracy_lower_matches_reference_backend() -> Result<(), Error> {
        let client = execution_client();
        let session = Session::builder().client(client).build()?;
        let mesh = domain_mesh(client, "x", 1);
        let values = [0.5f32, -1.0, 2.0];
        let input = replicated_array(&session, &mesh, DataType::F32, &[values.len()], &values_to_bytes(&values));
        let reference = CoreArray::vector(values.to_vec())?;
        let expected_sine = reference.sin()?.elements::<f32>()?;
        let expected_tanh = reference.tanh()?.elements::<f32>()?;

        // XLA compiles every requested result accuracy. Each one only bounds the error of the implementation XLA
        // selects, so results are compared with the reference within that bound.
        let tolerance = Accuracy::Tolerance(Tolerance::new(1e-6, 0.0, 0)?);
        for accuracy in [Accuracy::Highest, tolerance] {
            let sine = input.sin_with_accuracy(accuracy)?.copy_to_host()?.elements::<f32>()?;
            assert_eq!(sine.len(), expected_sine.len());
            for (sine, expected) in sine.iter().zip(&expected_sine) {
                assert!((sine - expected).abs() <= 1e-6, "{accuracy:?}: {sine} vs {expected}");
            }
            let tanh = input.tanh_with_accuracy(accuracy)?.copy_to_host()?.elements::<f32>()?;
            assert_eq!(tanh.len(), expected_tanh.len());
            for (tanh, expected) in tanh.iter().zip(&expected_tanh) {
                assert!((tanh - expected).abs() <= 1e-6, "{accuracy:?}: {tanh} vs {expected}");
            }
        }
        Ok(())
    }

    #[test]
    fn test_normalize_elementwise_input() -> Result<(), Error> {
        // The input converts to the output element type and then broadcasts, right aligned, to the higher output rank.
        let context = MlirContext::new();
        let location = context.unknown_location();
        let input_type = ArrayType::new_static(DataType::F32, [3, 1]);
        let output_type = ArrayType::new_static(DataType::F64, [2, 3, 4]);
        let block = context.block(&[(input_type.lower(&context, location)?, location)]);
        let input = block.as_ref().argument(0)?.as_ref();
        let output = normalize_elementwise_input(input, &output_type, &mut block.as_ref(), &context, location)?;
        assert_eq!(output.r#type()?, output_type.lower(&context, location)?.as_ref());
        Ok(())
    }

    #[test]
    fn test_normalize_elementwise_input_zero_sized_inputs() -> Result<(), Error> {
        let mut builder = PlainProgramBuilder::new();
        let scalar = builder.add_input(ArrayType::scalar(DataType::F32));
        let empty = builder.add_input(ArrayType::new(DataType::F64, Shape::new(vec![Dimension::Static(0)])));
        let output = builder.add_instruction(DivOperation::new(), Vec::new(), vec![scalar, empty], None)?[0];
        let program = builder.build::<Vec<ArrayConstant>, Vec<ArrayConstant>>(
            vec![output],
            vec![Placeholder, Placeholder],
            vec![Placeholder],
        )?;

        assert_eq!(
            unproject_plain_program(program).to_rendered_mlir("main", &LoweringOptions::new().without_pruning())?,
            indoc! {"
                module {
                  func.func @main(%arg0: tensor<f32>, %arg1: tensor<0xf64>) -> tensor<0xf64> {
                    %0 = stablehlo.convert %arg0 : (tensor<f32>) -> tensor<f64>
                    %1 = stablehlo.broadcast_in_dim %0, dims = [] : (tensor<f64>) -> tensor<0xf64>
                    %2 = stablehlo.divide %1, %arg1 : tensor<0xf64>
                    return %2 : tensor<0xf64>
                  }
                }
            "},
        );
        Ok(())
    }

    #[test]
    fn test_normalize_elementwise_input_preserves_bounds_on_promotion() -> Result<(), Error> {
        let context = MlirContext::new();
        let location = context.unknown_location();
        let input_type = ArrayType::new(DataType::I32, Shape::new(vec![dynamic_dimension("rows", Some(5))]));
        let output_type = input_type.clone().with_data_type(DataType::F64);
        let block = context.block(&[(input_type.lower(&context, location)?, location)]);
        let input = block.as_ref().argument(0)?.as_ref();
        let output = normalize_elementwise_input(input, &output_type, &mut block.as_ref(), &context, location)?;
        assert_eq!(output.r#type()?, output_type.lower(&context, location)?.as_ref());
        Ok(())
    }

    #[test]
    fn test_normalize_elementwise_input_rejects_incompatible_inputs() -> Result<(), Error> {
        let context = MlirContext::new();
        let location = context.unknown_location().as_ref();
        let token_type = context.stable_hlo_token_type()?;
        let matrix_type = ArrayType::new_static(DataType::F32, [2, 3]);
        let vector_type = ArrayType::new_static(DataType::F32, [3]);
        let block = context
            .block(&[(token_type.as_ref(), location), (matrix_type.lower(&context, location)?.as_ref(), location)]);
        let token = block.as_ref().argument(0)?.as_ref();
        let matrix = block.as_ref().argument(1)?.as_ref();
        assert!(matches!(
            normalize_elementwise_input(token, &vector_type, &mut block.as_ref(), &context, location),
            Err(Error::Lowering(LoweringError::UnsupportedOperation { operation, reason }))
                if operation == "elementwise input"
                    && reason == "elementwise operand has non-tensor MLIR type `!stablehlo.token`",
        ));
        assert!(matches!(
            normalize_elementwise_input(matrix, &vector_type, &mut block.as_ref(), &context, location),
            Err(Error::Lowering(LoweringError::UnsupportedOperation { operation, reason }))
                if operation == "elementwise input"
                    && reason == "cannot broadcast rank-2 elementwise operand to rank-1 output",
        ));
        Ok(())
    }

    #[test]
    fn test_normalize_elementwise_inputs() -> Result<(), Error> {
        let mut builder = PlainProgramBuilder::new();
        let scalar = builder.add_input(ArrayType::scalar(DataType::F32));
        let left = builder
            .add_input(ArrayType::new(DataType::F32, Shape::new(vec![Dimension::Static(3), Dimension::Static(1)])));
        let right = builder
            .add_input(ArrayType::new(DataType::F64, Shape::new(vec![Dimension::Static(1), Dimension::Static(4)])));
        let condition = builder.add_input(ArrayType::scalar(DataType::Boolean));
        let boolean_vector =
            builder.add_input(ArrayType::new(DataType::Boolean, Shape::new(vec![Dimension::Static(4)])));
        let divide = builder.add_instruction(DivOperation::new(), Vec::new(), vec![left, right], None)?[0];
        let atan2 = builder.add_instruction(Atan2Operation::new(), Vec::new(), vec![right, left], None)?[0];
        let compare = builder.add_instruction(
            CompareOperation::new(ComparisonDirection::GreaterThan),
            Vec::new(),
            vec![left, right],
            None,
        )?[0];
        let select =
            builder.add_instruction(SelectOperation::new(), Vec::new(), vec![condition, scalar, right], None)?[0];
        let and = builder.add_instruction(AndOperation::new(), Vec::new(), vec![condition, boolean_vector], None)?[0];
        let or = builder.add_instruction(OrOperation::new(), Vec::new(), vec![boolean_vector, condition], None)?[0];
        let xor = builder.add_instruction(XorOperation::new(), Vec::new(), vec![condition, boolean_vector], None)?[0];
        let program = builder.build::<Vec<ArrayConstant>, Vec<ArrayConstant>>(
            vec![divide, atan2, compare, select, and, or, xor],
            vec![Placeholder; 5],
            vec![Placeholder; 7],
        )?;
        let module = unproject_plain_program(program).to_rendered_mlir("main", &LoweringOptions::new())?;
        assert_eq!(
            module,
            indoc! {"
                module {
                  func.func @main(%arg0: tensor<f32>, %arg1: tensor<3x1xf32>, %arg2: tensor<1x4xf64>, \
                      %arg3: tensor<i1>, %arg4: tensor<4xi1>) -> (tensor<3x4xf64>, tensor<3x4xf64>, tensor<3x4xi1>, \
                      tensor<1x4xf64>, tensor<4xi1>, tensor<4xi1>, tensor<4xi1>) {
                    %0 = stablehlo.convert %arg1 : (tensor<3x1xf32>) -> tensor<3x1xf64>
                    %1 = stablehlo.broadcast_in_dim %0, dims = [0, 1] : (tensor<3x1xf64>) -> tensor<3x4xf64>
                    %2 = stablehlo.broadcast_in_dim %arg2, dims = [0, 1] : (tensor<1x4xf64>) -> tensor<3x4xf64>
                    %3 = stablehlo.divide %1, %2 : tensor<3x4xf64>
                    %4 = stablehlo.broadcast_in_dim %arg2, dims = [0, 1] : (tensor<1x4xf64>) -> tensor<3x4xf64>
                    %5 = stablehlo.convert %arg1 : (tensor<3x1xf32>) -> tensor<3x1xf64>
                    %6 = stablehlo.broadcast_in_dim %5, dims = [0, 1] : (tensor<3x1xf64>) -> tensor<3x4xf64>
                    %cst = stablehlo.constant dense<1.000000e+00> : tensor<f64>
                    %7 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f64>) -> tensor<3x4xf64>
                    %8 = stablehlo.bitcast_convert %4 : (tensor<3x4xf64>) -> tensor<3x4xui64>
                    %9 = stablehlo.bitcast_convert %7 : (tensor<3x4xf64>) -> tensor<3x4xui64>
                    %c = stablehlo.constant dense<9223372036854775807> : tensor<ui64>
                    %10 = stablehlo.broadcast_in_dim %c, dims = [] : (tensor<ui64>) -> tensor<3x4xui64>
                    %c_0 = stablehlo.constant dense<1> : tensor<ui64>
                    %11 = stablehlo.broadcast_in_dim %c_0, dims = [] : (tensor<ui64>) -> tensor<3x4xui64>
                    %c_1 = stablehlo.constant dense<4503599627370495> : tensor<ui64>
                    %12 = stablehlo.broadcast_in_dim %c_1, dims = [] : (tensor<ui64>) -> tensor<3x4xui64>
                    %13 = stablehlo.and %8, %10 : tensor<3x4xui64>
                    %14 = stablehlo.subtract %13, %11 : tensor<3x4xui64>
                    %15 = stablehlo.compare LT, %14, %12, UNSIGNED : (tensor<3x4xui64>, tensor<3x4xui64>) -> \
                        tensor<3x4xi1>
                    %16 = stablehlo.or %8, %9 : tensor<3x4xui64>
                    %17 = stablehlo.bitcast_convert %16 : (tensor<3x4xui64>) -> tensor<3x4xf64>
                    %18 = stablehlo.sign %17 : tensor<3x4xf64>
                    %19 = stablehlo.abs %17 : tensor<3x4xf64>
                    %20 = stablehlo.subtract %19, %7 : tensor<3x4xf64>
                    %21 = stablehlo.multiply %20, %18 : tensor<3x4xf64>
                    %cst_2 = stablehlo.constant dense<1.000000e+00> : tensor<f64>
                    %22 = stablehlo.broadcast_in_dim %cst_2, dims = [] : (tensor<f64>) -> tensor<3x4xf64>
                    %23 = stablehlo.bitcast_convert %6 : (tensor<3x4xf64>) -> tensor<3x4xui64>
                    %24 = stablehlo.bitcast_convert %22 : (tensor<3x4xf64>) -> tensor<3x4xui64>
                    %c_3 = stablehlo.constant dense<9223372036854775807> : tensor<ui64>
                    %25 = stablehlo.broadcast_in_dim %c_3, dims = [] : (tensor<ui64>) -> tensor<3x4xui64>
                    %c_4 = stablehlo.constant dense<1> : tensor<ui64>
                    %26 = stablehlo.broadcast_in_dim %c_4, dims = [] : (tensor<ui64>) -> tensor<3x4xui64>
                    %c_5 = stablehlo.constant dense<4503599627370495> : tensor<ui64>
                    %27 = stablehlo.broadcast_in_dim %c_5, dims = [] : (tensor<ui64>) -> tensor<3x4xui64>
                    %28 = stablehlo.and %23, %25 : tensor<3x4xui64>
                    %29 = stablehlo.subtract %28, %26 : tensor<3x4xui64>
                    %30 = stablehlo.compare LT, %29, %27, UNSIGNED : (tensor<3x4xui64>, tensor<3x4xui64>) -> \
                        tensor<3x4xi1>
                    %31 = stablehlo.or %23, %24 : tensor<3x4xui64>
                    %32 = stablehlo.bitcast_convert %31 : (tensor<3x4xui64>) -> tensor<3x4xf64>
                    %33 = stablehlo.sign %32 : tensor<3x4xf64>
                    %34 = stablehlo.abs %32 : tensor<3x4xf64>
                    %35 = stablehlo.subtract %34, %22 : tensor<3x4xf64>
                    %36 = stablehlo.multiply %35, %33 : tensor<3x4xf64>
                    %cst_6 = stablehlo.constant dense<4.4942328371557898E+307> : tensor<f64>
                    %37 = stablehlo.broadcast_in_dim %cst_6, dims = [] : (tensor<f64>) -> tensor<3x4xf64>
                    %38 = stablehlo.or %15, %30 : tensor<3x4xi1>
                    %39 = stablehlo.multiply %4, %37 : tensor<3x4xf64>
                    %40 = stablehlo.select %15, %21, %39 : tensor<3x4xi1>, tensor<3x4xf64>
                    %41 = stablehlo.select %38, %40, %4 : tensor<3x4xi1>, tensor<3x4xf64>
                    %42 = stablehlo.multiply %6, %37 : tensor<3x4xf64>
                    %43 = stablehlo.select %30, %36, %42 : tensor<3x4xi1>, tensor<3x4xf64>
                    %44 = stablehlo.select %38, %43, %6 : tensor<3x4xi1>, tensor<3x4xf64>
                    %45 = stablehlo.atan2 %41, %44 : tensor<3x4xf64>
                    %46 = stablehlo.convert %arg1 : (tensor<3x1xf32>) -> tensor<3x1xf64>
                    %47 = stablehlo.broadcast_in_dim %46, dims = [0, 1] : (tensor<3x1xf64>) -> tensor<3x4xf64>
                    %48 = stablehlo.broadcast_in_dim %arg2, dims = [0, 1] : (tensor<1x4xf64>) -> tensor<3x4xf64>
                    %49 = stablehlo.compare GT, %47, %48, FLOAT : (tensor<3x4xf64>, tensor<3x4xf64>) -> tensor<3x4xi1>
                    %50 = stablehlo.broadcast_in_dim %arg3, dims = [] : (tensor<i1>) -> tensor<1x4xi1>
                    %51 = stablehlo.convert %arg0 : (tensor<f32>) -> tensor<f64>
                    %52 = stablehlo.broadcast_in_dim %51, dims = [] : (tensor<f64>) -> tensor<1x4xf64>
                    %53 = stablehlo.select %50, %52, %arg2 : tensor<1x4xi1>, tensor<1x4xf64>
                    %54 = stablehlo.broadcast_in_dim %arg3, dims = [] : (tensor<i1>) -> tensor<4xi1>
                    %55 = stablehlo.and %54, %arg4 : tensor<4xi1>
                    %56 = stablehlo.broadcast_in_dim %arg3, dims = [] : (tensor<i1>) -> tensor<4xi1>
                    %57 = stablehlo.or %arg4, %56 : tensor<4xi1>
                    %58 = stablehlo.broadcast_in_dim %arg3, dims = [] : (tensor<i1>) -> tensor<4xi1>
                    %59 = stablehlo.xor %58, %arg4 : tensor<4xi1>
                    return %3, %45, %49, %53, %55, %57, %59 : tensor<3x4xf64>, tensor<3x4xf64>, tensor<3x4xi1>, \
                        tensor<1x4xf64>, tensor<4xi1>, tensor<4xi1>, tensor<4xi1>
                  }
                }
            "},
        );
        Ok(())
    }

    #[test]
    fn test_normalize_elementwise_inputs_executes_promoted_and_broadcast_operations() -> Result<(), Error> {
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let domain = ProjectedContext::<Session, ArrayType>::new(Session::builder().client(client).build()?);

        let scalar = f32_scalar(domain.parent(), &mesh, 2.0);
        let vector = f64_vector(domain.parent(), &mesh, &[1.0, 2.0, 4.0, 8.0]);

        let divide = domain.bind(DivOperation::new(), Vec::new(), &[scalar.clone(), vector.clone()])?;
        assert_eq!(read_first_shard::<f64>(client, &divide[0]), vec![2.0, 1.0, 0.5, 0.25]);

        let atan2 = domain.bind(Atan2Operation::new(), Vec::new(), &[vector.clone(), scalar.clone()])?;
        for (actual, expected) in read_first_shard::<f64>(client, &atan2[0]).into_iter().zip([
            1.0f64.atan2(2.0),
            2.0f64.atan2(2.0),
            4.0f64.atan2(2.0),
            8.0f64.atan2(2.0),
        ]) {
            assert!((actual - expected).abs() < 1e-12, "got {actual}, expected {expected}");
        }

        let compare = domain.bind(
            CompareOperation::new(ComparisonDirection::LessThan),
            Vec::new(),
            &[scalar.clone(), vector.clone()],
        )?;
        assert_eq!(read_booleans(client, &compare[0]), vec![false, false, true, true]);

        let select = domain.bind(
            SelectOperation::new(),
            Vec::new(),
            &[boolean_scalar(domain.parent(), &mesh, true), scalar, vector],
        )?;
        assert_eq!(read_first_shard::<f64>(client, &select[0]), vec![2.0, 2.0, 2.0, 2.0]);

        let boolean_vector = boolean_vector(domain.parent(), &mesh, &[true, false, true, false]);
        let and = domain.bind(
            AndOperation::new(),
            Vec::new(),
            &[boolean_scalar(domain.parent(), &mesh, true), boolean_vector],
        )?;
        assert_eq!(read_booleans(client, &and[0]), vec![true, false, true, false]);
        Ok(())
    }

    #[test]
    fn test_normalize_elementwise_inputs_bounded_broadcast() -> Result<(), Error> {
        let rows = dynamic_dimension("rows", Some(5));
        let columns = dynamic_dimension("columns", Some(5));
        let mut builder = PlainProgramBuilder::new();
        let row_values = builder.add_input(ArrayType::new(DataType::I32, Shape::new(vec![rows, 1.into()])));
        let column_values = builder.add_input(ArrayType::new(DataType::F64, Shape::new(vec![1.into(), columns])));
        let scalar = builder.add_input(ArrayType::scalar(DataType::F64));

        // The row operand promotes before it broadcasts. Each operand supplies one runtime extent, and adding a
        // scalar to the column operand exercises a broadcast with only one dynamic result dimension.
        let adjusted = builder.add_instruction(AddOperation::new(), Vec::new(), vec![scalar, column_values], None)?[0];
        let total = builder.add_instruction(AddOperation::new(), Vec::new(), vec![row_values, adjusted], None)?[0];
        let program = builder.build::<Vec<ArrayConstant>, Vec<ArrayConstant>>(
            vec![total],
            vec![Placeholder; 3],
            vec![Placeholder],
        )?;
        let program = unproject_plain_program(program);
        let inputs = [
            MixedValue::Integers(vec![2, -1, 99, 99], vec![4, 1]),
            MixedValue::Array(vec![10., 20., 30., 99.], vec![1, 4]),
            MixedValue::Array(vec![0.5], Vec::new()),
        ];
        let client = execution_client();
        assert_eq!(
            execute_mixed_program(client, &program, &inputs, &[2, 3], None)?,
            [
                MixedValue::Array(vec![12.5, 22.5, 32.5, 9.5, 19.5, 29.5], vec![2, 3]),
                MixedValue::Dimension(2),
                MixedValue::Dimension(3),
            ],
        );
        assert_eq!(
            execute_mixed_program(client, &program, &inputs, &[2, 0], None)?,
            [MixedValue::Array(Vec::new(), vec![2, 0]), MixedValue::Dimension(2), MixedValue::Dimension(0)],
        );
        Ok(())
    }

    #[test]
    fn test_normalize_elementwise_inputs_unbounded_broadcast() -> Result<(), Error> {
        let mut builder = PlainProgramBuilder::new();
        let rows = builder
            .add_input(ArrayType::new(DataType::F32, Shape::new(vec![dynamic_dimension("rows", None), 1.into()])));
        let columns = builder
            .add_input(ArrayType::new(DataType::F32, Shape::new(vec![1.into(), dynamic_dimension("columns", None)])));
        let scalar = builder.add_input(ArrayType::scalar(DataType::F32));

        // A scalar needs the column extent even when it is the only dynamic dimension. The cross broadcast then
        // combines the row and column extents and shares that shape between both expanding operands.
        let shifted = builder.add_instruction(AddOperation::new(), Vec::new(), vec![scalar, columns], None)?[0];
        let sum = builder.add_instruction(AddOperation::new(), Vec::new(), vec![rows, shifted], None)?[0];
        let program = builder.build::<Vec<ArrayConstant>, Vec<ArrayConstant>>(
            vec![sum],
            vec![Placeholder; 3],
            vec![Placeholder],
        )?;
        assert_eq!(
            unproject_plain_program(program).to_rendered_mlir("main", &LoweringOptions::new().without_pruning())?,
            indoc! {"
                module {
                  func.func @main(%arg0: tensor<?x1xf32>, %arg1: tensor<1x?xf32>, %arg2: tensor<f32>) -> \
                      tensor<?x?xf32> {
                    %c = stablehlo.constant dense<1> : tensor<i64>
                    %0 = stablehlo.get_dimension_size %arg1, dim = 1 : (tensor<1x?xf32>) -> tensor<i32>
                    %1 = stablehlo.convert %0 : (tensor<i32>) -> tensor<i64>
                    %2 = stablehlo.reshape %c : (tensor<i64>) -> tensor<1xi64>
                    %3 = stablehlo.reshape %1 : (tensor<i64>) -> tensor<1xi64>
                    %4 = stablehlo.concatenate %2, %3, dim = 0 : (tensor<1xi64>, tensor<1xi64>) -> tensor<2xi64>
                    %5 = stablehlo.dynamic_broadcast_in_dim %arg2, %4, dims = [] : \
                        (tensor<f32>, tensor<2xi64>) -> tensor<?x?xf32>
                    %cast = tensor.cast %5 : tensor<?x?xf32> to tensor<1x?xf32>
                    %6 = stablehlo.add %cast, %arg1 : tensor<1x?xf32>
                    %7 = stablehlo.get_dimension_size %arg0, dim = 0 : (tensor<?x1xf32>) -> tensor<i32>
                    %8 = stablehlo.convert %7 : (tensor<i32>) -> tensor<i64>
                    %9 = stablehlo.get_dimension_size %6, dim = 1 : (tensor<1x?xf32>) -> tensor<i32>
                    %10 = stablehlo.convert %9 : (tensor<i32>) -> tensor<i64>
                    %11 = stablehlo.reshape %8 : (tensor<i64>) -> tensor<1xi64>
                    %12 = stablehlo.reshape %10 : (tensor<i64>) -> tensor<1xi64>
                    %13 = stablehlo.concatenate %11, %12, dim = 0 : (tensor<1xi64>, tensor<1xi64>) -> tensor<2xi64>
                    %14 = stablehlo.dynamic_broadcast_in_dim %arg0, %13, dims = [0, 1] : \
                        (tensor<?x1xf32>, tensor<2xi64>) -> tensor<?x?xf32>
                    %15 = stablehlo.dynamic_broadcast_in_dim %6, %13, dims = [0, 1] : \
                        (tensor<1x?xf32>, tensor<2xi64>) -> tensor<?x?xf32>
                    %16 = stablehlo.add %14, %15 : tensor<?x?xf32>
                    return %16 : tensor<?x?xf32>
                  }
                }
            "},
        );
        Ok(())
    }

    #[test]
    fn test_normalize_elementwise_inputs_unreduced_values() {
        // A scalar input is broadcast to the shape of the vector, and an `f32` input is converted to `f64`, before the
        // operation. Both are computed by each device on its own contribution, so they are unreduced like the inputs
        // of the operation.
        let mut modules = Vec::new();
        for (operation, inputs, kind) in [
            (UnreducedOperation::Max, UnreducedInputs::VectorAndScalar, UnreducedKind::Max),
            (UnreducedOperation::Min, UnreducedInputs::VectorAndScalar, UnreducedKind::Min),
            (UnreducedOperation::Add, UnreducedInputs::VectorAndScalar, UnreducedKind::Sum),
            (UnreducedOperation::Add, UnreducedInputs::VectorAndF64Vector, UnreducedKind::Sum),
        ] {
            let (module, outcomes, expected_outcomes) =
                lower_unreduced_application(&UnreducedRow(operation, inputs), &inputs.inputs(kind))
                    .unwrap()
                    .into_parts();
            assert_eq!(outcomes, expected_outcomes, "{operation:?} of {inputs:?} with {kind}");
            modules.push(module);
        }
        assert_eq!(
            modules,
            [
                indoc! {r#"
                    module {
                      sdy.mesh @mesh = <["x"=2]>
                      func.func @main(%arg0: tensor<4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}], unreduced=max{"x"}>}, %arg1: tensor<f32> {sdy.sharding = #sdy.sharding<@mesh, [], unreduced=max{"x"}>}) -> (tensor<4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}], unreduced=max{"x"}>}) {
                        %0 = stablehlo.broadcast_in_dim %arg1, dims = [] : (tensor<f32>) -> tensor<4xf32>
                        %1 = sdy.sharding_constraint %0 <@mesh, [{}], unreduced=max{"x"}> : tensor<4xf32>
                        %2 = stablehlo.compare GT, %arg0, %1, FLOAT : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xi1>
                        %3 = sdy.sharding_constraint %2 <@mesh, [{}], unreduced=max{"x"}> : tensor<4xi1>
                        %4 = stablehlo.select %3, %arg0, %1 : tensor<4xi1>, tensor<4xf32>
                        %5 = sdy.sharding_constraint %4 <@mesh, [{}], unreduced=max{"x"}> : tensor<4xf32>
                        %6 = stablehlo.negate %arg0 : tensor<4xf32>
                        %7 = sdy.sharding_constraint %6 <@mesh, [{}], unreduced=max{"x"}> : tensor<4xf32>
                        %8 = stablehlo.compare EQ, %arg0, %1, FLOAT : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xi1>
                        %9 = sdy.sharding_constraint %8 <@mesh, [{}], unreduced=max{"x"}> : tensor<4xi1>
                        %10 = stablehlo.compare EQ, %arg0, %7, FLOAT : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xi1>
                        %11 = sdy.sharding_constraint %10 <@mesh, [{}], unreduced=max{"x"}> : tensor<4xi1>
                        %12 = stablehlo.and %9, %11 : tensor<4xi1>
                        %13 = sdy.sharding_constraint %12 <@mesh, [{}], unreduced=max{"x"}> : tensor<4xi1>
                        %14 = stablehlo.add %arg0, %1 : tensor<4xf32>
                        %15 = sdy.sharding_constraint %14 <@mesh, [{}], unreduced=max{"x"}> : tensor<4xf32>
                        %16 = stablehlo.select %13, %15, %5 : tensor<4xi1>, tensor<4xf32>
                        %17 = sdy.sharding_constraint %16 <@mesh, [{}], unreduced=max{"x"}> : tensor<4xf32>
                        %18 = stablehlo.compare NE, %arg0, %arg0, FLOAT : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xi1>
                        %19 = sdy.sharding_constraint %18 <@mesh, [{}], unreduced=max{"x"}> : tensor<4xi1>
                        %20 = stablehlo.compare NE, %1, %1, FLOAT : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xi1>
                        %21 = sdy.sharding_constraint %20 <@mesh, [{}], unreduced=max{"x"}> : tensor<4xi1>
                        %22 = stablehlo.select %21, %1, %17 : tensor<4xi1>, tensor<4xf32>
                        %23 = sdy.sharding_constraint %22 <@mesh, [{}], unreduced=max{"x"}> : tensor<4xf32>
                        %24 = stablehlo.select %19, %arg0, %23 : tensor<4xi1>, tensor<4xf32>
                        %25 = sdy.sharding_constraint %24 <@mesh, [{}], unreduced=max{"x"}> : tensor<4xf32>
                        return %25 : tensor<4xf32>
                      }
                    }
                "#},
                indoc! {r#"
                    module {
                      sdy.mesh @mesh = <["x"=2]>
                      func.func @main(%arg0: tensor<4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}], unreduced=min{"x"}>}, %arg1: tensor<f32> {sdy.sharding = #sdy.sharding<@mesh, [], unreduced=min{"x"}>}) -> (tensor<4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}], unreduced=min{"x"}>}) {
                        %0 = stablehlo.broadcast_in_dim %arg1, dims = [] : (tensor<f32>) -> tensor<4xf32>
                        %1 = sdy.sharding_constraint %0 <@mesh, [{}], unreduced=min{"x"}> : tensor<4xf32>
                        %2 = stablehlo.compare LT, %arg0, %1, FLOAT : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xi1>
                        %3 = sdy.sharding_constraint %2 <@mesh, [{}], unreduced=min{"x"}> : tensor<4xi1>
                        %4 = stablehlo.select %3, %arg0, %1 : tensor<4xi1>, tensor<4xf32>
                        %5 = sdy.sharding_constraint %4 <@mesh, [{}], unreduced=min{"x"}> : tensor<4xf32>
                        %6 = stablehlo.negate %arg0 : tensor<4xf32>
                        %7 = sdy.sharding_constraint %6 <@mesh, [{}], unreduced=min{"x"}> : tensor<4xf32>
                        %8 = stablehlo.compare EQ, %arg0, %1, FLOAT : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xi1>
                        %9 = sdy.sharding_constraint %8 <@mesh, [{}], unreduced=min{"x"}> : tensor<4xi1>
                        %10 = stablehlo.compare EQ, %arg0, %7, FLOAT : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xi1>
                        %11 = sdy.sharding_constraint %10 <@mesh, [{}], unreduced=min{"x"}> : tensor<4xi1>
                        %12 = stablehlo.and %9, %11 : tensor<4xi1>
                        %13 = sdy.sharding_constraint %12 <@mesh, [{}], unreduced=min{"x"}> : tensor<4xi1>
                        %14 = stablehlo.subtract %7, %1 : tensor<4xf32>
                        %15 = sdy.sharding_constraint %14 <@mesh, [{}], unreduced=min{"x"}> : tensor<4xf32>
                        %16 = stablehlo.negate %15 : tensor<4xf32>
                        %17 = sdy.sharding_constraint %16 <@mesh, [{}], unreduced=min{"x"}> : tensor<4xf32>
                        %18 = stablehlo.select %13, %17, %5 : tensor<4xi1>, tensor<4xf32>
                        %19 = sdy.sharding_constraint %18 <@mesh, [{}], unreduced=min{"x"}> : tensor<4xf32>
                        %20 = stablehlo.compare NE, %arg0, %arg0, FLOAT : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xi1>
                        %21 = sdy.sharding_constraint %20 <@mesh, [{}], unreduced=min{"x"}> : tensor<4xi1>
                        %22 = stablehlo.compare NE, %1, %1, FLOAT : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xi1>
                        %23 = sdy.sharding_constraint %22 <@mesh, [{}], unreduced=min{"x"}> : tensor<4xi1>
                        %24 = stablehlo.select %23, %1, %19 : tensor<4xi1>, tensor<4xf32>
                        %25 = sdy.sharding_constraint %24 <@mesh, [{}], unreduced=min{"x"}> : tensor<4xf32>
                        %26 = stablehlo.select %21, %arg0, %25 : tensor<4xi1>, tensor<4xf32>
                        %27 = sdy.sharding_constraint %26 <@mesh, [{}], unreduced=min{"x"}> : tensor<4xf32>
                        return %27 : tensor<4xf32>
                      }
                    }
                "#},
                indoc! {r#"
                    module {
                      sdy.mesh @mesh = <["x"=2]>
                      func.func @main(%arg0: tensor<4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}], unreduced={"x"}>}, %arg1: tensor<f32> {sdy.sharding = #sdy.sharding<@mesh, [], unreduced={"x"}>}) -> (tensor<4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}], unreduced={"x"}>}) {
                        %0 = stablehlo.broadcast_in_dim %arg1, dims = [] : (tensor<f32>) -> tensor<4xf32>
                        %1 = sdy.sharding_constraint %0 <@mesh, [{}], unreduced={"x"}> : tensor<4xf32>
                        %2 = stablehlo.add %arg0, %1 : tensor<4xf32>
                        %3 = sdy.sharding_constraint %2 <@mesh, [{}], unreduced={"x"}> : tensor<4xf32>
                        return %3 : tensor<4xf32>
                      }
                    }
                "#},
                indoc! {r#"
                    module {
                      sdy.mesh @mesh = <["x"=2]>
                      func.func @main(%arg0: tensor<4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}], unreduced={"x"}>}, %arg1: tensor<4xf64> {sdy.sharding = #sdy.sharding<@mesh, [{}], unreduced={"x"}>}) -> (tensor<4xf64> {sdy.sharding = #sdy.sharding<@mesh, [{}], unreduced={"x"}>}) {
                        %0 = stablehlo.convert %arg0 : (tensor<4xf32>) -> tensor<4xf64>
                        %1 = sdy.sharding_constraint %0 <@mesh, [{}], unreduced={"x"}> : tensor<4xf64>
                        %2 = stablehlo.add %1, %arg1 : tensor<4xf64>
                        %3 = sdy.sharding_constraint %2 <@mesh, [{}], unreduced={"x"}> : tensor<4xf64>
                        return %3 : tensor<4xf64>
                      }
                    }
                "#},
            ],
        );
    }

    #[test]
    fn test_normalize_elementwise_inputs_rejects_incompatible_shapes() -> Result<(), Error> {
        let context = MlirContext::new();
        let location = context.unknown_location();
        let scalar_type = ArrayType::scalar(DataType::F64);
        let cube_type = ArrayType::new_static(DataType::F64, [2, 2, 2]);
        let output_type = ArrayType::new(
            DataType::F64,
            Shape::new(vec![dynamic_dimension("rows", Some(5)), dynamic_dimension("columns", Some(5))]),
        );
        let block = context.block(&[
            (scalar_type.lower(&context, location)?, location),
            (cube_type.lower(&context, location)?, location),
            (output_type.lower(&context, location)?, location),
        ]);
        let scalar = block.as_ref().argument(0)?.as_ref();
        let cube = block.as_ref().argument(1)?.as_ref();
        let matrix = block.as_ref().argument(2)?.as_ref();

        // Each dynamic axis must come from an input, and the output rank must accommodate both inputs.
        let result = normalize_elementwise_inputs(
            "elementwise",
            [scalar, scalar],
            &[scalar_type.clone(), scalar_type],
            [&output_type; 2],
            &mut block.as_ref(),
            &context,
            location,
        );
        assert!(matches!(
            result,
            Err(Error::Lowering(LoweringError::UnsupportedOperation { operation, reason }))
                if operation == "elementwise"
                    && reason == "cannot recover `elementwise` output axis 0 extent from its inputs",
        ));
        let result = normalize_elementwise_inputs(
            "elementwise",
            [cube, matrix],
            &[cube_type, output_type.clone()],
            [&output_type; 2],
            &mut block.as_ref(),
            &context,
            location,
        );
        assert!(matches!(
            result,
            Err(Error::Lowering(LoweringError::UnsupportedOperation { operation, reason }))
                if operation == "elementwise"
                    && reason == "cannot broadcast rank-3 `elementwise` input to rank-2 output",
        ));
        Ok(())
    }

    #[test]
    fn test_normalize_binary_elementwise_inputs() -> Result<(), Error> {
        // Both inputs normalize to the single output type after the input and output counts are checked.
        let context = MlirContext::new();
        let location = context.unknown_location();
        let left_type = ArrayType::new_static(DataType::F32, [3, 1]);
        let right_type = ArrayType::new_static(DataType::F64, [1, 4]);
        let output_type = ArrayType::new_static(DataType::F64, [3, 4]);
        let block = context.block(&[
            (left_type.lower(&context, location)?, location),
            (right_type.lower(&context, location)?, location),
        ]);
        let left = block.as_ref().argument(0)?.as_ref();
        let right = block.as_ref().argument(1)?.as_ref();
        let input_types = [left_type, right_type];
        let output_types = [output_type.clone()];
        let [left, right] = normalize_binary_elementwise_inputs(
            &[left, right],
            &input_types,
            &output_types,
            &mut block.as_ref(),
            &context,
            location,
        )?;
        assert_eq!(left.r#type()?, output_type.lower(&context, location)?.as_ref());
        assert_eq!(right.r#type()?, output_type.lower(&context, location)?.as_ref());
        assert_eq!(
            normalize_binary_elementwise_inputs(
                &[left],
                &input_types,
                &output_types,
                &mut block.as_ref(),
                &context,
                location,
            ),
            Err(Error::from(ProgramError::InvalidInputCount { expected: 2, actual: 1 })),
        );
        assert_eq!(
            normalize_binary_elementwise_inputs(
                &[left, right],
                &input_types,
                &[output_type.clone(), output_type],
                &mut block.as_ref(),
                &context,
                location,
            ),
            Err(Error::from(ProgramError::InvalidOutputCount { expected: 1, actual: 2 })),
        );
        Ok(())
    }

    #[test]
    fn test_normalize_binary_elementwise_inputs_shared_dynamic_dimensions() -> Result<(), Error> {
        // Both inputs have the same logical rows and columns. Promotion and sharing their extents must preserve
        // the distinct payloads and exclude the padding at the end of each row.
        let shape = Shape::new(vec![dynamic_dimension("rows", Some(3)), dynamic_dimension("columns", Some(4))]);
        let mut builder = PlainProgramBuilder::new();
        let left = builder.add_input(ArrayType::new(DataType::I32, shape.clone()));
        let right = builder.add_input(ArrayType::new(DataType::F64, shape));
        let sum = builder.add_instruction(AddOperation::new(), Vec::new(), vec![left, right], None)?[0];
        let program = unproject_plain_program(builder.build(vec![sum], vec![Placeholder; 2], vec![Placeholder])?);
        let inputs = [
            MixedValue::Integers(vec![1, 2, 99, 3, 4, 99], vec![2, 3]),
            MixedValue::Array(vec![0.5, 1.5, 99.0, 2.5, 3.5, 99.0], vec![2, 3]),
        ];
        let client = execution_client();
        assert_eq!(
            execute_mixed_program(client, &program, &inputs, &[2, 2, 2, 2], None)?,
            [
                MixedValue::Array(vec![1.5, 3.5, 5.5, 7.5], vec![2, 2]),
                MixedValue::Dimension(2),
                MixedValue::Dimension(2),
            ],
        );
        assert_eq!(
            execute_mixed_program(client, &program, &inputs, &[0, 1, 0, 1], None)?,
            [MixedValue::Array(Vec::new(), vec![0, 1]), MixedValue::Dimension(0), MixedValue::Dimension(1)],
        );
        Ok(())
    }

    #[test]
    fn test_lower_subnormal_fraction() -> Result<(), Error> {
        // Subnormals of both signs decode exactly to their fractions of the smallest normal value, and a negative zero
        // stays a negative zero.
        let context = MlirContext::new();
        let location = context.unknown_location();
        let module = context.module(location)?;
        let float_type = ArrayType::new_static(DataType::F32, [4]);
        let float_tensor_type = float_type.lower(&context, location)?;
        let bits_tensor_type = float_type.clone().with_data_type(DataType::U32).lower(&context, location)?;
        let block = context.block(&[(float_tensor_type, location)]);
        let mut body = block.as_ref();
        let input = body.argument(0)?.as_ref();
        let bits = body
            .append_operation(stable_hlo::bitcast_convert(input, bits_tensor_type, location)?)?
            .result(0)?
            .as_ref();
        let one = float_type.lower_f64_splat(1.0, &mut body, location)?;
        let one_bits = body
            .append_operation(stable_hlo::bitcast_convert(one, bits_tensor_type, location)?)?
            .result(0)?
            .as_ref();
        let fraction = lower_subnormal_fraction(bits, one_bits, one, float_tensor_type, &mut body, location.as_ref())?;
        body.append_operation(func::r#return(&[fraction], location)?)?;
        let mut region = context.region();
        region.append_block(block)?;
        let attributes = func::FuncAttributes {
            arguments: vec![float_tensor_type.into()],
            results: vec![float_tensor_type.into()],
            ..Default::default()
        };
        module.body()?.append_operation(func::func("main", attributes, region, location)?)?;
        let inputs = [0x0000_0001, 0x0040_0000, 0x807f_ffff, 0x8000_0000].map(f32::from_bits);
        let outputs = execute_inputs_on_cpu_devices::<1>(module.to_string(), &[(&[4], [&inputs])]);
        assert_eq!(
            outputs[0].iter().map(|output| output.to_bits()).collect::<Vec<_>>(),
            [2f32.powi(-23), 0.5, -(1.0 - 2f32.powi(-23)), -0.0].map(f32::to_bits),
        );
        Ok(())
    }

    #[test]
    fn test_lower_promoted_inputs() -> Result<(), Error> {
        let client = execution_client();
        let session = Session::builder().client(client).build()?;
        let mesh = domain_mesh(client, "x", 1);

        // A set signed one-bit input is -1 when it widens, where the predicate carrier alone would give +1.
        let bits = replicated_array(&session, &mesh, DataType::I1, &[2], &[1, 0]);
        let zero = replicated_array(&session, &mesh, DataType::I8, &[], &[0]);
        assert_eq!(
            bits.compare(&zero, ComparisonDirection::LessThan)?.copy_to_host()?.elements::<bool>()?,
            [true, false],
        );

        // An integer rounds once to a promoted floating-point type. This one lies just above the midpoint of two `BF16`
        // values, which rounding to `F32` first would turn into a tie.
        let integer = (1u64 << 60) + (1u64 << 52) + 1;
        let integer = replicated_array(&session, &mesh, DataType::U64, &[1], &values_to_bytes(&[integer]));
        let rounded = replicated_array(&session, &mesh, DataType::BF16, &[1], &values_to_bytes(&[0x5d81u16]));
        assert_eq!(integer.compare(&rounded, ComparisonDirection::Equal)?.copy_to_host()?.elements::<bool>()?, [true]);
        Ok(())
    }

    #[test]
    fn test_broadcast_scalar_like() -> Result<(), Error> {
        let context = MlirContext::new();
        let location = context.unknown_location();
        let module = context.module(location)?;
        let block = context.block_with_no_arguments();
        let mut body = block.as_ref();
        let exemplar_type = ArrayType::new(DataType::F64, Shape::new(vec![dynamic_dimension("n", Some(6))]));
        let storage = exemplar_type.physical_bound_type()?.lower_f64_splat(0.0, &mut body, location)?;
        let size_type = ArrayType::scalar(DataType::I32);
        let size = size_type.lower_i64_splat(3, &mut body, location)?;
        let exemplar = body
            .append_operation(stable_hlo::set_dimension_size(
                storage,
                size,
                exemplar_type.lower(&context, location)?,
                0,
                location,
            )?)?
            .result(0)?
            .as_ref();
        let scalar = ArrayType::scalar(DataType::F64).lower_f64_splat(1.0, &mut body, location)?;
        let splat = broadcast_scalar_like(scalar, exemplar, &exemplar_type, &mut body, location.as_ref())?;

        // Read the extent of the splat itself, because an elementwise consumer of the splat and the exemplar could
        // recover the extent from the exemplar and hide a splat that lost it.
        let size = body.append_operation(stable_hlo::get_dimension_size(splat, 0, location)?)?.result(0)?.as_ref();
        body.append_operation(func::r#return(&[size], location)?)?;
        let mut region = context.region();
        region.append_block(block)?;
        let attributes =
            func::FuncAttributes { results: vec![size_type.lower(&context, location)?.into()], ..Default::default() };
        module.body()?.append_operation(func::func("main", attributes, region, location)?)?;
        let client = execution_client();
        let executable = client.compile(
            &PjrtProgram::Mlir { bytecode: module.to_string().into_bytes() },
            &test_compilation_options(client, None),
        )?;
        let outputs = executable
            .execute(vec![ExecutionDeviceInputs::default()], Vec::new(), 0, None, None, None, None, &[])?
            .block_until_ready()?;
        assert_eq!(outputs[0].outputs[0].copy_to_host(None)?.r#await()?.as_slice(), 3i32.to_ne_bytes());
        Ok(())
    }
}
