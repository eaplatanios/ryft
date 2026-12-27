use serde::{Deserialize, Serialize};

use ryft_macros::Operation;

use crate::arrays::arrays::{Array, SerializedArray};
use crate::arrays::dimensions::DimensionValue;
use crate::arrays::ir::ArrayIrValue;
use crate::arrays::references::ArrayReferenceTransform;
use crate::arrays::sharding::meshes::LogicalMesh;
use crate::arrays::types::arrays::{ArrayMemberType, ArrayType, SerializedArrayType};
use crate::arrays::types::dimensions::{DimensionMemberType, DimensionType, SerializedDimension};
use crate::arrays::types::ir::{ArrayIrType, SerializedArrayIrType};
use crate::contexts::Context;
use crate::macros::check_count;
use crate::operations::{
    AbsOperation, Add, AddOperation, AndOperation, ArgMaxOperation, ArgMinOperation, ArithmeticOperations, Assert,
    AssertOperation, Atan2Operation, AxisIndexOperation, BitManipulationOperations, BroadcastLikeOperation,
    BroadcastOperation, COMPOSITE_TRANSPOSE_OPERATION_NAME, CallOperation, CallOperationKey, Capability, CastOperation,
    CeilOperation, CholeskyOperation, ClampOperation, CollectiveOperations, Compare, CompareOperation,
    ComplexOperation, ComplexOperations, CompositeConversion, CompositeOperation, CompositeOperationKey,
    CompositeTransposeOperation, ConcatenateOperation, ConditionOperation, ConjugateOperation, ConstantOperation,
    ConstantOperations, ConstrainShardingOperation, ConvertElementTypeOperation, CosOperation,
    CountLeadingZerosOperation, Cumulative, CumulativeOperation, CustomCall, CustomCallOperation,
    CustomCallOperationKey, DimensionAddOperation, DimensionArithmeticKey, DimensionDivOperation, DimensionFromScalar,
    DimensionFromScalarOperation, DimensionMaxOperation, DimensionMaximum, DimensionMinOperation, DimensionMinimum,
    DimensionMulOperation, DimensionPow, DimensionPowOperation, DimensionRemOperation, DimensionSize,
    DimensionSizeOperation, DimensionSubOperation, DimensionToScalar, DimensionToScalarOperation, Div, DivOperation,
    DotOperation, DotOperations, Dropout, DropoutOperation, DynamicBroadcastOperation, DynamicManipulationOperations,
    DynamicReshapeOperation, DynamicRngBitGenerator, DynamicSliceOperation, DynamicUpdateSliceOperation, Einsum, Erf,
    ErfOperation, ExpM1Operation, ExpOperation, ExponentialOperations, ExtremaOperations, FillLikeOperation,
    FloorOperation, GatherOperation, GuardOperation, GuardOperationKey, HermitianEigendecompositionOperation,
    ImaginaryOperation, IotaLikeOperation, IotaOperation, LiftedCustomRules, LinearAlgebraOperations,
    LinearCallOperation, Ln1pOperation, LogAddExpOperation, LogOperation, LogicalOperations, LogisticOperation,
    ManipulationOperations, MaxOperation, MinOperation, Mul, MulOperation, NegOperation, NotOperation,
    OneLikeOperation, OneOperation, OrOperation, PadOperation, ParallelAllGatherOperation, ParallelAllToAllOperation,
    ParallelBroadcastOperation, ParallelCastOperation, ParallelPermuteOperation, ParallelRaggedAllToAllOperation,
    ParallelReduceOperation, ParallelSumScatterOperation, ParallelVaryOperation, Place, PlaceOperation, Placed,
    PowOperation, Print, PrintOperation, QrOperation, REMATERIALIZE_OPERATION_NAME, RaggedDotOperation, RealOperation,
    ReduceOperation, ReducePrecisionOperation, ReductionOperations, ReferenceAddUpdateOperation,
    ReferenceAtomicAddUpdateOperation, ReferenceFreezeOperation, ReferenceNewOperation, ReferenceOperations,
    ReferenceReadOperation, ReferenceSwapOperation, ReferenceWriteOperation, Rem, RemOperation, RematerializeOperation,
    ReshapeOperation, ReshardOperation, ReverseOperation, RngBitGenerator, RngBitGeneratorOperation, RoundOperation,
    RoundingOperations, RsqrtOperation, SaturatingSub, SaturatingSubOperation, ScaledDotOperation, ScanOperation,
    ScatterOperation, Select, SelectOperation, SerializedBroadcastOperation, SerializedCastOperation,
    SerializedGatherOperation, SerializedIotaOperation, SerializedReshapeOperation, SerializedRngBitGeneratorOperation,
    SerializedScanOperation, SerializedShardMapOperation, SerializedSliceOperation, ShardMapOperation,
    ShardingOperations, ShiftOperation, SignOperation, SinOperation, SingularValueDecompositionOperation,
    SliceOperation, Softmax, Sort, SortOperation, SqrtOperation, StopGradient, StopGradientOperation, Sub,
    SubOperation, Tag, TagOperation, TanOperation, TanhOperation, TransferToMemoryOperation, TransposeOperation,
    TriangularSolveOperation, TrigonometricOperations, UpdateSliceOperation, WhileOperation, XorOperation,
    ZeroLikeOperation, ZeroOperation, decode_dimension_arithmetic, encode_dimension_arithmetic,
    encode_dimension_arithmetic_key,
};
use crate::partial::{
    PartialEvaluationContext, PartialEvaluationDriver, PartialEvaluationValue, PartiallyEvaluatableOperation,
    ResidualDemandSplit,
};
use crate::programs::serialization::{
    SerializableOperation, SerializationDecoder, SerializationEncoder, SerializationError,
};
use crate::programs::{
    AttachedRegions, Operation, OperationProjection, OperationProvider, ProgramError, RegionRef, SemanticKeyEncoder,
    SemanticKeyOperation, TypeError, Typed, Value, ValueProjection,
};
use crate::tracing::TracingContext;

/// [`Operation`] family for ordinary staged [`Program`](crate::Program)s over [`Array`]s.
#[derive(Clone, Debug, Operation)]
#[ryft(dispatch(identity, partial_evaluation, batching, differentiation, transposition))]
pub enum ArrayOperation<V: Value<Type = ArrayType>> {
    Zero(ZeroOperation<ArrayType>),
    ZeroLike(ZeroLikeOperation<ArrayType>),
    One(OneOperation<ArrayType>),
    OneLike(OneLikeOperation<ArrayType>),
    Constant(ConstantOperation<Array>),
    Iota(IotaOperation<ArrayType>),
    FillLike(FillLikeOperation<ArrayType>),
    IotaLike(IotaLikeOperation<ArrayType>),
    Min(MinOperation<ArrayType>),
    Max(MaxOperation<ArrayType>),
    Clamp(ClampOperation<ArrayType>),
    Sign(SignOperation<ArrayType>),
    Neg(NegOperation<ArrayType>),
    Abs(AbsOperation<ArrayType>),
    Add(AddOperation<ArrayType>),
    Sub(SubOperation<ArrayType>),
    SaturatingSub(SaturatingSubOperation<ArrayType>),
    Mul(MulOperation<ArrayType>),
    Div(DivOperation<ArrayType>),
    Rem(RemOperation<ArrayType>),
    Pow(PowOperation<ArrayType>),
    Sqrt(SqrtOperation<ArrayType>),
    Rsqrt(RsqrtOperation<ArrayType>),
    Sin(SinOperation<ArrayType>),
    Cos(CosOperation<ArrayType>),
    Tan(TanOperation<ArrayType>),
    Tanh(TanhOperation<ArrayType>),
    Atan2(Atan2Operation<ArrayType>),
    Exp(ExpOperation<ArrayType>),
    ExpM1(ExpM1Operation<ArrayType>),
    Log(LogOperation<ArrayType>),
    Ln1p(Ln1pOperation<ArrayType>),
    LogAddExp(LogAddExpOperation<ArrayType>),
    Logistic(LogisticOperation<ArrayType>),
    Erf(ErfOperation<ArrayType>),
    Floor(FloorOperation<ArrayType>),
    Ceil(CeilOperation<ArrayType>),
    Round(RoundOperation<ArrayType>),
    Not(NotOperation<ArrayType>),
    And(AndOperation<ArrayType>),
    Or(OrOperation<ArrayType>),
    Xor(XorOperation<ArrayType>),
    Shift(ShiftOperation<ArrayType>),
    CountLeadingZeros(CountLeadingZerosOperation<ArrayType>),
    Complex(ComplexOperation<ArrayType>),
    Real(RealOperation<ArrayType>),
    Imaginary(ImaginaryOperation<ArrayType>),
    Conjugate(ConjugateOperation<ArrayType>),
    Reduce(ReduceOperation),
    ArgMax(ArgMaxOperation),
    ArgMin(ArgMinOperation),
    Cumulative(CumulativeOperation),
    Sort(SortOperation),
    Dot(DotOperation),
    RaggedDot(RaggedDotOperation),
    ScaledDot(ScaledDotOperation),
    TriangularSolve(TriangularSolveOperation),
    Cholesky(CholeskyOperation),
    Qr(QrOperation),
    HermitianEigendecomposition(HermitianEigendecompositionOperation),
    SingularValueDecomposition(SingularValueDecompositionOperation),
    #[ryft(collective, lockstep)]
    AxisIndex(AxisIndexOperation),
    #[ryft(collective, lockstep)]
    ParallelReduce(ParallelReduceOperation),
    #[ryft(collective, lockstep)]
    ParallelVary(ParallelVaryOperation),
    #[ryft(collective, lockstep)]
    ParallelCast(ParallelCastOperation),
    #[ryft(collective, lockstep)]
    ParallelAllGather(ParallelAllGatherOperation),
    #[ryft(collective, lockstep)]
    ParallelSumScatter(ParallelSumScatterOperation),
    #[ryft(collective, lockstep)]
    ParallelPermute(ParallelPermuteOperation),
    #[ryft(collective, lockstep)]
    ParallelBroadcast(ParallelBroadcastOperation),
    #[ryft(collective, lockstep)]
    ParallelAllToAll(ParallelAllToAllOperation),
    #[ryft(collective, lockstep)]
    ParallelRaggedAllToAll(ParallelRaggedAllToAllOperation),
    Compare(CompareOperation<ArrayType>),
    Select(SelectOperation<ArrayType>),
    Transpose(TransposeOperation),
    Reverse(ReverseOperation),
    Reshape(ReshapeOperation),
    Broadcast(BroadcastOperation),
    BroadcastLike(BroadcastLikeOperation),
    Pad(PadOperation<ArrayType>),
    Concatenate(ConcatenateOperation<ArrayType>),
    Gather(GatherOperation),
    Scatter(ScatterOperation),
    Slice(SliceOperation),
    UpdateSlice(UpdateSliceOperation),
    DynamicSlice(DynamicSliceOperation),
    DynamicUpdateSlice(DynamicUpdateSliceOperation),
    ConvertElementType(ConvertElementTypeOperation<ArrayType>),
    ReducePrecision(ReducePrecisionOperation<ArrayType>),
    TransferToMemory(TransferToMemoryOperation),
    Place(PlaceOperation),
    Reshard(ReshardOperation),
    ConstrainSharding(ConstrainShardingOperation),
    Condition(ConditionOperation<ArrayType>),
    While(WhileOperation<ArrayType>),
    Scan(ScanOperation<ArrayType>),
    StopGradient(StopGradientOperation<ArrayType>),
    Tag(TagOperation<ArrayType>),
    #[ryft(lockstep)]
    Rematerialize(RematerializeOperation<ArrayType>),
    #[ryft(lockstep)]
    LinearCall(LinearCallOperation<ArrayType>),
    RngBitGenerator(RngBitGeneratorOperation<ArrayType>),
    Dropout(DropoutOperation),
    Print(PrintOperation<ArrayType>),
    Assert(AssertOperation<ArrayType>),
    Guard(GuardOperation<ArrayType>),
    Cast(CastOperation<ArrayType>),
    CustomCall(CustomCallOperation),
    #[ryft(collective, composite, lockstep)]
    Composite(CompositeOperation<V, ArrayOperation<V>>),
    #[ryft(collective)]
    CompositeTranspose(CompositeTransposeOperation<V, ArrayOperation<V>>),
}

impl<V: Value<Type = ArrayType>> ArrayOperation<V> {
    /// Partially evaluates this member through its enclosing operation family and keeps all residual values in that
    /// family's type universe.
    ///
    /// # Errors
    ///
    /// Returns the placement rule's validation errors or any error from folding or residualizing the operation.
    #[doc(hidden)]
    #[inline]
    pub fn partially_evaluate_member<C: Context<Type: ArrayMemberType>, D: PartialEvaluationDriver<C>>(
        &self,
        operation: C::Operation,
        context: &PartialEvaluationContext<C>,
        driver: &D,
        inputs: &[PartialEvaluationValue<C::Value>],
    ) -> Result<Vec<PartialEvaluationValue<C::Value>>, ProgramError> {
        match self {
            Self::Place(place) => place.partially_evaluate_in_family(operation, context, driver, inputs),
            _ => context.fold_or_residualize(operation, driver.region_programs(), inputs, None),
        }
    }
}

impl<V: Value<Type = ArrayType>> OperationProjection<ArrayType> for ArrayOperation<V> {
    type Projected = Self;
}

impl SerializableOperation<Array> for ArrayOperation<Array> {
    type Serialized = SerializedArrayOperation;

    fn encode(
        &self,
        input_types: &[ArrayType],
        encoder: &mut SerializationEncoder,
    ) -> Result<SerializedArrayOperation, SerializationError> {
        let _ = input_types;
        Ok(match self {
            Self::Zero(inner) => SerializedArrayOperation::Zero(inner.r#type().encode(encoder)?),
            Self::ZeroLike(_) => SerializedArrayOperation::ZeroLike,
            Self::One(inner) => SerializedArrayOperation::One(inner.r#type().encode(encoder)?),
            Self::OneLike(_) => SerializedArrayOperation::OneLike,
            Self::Constant(inner) => SerializedArrayOperation::Constant(Box::new(inner.value().encode(encoder)?)),
            Self::Iota(inner) => SerializedArrayOperation::Iota(inner.encode(encoder)?),
            Self::FillLike(inner) => SerializedArrayOperation::FillLike(Box::new(inner.value().encode(encoder)?)),
            Self::IotaLike(inner) => SerializedArrayOperation::IotaLike(*inner),
            Self::Min(_) => SerializedArrayOperation::Min,
            Self::Max(_) => SerializedArrayOperation::Max,
            Self::Clamp(_) => SerializedArrayOperation::Clamp,
            Self::Sign(_) => SerializedArrayOperation::Sign,
            Self::Neg(_) => SerializedArrayOperation::Neg,
            Self::Abs(_) => SerializedArrayOperation::Abs,
            Self::Add(_) => SerializedArrayOperation::Add,
            Self::Sub(_) => SerializedArrayOperation::Sub,
            Self::SaturatingSub(_) => SerializedArrayOperation::SaturatingSub,
            Self::Mul(_) => SerializedArrayOperation::Mul,
            Self::Div(_) => SerializedArrayOperation::Div,
            Self::Rem(_) => SerializedArrayOperation::Rem,
            Self::Pow(_) => SerializedArrayOperation::Pow,
            Self::Sqrt(inner) => SerializedArrayOperation::Sqrt(inner.clone()),
            Self::Rsqrt(inner) => SerializedArrayOperation::Rsqrt(inner.clone()),
            Self::Sin(inner) => SerializedArrayOperation::Sin(inner.clone()),
            Self::Cos(inner) => SerializedArrayOperation::Cos(inner.clone()),
            Self::Tan(inner) => SerializedArrayOperation::Tan(inner.clone()),
            Self::Tanh(inner) => SerializedArrayOperation::Tanh(inner.clone()),
            Self::Atan2(_) => SerializedArrayOperation::Atan2,
            Self::Exp(inner) => SerializedArrayOperation::Exp(inner.clone()),
            Self::ExpM1(inner) => SerializedArrayOperation::ExpM1(inner.clone()),
            Self::Log(inner) => SerializedArrayOperation::Log(inner.clone()),
            Self::Ln1p(inner) => SerializedArrayOperation::Ln1p(inner.clone()),
            Self::LogAddExp(_) => SerializedArrayOperation::LogAddExp,
            Self::Logistic(inner) => SerializedArrayOperation::Logistic(inner.clone()),
            Self::Erf(_) => SerializedArrayOperation::Erf,
            Self::Floor(_) => SerializedArrayOperation::Floor,
            Self::Ceil(_) => SerializedArrayOperation::Ceil,
            Self::Round(inner) => SerializedArrayOperation::Round(inner.clone()),
            Self::Not(_) => SerializedArrayOperation::Not,
            Self::And(_) => SerializedArrayOperation::And,
            Self::Or(_) => SerializedArrayOperation::Or,
            Self::Xor(_) => SerializedArrayOperation::Xor,
            Self::Shift(inner) => SerializedArrayOperation::Shift(*inner),
            Self::CountLeadingZeros(_) => SerializedArrayOperation::CountLeadingZeros,
            Self::Complex(_) => SerializedArrayOperation::Complex,
            Self::Real(_) => SerializedArrayOperation::Real,
            Self::Imaginary(_) => SerializedArrayOperation::Imaginary,
            Self::Conjugate(_) => SerializedArrayOperation::Conjugate,
            Self::Reduce(inner) => {
                encoder.reserve_records(inner.axes().len())?;
                if let Some(sharding) = inner.output_sharding() {
                    encoder.validate_sharding(sharding)?;
                }
                SerializedArrayOperation::Reduce(Box::new(inner.clone()))
            }
            Self::ArgMax(inner) => SerializedArrayOperation::ArgMax(*inner),
            Self::ArgMin(inner) => SerializedArrayOperation::ArgMin(*inner),
            Self::Cumulative(inner) => SerializedArrayOperation::Cumulative(inner.clone()),
            Self::Sort(inner) => SerializedArrayOperation::Sort(*inner),
            Self::Dot(inner) => {
                let dimensions = inner.dimensions();
                encoder.reserve_records(dimensions.lhs_contracting_dimensions().len())?;
                encoder.reserve_records(dimensions.rhs_contracting_dimensions().len())?;
                encoder.reserve_records(dimensions.lhs_batching_dimensions().len())?;
                encoder.reserve_records(dimensions.rhs_batching_dimensions().len())?;
                if let Some(sharding) = inner.output_sharding() {
                    encoder.validate_sharding(sharding)?;
                }
                SerializedArrayOperation::Dot(Box::new(inner.clone()))
            }
            Self::RaggedDot(inner) => {
                let dimensions = inner.dimensions().dot_dimensions();
                encoder.reserve_records(dimensions.lhs_contracting_dimensions().len())?;
                encoder.reserve_records(dimensions.rhs_contracting_dimensions().len())?;
                encoder.reserve_records(dimensions.lhs_batching_dimensions().len())?;
                encoder.reserve_records(dimensions.rhs_batching_dimensions().len())?;
                SerializedArrayOperation::RaggedDot(Box::new(inner.clone()))
            }
            Self::ScaledDot(inner) => {
                let dimensions = inner.dimensions();
                encoder.reserve_records(dimensions.lhs_contracting_dimensions().len())?;
                encoder.reserve_records(dimensions.rhs_contracting_dimensions().len())?;
                encoder.reserve_records(dimensions.lhs_batching_dimensions().len())?;
                encoder.reserve_records(dimensions.rhs_batching_dimensions().len())?;
                SerializedArrayOperation::ScaledDot(Box::new(inner.clone()))
            }
            Self::TriangularSolve(inner) => SerializedArrayOperation::TriangularSolve(*inner),
            Self::Cholesky(_) => SerializedArrayOperation::Cholesky,
            Self::Qr(inner) => SerializedArrayOperation::Qr(*inner),
            Self::HermitianEigendecomposition(inner) => SerializedArrayOperation::HermitianEigendecomposition(*inner),
            Self::SingularValueDecomposition(inner) => SerializedArrayOperation::SingularValueDecomposition(*inner),
            Self::AxisIndex(inner) => {
                validate_encoded_collective(&[inner.axis_name()], None, inner.mesh(), encoder)?;
                SerializedArrayOperation::AxisIndex(inner.clone())
            }
            Self::ParallelReduce(inner) => {
                validate_encoded_collective(&[inner.axis_name()], inner.axis_index_groups(), inner.mesh(), encoder)?;
                SerializedArrayOperation::ParallelReduce(Box::new(inner.clone()))
            }
            Self::ParallelVary(inner) => {
                validate_encoded_collective(&[inner.axis_name()], None, None, encoder)?;
                SerializedArrayOperation::ParallelVary(inner.clone())
            }
            Self::ParallelCast(inner) => {
                validate_encoded_collective(&[inner.axis_name()], None, None, encoder)?;
                SerializedArrayOperation::ParallelCast(inner.clone())
            }
            Self::ParallelAllGather(inner) => {
                let groups = inner.options().axis_index_groups();
                validate_encoded_collective(inner.axes().names(), groups, inner.mesh(), encoder)?;
                SerializedArrayOperation::ParallelAllGather(Box::new(inner.clone()))
            }
            Self::ParallelSumScatter(inner) => {
                let groups = inner.options().axis_index_groups();
                validate_encoded_collective(inner.axes().names(), groups, inner.mesh(), encoder)?;
                SerializedArrayOperation::ParallelSumScatter(Box::new(inner.clone()))
            }
            Self::ParallelPermute(inner) => {
                validate_encoded_collective(inner.axes().names(), None, inner.mesh(), encoder)?;
                encoder.reserve_records(inner.source_target_pairs().len())?;
                SerializedArrayOperation::ParallelPermute(Box::new(inner.clone()))
            }
            Self::ParallelBroadcast(inner) => {
                validate_encoded_collective(inner.axes().names(), None, inner.mesh(), encoder)?;
                SerializedArrayOperation::ParallelBroadcast(Box::new(inner.clone()))
            }
            Self::ParallelAllToAll(inner) => {
                let groups = inner.options().axis_index_groups();
                validate_encoded_collective(inner.axes().names(), groups, inner.mesh(), encoder)?;
                SerializedArrayOperation::ParallelAllToAll(Box::new(inner.clone()))
            }
            Self::ParallelRaggedAllToAll(inner) => {
                validate_encoded_collective(&[inner.axis_name()], inner.axis_index_groups(), inner.mesh(), encoder)?;
                SerializedArrayOperation::ParallelRaggedAllToAll(Box::new(inner.clone()))
            }
            Self::Compare(inner) => SerializedArrayOperation::Compare(*inner),
            Self::Select(_) => SerializedArrayOperation::Select,
            Self::Transpose(inner) => {
                encoder.reserve_records(inner.permutation().len())?;
                SerializedArrayOperation::Transpose(inner.clone())
            }
            Self::Reverse(inner) => {
                encoder.reserve_records(inner.axes().len())?;
                SerializedArrayOperation::Reverse(inner.clone())
            }
            Self::Reshape(inner) => SerializedArrayOperation::Reshape(inner.encode(encoder)?),
            Self::Broadcast(inner) => SerializedArrayOperation::Broadcast(inner.encode(encoder)?),
            Self::BroadcastLike(inner) => {
                encoder.reserve_records(inner.output_axes().len())?;
                SerializedArrayOperation::BroadcastLike(inner.clone())
            }
            Self::Pad(inner) => {
                encoder.reserve_records(inner.edge_padding_low().len())?;
                encoder.reserve_records(inner.edge_padding_high().len())?;
                encoder.reserve_records(inner.interior_padding().len())?;
                SerializedArrayOperation::Pad(inner.clone())
            }
            Self::Concatenate(inner) => SerializedArrayOperation::Concatenate(inner.clone()),
            Self::Gather(inner) => SerializedArrayOperation::Gather(Box::new(inner.encode(encoder)?)),
            Self::Scatter(inner) => {
                let dimensions = inner.dimensions();
                encoder.reserve_records(dimensions.update_window_dimensions().len())?;
                encoder.reserve_records(dimensions.inserted_window_dimensions().len())?;
                encoder.reserve_records(dimensions.scatter_dimensions_to_operand_dimensions().len())?;
                encoder.reserve_records(dimensions.input_batching_dimensions().len())?;
                encoder.reserve_records(dimensions.scatter_indices_batching_dimensions().len())?;
                if let Some(sharding) = inner.output_sharding() {
                    encoder.validate_sharding(sharding)?;
                }
                SerializedArrayOperation::Scatter(Box::new(inner.clone()))
            }
            Self::Slice(inner) => SerializedArrayOperation::Slice(inner.encode(encoder)?),
            Self::UpdateSlice(inner) => {
                encoder.reserve_records(inner.start_indices().len())?;
                SerializedArrayOperation::UpdateSlice(inner.clone())
            }
            Self::DynamicSlice(inner) => {
                encoder.reserve_records(inner.sizes().len())?;
                SerializedArrayOperation::DynamicSlice(inner.clone())
            }
            Self::DynamicUpdateSlice(inner) => SerializedArrayOperation::DynamicUpdateSlice(*inner),
            Self::ConvertElementType(inner) => SerializedArrayOperation::ConvertElementType(*inner),
            Self::ReducePrecision(inner) => SerializedArrayOperation::ReducePrecision(*inner),
            Self::TransferToMemory(inner) => SerializedArrayOperation::TransferToMemory(*inner),
            Self::Place(_) => {
                // A placement names the device assignment of one runtime, which neither a wire representation nor a
                // semantic key can depend on.
                return Err(SerializationError::unsupported(format!("`{}`", self.name())));
            }
            Self::Reshard(inner) => {
                encoder.validate_sharding(inner.sharding())?;
                SerializedArrayOperation::Reshard(Box::new(inner.clone()))
            }
            Self::ConstrainSharding(inner) => {
                encoder.validate_sharding(inner.sharding())?;
                SerializedArrayOperation::ConstrainSharding(Box::new(inner.clone()))
            }
            Self::Condition(_) => SerializedArrayOperation::Condition,
            Self::While(inner) => SerializedArrayOperation::While(inner.encode(encoder)),
            Self::Scan(inner) => SerializedArrayOperation::Scan(inner.encode(encoder)?),
            Self::StopGradient(_) => SerializedArrayOperation::StopGradient,
            Self::Tag(inner) => {
                encoder.validate_string(inner.key())?;
                SerializedArrayOperation::Tag(inner.clone())
            }
            Self::Rematerialize(_) => return Err(SerializationError::unsupported(format!("`{}`", self.name()))),
            Self::LinearCall(inner) => SerializedArrayOperation::LinearCall(inner.clone()),
            Self::RngBitGenerator(inner) => SerializedArrayOperation::RngBitGenerator(inner.encode(encoder)?),
            Self::Dropout(inner) => {
                encoder.reserve_records(inner.broadcast_axes().len())?;
                SerializedArrayOperation::Dropout(inner.clone())
            }
            Self::Print(inner) => {
                encoder.validate_string(inner.label())?;
                SerializedArrayOperation::Print(inner.clone())
            }
            Self::Assert(inner) => {
                encoder.validate_string(inner.message())?;
                encoder.reserve_records(inner.labels().len())?;
                for label in inner.labels() {
                    encoder.validate_string(label)?;
                }
                SerializedArrayOperation::Assert(inner.clone())
            }
            Self::Guard(_) => return Err(SerializationError::unsupported(format!("`{}`", self.name()))),
            Self::Cast(inner) => SerializedArrayOperation::Cast(inner.encode(encoder)?),
            Self::CustomCall(_) | Self::Composite(_) | Self::CompositeTranspose(_) => {
                return Err(SerializationError::unsupported(format!("`{}`", self.name())));
            }
        })
    }

    fn decode(
        wire: SerializedArrayOperation,
        input_types: &[ArrayType],
        decoder: &SerializationDecoder,
    ) -> Result<Self, SerializationError> {
        let _ = input_types;
        Ok(match wire {
            SerializedArrayOperation::Zero(wire) => Self::Zero(ZeroOperation::new(ArrayType::decode(wire, decoder)?)),
            SerializedArrayOperation::ZeroLike => Self::ZeroLike(ZeroLikeOperation::new()),
            SerializedArrayOperation::One(wire) => Self::One(OneOperation::new(ArrayType::decode(wire, decoder)?)),
            SerializedArrayOperation::OneLike => Self::OneLike(OneLikeOperation::new()),
            SerializedArrayOperation::Constant(wire) => {
                Self::Constant(ConstantOperation::new(Array::decode(*wire, decoder)?))
            }
            SerializedArrayOperation::Iota(wire) => Self::Iota(IotaOperation::decode(wire, decoder)?),
            SerializedArrayOperation::FillLike(wire) => {
                Self::FillLike(FillLikeOperation::new(Array::decode(*wire, decoder)?)?)
            }
            SerializedArrayOperation::IotaLike(operation) => Self::IotaLike(operation),
            SerializedArrayOperation::Min => Self::Min(MinOperation::new()),
            SerializedArrayOperation::Max => Self::Max(MaxOperation::new()),
            SerializedArrayOperation::Clamp => Self::Clamp(ClampOperation::new()),
            SerializedArrayOperation::Sign => Self::Sign(SignOperation::new()),
            SerializedArrayOperation::Neg => Self::Neg(NegOperation::new()),
            SerializedArrayOperation::Abs => Self::Abs(AbsOperation::new()),
            SerializedArrayOperation::Add => Self::Add(AddOperation::new()),
            SerializedArrayOperation::Sub => Self::Sub(SubOperation::new()),
            SerializedArrayOperation::SaturatingSub => Self::SaturatingSub(SaturatingSubOperation::new()),
            SerializedArrayOperation::Mul => Self::Mul(MulOperation::new()),
            SerializedArrayOperation::Div => Self::Div(DivOperation::new()),
            SerializedArrayOperation::Rem => Self::Rem(RemOperation::new()),
            SerializedArrayOperation::Pow => Self::Pow(PowOperation::new()),
            SerializedArrayOperation::Sqrt(operation) => Self::Sqrt(operation),
            SerializedArrayOperation::Rsqrt(operation) => Self::Rsqrt(operation),
            SerializedArrayOperation::Sin(operation) => Self::Sin(operation),
            SerializedArrayOperation::Cos(operation) => Self::Cos(operation),
            SerializedArrayOperation::Tan(operation) => Self::Tan(operation),
            SerializedArrayOperation::Tanh(operation) => Self::Tanh(operation),
            SerializedArrayOperation::Atan2 => Self::Atan2(Atan2Operation::new()),
            SerializedArrayOperation::Exp(operation) => Self::Exp(operation),
            SerializedArrayOperation::ExpM1(operation) => Self::ExpM1(operation),
            SerializedArrayOperation::Log(operation) => Self::Log(operation),
            SerializedArrayOperation::Ln1p(operation) => Self::Ln1p(operation),
            SerializedArrayOperation::LogAddExp => Self::LogAddExp(LogAddExpOperation::new()),
            SerializedArrayOperation::Logistic(operation) => Self::Logistic(operation),
            SerializedArrayOperation::Erf => Self::Erf(ErfOperation::new()),
            SerializedArrayOperation::Floor => Self::Floor(FloorOperation::new()),
            SerializedArrayOperation::Ceil => Self::Ceil(CeilOperation::new()),
            SerializedArrayOperation::Round(operation) => Self::Round(operation),
            SerializedArrayOperation::Not => Self::Not(NotOperation::new()),
            SerializedArrayOperation::And => Self::And(AndOperation::new()),
            SerializedArrayOperation::Or => Self::Or(OrOperation::new()),
            SerializedArrayOperation::Xor => Self::Xor(XorOperation::new()),
            SerializedArrayOperation::Shift(inner) => Self::Shift(inner),
            SerializedArrayOperation::CountLeadingZeros => Self::CountLeadingZeros(CountLeadingZerosOperation::new()),
            SerializedArrayOperation::Complex => Self::Complex(ComplexOperation::new()),
            SerializedArrayOperation::Real => Self::Real(RealOperation::new()),
            SerializedArrayOperation::Imaginary => Self::Imaginary(ImaginaryOperation::new()),
            SerializedArrayOperation::Conjugate => Self::Conjugate(ConjugateOperation::new()),
            SerializedArrayOperation::Reduce(operation) => {
                decoder.reserve_records(operation.axes().len())?;
                if let Some(sharding) = operation.output_sharding() {
                    decoder.reserve_records(sharding.record_count())?;
                }
                Self::Reduce(*operation)
            }
            SerializedArrayOperation::ArgMax(operation) => Self::ArgMax(operation),
            SerializedArrayOperation::ArgMin(operation) => Self::ArgMin(operation),
            SerializedArrayOperation::Cumulative(operation) => Self::Cumulative(operation),
            SerializedArrayOperation::Sort(operation) => Self::Sort(operation),
            SerializedArrayOperation::Dot(operation) => {
                let dimensions = operation.dimensions();
                decoder.reserve_records(dimensions.lhs_contracting_dimensions().len())?;
                decoder.reserve_records(dimensions.rhs_contracting_dimensions().len())?;
                decoder.reserve_records(dimensions.lhs_batching_dimensions().len())?;
                decoder.reserve_records(dimensions.rhs_batching_dimensions().len())?;
                if let Some(sharding) = operation.output_sharding() {
                    decoder.reserve_records(sharding.record_count())?;
                }
                Self::Dot(*operation)
            }
            SerializedArrayOperation::RaggedDot(operation) => {
                let dimensions = operation.dimensions().dot_dimensions();
                decoder.reserve_records(dimensions.lhs_contracting_dimensions().len())?;
                decoder.reserve_records(dimensions.rhs_contracting_dimensions().len())?;
                decoder.reserve_records(dimensions.lhs_batching_dimensions().len())?;
                decoder.reserve_records(dimensions.rhs_batching_dimensions().len())?;
                Self::RaggedDot(*operation)
            }
            SerializedArrayOperation::ScaledDot(operation) => {
                let dimensions = operation.dimensions();
                decoder.reserve_records(dimensions.lhs_contracting_dimensions().len())?;
                decoder.reserve_records(dimensions.rhs_contracting_dimensions().len())?;
                decoder.reserve_records(dimensions.lhs_batching_dimensions().len())?;
                decoder.reserve_records(dimensions.rhs_batching_dimensions().len())?;
                Self::ScaledDot(*operation)
            }
            SerializedArrayOperation::TriangularSolve(operation) => Self::TriangularSolve(operation),
            SerializedArrayOperation::Cholesky => Self::Cholesky(CholeskyOperation),
            SerializedArrayOperation::Qr(operation) => Self::Qr(operation),
            SerializedArrayOperation::HermitianEigendecomposition(operation) => {
                Self::HermitianEigendecomposition(operation)
            }
            SerializedArrayOperation::SingularValueDecomposition(operation) => {
                Self::SingularValueDecomposition(operation)
            }
            SerializedArrayOperation::AxisIndex(operation) => {
                validate_decoded_collective(1, None, operation.mesh(), decoder)?;
                Self::AxisIndex(operation)
            }
            SerializedArrayOperation::ParallelReduce(operation) => {
                validate_decoded_collective(1, operation.axis_index_groups(), operation.mesh(), decoder)?;
                Self::ParallelReduce(*operation)
            }
            SerializedArrayOperation::ParallelVary(operation) => Self::ParallelVary(operation),
            SerializedArrayOperation::ParallelCast(operation) => Self::ParallelCast(operation),
            SerializedArrayOperation::ParallelAllGather(operation) => {
                let (axis_count, groups) = (operation.axes().names().len(), operation.options().axis_index_groups());
                validate_decoded_collective(axis_count, groups, operation.mesh(), decoder)?;
                Self::ParallelAllGather(*operation)
            }
            SerializedArrayOperation::ParallelSumScatter(operation) => {
                let (axis_count, groups) = (operation.axes().names().len(), operation.options().axis_index_groups());
                validate_decoded_collective(axis_count, groups, operation.mesh(), decoder)?;
                Self::ParallelSumScatter(*operation)
            }
            SerializedArrayOperation::ParallelPermute(operation) => {
                validate_decoded_collective(operation.axes().names().len(), None, operation.mesh(), decoder)?;
                decoder.reserve_records(operation.source_target_pairs().len())?;
                Self::ParallelPermute(*operation)
            }
            SerializedArrayOperation::ParallelBroadcast(operation) => {
                validate_decoded_collective(operation.axes().names().len(), None, operation.mesh(), decoder)?;
                Self::ParallelBroadcast(*operation)
            }
            SerializedArrayOperation::ParallelAllToAll(operation) => {
                let (axis_count, groups) = (operation.axes().names().len(), operation.options().axis_index_groups());
                validate_decoded_collective(axis_count, groups, operation.mesh(), decoder)?;
                Self::ParallelAllToAll(*operation)
            }
            SerializedArrayOperation::ParallelRaggedAllToAll(operation) => {
                validate_decoded_collective(1, operation.axis_index_groups(), operation.mesh(), decoder)?;
                Self::ParallelRaggedAllToAll(*operation)
            }
            SerializedArrayOperation::Compare(operation) => Self::Compare(operation),
            SerializedArrayOperation::Select => Self::Select(SelectOperation::new()),
            SerializedArrayOperation::Transpose(operation) => {
                decoder.reserve_records(operation.permutation().len())?;
                Self::Transpose(operation)
            }
            SerializedArrayOperation::Reverse(operation) => {
                decoder.reserve_records(operation.axes().len())?;
                Self::Reverse(operation)
            }
            SerializedArrayOperation::Reshape(wire) => Self::Reshape(ReshapeOperation::decode(wire, decoder)?),
            SerializedArrayOperation::Broadcast(wire) => Self::Broadcast(BroadcastOperation::decode(wire, decoder)?),
            SerializedArrayOperation::BroadcastLike(operation) => {
                decoder.reserve_records(operation.output_axes().len())?;
                Self::BroadcastLike(operation)
            }
            SerializedArrayOperation::Pad(operation) => {
                decoder.reserve_records(operation.edge_padding_low().len())?;
                decoder.reserve_records(operation.edge_padding_high().len())?;
                decoder.reserve_records(operation.interior_padding().len())?;
                Self::Pad(operation)
            }
            SerializedArrayOperation::Concatenate(operation) => Self::Concatenate(operation),
            SerializedArrayOperation::Gather(wire) => Self::Gather(GatherOperation::decode(*wire, decoder)?),
            SerializedArrayOperation::Scatter(operation) => {
                let dimensions = operation.dimensions();
                decoder.reserve_records(dimensions.update_window_dimensions().len())?;
                decoder.reserve_records(dimensions.inserted_window_dimensions().len())?;
                decoder.reserve_records(dimensions.scatter_dimensions_to_operand_dimensions().len())?;
                decoder.reserve_records(dimensions.input_batching_dimensions().len())?;
                decoder.reserve_records(dimensions.scatter_indices_batching_dimensions().len())?;
                if let Some(sharding) = operation.output_sharding() {
                    decoder.reserve_records(sharding.record_count())?;
                }
                Self::Scatter(*operation)
            }
            SerializedArrayOperation::Slice(wire) => Self::Slice(SliceOperation::decode(wire, decoder)?),
            SerializedArrayOperation::UpdateSlice(operation) => {
                decoder.reserve_records(operation.start_indices().len())?;
                Self::UpdateSlice(operation)
            }
            SerializedArrayOperation::DynamicSlice(operation) => {
                // The strides of a homogeneous record are not charged, because type inference rejects a record
                // that has any.
                decoder.reserve_records(operation.sizes().len())?;
                Self::DynamicSlice(operation)
            }
            SerializedArrayOperation::DynamicUpdateSlice(operation) => Self::DynamicUpdateSlice(operation),
            SerializedArrayOperation::ConvertElementType(operation) => Self::ConvertElementType(operation),
            SerializedArrayOperation::ReducePrecision(operation) => Self::ReducePrecision(operation),
            SerializedArrayOperation::TransferToMemory(operation) => Self::TransferToMemory(operation),
            SerializedArrayOperation::Reshard(operation) => {
                decoder.reserve_records(operation.sharding().record_count())?;
                Self::Reshard(*operation)
            }
            SerializedArrayOperation::ConstrainSharding(operation) => {
                decoder.reserve_records(operation.sharding().record_count())?;
                Self::ConstrainSharding(*operation)
            }
            SerializedArrayOperation::Condition => Self::Condition(ConditionOperation::new()),
            SerializedArrayOperation::While(operation) => Self::While(operation),
            SerializedArrayOperation::Scan(wire) => Self::Scan(ScanOperation::decode(wire, decoder)?),
            SerializedArrayOperation::StopGradient => Self::StopGradient(StopGradientOperation::new()),
            SerializedArrayOperation::Tag(operation) => Self::Tag(operation),
            SerializedArrayOperation::LinearCall(operation) => Self::LinearCall(operation),
            SerializedArrayOperation::RngBitGenerator(wire) => {
                Self::RngBitGenerator(RngBitGeneratorOperation::decode(wire, decoder)?)
            }
            SerializedArrayOperation::Dropout(operation) => {
                decoder.reserve_records(operation.broadcast_axes().len())?;
                Self::Dropout(operation)
            }
            SerializedArrayOperation::Print(operation) => Self::Print(operation),
            SerializedArrayOperation::Assert(operation) => {
                decoder.reserve_records(operation.labels().len())?;
                Self::Assert(operation)
            }
            SerializedArrayOperation::Cast(wire) => Self::Cast(CastOperation::decode(wire, decoder)?),
        })
    }
}

impl SemanticKeyOperation<Array> for ArrayOperation<Array> {
    type Key = ArrayOperationKey;

    fn encode_operation_key(
        &self,
        input_types: &[ArrayType],
        encoder: &mut SemanticKeyEncoder,
    ) -> Result<ArrayOperationKey, SerializationError> {
        Ok(match self {
            Self::Rematerialize(_) => {
                return Err(TypeError::invalid(format!(
                    "`{REMATERIALIZE_OPERATION_NAME}` operations have no semantic key encoding, because the identity \
                     of their residual policies is local to the process",
                ))
                .into());
            }
            Self::Guard(inner) => ArrayOperationKey::Guard(inner.encode_key(
                |r#type, local_encoder| Ok(SerializedArrayIrType::Array(r#type.encode(local_encoder)?)),
                encoder,
            )?),
            Self::CustomCall(inner) => ArrayOperationKey::CustomCall(inner.encode_key(encoder)?),
            Self::Composite(inner) => ArrayOperationKey::Composite(inner.encode_key(ArrayType::encode, encoder)?),
            Self::CompositeTranspose(inner) => {
                let message = if inner.rules().is_some() {
                    format!(
                        "`{COMPOSITE_TRANSPOSE_OPERATION_NAME}` operations with retained rules have no semantic key \
                         encoding, because the identity of their rules is local to the process",
                    )
                } else {
                    format!("`{COMPOSITE_TRANSPOSE_OPERATION_NAME}` operations have no semantic key encoding")
                };
                return Err(TypeError::invalid(message).into());
            }
            _ => ArrayOperationKey::Wire(self.encode(input_types, encoder.encoder())?),
        })
    }
}

/// Checked wire representation of [`ArrayOperation`] payloads over concrete [`Array`] literals. [`ArrayOperation`] uses
/// [`SerializedArrayOperation`] rather than deriving [`Serialize`] and [`Deserialize`] directly because type-, shape-,
/// and literal-carrying variants resolve nominal [`DimensionVariable`](crate::DimensionVariable)s and literal budgets
/// through [`SerializationEncoder`] and [`SerializationDecoder`]. Payloads outside the portable schema have no variant.
/// Their semantic keys use the records of [`ArrayOperationKey`] instead.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub enum SerializedArrayOperation {
    Zero(SerializedArrayType),
    ZeroLike,
    One(SerializedArrayType),
    OneLike,
    Constant(Box<SerializedArray>),
    Iota(SerializedIotaOperation),
    FillLike(Box<SerializedArray>),
    IotaLike(IotaLikeOperation<ArrayType>),
    Min,
    Max,
    Clamp,
    Sign,
    Neg,
    Abs,
    Add,
    Sub,
    SaturatingSub,
    Mul,
    Div,
    Rem,
    Pow,
    Sqrt(SqrtOperation<ArrayType>),
    Rsqrt(RsqrtOperation<ArrayType>),
    Sin(SinOperation<ArrayType>),
    Cos(CosOperation<ArrayType>),
    Tan(TanOperation<ArrayType>),
    Tanh(TanhOperation<ArrayType>),
    Atan2,
    Exp(ExpOperation<ArrayType>),
    ExpM1(ExpM1Operation<ArrayType>),
    Log(LogOperation<ArrayType>),
    Ln1p(Ln1pOperation<ArrayType>),
    LogAddExp,
    Logistic(LogisticOperation<ArrayType>),
    Erf,
    Floor,
    Ceil,
    Round(RoundOperation<ArrayType>),
    Not,
    And,
    Or,
    Xor,
    Shift(ShiftOperation<ArrayType>),
    CountLeadingZeros,
    Complex,
    Real,
    Imaginary,
    Conjugate,
    Reduce(Box<ReduceOperation>),
    ArgMax(ArgMaxOperation),
    ArgMin(ArgMinOperation),
    Cumulative(CumulativeOperation),
    Sort(SortOperation),
    Dot(Box<DotOperation>),
    RaggedDot(Box<RaggedDotOperation>),
    ScaledDot(Box<ScaledDotOperation>),
    TriangularSolve(TriangularSolveOperation),
    Cholesky,
    Qr(QrOperation),
    HermitianEigendecomposition(HermitianEigendecompositionOperation),
    SingularValueDecomposition(SingularValueDecompositionOperation),
    AxisIndex(AxisIndexOperation),
    ParallelReduce(Box<ParallelReduceOperation>),
    ParallelVary(ParallelVaryOperation),
    ParallelCast(ParallelCastOperation),
    ParallelAllGather(Box<ParallelAllGatherOperation>),
    ParallelSumScatter(Box<ParallelSumScatterOperation>),
    ParallelPermute(Box<ParallelPermuteOperation>),
    ParallelBroadcast(Box<ParallelBroadcastOperation>),
    ParallelAllToAll(Box<ParallelAllToAllOperation>),
    ParallelRaggedAllToAll(Box<ParallelRaggedAllToAllOperation>),
    Compare(CompareOperation<ArrayType>),
    Select,
    Transpose(TransposeOperation),
    Reverse(ReverseOperation),
    Reshape(SerializedReshapeOperation),
    Broadcast(SerializedBroadcastOperation),
    BroadcastLike(BroadcastLikeOperation),
    Pad(PadOperation<ArrayType>),
    Concatenate(ConcatenateOperation<ArrayType>),
    Gather(Box<SerializedGatherOperation>),
    Scatter(Box<ScatterOperation>),
    Slice(SerializedSliceOperation),
    UpdateSlice(UpdateSliceOperation),
    DynamicSlice(DynamicSliceOperation<ArrayType>),
    DynamicUpdateSlice(DynamicUpdateSliceOperation),
    ConvertElementType(ConvertElementTypeOperation<ArrayType>),
    ReducePrecision(ReducePrecisionOperation<ArrayType>),
    TransferToMemory(TransferToMemoryOperation),
    Reshard(Box<ReshardOperation>),
    ConstrainSharding(Box<ConstrainShardingOperation>),
    Condition,
    While(WhileOperation<ArrayType>),
    Scan(SerializedScanOperation),
    StopGradient,
    Tag(TagOperation<ArrayType>),
    LinearCall(LinearCallOperation<ArrayType>),
    RngBitGenerator(SerializedRngBitGeneratorOperation),
    Dropout(DropoutOperation),
    Print(PrintOperation<ArrayType>),
    Assert(AssertOperation<ArrayType>),
    Cast(SerializedCastOperation<SerializedArrayType>),
}

/// Semantic key record of [`ArrayOperation`] payloads over concrete [`Array`] literals. A payload that has a wire
/// record uses it as its key record. The remaining variants cover payloads outside the portable schema.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub enum ArrayOperationKey {
    Wire(SerializedArrayOperation),
    Guard(GuardOperationKey),
    CustomCall(CustomCallOperationKey),
    Composite(CompositeOperationKey<SerializedArrayType>),
}

/// Value-level capability bundle that groups every operation Ryft supports on arrays, so that generic array code can
/// state one bound instead of listing each capability it uses. Its members are the capability groups and individual
/// capabilities through which values stage or execute [`ArrayOperation`] variants, listed in variant order. It is
/// implemented automatically for every value that implements all of its members, and so it must never be implemented
/// manually.
///
/// The bundle is parameterized by the [`Capability`] universe `T` of its values, which defaults to that of the
/// implementing value. Homogeneous array values (e.g., [`Array`] and the tracers over [`ArrayType`]) implement
/// `ArrayOperations<ArrayType>`, and array IR values (e.g., [`ArrayIrValue`] and the tracers over [`ArrayIrType`])
/// implement `ArrayOperations<ArrayIrType>` by applying the array capabilities to their array members (a first-class
/// dimension or reference member fails with the projection's [`TypeError`]). Generic code bounded by
/// `V: ArrayOperations` therefore works for values of either universe without projecting them.
///
/// The bundle deliberately does not pin `Value<Type = T>`. A value's capability universe is its own [`Typed::Type`]
/// by convention (refer to [`Capability`]), and an equality between the two in the bound would make the trait solver
/// normalize `V::Type` to the universe projection, so that bounds on `V::Type` in generic code
/// (e.g., `V::Type: DifferentiableType`) would no longer apply.
pub trait ArrayOperations<T = <Self as Capability>::Universe>:
    Value
    + ConstantOperations<T>
    + ExtremaOperations<T>
    + ArithmeticOperations<T>
    + SaturatingSub<T>
    + TrigonometricOperations<T>
    + ExponentialOperations<T>
    + Softmax<T>
    + Erf<T>
    + RoundingOperations<T>
    + LogicalOperations<T>
    + BitManipulationOperations<T>
    + ComplexOperations<T>
    + ReductionOperations<T>
    + Cumulative<T>
    + Sort<T>
    + DotOperations<T>
    + Einsum<T>
    + LinearAlgebraOperations<T>
    + CollectiveOperations<T>
    + Compare<Self, T>
    + Select<T>
    + ManipulationOperations<T>
    + Placed
    + Place<Self, T>
    + ShardingOperations<Self, T>
    + StopGradient<T>
    + Tag<T>
    + RngBitGenerator<T>
    + Dropout<T>
    + Print<T>
    + Assert<T>
    + CustomCall<T>
{
}

impl<
    T,
    V: Value
        + ConstantOperations<T>
        + ExtremaOperations<T>
        + ArithmeticOperations<T>
        + SaturatingSub<T>
        + TrigonometricOperations<T>
        + ExponentialOperations<T>
        + Softmax<T>
        + Erf<T>
        + RoundingOperations<T>
        + LogicalOperations<T>
        + BitManipulationOperations<T>
        + ComplexOperations<T>
        + ReductionOperations<T>
        + Cumulative<T>
        + Sort<T>
        + DotOperations<T>
        + Einsum<T>
        + LinearAlgebraOperations<T>
        + CollectiveOperations<T>
        + Compare<V, T>
        + Select<T>
        + ManipulationOperations<T>
        + Placed
        + Place<V, T>
        + ShardingOperations<V, T>
        + StopGradient<T>
        + Tag<T>
        + RngBitGenerator<T>
        + Dropout<T>
        + Print<T>
        + Assert<T>
        + CustomCall<T>,
> ArrayOperations<T> for V
{
}

/// [`Operation`] family used for staged [`Program`](crate::Program)s over [`DimensionValue`]s.
#[derive(Clone, Debug, Operation)]
#[ryft(dispatch(identity, partial_evaluation))]
pub enum DimensionOperation<V: Value<Type = DimensionType>> {
    Constant(ConstantOperation<V>),
    Max(DimensionMaxOperation),
    Min(DimensionMinOperation),
    Add(DimensionAddOperation),
    Sub(DimensionSubOperation),
    // Saturating subtraction is total over valid dimension extents, so it uses the shared stateless operation.
    // Checked dimension operations such as `DimensionAddOperation` instead store input-dependent assertion metadata:
    // `Operation::effects(&self)` has no input types from which to decide whether an ordered runtime check is needed.
    SaturatingSub(SaturatingSubOperation<DimensionType>),
    Mul(DimensionMulOperation),
    Div(DimensionDivOperation),
    Rem(DimensionRemOperation),
    Pow(DimensionPowOperation),
}

impl<V: Value<Type = DimensionType>> DimensionOperation<V> {
    /// Returns this [`DimensionOperation`] reconstructed from `input_types`, recomputing stored bounds and runtime
    /// assertion requirements for checked arithmetic variants while validating input arity and representable extent
    /// ranges for every variant.
    ///
    /// # Errors
    ///
    /// Returns [`ProgramError::InvalidInputCount`] when `input_types.len()` differs from the arity of `self` and
    /// converts any [`DimensionError`](crate::DimensionError) from bounds validation or checked arithmetic construction
    /// into a [`ProgramError`].
    pub fn with_input_types(&self, input_types: &[DimensionType]) -> Result<Self, ProgramError> {
        if matches!(self, Self::Constant(_)) {
            check_count!("input", input_types, 0, ProgramError);
            return Ok(self.clone());
        }

        check_count!("input", input_types, 2, ProgramError);
        let [left, right] = input_types else { unreachable!() };

        Ok(match self {
            Self::Constant(_) => unreachable!(),
            Self::Max(_) => Self::Max(DimensionMaxOperation::new(left, right)?),
            Self::Min(_) => Self::Min(DimensionMinOperation::new(left, right)?),
            Self::Add(_) => Self::Add(DimensionAddOperation::new(left, right)?),
            Self::Sub(_) => Self::Sub(DimensionSubOperation::new(left, right)?),
            Self::SaturatingSub(_) => {
                left.bounds().representable_extent_range()?;
                right.bounds().representable_extent_range()?;
                self.clone()
            }
            Self::Mul(_) => Self::Mul(DimensionMulOperation::new(left, right)?),
            Self::Div(_) => Self::Div(DimensionDivOperation::new(left, right)?),
            Self::Rem(_) => Self::Rem(DimensionRemOperation::new(left, right)?),
            Self::Pow(_) => Self::Pow(DimensionPowOperation::new(left, right)?),
        })
    }
}

impl SerializableOperation<DimensionValue> for DimensionOperation<DimensionValue> {
    type Serialized = SerializedDimensionOperation;

    fn encode(
        &self,
        input_types: &[DimensionType],
        encoder: &mut SerializationEncoder,
    ) -> Result<SerializedDimensionOperation, SerializationError> {
        let _ = input_types;

        // Each arithmetic arm rebuilds the operation from its input types, as decoding does, to check that the wire
        // record preserves it.
        Ok(match self {
            Self::Constant(constant) => SerializedDimensionOperation::Constant(constant.value().clone()),
            Self::Max(binary) => {
                let (left, right) = encode_dimension_arithmetic(
                    binary,
                    DimensionMaxOperation::new(binary.left_type(), binary.right_type()),
                    encoder,
                )?;
                SerializedDimensionOperation::Max { left, right }
            }
            Self::Min(binary) => {
                let (left, right) = encode_dimension_arithmetic(
                    binary,
                    DimensionMinOperation::new(binary.left_type(), binary.right_type()),
                    encoder,
                )?;
                SerializedDimensionOperation::Min { left, right }
            }
            Self::Add(binary) => {
                let (left, right) = encode_dimension_arithmetic(
                    binary,
                    DimensionAddOperation::new(binary.left_type(), binary.right_type()),
                    encoder,
                )?;
                SerializedDimensionOperation::Add { left, right }
            }
            Self::Sub(binary) => {
                let (left, right) = encode_dimension_arithmetic(
                    binary,
                    DimensionSubOperation::new(binary.left_type(), binary.right_type()),
                    encoder,
                )?;
                SerializedDimensionOperation::Sub { left, right }
            }
            Self::SaturatingSub(_) => SerializedDimensionOperation::SaturatingSub,
            Self::Mul(binary) => {
                let (left, right) = encode_dimension_arithmetic(
                    binary,
                    DimensionMulOperation::new(binary.left_type(), binary.right_type()),
                    encoder,
                )?;
                SerializedDimensionOperation::Mul { left, right }
            }
            Self::Div(binary) => {
                let (left, right) = encode_dimension_arithmetic(
                    binary,
                    DimensionDivOperation::new(binary.left_type(), binary.right_type()),
                    encoder,
                )?;
                SerializedDimensionOperation::Div { left, right }
            }
            Self::Rem(binary) => {
                let (left, right) = encode_dimension_arithmetic(
                    binary,
                    DimensionRemOperation::new(binary.left_type(), binary.right_type()),
                    encoder,
                )?;
                SerializedDimensionOperation::Rem { left, right }
            }
            Self::Pow(binary) => {
                let (left, right) = encode_dimension_arithmetic(
                    binary,
                    DimensionPowOperation::new(binary.left_type(), binary.right_type()),
                    encoder,
                )?;
                SerializedDimensionOperation::Pow { left, right }
            }
        })
    }

    fn decode(
        wire: SerializedDimensionOperation,
        input_types: &[DimensionType],
        decoder: &SerializationDecoder,
    ) -> Result<Self, SerializationError> {
        let _ = input_types;
        Ok(match wire {
            SerializedDimensionOperation::Constant(value) => Self::Constant(ConstantOperation::new(value)),
            SerializedDimensionOperation::Max { left, right } => {
                Self::Max(decode_dimension_arithmetic(left, right, decoder, DimensionMaxOperation::new)?)
            }
            SerializedDimensionOperation::Min { left, right } => {
                Self::Min(decode_dimension_arithmetic(left, right, decoder, DimensionMinOperation::new)?)
            }
            SerializedDimensionOperation::Add { left, right } => {
                Self::Add(decode_dimension_arithmetic(left, right, decoder, DimensionAddOperation::new)?)
            }
            SerializedDimensionOperation::Sub { left, right } => {
                Self::Sub(decode_dimension_arithmetic(left, right, decoder, DimensionSubOperation::new)?)
            }
            SerializedDimensionOperation::SaturatingSub => Self::SaturatingSub(SaturatingSubOperation::new()),
            SerializedDimensionOperation::Mul { left, right } => {
                Self::Mul(decode_dimension_arithmetic(left, right, decoder, DimensionMulOperation::new)?)
            }
            SerializedDimensionOperation::Div { left, right } => {
                Self::Div(decode_dimension_arithmetic(left, right, decoder, DimensionDivOperation::new)?)
            }
            SerializedDimensionOperation::Rem { left, right } => {
                Self::Rem(decode_dimension_arithmetic(left, right, decoder, DimensionRemOperation::new)?)
            }
            SerializedDimensionOperation::Pow { left, right } => {
                Self::Pow(decode_dimension_arithmetic(left, right, decoder, DimensionPowOperation::new)?)
            }
        })
    }
}

impl SemanticKeyOperation<DimensionValue> for DimensionOperation<DimensionValue> {
    type Key = DimensionOperationKey;

    fn encode_operation_key(
        &self,
        input_types: &[DimensionType],
        encoder: &mut SemanticKeyEncoder,
    ) -> Result<DimensionOperationKey, SerializationError> {
        // Each arithmetic arm rebuilds the operation from its input types, as decoding does, to check whether its wire
        // record preserves it.
        let arithmetic = match self {
            Self::Constant(_) | Self::SaturatingSub(_) => None,
            Self::Max(binary) => encode_dimension_arithmetic_key(
                binary,
                DimensionMaxOperation::new(binary.left_type(), binary.right_type()),
                encoder,
            )?,
            Self::Min(binary) => encode_dimension_arithmetic_key(
                binary,
                DimensionMinOperation::new(binary.left_type(), binary.right_type()),
                encoder,
            )?,
            Self::Add(binary) => encode_dimension_arithmetic_key(
                binary,
                DimensionAddOperation::new(binary.left_type(), binary.right_type()),
                encoder,
            )?,
            Self::Sub(binary) => encode_dimension_arithmetic_key(
                binary,
                DimensionSubOperation::new(binary.left_type(), binary.right_type()),
                encoder,
            )?,
            Self::Mul(binary) => encode_dimension_arithmetic_key(
                binary,
                DimensionMulOperation::new(binary.left_type(), binary.right_type()),
                encoder,
            )?,
            Self::Div(binary) => encode_dimension_arithmetic_key(
                binary,
                DimensionDivOperation::new(binary.left_type(), binary.right_type()),
                encoder,
            )?,
            Self::Rem(binary) => encode_dimension_arithmetic_key(
                binary,
                DimensionRemOperation::new(binary.left_type(), binary.right_type()),
                encoder,
            )?,
            Self::Pow(binary) => encode_dimension_arithmetic_key(
                binary,
                DimensionPowOperation::new(binary.left_type(), binary.right_type()),
                encoder,
            )?,
        };
        Ok(match arithmetic {
            Some(arithmetic) => DimensionOperationKey::Arithmetic(arithmetic),
            None => DimensionOperationKey::Wire(self.encode(input_types, encoder.encoder())?),
        })
    }
}

/// Checked wire representation of [`DimensionOperation`] payloads over concrete [`DimensionValue`]s, ordered to
/// match [`DimensionOperation`]. [`DimensionOperation`] uses [`SerializedDimensionOperation`] rather than deriving
/// [`Serialize`] and [`Deserialize`] directly because binary arithmetic operations resolve symbolic
/// [`DimensionVariable`](crate::DimensionVariable)s through [`SerializationEncoder`] and [`SerializationDecoder`]
/// while comparing only semantic bounds and effects rather than diagnostic variable names. An arithmetic operation
/// whose refined bounds differ from canonical reconstruction has no wire record.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub enum SerializedDimensionOperation {
    Constant(DimensionValue),
    Max { left: SerializedDimension, right: SerializedDimension },
    Min { left: SerializedDimension, right: SerializedDimension },
    Add { left: SerializedDimension, right: SerializedDimension },
    Sub { left: SerializedDimension, right: SerializedDimension },
    SaturatingSub,
    Mul { left: SerializedDimension, right: SerializedDimension },
    Div { left: SerializedDimension, right: SerializedDimension },
    Rem { left: SerializedDimension, right: SerializedDimension },
    Pow { left: SerializedDimension, right: SerializedDimension },
}

/// Semantic key record of [`DimensionOperation`] payloads over concrete [`DimensionValue`]s. A payload that has a wire
/// record uses it as its key record.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub enum DimensionOperationKey {
    Wire(SerializedDimensionOperation),
    Arithmetic(DimensionArithmeticKey),
}

/// Value-level capability bundle that groups every operation Ryft supports on first-class dimension values, so that
/// generic first-class-dimension code can state one bound instead of listing each capability it uses. Its members are
/// the capabilities through which values stage or execute [`DimensionOperation`] variants, listed in variant order.
/// Checked arithmetic reuses the shared [`Add`], [`Sub`], [`SaturatingSub`], [`Mul`], [`Div`] (i.e., flooring
/// division), and [`Rem`] capabilities, alongside [`DimensionMinimum`], [`DimensionMaximum`], and [`DimensionPow`].
/// It is implemented automatically for every value that implements all of its members, and so it must never be
/// implemented manually.
///
/// The universe parameter `T` defaults to the [`Capability`] universe of the implementor and is passed to every member,
/// so that first-class dimension values implement this bundle for [`DimensionType`].
pub trait DimensionOperations<T = <Self as Capability>::Universe>:
    Value
    + DimensionMaximum<T>
    + DimensionMinimum<T>
    + Add<T>
    + Sub<T>
    + SaturatingSub<T>
    + Mul<T>
    + Div<T>
    + Rem<T>
    + DimensionPow<T>
{
}

impl<
    T,
    V: Value
        + DimensionMinimum<T>
        + DimensionMaximum<T>
        + Add<T>
        + Sub<T>
        + SaturatingSub<T>
        + Mul<T>
        + Div<T>
        + Rem<T>
        + DimensionPow<T>,
> DimensionOperations<T> for V
{
}

/// [`Operation`] family for Ryft's array Intermediate Representation (IR), whose values include arrays, first-class
/// dimensions, and array references. Homogeneous operations project their complete boundary into [`ArrayOperation`] or
/// [`DimensionOperation`], delegate to that family's rule, and lift the result types back into [`ArrayIrType`]. Mixed
/// signatures need explicit variants. For example, [`DimensionSizeOperation`] consumes an array and produces a
/// dimension. Reference operations also stay family-native so that their array/reference boundaries,
/// [`ArrayReferenceTransform`] access paths, and ordered effects remain visible to program passes.
///
/// Mixed array constructors and shape-changing operations receive runtime extents as explicit first-class dimension
/// inputs. Stored types carry their identities and bounds, but not the values of dynamic extents. [`Zero`](Self::Zero),
/// [`One`](Self::One), and [`Iota`](Self::Iota) store the complete result [`ArrayType`] and take one extent per dynamic
/// result axis, in axis order. Static result types need no inputs and remain valid, although canonical lifts prefer
/// the homogeneous array encoding. Collective operations like [`ParallelAllGather`](Self::ParallelAllGather),
/// [`ParallelSumScatter`](Self::ParallelSumScatter), and [`ParallelAllToAll`](Self::ParallelAllToAll) take trailing
/// extent inputs for every result axis, in axis order. Other mixed variants describe their extent-input conventions
/// in their documentation.
///
/// Attached regions use the full [`ArrayIrType`] universe. Refer to the corresponding payload operation documentation
/// for reference-state validation and transform restrictions.
///
/// When another family embeds this one, its regions may also contain operations from that family. Only variants marked
/// `#[ryft(batching_in_parent)]` can reuse their batching rules with those regions. The remaining variants return
/// `Ok(None)` from [`batch_in_parent`](crate::MemberBatchableOperation::batch_in_parent).
#[derive(Clone, Debug, Operation)]
#[ryft(
    type(ArrayIrType),
    constant(ArrayIrValue<A>),
    members(ArrayType, structural(DimensionType)),
    dispatch(identity, discharge, partial_evaluation, batching, differentiation, transposition),
)]
pub enum ArrayIrOperation<A: Value<Type = ArrayType>> {
    /// Constructs a zero-filled array of the stored type using explicit runtime extents.
    #[ryft(mixed(structural), skip_from, batching_in_parent)]
    Zero(ZeroOperation<ArrayType>),

    /// Constructs a one-filled array of the stored type using explicit runtime extents.
    #[ryft(mixed(structural), skip_from, batching_in_parent)]
    One(OneOperation<ArrayType>),

    /// Constructs an index array using the stored type, iota axis, and explicit runtime extents.
    #[ryft(mixed(structural), skip_from, batching_in_parent)]
    Iota(IotaOperation<ArrayType>),

    /// Region-free [`ArrayOperation`] member, reached by projecting the complete instruction boundary to [`ArrayType`].
    /// Attached regions belong to the array IR universe and cannot pass through this projection. Region-carrying
    /// operations must instead use dedicated array IR family variants that retain access to their regions. Transforms
    /// reject a region-carrying payload constructed here directly, with a diagnostic naming its operation.
    #[ryft(
        projected(ArrayType),
        collective,
        lockstep,
        skip_from,
        partial_evaluation = ArrayOperation::partially_evaluate_member,
        batching_in_parent,
    )]
    Array(ArrayOperation<A>),

    /// Homogeneous [`DimensionOperation`] member.
    #[ryft(projected(DimensionType, structural), batching_in_parent)]
    Dimension(DimensionOperation<DimensionValue>),

    /// Reads an array axis extent as a first-class dimension.
    #[ryft(batching_in_parent)]
    DimensionSize(DimensionSizeOperation),

    /// Checks and converts scalar-array data into a first-class dimension.
    #[ryft(batching_in_parent)]
    DimensionFromScalar(DimensionFromScalarOperation),

    /// Converts a first-class dimension into scalar-array data.
    #[ryft(batching_in_parent)]
    DimensionToScalar(DimensionToScalarOperation),

    /// Creates a whole-array reference root.
    #[ryft(batching_in_parent)]
    ReferenceNew(ReferenceNewOperation<ArrayType, ArrayIrType>),

    /// Reads the array addressed by a reference path.
    #[ryft(batching_in_parent)]
    ReferenceRead(ReferenceReadOperation<ArrayType, ArrayIrType, ArrayReferenceTransform>),

    /// Writes through a reference path without reading its previous value.
    #[ryft(batching_in_parent)]
    ReferenceWrite(ReferenceWriteOperation<ArrayType, ArrayIrType, ArrayReferenceTransform>),

    /// Writes through a reference path and returns the previous value.
    #[ryft(batching_in_parent)]
    ReferenceSwap(ReferenceSwapOperation<ArrayType, ArrayIrType, ArrayReferenceTransform>),

    /// Adds an update through a reference path in program order.
    #[ryft(batching_in_parent)]
    ReferenceAddUpdate(ReferenceAddUpdateOperation<ArrayType, ArrayIrType, ArrayReferenceTransform>),

    /// Atomically adds an update through a reference path.
    #[ryft(batching_in_parent)]
    ReferenceAtomicAddUpdate(ReferenceAtomicAddUpdateOperation<ArrayType, ArrayIrType, ArrayReferenceTransform>),

    /// Consumes a whole-array reference and returns its final value.
    #[ryft(batching_in_parent)]
    ReferenceFreeze(ReferenceFreezeOperation<ArrayType, ArrayIrType>),

    /// All-gather with explicit result extents.
    #[ryft(mixed, collective, lockstep)]
    ParallelAllGather(ParallelAllGatherOperation),

    /// Sum-scatter with explicit result extents.
    #[ryft(mixed, collective, lockstep)]
    ParallelSumScatter(ParallelSumScatterOperation),

    /// All-to-all with explicit result extents.
    #[ryft(mixed, collective, lockstep)]
    ParallelAllToAll(ParallelAllToAllOperation),

    /// Array-only ragged all-to-all. It needs an explicit carrier because [`Array`](Self::Array) is already the single
    /// canonical projected carrier for [`ArrayType`].
    #[ryft(mixed, collective, lockstep)]
    ParallelRaggedAllToAll(ParallelRaggedAllToAllOperation),

    /// Compares two dimensions, producing a rank-zero Boolean array: `(Dimension, Dimension) -> Array(Boolean scalar)`.
    /// This crossing cannot belong to the homogeneous [`DimensionOperation`] family. Array comparisons use
    /// [`ArrayOperation::Compare`] through [`Array`](Self::Array) while array-dimension and dimension-array
    /// pairs are rejected.
    #[ryft(batching_in_parent)]
    Compare(CompareOperation<ArrayIrType>),

    /// Reshapes using one first-class dimension input per output axis.
    #[ryft(batching_in_parent)]
    Reshape(DynamicReshapeOperation),

    /// Broadcasts using one first-class dimension input per output axis.
    #[ryft(batching_in_parent)]
    Broadcast(DynamicBroadcastOperation),

    /// Pads using one explicit result-extent input per output axis.
    #[ryft(batching_in_parent)]
    Pad(PadOperation<ArrayIrType>),

    /// Concatenates arrays using one trailing result-extent input.
    #[ryft(batching_in_parent)]
    Concatenate(ConcatenateOperation<ArrayIrType>),

    /// Slices using first-class dimension inputs for starts and output sizes.
    #[ryft(batching_in_parent)]
    DynamicSlice(DynamicSliceOperation<ArrayIrType>),

    /// Manual Single Program Multiple Data (SPMD) computation whose array IR body runs once per device coordinate along
    /// its active manual axes. Refer to [`ShardMapOperation`] for array/reference boundaries and first-class dimensions
    /// inside the body.
    #[ryft(batching_in_parent)]
    ShardMap(ShardMapOperation),

    /// Branches between array IR regions.
    #[ryft(lockstep, batching_in_parent)]
    Condition(ConditionOperation<ArrayIrType>),

    /// Loops over array IR condition and body regions.
    #[ryft(lockstep, batching_in_parent)]
    While(WhileOperation<ArrayIrType>),

    /// Scans an array IR body, including first-class dimension carries, dynamic trip counts, reference carries,
    /// and reference stacks.
    #[ryft(lockstep, batching_in_parent)]
    Scan(ScanOperation<ArrayIrType>),

    /// Rematerialized call with an array IR body.
    #[ryft(lockstep, batching_in_parent)]
    Rematerialize(RematerializeOperation<ArrayIrType>),

    /// Differentiation-owned linear call with ordinary trailing residual inputs.
    #[ryft(lockstep, batching_in_parent)]
    LinearCall(LinearCallOperation<ArrayIrType>),

    /// Staged call of a flat array IR program whose callee is attached as a region, which keeps the boundary of the
    /// compiled function whose program the callee is. Refer to [`CallOperation`] for its boundary and type rule.
    #[ryft(lockstep, batching_in_parent)]
    Call(CallOperation<ArrayIrType>),

    /// Bit generator with trailing dimension inputs for its dynamic bits-output axes.
    #[ryft(batching_in_parent)]
    RngBitGenerator(RngBitGeneratorOperation<ArrayIrType>),

    /// Asserts a Boolean array predicate with optional array or dimension diagnostics.
    Assert(AssertOperation<ArrayIrType>),

    /// Checks unproven entry identity relationships at runtime and returns inputs narrowed by those facts.
    #[ryft(batching_in_parent)]
    Guard(GuardOperation<ArrayIrType>),

    /// Returns its first input at a compatible array or dimension type, using further shape and proof witnesses.
    #[ryft(batching_in_parent)]
    Cast(CastOperation<ArrayIrType>),

    /// Foreign-kernel call with trailing dimension inputs for its dynamic output axes.
    #[ryft(mixed)]
    CustomCall(CustomCallOperation),

    /// Calls an array IR primal region with custom transform rules, supplied as attached program regions or retained
    /// callbacks registered for this array IR family. Converting an [`ArrayOperation::Composite`] with attached rules
    /// uses this variant because those regions convert with the primal. Calls with retained array-only callbacks
    /// instead use [`LiftedComposite`](Self::LiftedComposite). Reference inputs are allowed only in the leading
    /// non-differentiated segment and reference outputs are rejected.
    #[ryft(collective, composite, lockstep)]
    Composite(CompositeOperation<ArrayIrValue<A>, ArrayIrOperation<A>>),

    /// Temporary reverse mode carrier of [`Composite`](Self::Composite) calls with custom backward rules. It represents
    /// the tangent map whose transpose is the backward rule, and has no executable forward program. Transposition
    /// replaces it with the backward computation. The corresponding carrier for retained array-only rules is
    /// [`LiftedCompositeTranspose`](Self::LiftedCompositeTranspose).
    #[ryft(collective)]
    CompositeTranspose(CompositeTransposeOperation<ArrayIrValue<A>, ArrayIrOperation<A>>),

    /// Calls an array IR primal region while retaining custom transform callbacks registered for the original
    /// [`ArrayOperation`] family. The primal region has already been converted into array IR, but the callbacks still
    /// accept array-only tracers. When a rule is needed, [`LiftedCustomRules`] requests its specialization from the
    /// original definition and converts the resulting program into array IR, caching the conversion for reuse.
    ///
    /// This uses the same [`CompositeOperation`] as [`Composite`](Self::Composite), with a different rule-source type
    /// that adapts the retained array-only rules. Calls with attached rule programs need no such adapter: their rules
    /// convert with the primal, so they use [`Composite`](Self::Composite) even when promoted from [`ArrayOperation`].
    #[ryft(collective, composite, lockstep)]
    LiftedComposite(CompositeOperation<ArrayIrValue<A>, ArrayIrOperation<A>, LiftedCustomRules<A, ArrayOperation<A>>>),

    /// Temporary reverse mode carrier of [`LiftedComposite`](Self::LiftedComposite), with the same role as
    /// [`CompositeTranspose`](Self::CompositeTranspose). It retains the original array-only rule definition through
    /// [`LiftedCustomRules`], which specializes and converts the backward program into array IR during transposition.
    /// Like the native carrier, it has no executable forward program and is replaced by the backward computation.
    #[ryft(collective)]
    LiftedCompositeTranspose(
        CompositeTransposeOperation<ArrayIrValue<A>, ArrayIrOperation<A>, LiftedCustomRules<A, ArrayOperation<A>>>,
    ),
}

impl<A: Value<Type = ArrayType>> ArrayIrOperation<A> {
    /// Partially evaluates an array IR operation embedded in another operation family. Select this rule with
    /// `#[ryft(family, partial_evaluation = ArrayIrOperation::partially_evaluate_in_family)]` on the variant that holds
    /// this family. `operation` is the complete enclosing operation, so every residual instruction and every attached
    /// region stays in the enclosing family.
    ///
    /// Shape and control flow rules run in the enclosing context. A [call](Self::Call) folds or residualizes as a whole
    /// even when only some inputs are known. This preserves the shared callee without requiring the enclosing family to
    /// construct the guards and split calls of the standalone array IR rule. A composite likewise retains its shared
    /// regions and its original rule source.
    ///
    /// # Errors
    ///
    /// Returns the validation, folding, or residualization error of the selected rule.
    pub fn partially_evaluate_in_family<C, D>(
        &self,
        operation: &C::Operation,
        context: &PartialEvaluationContext<C>,
        driver: &D,
        inputs: &[PartialEvaluationValue<C::Value>],
    ) -> Result<Vec<PartialEvaluationValue<C::Value>>, ProgramError>
    where
        C: Context<Type = ArrayIrType, Constant = ArrayIrValue<A>, Operation: From<CallOperation<ArrayIrType>>>,
        D: PartialEvaluationDriver<C>,
        CompareOperation<ArrayIrType>: PartiallyEvaluatableOperation<C>,
        DynamicReshapeOperation: PartiallyEvaluatableOperation<C>,
        DynamicBroadcastOperation: PartiallyEvaluatableOperation<C>,
        PadOperation<ArrayIrType>: PartiallyEvaluatableOperation<C>,
        ConcatenateOperation<ArrayIrType>: PartiallyEvaluatableOperation<C>,
        DynamicSliceOperation<ArrayIrType>: PartiallyEvaluatableOperation<C>,
        ShardMapOperation: PartiallyEvaluatableOperation<C>,
        ConditionOperation<ArrayIrType>: PartiallyEvaluatableOperation<C>,
        WhileOperation<ArrayIrType>: PartiallyEvaluatableOperation<C>,
        ScanOperation<ArrayIrType>: PartiallyEvaluatableOperation<C>,
        RematerializeOperation<ArrayIrType>: PartiallyEvaluatableOperation<C>,
        AssertOperation<ArrayIrType>: PartiallyEvaluatableOperation<C>,
        CastOperation<ArrayIrType>: PartiallyEvaluatableOperation<C>,
    {
        match self {
            Self::Array(member) => member.partially_evaluate_member(operation.clone(), context, driver, inputs),
            Self::Compare(payload) => payload.partially_evaluate(context, driver, inputs),
            Self::Reshape(payload) => payload.partially_evaluate(context, driver, inputs),
            Self::Broadcast(payload) => payload.partially_evaluate(context, driver, inputs),
            Self::Pad(payload) => payload.partially_evaluate(context, driver, inputs),
            Self::Concatenate(payload) => payload.partially_evaluate(context, driver, inputs),
            Self::DynamicSlice(payload) => payload.partially_evaluate(context, driver, inputs),
            Self::ShardMap(payload) => payload.partially_evaluate(context, driver, inputs),
            Self::Condition(payload) => payload.partially_evaluate(context, driver, inputs),
            Self::While(payload) => payload.partially_evaluate(context, driver, inputs),
            Self::Scan(payload) => payload.partially_evaluate(context, driver, inputs),
            Self::Rematerialize(payload) => payload.partially_evaluate(context, driver, inputs),
            Self::Call(call) => {
                if let Some(error) = context.error() {
                    return Err(error);
                }
                call.validate_region_count(driver.region_count())?;
                call.fold_or_residualize(context, driver, inputs)
            }
            Self::Assert(payload) => payload.partially_evaluate(context, driver, inputs),
            Self::Guard(guard) => {
                // The enclosing family may provide guards through this variant without a direct guard conversion.
                guard.infer_output_types(
                    &inputs.iter().map(|input| input.r#type().into_owned()).collect::<Vec<_>>(),
                    &driver.region_interfaces(),
                )?;
                context.fold_or_residualize(operation.clone(), Vec::new(), inputs, None)
            }
            Self::Cast(payload) => payload.partially_evaluate(context, driver, inputs),
            Self::Composite(_) | Self::LiftedComposite(_) => {
                let callees = driver.regions().map(RegionRef::to_shared_program).collect::<Vec<_>>();
                context.fold_or_residualize(operation.clone(), AttachedRegions::Callees(&callees), inputs, None)
            }
            Self::Zero(_)
            | Self::One(_)
            | Self::Iota(_)
            | Self::Dimension(_)
            | Self::DimensionSize(_)
            | Self::DimensionFromScalar(_)
            | Self::DimensionToScalar(_)
            | Self::ReferenceNew(_)
            | Self::ReferenceRead(_)
            | Self::ReferenceWrite(_)
            | Self::ReferenceSwap(_)
            | Self::ReferenceAddUpdate(_)
            | Self::ReferenceAtomicAddUpdate(_)
            | Self::ReferenceFreeze(_)
            | Self::ParallelAllGather(_)
            | Self::ParallelSumScatter(_)
            | Self::ParallelAllToAll(_)
            | Self::ParallelRaggedAllToAll(_)
            | Self::LinearCall(_)
            | Self::RngBitGenerator(_)
            | Self::CustomCall(_)
            | Self::CompositeTranspose(_)
            | Self::LiftedCompositeTranspose(_) => {
                context.fold_or_residualize(operation.clone(), driver.region_programs(), inputs, None)
            }
        }
    }

    /// Splits a [condition](Self::Condition) or [scan](Self::Scan) embedded in an
    /// enclosing family when the residual program demands its outputs. Select this rule with
    /// `split_on_residual_demand = ArrayIrOperation::split_on_residual_demand_in_family` alongside
    /// [`Self::partially_evaluate_in_family`]. All other applications, including calls, stay whole.
    ///
    /// # Errors
    ///
    /// Returns any error from partitioning the regions or staging the known and replayed operations.
    pub fn split_on_residual_demand_in_family<O, C, D>(
        &self,
        context: &PartialEvaluationContext<C>,
        driver: &D,
        inputs: &[PartialEvaluationValue<C::Value>],
        demanded_outputs: &[bool],
    ) -> Result<Option<ResidualDemandSplit<C::Value>>, ProgramError>
    where
        O: Operation<Type = ArrayIrType>
            + OperationProvider<ArrayIrType, GuardOperation<ArrayIrType>, Operation = O>
            + PartiallyEvaluatableOperation<TracingContext<ArrayIrValue<A>, O>>,
        C: Context<Type = ArrayIrType, Constant = ArrayIrValue<A>, Operation = O>,
        D: PartialEvaluationDriver<C>,
        ConditionOperation<ArrayIrType>: PartiallyEvaluatableOperation<C>,
        ScanOperation<ArrayIrType>: PartiallyEvaluatableOperation<C>,
    {
        match self {
            Self::Condition(condition) => condition.split_on_residual_demand(context, driver, inputs, demanded_outputs),
            Self::Scan(scan) => scan.split_on_residual_demand(context, driver, inputs, demanded_outputs),
            _ => Ok(None),
        }
    }
}

/// Value-level capability bundle that groups every operation Ryft supports on array IR values, so that generic array
/// IR code can state one bound instead of listing each capability it uses. It is implemented automatically for every
/// value that implements all of its members, and so it must never be implemented manually.
///
/// The bundle extends [`ArrayOperations<ArrayIrType>`](ArrayOperations), through which array IR values apply every
/// array capability to their array members, with the mixed capabilities whose signatures cross the array and
/// first-class-dimension member kinds (e.g., [`DimensionSize`] and [`DynamicManipulationOperations`]), the
/// [`ReferenceOperations`] over [`ArrayReferenceTransform`] paths, and the dynamic random bit generator. It also
/// requires that the [`ValueProjection<ArrayType>`](ValueProjection) of a value satisfies [`ArrayOperations`] and that
/// its [`ValueProjection<DimensionType>`](ValueProjection) satisfies [`DimensionOperations`], so that generic array IR
/// code that projects explicitly (e.g., to compute in the array universe over several operations) does not have to
/// restate `ValueProjection<ArrayType, Projected: ArrayOperations>`-style bounds. That projected guarantee is not
/// implied by the member bound: a blanket implementation that derives `V: X` from `V::Projected: X` cannot be inverted.
///
/// Variants without a value-level capability are necessarily absent. These are the context-side constructors
/// [`DynamicZero`](crate::DynamicZero), [`DynamicOne`](crate::DynamicOne), and [`DynamicIota`](crate::DynamicIota),
/// and the variants that function-level APIs and transforms stage on behalf of values, namely control flow,
/// rematerialization, linear calls, composites, and shard maps.
///
/// Array capabilities apply directly to array IR values, and checked arithmetic over first-class dimensions uses
/// their member projection:
///
/// ```rust
/// # use ryft_core::{Array, ArrayIrValue, DimensionType, DimensionValue, Mul, ProgramError, ValueProjection};
/// # fn main() -> Result<(), ProgramError> {
/// // Array capabilities apply directly to array IR values containing arrays.
/// let left = ArrayIrValue::Array(Array::vector(vec![2.0f64, 3.0]).unwrap());
/// let right = ArrayIrValue::Array(Array::vector(vec![4.0f64, 5.0]).unwrap());
/// assert_eq!(left.mul(&right)?, ArrayIrValue::Array(Array::vector(vec![8.0f64, 15.0]).unwrap()));
///
/// // The same array IR universe also holds first-class dimension values representing extents.
/// let rows = ArrayIrValue::<Array>::Dimension(DimensionValue::constant(2)?);
/// let columns = ArrayIrValue::<Array>::Dimension(DimensionValue::constant(3)?);
///
/// // Project those members so that `mul` uses checked dimension arithmetic.
/// let rows = ValueProjection::<DimensionType>::into_projected(rows)?;
/// let columns = ValueProjection::<DimensionType>::into_projected(columns)?;
/// let elements = rows.mul(&columns)?;
/// assert_eq!(elements.extent(), 6);
/// # Ok(())
/// # }
/// ```
///
/// The [`ParameterProjection`](crate::ParameterProjection) extension trait applies the member projection to a whole
/// [`Parameterized`](crate::Parameterized) tree at a boundary (i.e., `model.project_parameters::<ArrayType>()?` and
/// `projected.lift_parameters::<ArrayIrValue<A>>()?`), which code whose machinery is defined only on [`ArrayType`]
/// uses instead of projecting leaf by leaf. Dense derivative terminals (i.e., [`Jacobian`](crate::Jacobian) and
/// [`Hessian`](crate::Hessian)) use that route for their coordinate machinery.
///
/// As with [`ArrayOperations`], this bundle implies nothing about the tracers derived from an implementing value,
/// and a tracer requirement stays a separate bound.
pub trait ArrayIrOperations:
    Value<Type = ArrayIrType>
    + ArrayOperations<ArrayIrType>
    + ValueProjection<ArrayType, Projected: ArrayOperations<ArrayType>>
    + ValueProjection<DimensionType, Projected: DimensionOperations<DimensionType>>
    + DimensionSize<Extent = Self>
    + DimensionFromScalar
    + DimensionToScalar
    + ReferenceOperations<ArrayReferenceTransform, ArrayIrType>
    + DynamicManipulationOperations<ArrayIrType>
    + DynamicRngBitGenerator<ArrayIrType>
{
}

impl<
    V: Value<Type = ArrayIrType>
        + ArrayOperations<ArrayIrType>
        + ValueProjection<ArrayType>
        + ValueProjection<DimensionType>
        + DimensionSize<Extent = V>
        + DimensionFromScalar
        + DimensionToScalar
        + ReferenceOperations<ArrayReferenceTransform, ArrayIrType>
        + DynamicManipulationOperations<ArrayIrType>
        + DynamicRngBitGenerator<ArrayIrType>,
> ArrayIrOperations for V
where
    <V as ValueProjection<ArrayType>>::Projected: ArrayOperations<ArrayType>,
    <V as ValueProjection<DimensionType>>::Projected: DimensionOperations<DimensionType>,
{
}

impl<A: Value<Type = ArrayType>> From<ArrayOperation<A>> for ArrayIrOperation<A> {
    #[inline]
    fn from(operation: ArrayOperation<A>) -> Self {
        match operation {
            ArrayOperation::Zero(operation) => Self::from(operation),
            ArrayOperation::ParallelRaggedAllToAll(operation) => Self::from(operation),
            ArrayOperation::Condition(operation) => Self::Condition(operation.into()),
            ArrayOperation::While(operation) => Self::While(operation.into()),
            ArrayOperation::Scan(operation) => Self::Scan(operation.into()),
            ArrayOperation::LinearCall(operation) => Self::LinearCall(operation.into()),
            ArrayOperation::Rematerialize(operation) => Self::Rematerialize(operation.into()),
            // The family chooses the native or lifted carrier; payload retyping preserves its rule metadata.
            ArrayOperation::Composite(operation) => match operation.into_family(LiftedCustomRules::Member) {
                CompositeConversion::Attached(operation) => Self::Composite(operation),
                CompositeConversion::Retained(operation) => Self::LiftedComposite(operation),
            },
            ArrayOperation::CompositeTranspose(operation) => match operation.into_family(LiftedCustomRules::Member) {
                CompositeConversion::Attached(operation) => Self::CompositeTranspose(operation),
                CompositeConversion::Retained(operation) => Self::LiftedCompositeTranspose(operation),
            },
            operation => {
                // Preserve existing instruction inputs. Mixed payload conversions such as `PadOperation` require
                // extra extent inputs, which lifting an existing homogeneous instruction cannot introduce.
                Self::Array(operation)
            }
        }
    }
}

impl SerializableOperation<ArrayIrValue<Array>> for ArrayIrOperation<Array> {
    type Serialized = SerializedArrayIrOperation;

    fn encode(
        &self,
        input_types: &[ArrayIrType],
        encoder: &mut SerializationEncoder,
    ) -> Result<SerializedArrayIrOperation, SerializationError> {
        Ok(match self {
            Self::Zero(inner) => SerializedArrayIrOperation::Zero(inner.r#type().encode(encoder)?),
            Self::One(inner) => SerializedArrayIrOperation::One(inner.r#type().encode(encoder)?),
            Self::Iota(inner) => SerializedArrayIrOperation::Iota(inner.encode(encoder)?),
            Self::Array(inner) => {
                let array_inputs = input_types
                    .iter()
                    .map(|r#type| Ok(r#type.as_array_type()?.clone()))
                    .collect::<Result<Vec<_>, SerializationError>>()?;
                SerializedArrayIrOperation::Array(inner.encode(&array_inputs, encoder)?)
            }
            Self::Dimension(inner) => {
                let dimension_inputs = input_types
                    .iter()
                    .map(|r#type| Ok(r#type.as_dimension_type()?.clone()))
                    .collect::<Result<Vec<_>, SerializationError>>()?;
                SerializedArrayIrOperation::Dimension(inner.encode(&dimension_inputs, encoder)?)
            }
            Self::DimensionSize(inner) => {
                let (axis, input_dimension) = inner.encode(input_types, encoder)?;
                SerializedArrayIrOperation::DimensionSize { axis, input_dimension }
            }
            Self::DimensionFromScalar(inner) => SerializedArrayIrOperation::DimensionFromScalar {
                output_type: inner.output_type().encode(encoder)?,
                requires_runtime_assertion: inner.requires_runtime_assertion(),
            },
            Self::DimensionToScalar(_) => SerializedArrayIrOperation::DimensionToScalar,
            Self::ReferenceNew(_) => SerializedArrayIrOperation::ReferenceNew,
            Self::ReferenceRead(_) => SerializedArrayIrOperation::ReferenceRead,
            Self::ReferenceWrite(_) => SerializedArrayIrOperation::ReferenceWrite,
            Self::ReferenceSwap(_) => SerializedArrayIrOperation::ReferenceSwap,
            Self::ReferenceAddUpdate(_) => SerializedArrayIrOperation::ReferenceAddUpdate,
            Self::ReferenceAtomicAddUpdate(_) => SerializedArrayIrOperation::ReferenceAtomicAddUpdate,
            Self::ReferenceFreeze(_) => SerializedArrayIrOperation::ReferenceFreeze,
            Self::ParallelAllGather(inner) => {
                let groups = inner.options().axis_index_groups();
                validate_encoded_collective(inner.axes().names(), groups, inner.mesh(), encoder)?;
                SerializedArrayIrOperation::ParallelAllGather(Box::new(inner.clone()))
            }
            Self::ParallelSumScatter(inner) => {
                let groups = inner.options().axis_index_groups();
                validate_encoded_collective(inner.axes().names(), groups, inner.mesh(), encoder)?;
                SerializedArrayIrOperation::ParallelSumScatter(Box::new(inner.clone()))
            }
            Self::ParallelAllToAll(inner) => {
                let groups = inner.options().axis_index_groups();
                validate_encoded_collective(inner.axes().names(), groups, inner.mesh(), encoder)?;
                SerializedArrayIrOperation::ParallelAllToAll(Box::new(inner.clone()))
            }
            Self::ParallelRaggedAllToAll(inner) => {
                validate_encoded_collective(&[inner.axis_name()], inner.axis_index_groups(), inner.mesh(), encoder)?;
                SerializedArrayIrOperation::ParallelRaggedAllToAll(Box::new(inner.clone()))
            }
            Self::Compare(inner) => SerializedArrayIrOperation::Compare(*inner),
            Self::Reshape(inner) => {
                if let Some(sharding) = inner.output_sharding() {
                    encoder.validate_sharding(sharding)?;
                }
                SerializedArrayIrOperation::Reshape(Box::new(inner.clone()))
            }
            Self::Broadcast(inner) => {
                if let Some(sharding) = inner.output_sharding() {
                    encoder.validate_sharding(sharding)?;
                }
                encoder.reserve_records(inner.output_axes().len())?;
                if let Some(layout) = inner.output_layout() {
                    encoder.reserve_records(layout.record_count())?;
                }
                SerializedArrayIrOperation::Broadcast(Box::new(inner.clone()))
            }
            Self::Pad(inner) => {
                encoder.reserve_records(inner.edge_padding_low().len())?;
                encoder.reserve_records(inner.edge_padding_high().len())?;
                encoder.reserve_records(inner.interior_padding().len())?;
                SerializedArrayIrOperation::Pad(inner.clone())
            }
            Self::Concatenate(inner) => SerializedArrayIrOperation::Concatenate(inner.clone()),
            Self::DynamicSlice(inner) => {
                encoder.reserve_records(inner.strides().len())?;
                SerializedArrayIrOperation::DynamicSlice(inner.clone())
            }
            Self::ShardMap(inner) => SerializedArrayIrOperation::ShardMap(Box::new(inner.encode(encoder)?)),
            Self::Condition(_) => SerializedArrayIrOperation::Condition,
            Self::While(inner) => SerializedArrayIrOperation::While(inner.encode(encoder)),
            Self::Scan(inner) => SerializedArrayIrOperation::Scan(inner.encode(encoder)?),
            Self::Rematerialize(_) => return Err(SerializationError::unsupported(format!("`{}`", self.name()))),
            Self::LinearCall(inner) => SerializedArrayIrOperation::LinearCall(inner.clone()),
            Self::Call(_) => return Err(SerializationError::unsupported(format!("`{}`", self.name()))),
            Self::RngBitGenerator(inner) => SerializedArrayIrOperation::RngBitGenerator(inner.encode(encoder)?),
            Self::Assert(inner) => {
                encoder.validate_string(inner.message())?;
                encoder.reserve_records(inner.labels().len())?;
                for label in inner.labels() {
                    encoder.validate_string(label)?;
                }
                SerializedArrayIrOperation::Assert(inner.clone())
            }
            Self::Guard(_) => return Err(SerializationError::unsupported(format!("`{}`", self.name()))),
            Self::Cast(inner) => SerializedArrayIrOperation::Cast(inner.encode(encoder)?),
            Self::CustomCall(_)
            | Self::Composite(_)
            | Self::CompositeTranspose(_)
            | Self::LiftedComposite(_)
            | Self::LiftedCompositeTranspose(_) => {
                return Err(SerializationError::unsupported(format!("`{}`", self.name())));
            }
        })
    }

    fn decode(
        wire: SerializedArrayIrOperation,
        input_types: &[ArrayIrType],
        decoder: &SerializationDecoder,
    ) -> Result<Self, SerializationError> {
        Ok(match wire {
            SerializedArrayIrOperation::Zero(wire) => Self::Zero(ZeroOperation::new(ArrayType::decode(wire, decoder)?)),
            SerializedArrayIrOperation::One(wire) => Self::One(OneOperation::new(ArrayType::decode(wire, decoder)?)),
            SerializedArrayIrOperation::Iota(wire) => Self::Iota(IotaOperation::decode(wire, decoder)?),
            SerializedArrayIrOperation::Array(wire) => {
                let array_inputs = input_types
                    .iter()
                    .map(|r#type| Ok(r#type.as_array_type()?.clone()))
                    .collect::<Result<Vec<_>, SerializationError>>()?;
                Self::Array(ArrayOperation::decode(wire, &array_inputs, decoder)?)
            }
            SerializedArrayIrOperation::Dimension(wire) => {
                let dimension_inputs = input_types
                    .iter()
                    .map(|r#type| Ok(r#type.as_dimension_type()?.clone()))
                    .collect::<Result<Vec<_>, SerializationError>>()?;
                Self::Dimension(DimensionOperation::decode(wire, &dimension_inputs, decoder)?)
            }
            SerializedArrayIrOperation::DimensionSize { axis, input_dimension } => {
                Self::DimensionSize(DimensionSizeOperation::decode(axis, input_dimension, input_types, decoder)?)
            }
            SerializedArrayIrOperation::DimensionFromScalar { output_type, requires_runtime_assertion } => {
                Self::DimensionFromScalar(DimensionFromScalarOperation::decode(
                    DimensionType::decode(output_type, decoder)?,
                    requires_runtime_assertion,
                ))
            }
            SerializedArrayIrOperation::DimensionToScalar => Self::DimensionToScalar(DimensionToScalarOperation),
            SerializedArrayIrOperation::ReferenceNew => Self::ReferenceNew(ReferenceNewOperation::new()),
            SerializedArrayIrOperation::ReferenceRead => Self::ReferenceRead(ReferenceReadOperation::new()),
            SerializedArrayIrOperation::ReferenceWrite => Self::ReferenceWrite(ReferenceWriteOperation::new()),
            SerializedArrayIrOperation::ReferenceSwap => Self::ReferenceSwap(ReferenceSwapOperation::new()),
            SerializedArrayIrOperation::ReferenceAddUpdate => {
                Self::ReferenceAddUpdate(ReferenceAddUpdateOperation::new())
            }
            SerializedArrayIrOperation::ReferenceAtomicAddUpdate => {
                Self::ReferenceAtomicAddUpdate(ReferenceAtomicAddUpdateOperation::new())
            }
            SerializedArrayIrOperation::ReferenceFreeze => Self::ReferenceFreeze(ReferenceFreezeOperation::new()),
            SerializedArrayIrOperation::ParallelAllGather(operation) => {
                let (axis_count, groups) = (operation.axes().names().len(), operation.options().axis_index_groups());
                validate_decoded_collective(axis_count, groups, operation.mesh(), decoder)?;
                Self::ParallelAllGather(*operation)
            }
            SerializedArrayIrOperation::ParallelSumScatter(operation) => {
                let (axis_count, groups) = (operation.axes().names().len(), operation.options().axis_index_groups());
                validate_decoded_collective(axis_count, groups, operation.mesh(), decoder)?;
                Self::ParallelSumScatter(*operation)
            }
            SerializedArrayIrOperation::ParallelAllToAll(operation) => {
                let (axis_count, groups) = (operation.axes().names().len(), operation.options().axis_index_groups());
                validate_decoded_collective(axis_count, groups, operation.mesh(), decoder)?;
                Self::ParallelAllToAll(*operation)
            }
            SerializedArrayIrOperation::ParallelRaggedAllToAll(operation) => {
                validate_decoded_collective(1, operation.axis_index_groups(), operation.mesh(), decoder)?;
                Self::ParallelRaggedAllToAll(*operation)
            }
            SerializedArrayIrOperation::Compare(operation) => Self::Compare(operation),
            SerializedArrayIrOperation::Reshape(operation) => {
                if let Some(sharding) = operation.output_sharding() {
                    decoder.reserve_records(sharding.record_count())?;
                }
                Self::Reshape(*operation)
            }
            SerializedArrayIrOperation::Broadcast(operation) => {
                decoder.reserve_records(operation.output_axes().len())?;
                if let Some(layout) = operation.output_layout() {
                    decoder.reserve_records(layout.record_count())?;
                }
                if let Some(sharding) = operation.output_sharding() {
                    decoder.reserve_records(sharding.record_count())?;
                }
                Self::Broadcast(*operation)
            }
            SerializedArrayIrOperation::Pad(operation) => {
                decoder.reserve_records(operation.edge_padding_low().len())?;
                decoder.reserve_records(operation.edge_padding_high().len())?;
                decoder.reserve_records(operation.interior_padding().len())?;
                Self::Pad(operation)
            }
            SerializedArrayIrOperation::Concatenate(operation) => Self::Concatenate(operation),
            SerializedArrayIrOperation::DynamicSlice(operation) => {
                // The sizes of a mixed record are not charged, because type inference rejects a record that has any.
                decoder.reserve_records(operation.strides().len())?;
                Self::DynamicSlice(operation)
            }
            SerializedArrayIrOperation::ShardMap(wire) => Self::ShardMap(ShardMapOperation::decode(*wire, decoder)?),
            SerializedArrayIrOperation::Condition => Self::Condition(ConditionOperation::new()),
            SerializedArrayIrOperation::While(operation) => Self::While(operation),
            SerializedArrayIrOperation::Scan(wire) => Self::Scan(ScanOperation::decode(wire, decoder)?),
            SerializedArrayIrOperation::LinearCall(operation) => Self::LinearCall(operation),
            SerializedArrayIrOperation::RngBitGenerator(wire) => {
                Self::RngBitGenerator(RngBitGeneratorOperation::decode(wire, decoder)?)
            }
            SerializedArrayIrOperation::Assert(operation) => {
                decoder.reserve_records(operation.labels().len())?;
                Self::Assert(operation)
            }
            SerializedArrayIrOperation::Cast(wire) => Self::Cast(CastOperation::decode(wire, decoder)?),
        })
    }
}

impl SemanticKeyOperation<ArrayIrValue<Array>> for ArrayIrOperation<Array> {
    type Key = ArrayIrOperationKey;

    fn encode_operation_key(
        &self,
        input_types: &[ArrayIrType],
        encoder: &mut SemanticKeyEncoder,
    ) -> Result<ArrayIrOperationKey, SerializationError> {
        Ok(match self {
            Self::Array(inner) => {
                let array_inputs = input_types
                    .iter()
                    .map(|r#type| Ok(r#type.as_array_type()?.clone()))
                    .collect::<Result<Vec<_>, SerializationError>>()?;
                ArrayIrOperationKey::Array(inner.encode_operation_key(&array_inputs, encoder)?)
            }
            Self::Dimension(inner) => {
                let dimension_inputs = input_types
                    .iter()
                    .map(|r#type| Ok(r#type.as_dimension_type()?.clone()))
                    .collect::<Result<Vec<_>, SerializationError>>()?;
                ArrayIrOperationKey::Dimension(inner.encode_operation_key(&dimension_inputs, encoder)?)
            }
            Self::Rematerialize(_) => {
                return Err(TypeError::invalid(format!(
                    "`{REMATERIALIZE_OPERATION_NAME}` operations have no semantic key encoding, because the identity \
                     of their residual policies is local to the process",
                ))
                .into());
            }
            Self::Call(inner) => ArrayIrOperationKey::Call(inner.encode_key(ArrayIrType::encode, encoder)?),
            Self::Guard(inner) => ArrayIrOperationKey::Guard(inner.encode_key(ArrayIrType::encode, encoder)?),
            Self::CustomCall(inner) => ArrayIrOperationKey::CustomCall(inner.encode_key(encoder)?),
            Self::Composite(inner) => ArrayIrOperationKey::Composite(inner.encode_key(ArrayIrType::encode, encoder)?),
            Self::CompositeTranspose(inner) => {
                let message = if inner.rules().is_some() {
                    format!(
                        "`{COMPOSITE_TRANSPOSE_OPERATION_NAME}` operations with retained rules have no semantic key \
                         encoding, because the identity of their rules is local to the process",
                    )
                } else {
                    format!("`{COMPOSITE_TRANSPOSE_OPERATION_NAME}` operations have no semantic key encoding")
                };
                return Err(TypeError::invalid(message).into());
            }
            Self::LiftedComposite(inner) => {
                ArrayIrOperationKey::LiftedComposite(inner.encode_key(ArrayIrType::encode, encoder)?)
            }
            Self::LiftedCompositeTranspose(inner) => {
                let message = if inner.rules().is_some() {
                    format!(
                        "`{COMPOSITE_TRANSPOSE_OPERATION_NAME}` operations with retained rules have no semantic key \
                         encoding, because the identity of their rules is local to the process",
                    )
                } else {
                    format!("`{COMPOSITE_TRANSPOSE_OPERATION_NAME}` operations have no semantic key encoding")
                };
                return Err(TypeError::invalid(message).into());
            }
            _ => ArrayIrOperationKey::Wire(self.encode(input_types, encoder.encoder())?),
        })
    }
}

/// Checked wire representation of [`ArrayIrOperation`] payloads over concrete [`Array`] and [`DimensionValue`]
/// literals, ordered to match [`ArrayIrOperation`]. [`ArrayIrOperation`] uses [`SerializedArrayIrOperation`]
/// rather than deriving [`Serialize`] and [`Deserialize`] directly because homogeneous [`ArrayOperation`] and
/// [`DimensionOperation`] members delegate to [`SerializedArrayOperation`] and [`SerializedDimensionOperation`],
/// and the cached dimension metadata of [`DimensionSizeOperation`] is rebuilt from the instruction's input types
/// unless the operation declares a dimension that its input refines.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub enum SerializedArrayIrOperation {
    Zero(SerializedArrayType),
    One(SerializedArrayType),
    Iota(SerializedIotaOperation),
    Array(SerializedArrayOperation),
    Dimension(SerializedDimensionOperation),
    DimensionSize { axis: usize, input_dimension: Option<SerializedDimension> },
    DimensionFromScalar { output_type: SerializedDimension, requires_runtime_assertion: bool },
    DimensionToScalar,
    ReferenceNew,
    ReferenceRead,
    ReferenceWrite,
    ReferenceSwap,
    ReferenceAddUpdate,
    ReferenceAtomicAddUpdate,
    ReferenceFreeze,
    ParallelAllGather(Box<ParallelAllGatherOperation>),
    ParallelSumScatter(Box<ParallelSumScatterOperation>),
    ParallelAllToAll(Box<ParallelAllToAllOperation>),
    ParallelRaggedAllToAll(Box<ParallelRaggedAllToAllOperation>),
    Compare(CompareOperation<ArrayIrType>),
    Reshape(Box<DynamicReshapeOperation>),
    Broadcast(Box<DynamicBroadcastOperation>),
    Pad(PadOperation<ArrayIrType>),
    Concatenate(ConcatenateOperation<ArrayIrType>),
    DynamicSlice(DynamicSliceOperation<ArrayIrType>),
    ShardMap(Box<SerializedShardMapOperation>),
    Condition,
    While(WhileOperation<ArrayIrType>),
    Scan(SerializedScanOperation),
    LinearCall(LinearCallOperation<ArrayIrType>),
    RngBitGenerator(SerializedRngBitGeneratorOperation),
    Assert(AssertOperation<ArrayIrType>),
    Cast(SerializedCastOperation<SerializedArrayIrType>),
}

/// Semantic key record of [`ArrayIrOperation`] payloads over concrete [`Array`] and [`DimensionValue`] literals.
/// A payload that has a wire record uses it as its key record, homogeneous members use the key record of their own
/// family, and the remaining variants cover payloads outside the portable schema.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub enum ArrayIrOperationKey {
    Wire(SerializedArrayIrOperation),
    Array(ArrayOperationKey),
    Dimension(DimensionOperationKey),
    Guard(GuardOperationKey),
    Call(CallOperationKey<SerializedArrayIrType>),
    CustomCall(CustomCallOperationKey),
    Composite(CompositeOperationKey<SerializedArrayIrType>),
    LiftedComposite(CompositeOperationKey<SerializedArrayIrType>),
}

/// Validates the cumulative transport budgets of the axis names, the participant groups, and the mesh of a collective
/// operation using `encoder`.
fn validate_encoded_collective(
    axis_names: &[impl AsRef<str>],
    axis_index_groups: Option<&[Vec<usize>]>,
    mesh: Option<&LogicalMesh>,
    encoder: &mut SerializationEncoder,
) -> Result<(), SerializationError> {
    encoder.reserve_records(axis_names.len())?;
    for axis_name in axis_names {
        encoder.validate_string(axis_name.as_ref())?;
    }

    if let Some(axis_index_groups) = axis_index_groups {
        encoder.reserve_records(axis_index_groups.len())?;
        for group in axis_index_groups {
            encoder.reserve_records(group.len())?;
        }
    }

    if let Some(mesh) = mesh {
        encoder.reserve_records(mesh.axes().len())?;
        for axis in mesh.axes() {
            encoder.validate_string(axis.name())?;
        }
    }

    Ok(())
}

/// Validates the cumulative transport budgets of the `axis_count` axis names, the participant groups, and the mesh of
/// a decoded collective operation using `decoder`.
fn validate_decoded_collective(
    axis_count: usize,
    axis_index_groups: Option<&[Vec<usize>]>,
    mesh: Option<&LogicalMesh>,
    decoder: &SerializationDecoder,
) -> Result<(), SerializationError> {
    decoder.reserve_records(axis_count)?;
    if let Some(axis_index_groups) = axis_index_groups {
        decoder.reserve_records(axis_index_groups.len())?;
        for group in axis_index_groups {
            decoder.reserve_records(group.len())?;
        }
    }

    if let Some(mesh) = mesh {
        decoder.reserve_records(mesh.axes().len())?;
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::hash::Hash;
    use std::num::NonZeroUsize;

    use indoc::indoc;
    use pretty_assertions::assert_eq;

    use crate::arrays::addressing::ArraySliceAxis;
    use crate::arrays::arrays::Array;
    use crate::arrays::batching::{ArrayBatchingPolicy, ArrayIrBatch, ArrayIrBatchingPolicy};
    use crate::arrays::dimensions::DimensionValue;
    use crate::arrays::ir::ArrayIrValue;
    use crate::arrays::operations::{ArrayIrOperation, ArrayOperation, DimensionOperation};
    use crate::arrays::references::{ArrayReferenceTransform, ArrayReferenceTransformIndex};
    use crate::arrays::sharding::meshes::{Device, DeviceMesh, LogicalMesh, MeshAxis, MeshAxisType};
    use crate::arrays::sharding::placements::Placement;
    use crate::arrays::sharding::shardings::{Sharding, ShardingDimension};
    use crate::arrays::types::arrays::ArrayType;
    use crate::arrays::types::data::DataType;
    use crate::arrays::types::dimensions::{
        Dimension, DimensionBounds, DimensionError, DimensionMemberType, DimensionType, DimensionVariable,
        MAX_DIMENSION_EXTENT, Shape,
    };
    use crate::arrays::types::ir::ArrayIrType;
    use crate::arrays::types::layouts::{Layout, StridedLayout};
    use crate::arrays::types::memories::Memory;
    use crate::batching::{BatchAxis, BatchingContext, BatchingTracer};
    use crate::contexts::{Context, EagerContext, StagingContext};
    use crate::differentiation::{
        DOTS_SAVABLE_POLICY_NAME, DifferentiationContext, DotsSavable, LinearizationTracer, NothingSavable,
        PartitionedDifferentiationPolicy,
    };
    use crate::macros::check_operation_type_inference;
    use crate::operations::{
        Accuracy, AddOperation, AssertOperation, CollectiveAxes, CollectiveMode, CollectiveOperation,
        CollectiveOptions, ComparisonDirection, CompositeJvpRule, CompositeKey, CompositeOperation,
        CompositeTransposeOperation, ConcatenateOperation, ConditionOperation, CumulativeKind, CustomRuleDefinition,
        CustomRuleRegistration, DimensionAddOperation, DimensionFromScalarOperation, DimensionMulOperation,
        DimensionSizeOperation, DotAlgorithm, DotAlgorithmPreset, DotDimensionNumbers, DotInputPrecision, DotPrecision,
        DynamicBroadcastOperation, DynamicReshapeOperation, FactorKind, GatherDimensionNumbers, MulOperation,
        NamedComposite, ParallelAllGatherOutputVariance, ParallelCastTarget, RaggedDotDimensionNumbers,
        RandomAlgorithm, ReduceOperation, ReductionKind, RematerializationOptimizationBarrier, RoundingMethod,
        ScanOperation, ScatterDimensionNumbers, ScatterReductionKind, ShardMapBoundary, ShiftKind, SortDirection,
        Tolerance, TriangleKind, TriangularSolveOptions, WhileOperation, ZeroOperation,
    };
    use crate::parameters::Placeholder;
    use crate::partial::{PartialEvaluationContext, PartialValue, ResidualPolicyReference};
    use crate::programs::serialization::{
        MAXIMUM_SERIALIZED_RECORDS, MAXIMUM_SERIALIZED_STRING_BYTES, SerializedProgram,
    };
    use crate::programs::{
        Atom, AtomId, EffectClass, EffectClasses, LiteralIdentity, Operation, OperationProjection, Program,
        ProgramBuilder, ProgramError, ReferenceAccessOperation, ReferenceType, RegionInterface, Type, TypeError,
        TypeIdentityPosition, TypeIdentityRenaming, Typed, TypedProgram, Value, ValueProjection,
    };
    use crate::tests::hash_of;
    use crate::tracing::{Trace, Tracer, TracingContext};

    use super::*;

    type TestValue = ArrayIrValue<Array>;
    type TestOperation = ArrayIrOperation<Array>;
    type TestProgram = Program<TestValue, TestOperation, Vec<TestValue>, Vec<TestValue>>;

    /// Asserts at compile time that an operation family implements equality and hashing.
    fn assert_identity<T: Eq + Hash>() {}

    /// Builds an array IR scalar `f64` [`Program`] from `build`, which receives the region builder together with its
    /// `input_count` scalar inputs and returns the region's output atoms.
    fn array_ir_scalar_program<BuildFn>(input_count: usize, build: BuildFn) -> TestProgram
    where
        BuildFn: FnOnce(&mut ProgramBuilder<TestValue, TestOperation>, &[AtomId]) -> Vec<AtomId>,
    {
        let array_type = ArrayType::scalar(DataType::F64);
        let mut builder = ProgramBuilder::<TestValue, TestOperation>::new();
        let inputs = (0..input_count).map(|_| builder.add_input(array_type.clone().into())).collect::<Vec<_>>();
        let outputs = build(&mut builder, inputs.as_slice());
        let output_count = outputs.len();
        builder.build(outputs, vec![Placeholder; input_count], vec![Placeholder; output_count]).unwrap()
    }

    /// Stages `input * scale` in `builder` and returns its result atom.
    fn array_ir_scaled(builder: &mut ProgramBuilder<TestValue, TestOperation>, input: AtomId, scale: f64) -> AtomId {
        let scale = builder.add_constant(ArrayIrValue::Array(Array::scalar(scale).unwrap()));
        builder
            .add_instruction(ArrayOperation::Mul(MulOperation::new()), Vec::new(), vec![input, scale], None)
            .unwrap()[0]
    }

    /// Builds the `["primal", "jvp"]` regions of an array IR `composite` call with a JVP rule, implementing
    /// `primal(x) = 2 * x` with the deliberately distinct rule `jvp(x, dx) = (2 * x, 3 * dx)`, so a surviving composite
    /// boundary stays detectable in a transformed program's numbers.
    fn array_ir_custom_jvp_regions() -> Vec<TestProgram> {
        vec![
            array_ir_scalar_program(1, |builder, inputs| vec![array_ir_scaled(builder, inputs[0], 2.0)]),
            array_ir_scalar_program(2, |builder, inputs| {
                vec![array_ir_scaled(builder, inputs[0], 2.0), array_ir_scaled(builder, inputs[1], 3.0)]
            }),
        ]
    }

    /// Builds the `["primal", "forward", "backward"]` regions of an array IR `composite` call with reverse mode rules,
    /// implementing `primal(x) = 2 * x`, `forward(x) = (2 * x, x)`, and the deliberately distinct rule
    /// `backward(r, ȳ) = 3 * ȳ`.
    fn array_ir_custom_vjp_regions() -> Vec<TestProgram> {
        vec![
            array_ir_scalar_program(1, |builder, inputs| vec![array_ir_scaled(builder, inputs[0], 2.0)]),
            array_ir_scalar_program(1, |builder, inputs| vec![array_ir_scaled(builder, inputs[0], 2.0), inputs[0]]),
            array_ir_scalar_program(2, |builder, inputs| vec![array_ir_scaled(builder, inputs[1], 3.0)]),
        ]
    }

    /// Batches one array IR region-carrying payload over a single input mapped along axis zero and returns the
    /// rendered staged program together with the result's [`BatchAxis`].
    fn batched_array_ir_payload(operation: ArrayOperation<Array>, regions: Vec<TestProgram>) -> (String, BatchAxis) {
        let extent = DimensionVariable::new("batch", DimensionBounds::new(1, Some(9)).unwrap());
        let trace = TracingContext::<TestValue, TestOperation>::new();
        let extent_input = trace.input(DimensionType::from(extent.clone()).into());
        let mapped = trace.input(ArrayType::new(DataType::F64, Shape::new(vec![Dimension::Dynamic(extent)])).into());
        let context = BatchingContext::<_, ArrayIrBatchingPolicy>::new(trace.clone(), extent_input);
        let input = BatchingTracer::new(context.clone(), ArrayIrBatch::new(mapped, BatchAxis::new(0)).unwrap());
        let output = context.bind(operation, regions, std::slice::from_ref(&input)).unwrap().remove(0);
        let batch_axis = output.batch().batch_axis();
        let program = trace
            .builder()
            .borrow()
            .clone()
            .build::<Vec<TestValue>, Vec<TestValue>>(
                vec![output.batch().value().atom_id().unwrap()],
                vec![Placeholder; 2],
                vec![Placeholder],
            )
            .unwrap();
        (program.to_string(), batch_axis)
    }

    /// Builds an array IR program holding one `composite` call with a JVP rule over a scalar input.
    fn array_ir_custom_jvp_program() -> TestProgram {
        let mut builder = ProgramBuilder::<TestValue, TestOperation>::new();
        let regions = array_ir_custom_jvp_regions()
            .into_iter()
            .map(|region| builder.import_region(region.entry_region_ref()))
            .collect::<Vec<_>>();
        let input = builder.add_input(ArrayType::scalar(DataType::F64).into());
        let output = builder
            .add_instruction(
                ArrayOperation::Composite(CompositeOperation::from_rule_regions(CompositeJvpRule::Explicit, false)),
                regions,
                vec![input],
                None,
            )
            .unwrap()[0];
        builder.build(vec![output], vec![Placeholder], vec![Placeholder]).unwrap()
    }

    /// Builds a shape-polymorphic program whose dimension product supplies the same explicit extent to a reshape
    /// and a broadcast. The stored multiplication remains visible until staging or partial evaluation folds it.
    fn array_ir_shared_extent_program() -> TestProgram {
        let extent_type = DimensionType::new("extent", DimensionBounds::new(1, Some(5)).unwrap());
        let input_type = ArrayType::new(DataType::F64, Shape::new(vec![extent_type.dimension().clone()]));

        // Build one stored program in which ordinary dimension arithmetic supplies explicit reshape and broadcast
        // inputs. The repeated extent edge deliberately feeds both shape operations.
        let mut builder = ProgramBuilder::<TestValue, TestOperation>::new();
        let input = builder.add_input(input_type.into());
        let extent = builder.add_input(extent_type.clone().into());
        let one_value = DimensionValue::constant(1).unwrap();
        let one_type = one_value.r#type().into_owned();
        let one = builder.add_constant(ArrayIrValue::Dimension(one_value));
        let repeated_extent = builder
            .add_instruction(
                DimensionOperation::Mul(DimensionMulOperation::new(&extent_type, &one_type).unwrap()),
                Vec::new(),
                vec![extent, one],
                None,
            )
            .unwrap()[0];
        let two = builder
            .add_instruction(
                DimensionOperation::Add(DimensionAddOperation::new(&one_type, &one_type).unwrap()),
                Vec::new(),
                vec![one, one],
                None,
            )
            .unwrap()[0];
        let reshaped = builder
            .add_instruction(DynamicReshapeOperation::new(), Vec::new(), vec![input, one, repeated_extent], None)
            .unwrap()[0];
        let output = builder
            .add_instruction(
                DynamicBroadcastOperation::new(vec![0, 1]),
                Vec::new(),
                vec![reshaped, two, repeated_extent],
                None,
            )
            .unwrap()[0];
        builder
            .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(
                vec![output],
                vec![Placeholder, Placeholder],
                vec![Placeholder],
            )
            .unwrap()
    }

    /// Returns one instance of every [`SerializedArrayOperation`] variant, paired with the stable JSON of its wire
    /// record. The instances use static types, so that their records need no dimension variable table entries.
    fn portable_array_operations() -> Vec<(ArrayOperation<Array>, serde_json::Value)> {
        let f32_2 = ArrayType::new_static(DataType::F32, [2]);
        let f32_2x3 = ArrayType::new_static(DataType::F32, [2, 3]);
        let mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Explicit).unwrap()]).unwrap();
        let sharding = Sharding::new(mesh.clone(), vec![ShardingDimension::sharded(["x"])]).unwrap();
        let mesh_json = serde_json::json!([{ "name": "x", "size": 2, "type": "Explicit" }]);
        let f32_2_json = serde_json::json!({
            "data_type": "F32",
            "shape": [{ "Static": 2 }],
            "layout": null,
            "memory": "Device",
            "sharding": null,
        });
        let f32_2x3_json = serde_json::json!({
            "data_type": "F32",
            "shape": [{ "Static": 2 }, { "Static": 3 }],
            "layout": null,
            "memory": "Device",
            "sharding": null,
        });
        let sharding_json = serde_json::json!({
            "mesh": [{ "name": "x", "size": 2, "type": "Explicit" }],
            "dimensions": [{ "Sharded": ["x"] }],
            "unreduced_axes": [],
            "unreduced_kind": "Sum",
            "reduced_axes": [],
            "varying_manual_axes": [],
        });
        vec![
            (
                ArrayOperation::<Array>::Zero(ZeroOperation::new(f32_2x3.clone())),
                serde_json::json!({ "Zero": f32_2x3_json }),
            ),
            (ArrayOperation::ZeroLike(ZeroLikeOperation::new()), serde_json::json!("ZeroLike")),
            (ArrayOperation::One(OneOperation::new(f32_2x3.clone())), serde_json::json!({ "One": f32_2x3_json })),
            (ArrayOperation::OneLike(OneLikeOperation::new()), serde_json::json!("OneLike")),
            (
                ArrayOperation::Constant(ConstantOperation::new(Array::vector(vec![1.0f32, -0.0]).unwrap())),
                serde_json::json!({ "Constant": { "type": f32_2_json, "bytes": "0000803f00000080" } }),
            ),
            (
                ArrayOperation::Iota(IotaOperation::new(f32_2x3.clone(), 1).unwrap()),
                serde_json::json!({ "Iota": { "type": f32_2x3_json, "dimension": 1 } }),
            ),
            (
                ArrayOperation::FillLike(FillLikeOperation::new(Array::scalar(2.0f32).unwrap()).unwrap()),
                serde_json::json!({
                    "FillLike": {
                        "type": {
                            "data_type": "F32",
                            "shape": [],
                            "layout": null,
                            "memory": "Device",
                            "sharding": null,
                        },
                        "bytes": "00000040",
                    },
                }),
            ),
            (
                ArrayOperation::IotaLike(IotaLikeOperation::new(0, DataType::I32).unwrap()),
                serde_json::json!({ "IotaLike": { "dimension": 0, "data_type": "I32" } }),
            ),
            (ArrayOperation::Min(MinOperation::new()), serde_json::json!("Min")),
            (ArrayOperation::Max(MaxOperation::new()), serde_json::json!("Max")),
            (ArrayOperation::Clamp(ClampOperation::new()), serde_json::json!("Clamp")),
            (ArrayOperation::Sign(SignOperation::new()), serde_json::json!("Sign")),
            (ArrayOperation::Neg(NegOperation::new()), serde_json::json!("Neg")),
            (ArrayOperation::Abs(AbsOperation::new()), serde_json::json!("Abs")),
            (ArrayOperation::Add(AddOperation::new()), serde_json::json!("Add")),
            (ArrayOperation::Sub(SubOperation::new()), serde_json::json!("Sub")),
            (ArrayOperation::SaturatingSub(SaturatingSubOperation::new()), serde_json::json!("SaturatingSub")),
            (ArrayOperation::Mul(MulOperation::new()), serde_json::json!("Mul")),
            (ArrayOperation::Div(DivOperation::new()), serde_json::json!("Div")),
            (ArrayOperation::Rem(RemOperation::new()), serde_json::json!("Rem")),
            (ArrayOperation::Pow(PowOperation::new()), serde_json::json!("Pow")),
            (ArrayOperation::Sqrt(SqrtOperation::new()), serde_json::json!({ "Sqrt": "Default" })),
            (ArrayOperation::Rsqrt(RsqrtOperation::new()), serde_json::json!({ "Rsqrt": "Default" })),
            (ArrayOperation::Sin(SinOperation::new()), serde_json::json!({ "Sin": "Default" })),
            (ArrayOperation::Cos(CosOperation::new()), serde_json::json!({ "Cos": "Default" })),
            (ArrayOperation::Tan(TanOperation::new()), serde_json::json!({ "Tan": "Default" })),
            (ArrayOperation::Tanh(TanhOperation::new()), serde_json::json!({ "Tanh": "Default" })),
            (ArrayOperation::Atan2(Atan2Operation::new()), serde_json::json!("Atan2")),
            (ArrayOperation::Exp(ExpOperation::new()), serde_json::json!({ "Exp": "Default" })),
            (ArrayOperation::ExpM1(ExpM1Operation::new()), serde_json::json!({ "ExpM1": "Default" })),
            (ArrayOperation::Log(LogOperation::new()), serde_json::json!({ "Log": "Default" })),
            (ArrayOperation::Ln1p(Ln1pOperation::new()), serde_json::json!({ "Ln1p": "Default" })),
            (ArrayOperation::LogAddExp(LogAddExpOperation::new()), serde_json::json!("LogAddExp")),
            (ArrayOperation::Logistic(LogisticOperation::new()), serde_json::json!({ "Logistic": "Default" })),
            (ArrayOperation::Erf(ErfOperation::new()), serde_json::json!("Erf")),
            (ArrayOperation::Floor(FloorOperation::new()), serde_json::json!("Floor")),
            (ArrayOperation::Ceil(CeilOperation::new()), serde_json::json!("Ceil")),
            (ArrayOperation::Round(RoundOperation::new()), serde_json::json!({ "Round": "ToNearestEven" })),
            (
                ArrayOperation::Round(RoundOperation::new().with_rounding_method(RoundingMethod::AwayFromZero)),
                serde_json::json!({ "Round": "AwayFromZero" }),
            ),
            (ArrayOperation::Not(NotOperation::new()), serde_json::json!("Not")),
            (ArrayOperation::And(AndOperation::new()), serde_json::json!("And")),
            (ArrayOperation::Or(OrOperation::new()), serde_json::json!("Or")),
            (ArrayOperation::Xor(XorOperation::new()), serde_json::json!("Xor")),
            (ArrayOperation::Shift(ShiftOperation::new(ShiftKind::Left)), serde_json::json!({ "Shift": "Left" })),
            (
                ArrayOperation::Shift(ShiftOperation::new(ShiftKind::RightLogical)),
                serde_json::json!({ "Shift": "RightLogical" }),
            ),
            (
                ArrayOperation::Shift(ShiftOperation::new(ShiftKind::RightArithmetic)),
                serde_json::json!({ "Shift": "RightArithmetic" }),
            ),
            (
                ArrayOperation::CountLeadingZeros(CountLeadingZerosOperation::new()),
                serde_json::json!("CountLeadingZeros"),
            ),
            (ArrayOperation::Complex(ComplexOperation::new()), serde_json::json!("Complex")),
            (ArrayOperation::Real(RealOperation::new()), serde_json::json!("Real")),
            (ArrayOperation::Imaginary(ImaginaryOperation::new()), serde_json::json!("Imaginary")),
            (ArrayOperation::Conjugate(ConjugateOperation::new()), serde_json::json!("Conjugate")),
            (
                ArrayOperation::Reduce(ReduceOperation::new(vec![0], ReductionKind::Sum)),
                serde_json::json!({ "Reduce": { "axes": [0], "kind": "Sum", "output_sharding": null } }),
            ),
            (
                ArrayOperation::ArgMax(ArgMaxOperation::new(0, DataType::I32)),
                serde_json::json!({ "ArgMax": { "axis": 0, "index_data_type": "I32" } }),
            ),
            (
                ArrayOperation::ArgMin(ArgMinOperation::new(1, DataType::I64)),
                serde_json::json!({ "ArgMin": { "axis": 1, "index_data_type": "I64" } }),
            ),
            (
                ArrayOperation::Cumulative(CumulativeOperation::new(0, CumulativeKind::Sum)),
                serde_json::json!({ "Cumulative": { "axis": 0, "kind": "Sum", "reverse": false } }),
            ),
            (
                ArrayOperation::Sort(SortOperation::new(0, SortDirection::Descending)),
                serde_json::json!({
                    "Sort": { "axis": 0, "key_count": 1, "direction": "Descending", "ordering": "Canonical" },
                }),
            ),
            (
                ArrayOperation::Dot(DotOperation::matmul()),
                serde_json::json!({
                    "Dot": {
                        "dimensions": {
                            "lhs_contracting_dimensions": [1],
                            "rhs_contracting_dimensions": [0],
                            "lhs_batching_dimensions": [],
                            "rhs_batching_dimensions": [],
                        },
                        "precision": { "Inputs": { "lhs": "Default", "rhs": "Default" } },
                        "accumulation_type": null,
                        "output_sharding": null,
                    },
                }),
            ),
            (
                ArrayOperation::RaggedDot(RaggedDotOperation::new(RaggedDotDimensionNumbers::matmul())),
                serde_json::json!({
                    "RaggedDot": {
                        "dimensions": {
                            "dot_dimensions": {
                                "lhs_contracting_dimensions": [1],
                                "rhs_contracting_dimensions": [1],
                                "lhs_batching_dimensions": [],
                                "rhs_batching_dimensions": [],
                            },
                            "lhs_ragged_dimension": 0,
                            "rhs_group_dimension": 0,
                        },
                    },
                }),
            ),
            (
                ArrayOperation::ScaledDot(ScaledDotOperation::new(
                    DotDimensionNumbers::new(vec![1], vec![0], vec![], vec![]),
                    DataType::F32,
                    true,
                    false,
                )),
                serde_json::json!({
                    "ScaledDot": {
                        "dimensions": {
                            "lhs_contracting_dimensions": [1],
                            "rhs_contracting_dimensions": [0],
                            "lhs_batching_dimensions": [],
                            "rhs_batching_dimensions": [],
                        },
                        "accumulation_type": "F32",
                        "has_lhs_scale": true,
                        "has_rhs_scale": false,
                    },
                }),
            ),
            (
                ArrayOperation::TriangularSolve(TriangularSolveOperation::new(TriangularSolveOptions::new(
                    TriangleKind::Lower,
                ))),
                serde_json::json!({
                    "TriangularSolve": {
                        "options": {
                            "side": "Left",
                            "triangle": "Lower",
                            "unit_diagonal": false,
                            "transposition": "None",
                        },
                    },
                }),
            ),
            (ArrayOperation::Cholesky(CholeskyOperation), serde_json::json!("Cholesky")),
            (
                ArrayOperation::Qr(QrOperation::new(FactorKind::Reduced)),
                serde_json::json!({ "Qr": { "factors": "Reduced" } }),
            ),
            (
                ArrayOperation::HermitianEigendecomposition(HermitianEigendecompositionOperation::new(true)),
                serde_json::json!({ "HermitianEigendecomposition": { "computes_eigenvectors": true } }),
            ),
            (
                ArrayOperation::SingularValueDecomposition(SingularValueDecompositionOperation::new(Some(
                    FactorKind::Reduced,
                ))),
                serde_json::json!({ "SingularValueDecomposition": { "factors": "Reduced" } }),
            ),
            (
                ArrayOperation::AxisIndex(AxisIndexOperation::new("x".to_string()).with_mesh(mesh)),
                serde_json::json!({ "AxisIndex": { "axis_name": "x", "mesh": mesh_json } }),
            ),
            (
                ArrayOperation::ParallelReduce(
                    ParallelReduceOperation::grouped(
                        ReductionKind::Sum,
                        "x".to_string(),
                        4,
                        vec![vec![0, 1], vec![2, 3]],
                    )
                    .unwrap(),
                ),
                serde_json::json!({
                    "ParallelReduce": {
                        "kind": "Sum",
                        "axis_name": "x",
                        "axis_size": 4,
                        "axis_index_groups": [[0, 1], [2, 3]],
                        "mesh": null,
                    },
                }),
            ),
            (
                ArrayOperation::ParallelVary(ParallelVaryOperation::new("x".to_string())),
                serde_json::json!({ "ParallelVary": { "axis_name": "x" } }),
            ),
            (
                ArrayOperation::ParallelCast(ParallelCastOperation::new("x".to_string(), ParallelCastTarget::Varying)),
                serde_json::json!({ "ParallelCast": { "axis_name": "x", "target": "Varying" } }),
            ),
            (
                ArrayOperation::ParallelAllGather(ParallelAllGatherOperation::new(
                    "x",
                    2,
                    0,
                    CollectiveOptions::tiled(),
                    ParallelAllGatherOutputVariance::Invariant,
                )),
                serde_json::json!({
                    "ParallelAllGather": {
                        "axes": ["x"],
                        "axis_size": 2,
                        "concatenation_axis": 0,
                        "options": { "mode": "Tiled", "axis_index_groups": null },
                        "output_variance": "Invariant",
                        "mesh": null,
                    },
                }),
            ),
            (
                ArrayOperation::ParallelSumScatter(ParallelSumScatterOperation::new(
                    "x",
                    2,
                    0,
                    CollectiveOptions::default(),
                )),
                serde_json::json!({
                    "ParallelSumScatter": {
                        "axes": ["x"],
                        "axis_size": 2,
                        "scatter_axis": 0,
                        "options": { "mode": "Untiled", "axis_index_groups": null },
                        "mesh": null,
                    },
                }),
            ),
            (
                ArrayOperation::ParallelPermute(ParallelPermuteOperation::new("x", 2, vec![(0, 1), (1, 0)])),
                serde_json::json!({
                    "ParallelPermute": {
                        "axes": ["x"],
                        "axis_size": 2,
                        "source_target_pairs": [[0, 1], [1, 0]],
                        "mesh": null,
                    },
                }),
            ),
            (
                ArrayOperation::ParallelBroadcast(ParallelBroadcastOperation::new("x", 2, 1)),
                serde_json::json!({
                    "ParallelBroadcast": {
                        "axes": ["x"],
                        "axis_size": 2,
                        "source": { "Static": 1 },
                        "requires_source_validation": false,
                        "mesh": null,
                    },
                }),
            ),
            (
                ArrayOperation::ParallelAllToAll(ParallelAllToAllOperation::new(
                    "x",
                    2,
                    0,
                    1,
                    CollectiveOptions::tiled().with_axis_index_groups(vec![vec![0], vec![1]]),
                )),
                serde_json::json!({
                    "ParallelAllToAll": {
                        "axes": ["x"],
                        "axis_size": 2,
                        "split_axis": 0,
                        "concatenation_axis": 1,
                        "options": { "mode": "Tiled", "axis_index_groups": [[0], [1]] },
                        "mesh": null,
                    },
                }),
            ),
            (
                ArrayOperation::ParallelRaggedAllToAll(ParallelRaggedAllToAllOperation::new("x".to_string(), 2)),
                serde_json::json!({
                    "ParallelRaggedAllToAll": {
                        "axis_name": "x",
                        "axis_size": 2,
                        "axis_index_groups": null,
                        "representation": "Logical",
                        "update_kind": "Overwrite",
                        "batch_dimension_count": 0,
                        "mesh": null,
                    },
                }),
            ),
            (
                ArrayOperation::Compare(CompareOperation::new(ComparisonDirection::LessThan)),
                serde_json::json!({ "Compare": "LessThan" }),
            ),
            (ArrayOperation::Select(SelectOperation::new()), serde_json::json!("Select")),
            (ArrayOperation::Transpose(TransposeOperation::new([1, 0])), serde_json::json!({ "Transpose": [1, 0] })),
            (ArrayOperation::Reverse(ReverseOperation::new([0])), serde_json::json!({ "Reverse": [0] })),
            (
                ArrayOperation::Reshape(ReshapeOperation::new([2, 3], [3, 2])),
                serde_json::json!({
                    "Reshape": {
                        "input_shape": [{ "Static": 2 }, { "Static": 3 }],
                        "output_shape": [{ "Static": 3 }, { "Static": 2 }],
                        "output_sharding": null,
                    },
                }),
            ),
            (
                ArrayOperation::Broadcast(BroadcastOperation::new(f32_2x3.clone(), vec![1])),
                serde_json::json!({ "Broadcast": { "output_type": f32_2x3_json, "output_axes": [1] } }),
            ),
            (
                ArrayOperation::BroadcastLike(BroadcastLikeOperation::new(vec![1])),
                serde_json::json!({ "BroadcastLike": [1] }),
            ),
            (
                ArrayOperation::Pad(PadOperation::new(vec![1], vec![0], vec![0]).unwrap()),
                serde_json::json!({
                    "Pad": {
                        "edge_padding_low": [1],
                        "edge_padding_high": [0],
                        "interior_padding": [0],
                        "requires_runtime_assertion": true,
                    },
                }),
            ),
            (
                ArrayOperation::Concatenate(ConcatenateOperation::<ArrayType>::new(0, 2).unwrap()),
                serde_json::json!({ "Concatenate": { "axis": 0, "requires_runtime_assertion": false } }),
            ),
            (
                ArrayOperation::Gather(GatherOperation::new(
                    GatherDimensionNumbers::new(vec![1], vec![0], vec![0]),
                    vec![1, 3],
                )),
                serde_json::json!({
                    "Gather": {
                        "dimensions": {
                            "offset_dimensions": [1],
                            "collapsed_slice_dimensions": [0],
                            "start_index_map": [0],
                            "batching_dimensions": [],
                        },
                        "slice_sizes": [1, 3],
                        "mode": "PromiseInBounds",
                        "indices_are_sorted": false,
                        "unique_indices": false,
                        "output_sharding": null,
                    },
                }),
            ),
            (
                ArrayOperation::Scatter(ScatterOperation::new(
                    ScatterDimensionNumbers::new(vec![1], vec![0], vec![0]),
                    ScatterReductionKind::Add,
                )),
                serde_json::json!({
                    "Scatter": {
                        "dimensions": {
                            "update_window_dimensions": [1],
                            "inserted_window_dimensions": [0],
                            "scatter_dimensions_to_operand_dimensions": [0],
                            "input_batching_dimensions": [],
                            "scatter_indices_batching_dimensions": [],
                        },
                        "kind": "Add",
                        "options": {
                            "mode": "PromiseInBounds",
                            "indices_are_sorted": false,
                            "unique_indices": false,
                            "output_sharding": null,
                        },
                    },
                }),
            ),
            (
                ArrayOperation::Slice(SliceOperation::new(vec![0, 1], vec![2usize, 3])),
                serde_json::json!({
                    "Slice": {
                        "start_indices": [0, 1],
                        "limits": [{ "Static": 2 }, { "Static": 3 }],
                        "strides": [1, 1],
                    },
                }),
            ),
            (
                ArrayOperation::UpdateSlice(UpdateSliceOperation::new(vec![0, 1])),
                serde_json::json!({ "UpdateSlice": [0, 1] }),
            ),
            (
                ArrayOperation::DynamicSlice(DynamicSliceOperation::new(vec![1, 2])),
                serde_json::json!({
                    "DynamicSlice": {
                        "sizes": [1, 2],
                        "strides": [],
                        "bounds": "Clamp",
                        "allow_negative_indices": true,
                        "requires_runtime_assertion": false,
                    },
                }),
            ),
            (
                ArrayOperation::DynamicUpdateSlice(DynamicUpdateSliceOperation::new()),
                serde_json::json!({ "DynamicUpdateSlice": { "allow_negative_indices": true } }),
            ),
            (
                ArrayOperation::ConvertElementType(ConvertElementTypeOperation::new(DataType::F64, false)),
                serde_json::json!({ "ConvertElementType": { "data_type": "F64", "bitcast": false } }),
            ),
            (
                ArrayOperation::ReducePrecision(ReducePrecisionOperation::new(5, 10)),
                serde_json::json!({ "ReducePrecision": { "exponent_bits": 5, "mantissa_bits": 10 } }),
            ),
            (
                ArrayOperation::TransferToMemory(TransferToMemoryOperation::new(Memory::Host { pinned: true })),
                serde_json::json!({ "TransferToMemory": { "Host": { "pinned": true } } }),
            ),
            (
                ArrayOperation::Reshard(ReshardOperation::new(sharding.clone())),
                serde_json::json!({ "Reshard": sharding_json }),
            ),
            (
                ArrayOperation::ConstrainSharding(ConstrainShardingOperation::new(sharding)),
                serde_json::json!({ "ConstrainSharding": sharding_json }),
            ),
            (ArrayOperation::Condition(ConditionOperation::new()), serde_json::json!("Condition")),
            (ArrayOperation::While(WhileOperation::new()), serde_json::json!({ "While": { "iteration_bound": null } })),
            (
                ArrayOperation::Scan(
                    ScanOperation::new(1, Dimension::Static(3))
                        .with_reverse(true)
                        .with_unroll(2)
                        .unwrap()
                        .with_stacked_axis_shardings(vec![ShardingDimension::sharded(["x"])]),
                ),
                serde_json::json!({
                    "Scan": {
                        "carry_count": 1,
                        "iteration_count": { "Static": 3 },
                        "reverse": true,
                        "unroll": 2,
                        "stacked_axis_shardings": [{ "Sharded": ["x"] }],
                    },
                }),
            ),
            (ArrayOperation::StopGradient(StopGradientOperation::new()), serde_json::json!("StopGradient")),
            (ArrayOperation::Tag(TagOperation::new("residual")), serde_json::json!({ "Tag": "residual" })),
            (
                ArrayOperation::LinearCall(LinearCallOperation::new(2)),
                serde_json::json!({ "LinearCall": { "residual_count": 2 } }),
            ),
            (
                ArrayOperation::RngBitGenerator(RngBitGeneratorOperation::new(
                    RandomAlgorithm::Philox,
                    ArrayType::new_static(DataType::U32, [2]),
                )),
                serde_json::json!({
                    "RngBitGenerator": {
                        "algorithm": "Philox",
                        "output_type": {
                            "data_type": "U32",
                            "shape": [{ "Static": 2 }],
                            "layout": null,
                            "memory": "Device",
                            "sharding": null,
                        },
                    },
                }),
            ),
            (
                ArrayOperation::Dropout(DropoutOperation::new(0.5, [0])),
                serde_json::json!({ "Dropout": { "rate": 0.5f64.to_bits(), "broadcast_axes": [0] } }),
            ),
            (
                ArrayOperation::Print(PrintOperation::new("value")),
                serde_json::json!({ "Print": { "label": "value", "effect_class": "OrderedIo" } }),
            ),
            (
                ArrayOperation::Assert(
                    AssertOperation::new("failed")
                        .with_labels(vec!["x".to_string()])
                        .with_failure_limit(NonZeroUsize::new(3).unwrap()),
                ),
                serde_json::json!({ "Assert": { "message": "failed", "labels": ["x"], "failure_limit": 3 } }),
            ),
            (
                ArrayOperation::Cast(CastOperation::checked(f32_2.clone(), vec![f32_2]).unwrap()),
                serde_json::json!({
                    "Cast": { "output_type": f32_2_json, "input_types": [f32_2_json], "checked": true },
                }),
            ),
        ]
    }

    /// Returns one instance of every [`SerializedDimensionOperation`] variant, paired with the stable JSON of its wire
    /// record. Binary operations take static inputs, so that their records need no dimension variable table entries.
    fn portable_dimension_operations() -> Vec<(DimensionOperation<DimensionValue>, serde_json::Value)> {
        let six = DimensionType::from(Dimension::Static(6));
        let two = DimensionType::from(Dimension::Static(2));
        vec![
            (
                DimensionOperation::<DimensionValue>::Constant(ConstantOperation::new(
                    DimensionValue::constant(5).unwrap(),
                )),
                serde_json::json!({ "Constant": { "extent": 5 } }),
            ),
            (
                DimensionOperation::Max(DimensionMaxOperation::new(&six, &two).unwrap()),
                serde_json::json!({ "Max": { "left": { "Static": 6 }, "right": { "Static": 2 } } }),
            ),
            (
                DimensionOperation::Min(DimensionMinOperation::new(&six, &two).unwrap()),
                serde_json::json!({ "Min": { "left": { "Static": 6 }, "right": { "Static": 2 } } }),
            ),
            (
                DimensionOperation::Add(DimensionAddOperation::new(&six, &two).unwrap()),
                serde_json::json!({ "Add": { "left": { "Static": 6 }, "right": { "Static": 2 } } }),
            ),
            (
                DimensionOperation::Sub(DimensionSubOperation::new(&six, &two).unwrap()),
                serde_json::json!({ "Sub": { "left": { "Static": 6 }, "right": { "Static": 2 } } }),
            ),
            (DimensionOperation::SaturatingSub(SaturatingSubOperation::new()), serde_json::json!("SaturatingSub")),
            (
                DimensionOperation::Mul(DimensionMulOperation::new(&six, &two).unwrap()),
                serde_json::json!({ "Mul": { "left": { "Static": 6 }, "right": { "Static": 2 } } }),
            ),
            (
                DimensionOperation::Div(DimensionDivOperation::new(&six, &two).unwrap()),
                serde_json::json!({ "Div": { "left": { "Static": 6 }, "right": { "Static": 2 } } }),
            ),
            (
                DimensionOperation::Rem(DimensionRemOperation::new(&six, &two).unwrap()),
                serde_json::json!({ "Rem": { "left": { "Static": 6 }, "right": { "Static": 2 } } }),
            ),
            (
                DimensionOperation::Pow(DimensionPowOperation::new(&six, &two).unwrap()),
                serde_json::json!({ "Pow": { "left": { "Static": 6 }, "right": { "Static": 2 } } }),
            ),
        ]
    }

    /// Returns one instance of every [`SerializedArrayIrOperation`] variant, paired with the input types that its
    /// encoding and decoding read and with the stable JSON of its wire record. The instances use static types, so that
    /// their records need no dimension variable table entries.
    fn portable_array_ir_operations() -> Vec<(ArrayIrOperation<Array>, Vec<ArrayIrType>, serde_json::Value)> {
        let f32_2x3 = ArrayType::new_static(DataType::F32, [2, 3]);
        let pair = ArrayIrType::Array(ArrayType::new_static(DataType::F32, [2]));
        let extent = ArrayIrType::Dimension(DimensionType::from(Dimension::Static(4)));
        let six = DimensionType::from(Dimension::Static(6));
        let two = DimensionType::from(Dimension::Static(2));
        let manual_mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Manual).unwrap()]).unwrap();
        let manual_sharding = Sharding::new(manual_mesh.clone(), vec![ShardingDimension::sharded(["x"])]).unwrap();
        let manual_sharding_json = serde_json::json!({
            "mesh": [{ "name": "x", "size": 2, "type": "Manual" }],
            "dimensions": [{ "Sharded": ["x"] }],
            "unreduced_axes": [],
            "unreduced_kind": "Sum",
            "reduced_axes": [],
            "varying_manual_axes": [],
        });
        let f32_2_json = serde_json::json!({
            "data_type": "F32",
            "shape": [{ "Static": 2 }],
            "layout": null,
            "memory": "Device",
            "sharding": null,
        });
        let f32_2x3_json = serde_json::json!({
            "data_type": "F32",
            "shape": [{ "Static": 2 }, { "Static": 3 }],
            "layout": null,
            "memory": "Device",
            "sharding": null,
        });
        vec![
            (
                ArrayIrOperation::<Array>::Zero(ZeroOperation::new(f32_2x3.clone())),
                vec![],
                serde_json::json!({ "Zero": f32_2x3_json }),
            ),
            (
                ArrayIrOperation::One(OneOperation::new(f32_2x3.clone())),
                vec![],
                serde_json::json!({ "One": f32_2x3_json }),
            ),
            (
                ArrayIrOperation::Iota(IotaOperation::new(f32_2x3.clone(), 0).unwrap()),
                vec![],
                serde_json::json!({ "Iota": { "type": f32_2x3_json, "dimension": 0 } }),
            ),
            (
                ArrayIrOperation::Array(ArrayOperation::Add(AddOperation::new())),
                vec![],
                serde_json::json!({ "Array": "Add" }),
            ),
            (
                ArrayIrOperation::Dimension(DimensionOperation::Add(DimensionAddOperation::new(&six, &two).unwrap())),
                vec![],
                serde_json::json!({ "Dimension": { "Add": { "left": { "Static": 6 }, "right": { "Static": 2 } } } }),
            ),
            (
                ArrayIrOperation::DimensionSize(DimensionSizeOperation::new(&f32_2x3, 1).unwrap()),
                vec![ArrayIrType::Array(f32_2x3.clone())],
                serde_json::json!({ "DimensionSize": { "axis": 1, "input_dimension": null } }),
            ),
            (
                ArrayIrOperation::DimensionFromScalar(DimensionFromScalarOperation::new(DimensionType::from(
                    Dimension::Static(4),
                ))),
                vec![],
                serde_json::json!({
                    "DimensionFromScalar": { "output_type": { "Static": 4 }, "requires_runtime_assertion": true },
                }),
            ),
            (
                ArrayIrOperation::DimensionToScalar(DimensionToScalarOperation),
                vec![],
                serde_json::json!("DimensionToScalar"),
            ),
            (ArrayIrOperation::ReferenceNew(ReferenceNewOperation::new()), vec![], serde_json::json!("ReferenceNew")),
            (
                ArrayIrOperation::ReferenceRead(ReferenceReadOperation::new()),
                vec![],
                serde_json::json!("ReferenceRead"),
            ),
            (
                ArrayIrOperation::ReferenceWrite(ReferenceWriteOperation::new()),
                vec![],
                serde_json::json!("ReferenceWrite"),
            ),
            (
                ArrayIrOperation::ReferenceSwap(ReferenceSwapOperation::new()),
                vec![],
                serde_json::json!("ReferenceSwap"),
            ),
            (
                ArrayIrOperation::ReferenceAddUpdate(ReferenceAddUpdateOperation::new()),
                vec![],
                serde_json::json!("ReferenceAddUpdate"),
            ),
            (
                ArrayIrOperation::ReferenceAtomicAddUpdate(ReferenceAtomicAddUpdateOperation::new()),
                vec![],
                serde_json::json!("ReferenceAtomicAddUpdate"),
            ),
            (
                ArrayIrOperation::ReferenceFreeze(ReferenceFreezeOperation::new()),
                vec![],
                serde_json::json!("ReferenceFreeze"),
            ),
            (
                ArrayIrOperation::ParallelAllGather(ParallelAllGatherOperation::new(
                    "x",
                    2,
                    0,
                    CollectiveOptions::tiled(),
                    ParallelAllGatherOutputVariance::Invariant,
                )),
                vec![],
                serde_json::json!({
                    "ParallelAllGather": {
                        "axes": ["x"],
                        "axis_size": 2,
                        "concatenation_axis": 0,
                        "options": { "mode": "Tiled", "axis_index_groups": null },
                        "output_variance": "Invariant",
                        "mesh": null,
                    },
                }),
            ),
            (
                ArrayIrOperation::ParallelSumScatter(ParallelSumScatterOperation::new(
                    "x",
                    2,
                    0,
                    CollectiveOptions::default(),
                )),
                vec![],
                serde_json::json!({
                    "ParallelSumScatter": {
                        "axes": ["x"],
                        "axis_size": 2,
                        "scatter_axis": 0,
                        "options": { "mode": "Untiled", "axis_index_groups": null },
                        "mesh": null,
                    },
                }),
            ),
            (
                ArrayIrOperation::ParallelAllToAll(ParallelAllToAllOperation::new(
                    "x",
                    2,
                    0,
                    1,
                    CollectiveOptions::tiled().with_axis_index_groups(vec![vec![0], vec![1]]),
                )),
                vec![],
                serde_json::json!({
                    "ParallelAllToAll": {
                        "axes": ["x"],
                        "axis_size": 2,
                        "split_axis": 0,
                        "concatenation_axis": 1,
                        "options": { "mode": "Tiled", "axis_index_groups": [[0], [1]] },
                        "mesh": null,
                    },
                }),
            ),
            (
                ArrayIrOperation::ParallelRaggedAllToAll(ParallelRaggedAllToAllOperation::new("x".to_string(), 2)),
                vec![],
                serde_json::json!({
                    "ParallelRaggedAllToAll": {
                        "axis_name": "x",
                        "axis_size": 2,
                        "axis_index_groups": null,
                        "representation": "Logical",
                        "update_kind": "Overwrite",
                        "batch_dimension_count": 0,
                        "mesh": null,
                    },
                }),
            ),
            (
                ArrayIrOperation::Compare(CompareOperation::new(ComparisonDirection::Equal)),
                vec![],
                serde_json::json!({ "Compare": "Equal" }),
            ),
            (
                ArrayIrOperation::Reshape(DynamicReshapeOperation::new()),
                vec![],
                serde_json::json!({ "Reshape": { "requires_runtime_assertion": true, "output_sharding": null } }),
            ),
            (
                ArrayIrOperation::Broadcast(DynamicBroadcastOperation::new(vec![1])),
                vec![],
                serde_json::json!({
                    "Broadcast": { "output_axes": [1], "output_sharding": null, "output_layout": null },
                }),
            ),
            (
                ArrayIrOperation::Pad(PadOperation::new(vec![1], vec![0], vec![0]).unwrap()),
                vec![],
                serde_json::json!({
                    "Pad": {
                        "edge_padding_low": [1],
                        "edge_padding_high": [0],
                        "interior_padding": [0],
                        "requires_runtime_assertion": true,
                    },
                }),
            ),
            (
                ArrayIrOperation::Concatenate(
                    ConcatenateOperation::<ArrayIrType>::new(0, &[pair.clone(), pair.clone(), extent.clone()]).unwrap(),
                ),
                vec![],
                serde_json::json!({ "Concatenate": { "axis": 0, "requires_runtime_assertion": false } }),
            ),
            (
                ArrayIrOperation::DynamicSlice(DynamicSliceOperation::<ArrayIrType>::from_rank(1)),
                vec![],
                serde_json::json!({
                    "DynamicSlice": {
                        "sizes": [],
                        "strides": [1],
                        "bounds": "Checked",
                        "allow_negative_indices": true,
                        "requires_runtime_assertion": true,
                    },
                }),
            ),
            (
                ArrayIrOperation::ShardMap(ShardMapOperation::from_boundary(
                    ShardMapBoundary::new(
                        manual_mesh,
                        vec![manual_sharding.clone()],
                        vec![manual_sharding],
                        vec!["x".to_string()],
                    )
                    .unwrap(),
                    [pair.clone()],
                    [pair.clone()],
                )),
                vec![],
                serde_json::json!({
                    "ShardMap": {
                        "mesh": [{ "name": "x", "size": 2, "type": "Manual" }],
                        "caller_mesh": null,
                        "input_shardings": [manual_sharding_json],
                        "output_shardings": [manual_sharding_json],
                        "manual_axes": ["x"],
                        "checks_manual_variation": true,
                        "checks_output_replication": true,
                        "input_types": [{ "Array": f32_2_json }],
                        "output_types": [{ "Array": f32_2_json }],
                        "output_forwarding": [null],
                    },
                }),
            ),
            (ArrayIrOperation::Condition(ConditionOperation::new()), vec![], serde_json::json!("Condition")),
            (
                ArrayIrOperation::While(WhileOperation::new()),
                vec![],
                serde_json::json!({ "While": { "iteration_bound": null } }),
            ),
            (
                ArrayIrOperation::Scan(ScanOperation::new(1, Dimension::Static(3))),
                vec![],
                serde_json::json!({
                    "Scan": {
                        "carry_count": 1,
                        "iteration_count": { "Static": 3 },
                        "reverse": false,
                        "unroll": 1,
                        "stacked_axis_shardings": [],
                    },
                }),
            ),
            (
                ArrayIrOperation::LinearCall(LinearCallOperation::new(2)),
                vec![],
                serde_json::json!({ "LinearCall": { "residual_count": 2 } }),
            ),
            (
                ArrayIrOperation::RngBitGenerator(RngBitGeneratorOperation::new(
                    RandomAlgorithm::ThreeFry,
                    ArrayType::new_static(DataType::F32, [2]),
                )),
                vec![],
                serde_json::json!({ "RngBitGenerator": { "algorithm": "ThreeFry", "output_type": f32_2_json } }),
            ),
            (
                ArrayIrOperation::Assert(AssertOperation::new("failed")),
                vec![],
                serde_json::json!({ "Assert": { "message": "failed", "labels": [], "failure_limit": null } }),
            ),
            (
                ArrayIrOperation::Cast(CastOperation::checked(pair.clone(), vec![pair, extent]).unwrap()),
                vec![],
                serde_json::json!({
                    "Cast": {
                        "output_type": { "Array": f32_2_json },
                        "input_types": [{ "Array": f32_2_json }, { "Dimension": { "Static": 4 } }],
                        "checked": true,
                    },
                }),
            ),
        ]
    }

    #[test]
    fn test_array_operation_identity() {
        assert_identity::<ArrayOperation<Array>>();

        // Operations of the same variant with equal payloads are equal and hash identically, so they work as map keys.
        let add = ArrayOperation::<Array>::Add(AddOperation::new());
        assert_eq!(add, ArrayOperation::Add(AddOperation::new()));
        assert_eq!(hash_of(&add), hash_of(&ArrayOperation::<Array>::Add(AddOperation::new())));
        assert_ne!(add, ArrayOperation::Sub(SubOperation::new()));
        let sum = ArrayOperation::<Array>::Reduce(ReduceOperation::new(vec![0], ReductionKind::Sum));
        let same_sum = ArrayOperation::<Array>::Reduce(ReduceOperation::new(vec![0], ReductionKind::Sum));
        assert_eq!(sum, same_sum);
        assert_eq!(hash_of(&sum), hash_of(&same_sum));
        // Composite operations hash and compare by their rule definitions' immutable IDs, not their mutable caches.
        #[allow(clippy::mutable_key_type)]
        let operations = HashMap::from([(sum.clone(), "sum")]);
        assert_eq!(operations.get(&same_sum), Some(&"sum"));
        assert_eq!(operations.get(&add), None);

        // Payload attributes participate in the identity.
        assert_ne!(sum, ArrayOperation::Reduce(ReduceOperation::new(vec![1], ReductionKind::Sum)));
        assert_ne!(sum, ArrayOperation::Reduce(ReduceOperation::new(vec![0], ReductionKind::Product)));

        // Constant payloads follow literal identity rather than IEEE value equality.
        let constant =
            |value: f64| ArrayOperation::<Array>::Constant(ConstantOperation::new(Array::scalar(value).unwrap()));
        assert_eq!(constant(f64::NAN), constant(f64::NAN));
        assert_eq!(hash_of(&constant(f64::NAN)), hash_of(&constant(f64::NAN)));
        assert_ne!(constant(-0.0), constant(0.0));
    }

    #[test]
    fn test_array_operation_axes() {
        let x = CollectiveAxes::from("x");
        let xy = CollectiveAxes::from(["x", "y"]);

        // Every collective reports the axes that it communicates along, as does `axis_index`, which observes its axis.
        let operation = ArrayOperation::<Array>::AxisIndex(AxisIndexOperation::new("x".to_string()));
        assert_eq!(operation.axes().as_ref(), &x);
        let operation =
            ArrayOperation::<Array>::ParallelReduce(ParallelReduceOperation::new(ReductionKind::Sum, "x".to_string()));
        assert_eq!(operation.axes().as_ref(), &x);
        let operation = ArrayOperation::<Array>::ParallelVary(ParallelVaryOperation::new("x".to_string()));
        assert_eq!(operation.axes().as_ref(), &x);
        let operation = ArrayOperation::<Array>::ParallelCast(ParallelCastOperation::new(
            "x".to_string(),
            ParallelCastTarget::Varying,
        ));
        assert_eq!(operation.axes().as_ref(), &x);
        let operation = ArrayOperation::<Array>::ParallelAllGather(ParallelAllGatherOperation::new(
            ["x", "y"],
            4,
            0,
            CollectiveOptions::default(),
            ParallelAllGatherOutputVariance::Varying,
        ));
        assert_eq!(operation.axes().as_ref(), &xy);
        let operation = ArrayOperation::<Array>::ParallelSumScatter(ParallelSumScatterOperation::new(
            ["x", "y"],
            4,
            0,
            CollectiveOptions::default(),
        ));
        assert_eq!(operation.axes().as_ref(), &xy);
        let operation =
            ArrayOperation::<Array>::ParallelPermute(ParallelPermuteOperation::new(["x", "y"], 4, vec![(0, 1)]));
        assert_eq!(operation.axes().as_ref(), &xy);
        let operation = ArrayOperation::<Array>::ParallelBroadcast(ParallelBroadcastOperation::new(["x", "y"], 4, 0));
        assert_eq!(operation.axes().as_ref(), &xy);
        let operation = ArrayOperation::<Array>::ParallelAllToAll(ParallelAllToAllOperation::new(
            ["x", "y"],
            4,
            0,
            1,
            CollectiveOptions::default(),
        ));
        assert_eq!(operation.axes().as_ref(), &xy);
        let operation =
            ArrayOperation::<Array>::ParallelRaggedAllToAll(ParallelRaggedAllToAllOperation::new("x".to_string(), 4));
        assert_eq!(operation.axes().as_ref(), &x);

        // Every other operation is not a collective, so it communicates along no axis.
        assert_eq!(ArrayOperation::<Array>::Add(AddOperation::new()).axes().as_ref(), &CollectiveAxes::default());
    }

    #[test]
    fn test_array_operations() {
        // The bundle is satisfied exactly when every member capability is, so instantiating this function is a
        // compile-time assertion that the listed value families implement the complete `ArrayOperation` surface in
        // their own universe, including nested tracers over both homogeneous and array IR contexts.
        fn requires_array_operations<V: ArrayOperations>() {}

        /// Places `input` on `target` through the bundle bound alone.
        fn place_through_bundle<V: ArrayOperations>(input: &V, target: &Placement) -> Result<V, ProgramError> {
            input.place(target, None)
        }

        requires_array_operations::<Array>();
        requires_array_operations::<ArrayIrValue<Array>>();
        requires_array_operations::<Tracer<TracingContext<Array, ArrayOperation<Array>>>>();
        requires_array_operations::<Tracer<TracingContext<ArrayIrValue<Array>, ArrayIrOperation<Array>>>>();
        requires_array_operations::<LinearizationTracer<EagerContext<Array, ArrayOperation<Array>>>>();
        requires_array_operations::<LinearizationTracer<EagerContext<ArrayIrValue<Array>, ArrayIrOperation<Array>>>>();
        requires_array_operations::<BatchingTracer<EagerContext<Array, ArrayOperation<Array>>, ArrayBatchingPolicy>>();
        requires_array_operations::<
            BatchingTracer<EagerContext<ArrayIrValue<Array>, ArrayIrOperation<Array>>, ArrayIrBatchingPolicy>,
        >();
        requires_array_operations::<
            BatchingTracer<
                DifferentiationContext<
                    PartialEvaluationContext<TracingContext<Array, ArrayOperation<Array>>>,
                    PartitionedDifferentiationPolicy,
                >,
                ArrayBatchingPolicy,
            >,
        >();
        requires_array_operations::<
            BatchingTracer<
                DifferentiationContext<
                    PartialEvaluationContext<TracingContext<ArrayIrValue<Array>, ArrayIrOperation<Array>>>,
                    PartitionedDifferentiationPolicy,
                >,
                ArrayIrBatchingPolicy,
            >,
        >();

        // Generic code bounded by the bundle can move values of either universe to a concrete placement.
        let mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Explicit).unwrap()]).unwrap();
        let devices = DeviceMesh::new(mesh.clone(), vec![Device::new(0, 0), Device::new(1, 0)]).unwrap();
        let target =
            Placement::new(devices, Sharding::new(mesh, vec![ShardingDimension::sharded(["x"])]).unwrap()).unwrap();
        let input = Array::vector(vec![1.0f32, 2.0]).unwrap();
        let expected = Array::from_elements(
            ArrayType::new_static(DataType::F32, [2]).with_sharding(target.sharding().clone()).unwrap(),
            &[1.0f32, 2.0],
        )
        .unwrap();
        assert_eq!(place_through_bundle(&input, &target), Ok(expected.clone()));
        assert_eq!(place_through_bundle(&ArrayIrValue::Array(input), &target), Ok(ArrayIrValue::Array(expected)));
    }

    #[test]
    fn test_array_operation_encode() {
        let vector_f32 = ArrayType::new_static(DataType::F32, [2]);
        let mut encoder = SerializationEncoder::new();

        // Every portable variant encodes into a stable JSON record whose tag names the variant.
        for (operation, expected_json) in portable_array_operations() {
            let wire = operation.encode(&[], &mut encoder).unwrap();
            assert_eq!(serde_json::to_value(&wire).unwrap(), expected_json);
        }

        // `Accuracy::Tolerance` preserves the sign of a zero tolerance.
        let tolerance = Accuracy::Tolerance(Tolerance::new(-0.0, 1e-3, 2).unwrap());
        let exp = ArrayOperation::<Array>::Exp(ExpOperation::new().with_accuracy(tolerance));
        let exp_wire = exp.encode(std::slice::from_ref(&vector_f32), &mut encoder).unwrap();
        assert_eq!(
            serde_json::to_value(&exp_wire).unwrap(),
            serde_json::json!({
                "Exp": {
                    "Tolerance": {
                        "absolute": 0x8000_0000_0000_0000u64,
                        "relative": 1e-3f64.to_bits(),
                        "units_of_least_precision": 2,
                    }
                }
            }),
        );

        // Enforce cumulative record budgets.
        let mut budget_encoder = SerializationEncoder::new();
        budget_encoder.reserve_records(MAXIMUM_SERIALIZED_RECORDS - 1).unwrap();
        assert_eq!(
            ArrayOperation::<Array>::Reduce(ReduceOperation::new(vec![0, 1], ReductionKind::Sum))
                .encode(&[], &mut budget_encoder),
            Err(SerializationError::unsupported(format!("record count exceeding {MAXIMUM_SERIALIZED_RECORDS}"))),
        );
    }

    #[test]
    fn test_array_operation_encode_record_budgets() -> Result<(), SerializationError> {
        let mesh = LogicalMesh::new(vec![
            MeshAxis::new("x", 2, MeshAxisType::Explicit).unwrap(),
            MeshAxis::new("m", 2, MeshAxisType::Manual).unwrap(),
            MeshAxis::new("a", 2, MeshAxisType::Auto).unwrap(),
        ])
        .unwrap();
        let target = Sharding::new(mesh.clone(), vec![ShardingDimension::sharded(["x"])]).unwrap();
        let constraint = Sharding::new(mesh, vec![ShardingDimension::sharded(["a"])]).unwrap();
        let manual_mesh = LogicalMesh::new(vec![MeshAxis::new("m", 2, MeshAxisType::Manual).unwrap()]).unwrap();
        let grouped_reduce =
            ParallelReduceOperation::grouped(ReductionKind::Sum, "m".to_string(), 4, vec![vec![0, 1], vec![2, 3]])
                .unwrap();
        for (operation, records) in [
            (ArrayOperation::<Array>::RaggedDot(RaggedDotOperation::new(RaggedDotDimensionNumbers::matmul())), 2),
            (ArrayOperation::AxisIndex(AxisIndexOperation::new("m".to_string()).with_mesh(manual_mesh)), 2),
            (ArrayOperation::ParallelReduce(grouped_reduce), 7),
            (ArrayOperation::ParallelPermute(ParallelPermuteOperation::new("m", 2, vec![(0, 1), (1, 0)])), 3),
            (ArrayOperation::Transpose(TransposeOperation::new([-1, 0, 1])), 3),
            (ArrayOperation::Reverse(ReverseOperation::new([-1, 0])), 2),
            (ArrayOperation::BroadcastLike(BroadcastLikeOperation::new(vec![1, 3])), 2),
            (ArrayOperation::UpdateSlice(UpdateSliceOperation::new(vec![1, 2])), 2),
            (ArrayOperation::Reshard(ReshardOperation::new(target)), 5),
            (ArrayOperation::ConstrainSharding(ConstrainShardingOperation::new(constraint)), 5),
            (
                ArrayOperation::Scan(
                    ScanOperation::new(0, 2).with_stacked_axis_shardings(vec![ShardingDimension::sharded(["m"])]),
                ),
                2,
            ),
            (ArrayOperation::Dropout(DropoutOperation::new(-0.0, [0, -1])), 2),
            (ArrayOperation::Assert(AssertOperation::new("failed").with_labels(vec!["x".to_string()])), 1),
        ] {
            let mut encoder = SerializationEncoder::new();
            encoder.reserve_records(MAXIMUM_SERIALIZED_RECORDS - records)?;
            let wire = operation.encode(&[], &mut encoder)?;
            assert_eq!(
                encoder.reserve_records(1),
                Err(SerializationError::unsupported(format!("record count exceeding {MAXIMUM_SERIALIZED_RECORDS}"))),
            );

            let decoder = SerializationDecoder::new(Vec::new());
            decoder.reserve_records(MAXIMUM_SERIALIZED_RECORDS - records)?;
            assert_eq!(ArrayOperation::decode(wire, &[], &decoder), Ok(operation.clone()));
            assert_eq!(
                decoder.reserve_records(1),
                Err(SerializationError::invalid(format!("record count exceeds {MAXIMUM_SERIALIZED_RECORDS}"))),
            );

            let mut key_encoder = SemanticKeyEncoder::new();
            key_encoder.encoder().reserve_records(MAXIMUM_SERIALIZED_RECORDS)?;
            operation.encode_operation_key(&[], &mut key_encoder)?;
        }
        Ok(())
    }

    #[test]
    fn test_array_operation_encode_string_budgets() -> Result<(), SerializationError> {
        let mut transport = SerializationEncoder::new();
        for key in ["", "residual", &"k".repeat(MAXIMUM_SERIALIZED_STRING_BYTES)] {
            ArrayOperation::<Array>::Tag(TagOperation::new(key)).encode(&[], &mut transport)?;
        }

        let oversized_name = "x".repeat(MAXIMUM_SERIALIZED_STRING_BYTES + 1);
        let reshard_mesh =
            LogicalMesh::new(vec![MeshAxis::new(&oversized_name, 2, MeshAxisType::Explicit).unwrap()]).unwrap();
        let constrain_mesh =
            LogicalMesh::new(vec![MeshAxis::new(&oversized_name, 2, MeshAxisType::Auto).unwrap()]).unwrap();
        for operation in [
            ArrayOperation::<Array>::AxisIndex(AxisIndexOperation::new(oversized_name.clone())),
            ArrayOperation::Reshard(ReshardOperation::new(Sharding::replicated(reshard_mesh, 0))),
            ArrayOperation::ConstrainSharding(ConstrainShardingOperation::new(Sharding::replicated(constrain_mesh, 0))),
            ArrayOperation::Scan(
                ScanOperation::new(0, 2)
                    .with_stacked_axis_shardings(vec![ShardingDimension::sharded([oversized_name.as_str()])]),
            ),
            ArrayOperation::Tag(TagOperation::new(&oversized_name)),
            ArrayOperation::Print(PrintOperation::new(&oversized_name)),
            ArrayOperation::Assert(AssertOperation::new(&oversized_name)),
            ArrayOperation::Assert(AssertOperation::new("failed").with_labels(vec![oversized_name.clone()])),
        ] {
            assert_eq!(
                operation.encode(&[], &mut transport),
                Err(SerializationError::unsupported(format!(
                    "string byte length {} exceeding {MAXIMUM_SERIALIZED_STRING_BYTES}",
                    oversized_name.len(),
                ))),
            );
            operation.encode_operation_key(&[], &mut SemanticKeyEncoder::new())?;
        }
        Ok(())
    }

    #[test]
    fn test_array_operation_decode() {
        let vector_f32 = ArrayType::new_static(DataType::F32, [2]);
        let matrix_f32 = ArrayType::new_static(DataType::F32, [2, 2]);
        let mut encoder = SerializationEncoder::new();

        // Every portable variant decodes from its stable JSON record, and from its own encoding, to an equal operation.
        for (operation, json) in portable_array_operations() {
            let wire = serde_json::from_value::<SerializedArrayOperation>(json).unwrap();
            assert_eq!(ArrayOperation::decode(wire, &[], &SerializationDecoder::new(vec![])), Ok(operation.clone()),);
            let wire = operation.encode(&[], &mut encoder).unwrap();
            assert_eq!(ArrayOperation::decode(wire, &[], &SerializationDecoder::new(vec![])), Ok(operation));
        }

        // Verify negative zero preservation in `Accuracy::Tolerance`, `DotPrecision` variants, and sharding ops.
        let tolerance = Accuracy::Tolerance(Tolerance::new(-0.0, 1e-3, 2).unwrap());
        let exp = ArrayOperation::<Array>::Exp(ExpOperation::new().with_accuracy(tolerance));
        let exp_wire = serde_json::from_value::<SerializedArrayOperation>(serde_json::json!({
            "Exp": {
                "Tolerance": {
                    "absolute": 0x8000_0000_0000_0000u64,
                    "relative": 1e-3f64.to_bits(),
                    "units_of_least_precision": 2,
                }
            }
        }))
        .unwrap();
        assert_eq!(
            ArrayOperation::decode(exp_wire, std::slice::from_ref(&vector_f32), &SerializationDecoder::new(vec![]),),
            Ok(exp),
        );

        let dot_precision = DotPrecision::Algorithm(
            DotAlgorithm::new(DataType::BF16, DataType::BF16, DataType::F32)
                .with_component_counts(1, 2)
                .with_primitive_operation_count(3)
                .with_imprecise_accumulation(true),
        );
        for dot in [
            ArrayOperation::<Array>::Dot(DotOperation::matmul().with_precision(dot_precision)),
            ArrayOperation::Dot(
                DotOperation::matmul().with_precision(DotPrecision::Preset(DotAlgorithmPreset::F32_F32_F32)),
            ),
            ArrayOperation::Dot(DotOperation::matmul().with_precision(DotPrecision::Inputs {
                lhs: DotInputPrecision::High,
                rhs: DotInputPrecision::Default,
            })),
        ] {
            let wire = dot.encode(&[matrix_f32.clone(), matrix_f32.clone()], &mut encoder).unwrap();
            assert_eq!(
                ArrayOperation::decode(
                    wire,
                    &[matrix_f32.clone(), matrix_f32.clone()],
                    &SerializationDecoder::new(vec![]),
                ),
                Ok(dot),
            );
        }

        let logical_mesh = LogicalMesh::new(vec![MeshAxis::new("x", 1, MeshAxisType::Explicit).unwrap()]).unwrap();
        let sharding = Sharding::replicated(logical_mesh, 0);
        for sharding_op in [
            ArrayOperation::<Array>::Reshard(ReshardOperation::new(sharding.clone())),
            ArrayOperation::ConstrainSharding(ConstrainShardingOperation::new(sharding)),
        ] {
            let wire = sharding_op.encode(&[], &mut encoder).unwrap();
            assert_eq!(ArrayOperation::decode(wire, &[], &SerializationDecoder::new(vec![])), Ok(sharding_op),);
        }
    }

    #[test]
    fn test_array_operation_decode_zero() {
        // Static and sharded array types roundtrip without dimension-variable table entries.
        let mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Explicit).unwrap()]).unwrap();
        let sharded_type = ArrayType::new_static(DataType::F32, [4, 2])
            .with_sharding(
                Sharding::new(mesh, vec![ShardingDimension::sharded(["x"]), ShardingDimension::Replicated]).unwrap(),
            )
            .unwrap();
        for operation in [
            ArrayOperation::Zero(ZeroOperation::new(ArrayType::new_static(DataType::F64, [2, 3]))),
            ArrayOperation::Zero(ZeroOperation::new(sharded_type)),
        ] {
            let wire = operation.encode(&[], &mut SerializationEncoder::new()).unwrap();
            let json = serde_json::to_string(&wire).unwrap();
            assert_eq!(
                ArrayOperation::decode(
                    serde_json::from_str::<SerializedArrayOperation>(&json).unwrap(),
                    &[],
                    &SerializationDecoder::new(Vec::new()),
                ),
                Ok(operation),
            );
        }

        // Dynamic array types resolve symbolic dimension variables through the shared encoder/decoder table.
        let rows = DimensionVariable::new("rows", DimensionBounds::positive(Some(8)).unwrap());
        let dynamic = ArrayOperation::Zero(ZeroOperation::new(ArrayType::new(
            DataType::F32,
            Shape::new(vec![Dimension::Dynamic(rows.clone()), Dimension::Static(3), Dimension::Dynamic(rows)]),
        )));
        let mut encoder = SerializationEncoder::new();
        let wire = dynamic.encode(&[], &mut encoder).unwrap();
        let json = serde_json::to_string(&wire).unwrap();
        let decoder = SerializationDecoder::from_variables(encoder.into_variables()).unwrap();
        let decoded =
            ArrayOperation::decode(serde_json::from_str::<SerializedArrayOperation>(&json).unwrap(), &[], &decoder)
                .unwrap();
        let reconstructed = &decoder.variables()[0];
        assert_eq!(
            decoded,
            ArrayOperation::Zero(ZeroOperation::new(ArrayType::new(
                DataType::F32,
                Shape::new(vec![
                    Dimension::Dynamic(reconstructed.clone()),
                    Dimension::Static(3),
                    Dimension::Dynamic(reconstructed.clone()),
                ]),
            ))),
        );
    }

    #[test]
    fn test_array_operation_decode_one() {
        let static_operation = ArrayOperation::One(OneOperation::new(ArrayType::new_static(DataType::F64, [2, 3])));
        let wire = static_operation.encode(&[], &mut SerializationEncoder::new()).unwrap();
        let json = serde_json::to_string(&wire).unwrap();
        assert_eq!(
            ArrayOperation::decode(
                serde_json::from_str::<SerializedArrayOperation>(&json).unwrap(),
                &[],
                &SerializationDecoder::new(Vec::new()),
            ),
            Ok(static_operation),
        );

        let columns = DimensionVariable::new("columns", DimensionBounds::positive(Some(9)).unwrap());
        let dynamic_operation = ArrayOperation::One(OneOperation::new(ArrayType::new(
            DataType::I32,
            Shape::new(vec![Dimension::Static(2), Dimension::Dynamic(columns)]),
        )));
        let mut encoder = SerializationEncoder::new();
        let dynamic_wire = dynamic_operation.encode(&[], &mut encoder).unwrap();
        let dynamic_json = serde_json::to_string(&dynamic_wire).unwrap();
        let decoder = SerializationDecoder::from_variables(encoder.into_variables()).unwrap();
        let decoded = ArrayOperation::decode(
            serde_json::from_str::<SerializedArrayOperation>(&dynamic_json).unwrap(),
            &[],
            &decoder,
        )
        .unwrap();
        assert_eq!(
            decoded,
            ArrayOperation::One(OneOperation::new(ArrayType::new(
                DataType::I32,
                Shape::new(vec![Dimension::Static(2), Dimension::Dynamic(decoder.variables()[0].clone())]),
            ))),
        );
    }

    #[test]
    fn test_array_operation_decode_constant() {
        // Signed zeros preserve their exact bit patterns across encode/decode roundtrips.
        let negative_zero = ArrayOperation::Constant(ConstantOperation::new(Array::scalar(-0.0f32).unwrap()));
        let positive_zero = ArrayOperation::Constant(ConstantOperation::new(Array::scalar(0.0f32).unwrap()));
        let wire = negative_zero.encode(&[], &mut SerializationEncoder::new()).unwrap();
        let json = serde_json::to_value(&wire).unwrap();
        assert_eq!(
            json,
            serde_json::json!({
                "Constant": {
                    "type": { "data_type": "F32", "shape": [], "layout": null, "memory": "Device", "sharding": null },
                    "bytes": "00000080",
                }
            }),
        );
        let decoded = ArrayOperation::decode(
            serde_json::from_value::<SerializedArrayOperation>(json).unwrap(),
            &[],
            &SerializationDecoder::new(Vec::new()),
        )
        .unwrap();
        assert_eq!(decoded, negative_zero);
        assert_ne!(decoded, positive_zero);

        // Rank-2 arrays roundtrip with their full shape and elements intact.
        let matrix = ArrayOperation::Constant(ConstantOperation::new(
            Array::matrix(2, 3, vec![1.0f32, -2.5, 3.0, 4.5, -0.0, 6.0]).unwrap(),
        ));
        let matrix_wire = matrix.encode(&[], &mut SerializationEncoder::new()).unwrap();
        let matrix_json = serde_json::to_string(&matrix_wire).unwrap();
        assert_eq!(
            ArrayOperation::decode(
                serde_json::from_str::<SerializedArrayOperation>(&matrix_json).unwrap(),
                &[],
                &SerializationDecoder::new(Vec::new()),
            ),
            Ok(matrix),
        );
    }

    #[test]
    fn test_array_operation_decode_fill_like() {
        // Signed zeros and quiet NaN payloads preserve their exact bit patterns across encode/decode roundtrips.
        let negative_zero = ArrayOperation::FillLike(FillLikeOperation::new(Array::scalar(-0.0f32).unwrap()).unwrap());
        let positive_zero = ArrayOperation::FillLike(FillLikeOperation::new(Array::scalar(0.0f32).unwrap()).unwrap());
        let wire = negative_zero.encode(&[], &mut SerializationEncoder::new()).unwrap();
        let json = serde_json::to_string(&wire).unwrap();
        let decoded = ArrayOperation::decode(
            serde_json::from_str::<SerializedArrayOperation>(&json).unwrap(),
            &[],
            &SerializationDecoder::new(Vec::new()),
        )
        .unwrap();
        assert_eq!(decoded, negative_zero);
        assert_ne!(decoded, positive_zero);

        let nan_first = ArrayOperation::FillLike(
            FillLikeOperation::<ArrayType>::new(Array::scalar(f32::from_bits(0x7fc0_1234)).unwrap()).unwrap(),
        );
        let nan_second = ArrayOperation::FillLike(
            FillLikeOperation::<ArrayType>::new(Array::scalar(f32::from_bits(0x7fc0_5678)).unwrap()).unwrap(),
        );
        let nan_wire = nan_first.encode(&[], &mut SerializationEncoder::new()).unwrap();
        let nan_json = serde_json::to_string(&nan_wire).unwrap();
        let decoded_nan = ArrayOperation::decode(
            serde_json::from_str::<SerializedArrayOperation>(&nan_json).unwrap(),
            &[],
            &SerializationDecoder::new(Vec::new()),
        )
        .unwrap();
        assert_eq!(decoded_nan, nan_first);
        assert_ne!(decoded_nan, nan_second);

        // Non-scalar literals are rejected when decoding.
        let non_scalar_wire =
            Array::vector(vec![1.0f32, 2.0]).unwrap().encode(&mut SerializationEncoder::new()).unwrap();
        assert_eq!(
            ArrayOperation::decode(
                SerializedArrayOperation::FillLike(Box::new(non_scalar_wire)),
                &[],
                &SerializationDecoder::new(Vec::new()),
            ),
            Err(SerializationError::Type(TypeError::invalid(
                "`fill_like` requires a rank-0 value but got a value of type `f32[2]`",
            ))),
        );
    }

    #[test]
    fn test_array_operation_encode_operation_key() {
        // A payload with a wire record uses it as its key record, and the remaining payloads use their dedicated key
        // records.
        let custom_call = CustomCallOperation::new("ffi_kernel", vec![ArrayType::scalar(DataType::F32)])
            .with_attribute("alpha", f32::from_bits(0x7fc0_0002))
            .with_input_layouts([Some(Layout::Strided(StridedLayout::new(vec![])))])
            .with_input_output_alias(0, 0)
            .unwrap();
        let custom_call_json = serde_json::json!({
            "target": "ffi_kernel",
            "attributes": [["alpha", { "F32": 0x7fc0_0002 }]],
            "input_layouts": [{ "Strided": { "strides": [] } }],
            "input_output_aliases": [{ "input_index": 0, "output_index": 0 }],
            "output_types": [{ "data_type": "F32", "shape": [], "layout": null, "memory": "Device", "sharding": null }],
            "effect_class": null,
            "batching": "Rejected",
        });
        for (operation, expected_json) in [
            (ArrayOperation::<Array>::Add(AddOperation::new()), serde_json::json!({ "Wire": "Add" })),
            (
                ArrayOperation::While(WhileOperation::new().with_pipeline_stages(NonZeroUsize::MIN)),
                serde_json::json!({ "Wire": { "While": { "iteration_bound": null } } }),
            ),
            (
                ArrayOperation::Guard(GuardOperation::new("region", vec![ArrayType::new_static(DataType::F32, [2])])),
                serde_json::json!({
                    "Guard": {
                        "boundary": "region",
                        "variables": [],
                        "declared_types": [
                            {
                                "Array": {
                                    "data_type": "F32",
                                    "shape": [{ "Static": 2 }],
                                    "layout": null,
                                    "memory": "Device",
                                    "sharding": null,
                                },
                            },
                        ],
                        "retained_identities": [],
                    },
                }),
            ),
            (ArrayOperation::CustomCall(custom_call), serde_json::json!({ "CustomCall": custom_call_json })),
            (
                ArrayOperation::Composite(CompositeOperation::from_rule_regions(CompositeJvpRule::Explicit, true)),
                serde_json::json!({
                    "Composite": {
                        "Attached": { "non_differentiated_count": 0, "jvp_rule": "Explicit", "has_vjp_rule": true },
                    },
                }),
            ),
            (
                ArrayOperation::Scan(ScanOperation::new(0, Dimension::Static(3))),
                serde_json::json!({
                    "Wire": {
                        "Scan": {
                            "carry_count": 0,
                            "iteration_count": { "Static": 3 },
                            "reverse": false,
                            "unroll": 1,
                            "stacked_axis_shardings": [],
                        },
                    },
                }),
            ),
        ] {
            let key = operation.encode_operation_key(&[], &mut SemanticKeyEncoder::new()).unwrap();
            assert_eq!(serde_json::to_value(&key).unwrap(), expected_json);
        }
    }

    #[test]
    fn test_dimension_operation_with_input_types() {
        let unbounded_left = DimensionType::new("left", DimensionBounds::unbounded());
        let unbounded_right = DimensionType::new("right", DimensionBounds::unbounded());
        let narrow_left = DimensionType::new("left", DimensionBounds::new(2, Some(5)).unwrap());
        let narrow_right = DimensionType::new("right", DimensionBounds::new(1, Some(3)).unwrap());

        // `Constant` requires zero inputs and returns an equal operation.
        let constant = DimensionOperation::<DimensionValue>::Constant(ConstantOperation::new(
            DimensionValue::constant(7).unwrap(),
        ));
        assert_eq!(constant.with_input_types(&[]), Ok(constant.clone()));
        assert_eq!(
            constant.with_input_types(std::slice::from_ref(&narrow_left)),
            Err(ProgramError::InvalidInputCount { expected: 0, actual: 1 }),
        );

        // Every binary variant validates its two-input arity and rebuilds its checked metadata from `input_types`.
        let binary_cases = [
            (
                DimensionOperation::<DimensionValue>::Max(
                    DimensionMaxOperation::new(&unbounded_left, &unbounded_right).unwrap(),
                ),
                DimensionOperation::Max(DimensionMaxOperation::new(&narrow_left, &narrow_right).unwrap()),
                false,
            ),
            (
                DimensionOperation::Min(DimensionMinOperation::new(&unbounded_left, &unbounded_right).unwrap()),
                DimensionOperation::Min(DimensionMinOperation::new(&narrow_left, &narrow_right).unwrap()),
                false,
            ),
            (
                DimensionOperation::Add(DimensionAddOperation::new(&unbounded_left, &unbounded_right).unwrap()),
                DimensionOperation::Add(DimensionAddOperation::new(&narrow_left, &narrow_right).unwrap()),
                true,
            ),
            (
                DimensionOperation::Sub(DimensionSubOperation::new(&unbounded_left, &unbounded_right).unwrap()),
                DimensionOperation::Sub(DimensionSubOperation::new(&narrow_left, &narrow_right).unwrap()),
                true,
            ),
            (
                DimensionOperation::SaturatingSub(SaturatingSubOperation::new()),
                DimensionOperation::SaturatingSub(SaturatingSubOperation::new()),
                false,
            ),
            (
                DimensionOperation::Mul(DimensionMulOperation::new(&unbounded_left, &unbounded_right).unwrap()),
                DimensionOperation::Mul(DimensionMulOperation::new(&narrow_left, &narrow_right).unwrap()),
                true,
            ),
            (
                DimensionOperation::Div(DimensionDivOperation::new(&unbounded_left, &unbounded_right).unwrap()),
                DimensionOperation::Div(DimensionDivOperation::new(&narrow_left, &narrow_right).unwrap()),
                true,
            ),
            (
                DimensionOperation::Rem(DimensionRemOperation::new(&unbounded_left, &unbounded_right).unwrap()),
                DimensionOperation::Rem(DimensionRemOperation::new(&narrow_left, &narrow_right).unwrap()),
                true,
            ),
            (
                DimensionOperation::Pow(DimensionPowOperation::new(&unbounded_left, &unbounded_right).unwrap()),
                DimensionOperation::Pow(DimensionPowOperation::new(&narrow_left, &narrow_right).unwrap()),
                true,
            ),
        ];

        for (initial, expected, initially_asserting) in binary_cases {
            let expected_initial_effects = if initially_asserting {
                EffectClasses::single(EffectClass::OrderedAssertion)
            } else {
                EffectClasses::NONE
            };
            assert_eq!(initial.effects().classes(), expected_initial_effects);
            assert_eq!(initial.with_input_types(&[]), Err(ProgramError::InvalidInputCount { expected: 2, actual: 0 }),);
            assert_eq!(
                initial.with_input_types(std::slice::from_ref(&narrow_left)),
                Err(ProgramError::InvalidInputCount { expected: 2, actual: 1 }),
            );
            assert_eq!(
                initial.with_input_types(&[narrow_left.clone(), narrow_right.clone(), narrow_left.clone()]),
                Err(ProgramError::InvalidInputCount { expected: 2, actual: 3 }),
            );

            let rebuilt = initial.with_input_types(&[narrow_left.clone(), narrow_right.clone()]).unwrap();
            assert_eq!(rebuilt, expected);
            assert_eq!(rebuilt.effects().classes(), EffectClasses::NONE);
        }

        // Checked requirement violations and unrepresentable bounds convert into `ProgramError::Custom`.
        let small = DimensionType::new("small", DimensionBounds::new(0, Some(2)).unwrap());
        let large = DimensionType::new("large", DimensionBounds::new(3, Some(5)).unwrap());
        let sub = DimensionOperation::<DimensionValue>::Sub(
            DimensionSubOperation::new(&unbounded_left, &unbounded_right).unwrap(),
        );
        assert_eq!(
            sub.with_input_types(&[small, large]),
            Err(ProgramError::from(DimensionError::RequirementViolation {
                message: "small >= large is impossible from declared bounds".to_string(),
            })),
        );

        if let Some(unrepresentable) = MAX_DIMENSION_EXTENT.checked_add(1) {
            let invalid = DimensionType::new("invalid", DimensionBounds::at_least(unrepresentable));
            let saturating = DimensionOperation::<DimensionValue>::SaturatingSub(SaturatingSubOperation::new());
            for inputs in [[invalid.clone(), narrow_right], [narrow_left, invalid]] {
                assert_eq!(
                    saturating.with_input_types(&inputs),
                    Err(ProgramError::from(DimensionError::ExtentExceedsBackendWidth {
                        value: unrepresentable,
                        maximum: MAX_DIMENSION_EXTENT,
                    })),
                );
            }
        }
    }

    #[test]
    fn test_dimension_operation_identity() {
        assert_identity::<DimensionOperation<DimensionValue>>();

        // Operations of the same variant with equal payloads are equal and hash identically.
        let bounds = DimensionBounds::positive(Some(9)).unwrap();
        let left_type = DimensionType::new("left", bounds);
        let right_type = DimensionType::new("right", bounds);
        let add =
            DimensionOperation::<DimensionValue>::Add(DimensionAddOperation::new(&left_type, &right_type).unwrap());
        let same_add =
            DimensionOperation::<DimensionValue>::Add(DimensionAddOperation::new(&left_type, &right_type).unwrap());
        assert_eq!(add, same_add);
        assert_eq!(hash_of(&add), hash_of(&same_add));
        assert_ne!(add, DimensionOperation::Mul(DimensionMulOperation::new(&left_type, &right_type).unwrap()));
        assert_ne!(add, DimensionOperation::Add(DimensionAddOperation::new(&right_type, &left_type).unwrap()));

        // Constant payloads follow the dimension literal identity, which is the literal's extent.
        let constant = DimensionOperation::<DimensionValue>::Constant(ConstantOperation::new(
            DimensionValue::constant(3).unwrap(),
        ));
        let same_constant = DimensionOperation::<DimensionValue>::Constant(ConstantOperation::new(
            DimensionValue::constant(3).unwrap(),
        ));
        assert_eq!(constant, same_constant);
        assert_eq!(hash_of(&constant), hash_of(&same_constant));
        assert_ne!(
            constant,
            DimensionOperation::Constant(ConstantOperation::new(DimensionValue::constant(4).unwrap())),
        );
        let operations = HashMap::from([(add, "addition"), (constant, "constant")]);
        assert_eq!(operations.get(&same_add), Some(&"addition"));
        assert_eq!(operations.get(&same_constant), Some(&"constant"));
        assert_eq!(
            operations.get(&DimensionOperation::Mul(DimensionMulOperation::new(&left_type, &right_type).unwrap())),
            None,
        );
    }

    #[test]
    fn test_dimension_operation_staging_operators() {
        let left_type = DimensionType::new("left", DimensionBounds::new(3, Some(9)).unwrap());
        let right_type = DimensionType::new("right", DimensionBounds::new(1, Some(4)).unwrap());
        let (output_type, program) = EagerContext::<DimensionValue, DimensionOperation<DimensionValue>>::trace(
            |(left, right)| {
                let sum = left.clone() + right.clone();
                let product = sum * right.clone();
                let difference = product - left.clone();
                let quotient = difference / right.clone();
                Ok(quotient % left)
            },
            (left_type.clone(), right_type.clone()),
        )
        .unwrap();

        assert_eq!(output_type.bounds(), DimensionBounds::new(0, Some(8)).unwrap());
        assert_eq!(
            program
                .interpret((DimensionValue::new(left_type, 7).unwrap(), DimensionValue::new(right_type, 3).unwrap(),))
                .unwrap()
                .extent(),
            0,
        );
        assert_eq!(
            program.to_string(),
            indoc! {"
                lambda %0:dimension<left ∈ [3, 9)>, %1:dimension<right ∈ [1, 4)> .
                let %2:dimension<left + right ∈ [4, 12)> = dimension_add %0 %1
                    %3:dimension<left + right * right ∈ [4, 34)> = dimension_mul %2 %1
                    %4:dimension<left + right * right - left ∈ [0, 31)> = \
                        dimension_sub [requires_runtime_assertion=true] %3 %0
                    %5:dimension<left + right * right - left / right ∈ [0, 31)> = dimension_div %4 %1
                    %6:dimension<left + right * right - left / right % left ∈ [0, 8)> = dimension_rem %5 %0
                in (%6)
            "}
            .trim_end(),
        );
    }

    #[test]
    fn test_dimension_operation_staging_operator_error() {
        let left_type = DimensionType::new("left", DimensionBounds::new(0, Some(2)).unwrap());
        let right_type = DimensionType::new("right", DimensionBounds::new(3, Some(5)).unwrap());
        let result = EagerContext::<DimensionValue, DimensionOperation<DimensionValue>>::trace(
            |(left, right)| Ok(left - right),
            (left_type, right_type),
        );

        let Err(error) = result else {
            panic!("expected impossible subtraction bounds to fail tracing");
        };
        assert_eq!(
            error.downcast_custom::<DimensionError>(),
            Some(&DimensionError::RequirementViolation {
                message: "left >= right is impossible from declared bounds".to_string(),
            }),
        );
    }

    #[test]
    fn test_dimension_operations() {
        // The bundle is satisfied exactly when every member capability is, so instantiating this function is a
        // compile-time assertion that the listed value families implement the complete `DimensionOperation` surface.
        fn requires_dimension_operations<V: DimensionOperations>() {}

        requires_dimension_operations::<DimensionValue>();
        requires_dimension_operations::<Tracer<TracingContext<DimensionValue, DimensionOperation<DimensionValue>>>>();

        // `ArrayIrOperations` pins this bundle on its first-class-dimension member profile, so the dimension member
        // projected out of every canonical array IR value must satisfy it as well.
        requires_dimension_operations::<<ArrayIrValue<Array> as ValueProjection<DimensionType>>::Projected>();
        requires_dimension_operations::<
            <Tracer<TracingContext<TestValue, TestOperation>> as ValueProjection<DimensionType>>::Projected,
        >();
    }

    #[test]
    fn test_dimension_operation_encode() {
        let bounds = DimensionBounds::non_negative(Some(4)).unwrap();
        let left = DimensionType::new("left", bounds);
        let right = DimensionType::new("right", bounds);
        let mul = DimensionMulOperation::new(&left, &right).unwrap();
        let mut encoder = SerializationEncoder::new();
        let constant_wire = DimensionOperation::Constant(ConstantOperation::new(DimensionValue::constant(5).unwrap()))
            .encode(&[], &mut encoder)
            .unwrap();
        assert_eq!(serde_json::to_value(&constant_wire).unwrap(), serde_json::json!({ "Constant": { "extent": 5 } }));
        let mul_wire = DimensionOperation::Mul(mul).encode(&[left.clone(), right.clone()], &mut encoder).unwrap();
        assert_eq!(
            serde_json::to_value(&mul_wire).unwrap(),
            serde_json::json!({ "Mul": { "left": { "Dynamic": 0 }, "right": { "Dynamic": 1 } } }),
        );

        // Every portable variant encodes into a stable JSON record whose tag names the variant.
        for (operation, expected_json) in portable_dimension_operations() {
            let wire = operation.encode(&[], &mut encoder).unwrap();
            assert_eq!(serde_json::to_value(&wire).unwrap(), expected_json);
        }

        // Narrowed input bounds that canonical reconstruction does not preserve have no wire record.
        let wide = DimensionType::new("wide", DimensionBounds::non_negative(Some(8)).unwrap());
        let sub = DimensionSubOperation::new(&wide, &DimensionType::from(Dimension::Static(2))).unwrap();
        let mut narrow_renaming = TypeIdentityRenaming::new();
        narrow_renaming
            .insert(
                wide.variable().unwrap().clone(),
                DimensionVariable::new("narrow", DimensionBounds::new(4, Some(8)).unwrap()),
            )
            .unwrap();
        let refined_sub = DimensionOperation::Sub(sub.rename_type_identities(&narrow_renaming).unwrap());
        assert_eq!(
            refined_sub.encode(&[], &mut SerializationEncoder::new()),
            Err(SerializationError::unsupported("`dimension_sub` cached inference metadata")),
        );
    }

    #[test]
    fn test_dimension_operation_decode() {
        let bounds = DimensionBounds::non_negative(Some(4)).unwrap();
        let left = DimensionType::new("left", bounds);
        let right = DimensionType::new("right", bounds);
        let mul = DimensionMulOperation::new(&left, &right).unwrap();
        let mut encoder = SerializationEncoder::new();
        let mul_wire = DimensionOperation::Mul(mul).encode(&[left.clone(), right.clone()], &mut encoder).unwrap();
        let decoder = SerializationDecoder::from_variables(encoder.into_variables()).unwrap();
        let decoded_left = DimensionType::from(decoder.variable(0).unwrap());
        let decoded_right = DimensionType::from(decoder.variable(1).unwrap());
        assert_eq!(
            DimensionOperation::decode(mul_wire, &[decoded_left.clone(), decoded_right.clone()], &decoder),
            Ok(DimensionOperation::Mul(DimensionMulOperation::new(&decoded_left, &decoded_right).unwrap())),
        );

        // Identity renaming retains the original diagnostic `output_name`, yet remains portable because semantic fields
        // match canonical reconstruction, which decoding rebuilds from the renamed input types.
        let mut renaming = TypeIdentityRenaming::new();
        renaming
            .insert(left.variable().unwrap().clone(), DimensionVariable::new("renamed", bounds))
            .unwrap();
        let renamed_mul = DimensionOperation::Mul(
            DimensionMulOperation::new(&left, &right).unwrap().rename_type_identities(&renaming).unwrap(),
        );
        let mut renamed_encoder = SerializationEncoder::new();
        let renamed_wire = renamed_mul.encode(&[], &mut renamed_encoder).unwrap();
        let renamed_decoder = SerializationDecoder::from_variables(renamed_encoder.into_variables()).unwrap();
        let renamed_left = DimensionType::from(renamed_decoder.variable(0).unwrap());
        let renamed_right = DimensionType::from(renamed_decoder.variable(1).unwrap());
        assert_eq!(renamed_left.variable().unwrap().name(), "renamed");
        assert_eq!(
            DimensionOperation::decode(renamed_wire, &[], &renamed_decoder),
            Ok(DimensionOperation::Mul(DimensionMulOperation::new(&renamed_left, &renamed_right).unwrap())),
        );

        // Every portable variant decodes from its stable JSON record, and from its own encoding, to an equal operation.
        for (operation, json) in portable_dimension_operations() {
            let wire = serde_json::from_value::<SerializedDimensionOperation>(json).unwrap();
            assert_eq!(
                DimensionOperation::decode(wire, &[], &SerializationDecoder::new(vec![])),
                Ok(operation.clone()),
            );
            let wire = operation.encode(&[], &mut SerializationEncoder::new()).unwrap();
            assert_eq!(DimensionOperation::decode(wire, &[], &SerializationDecoder::new(vec![])), Ok(operation),);
        }
    }

    #[test]
    fn test_dimension_operation_encode_operation_key() {
        // An identity renaming keeps the wire record as the key record, whereas narrowed input bounds have no wire
        // record and are recorded by a `DimensionOperationKey::Arithmetic` key.
        let bounds = DimensionBounds::non_negative(Some(4)).unwrap();
        let left = DimensionType::new("left", bounds);
        let right = DimensionType::new("right", bounds);
        let mut renaming = TypeIdentityRenaming::new();
        renaming
            .insert(left.variable().unwrap().clone(), DimensionVariable::new("renamed", bounds))
            .unwrap();
        let renamed_mul = DimensionOperation::Mul(
            DimensionMulOperation::new(&left, &right).unwrap().rename_type_identities(&renaming).unwrap(),
        );
        let renamed_key = renamed_mul.encode_operation_key(&[], &mut SemanticKeyEncoder::new()).unwrap();
        assert_eq!(
            serde_json::to_value(&renamed_key).unwrap(),
            serde_json::json!({ "Wire": { "Mul": { "left": { "Dynamic": 0 }, "right": { "Dynamic": 1 } } } }),
        );

        let wide = DimensionType::new("wide", DimensionBounds::non_negative(Some(8)).unwrap());
        let sub = DimensionSubOperation::new(&wide, &DimensionType::from(Dimension::Static(2))).unwrap();
        let mut narrow_renaming = TypeIdentityRenaming::new();
        narrow_renaming
            .insert(
                wide.variable().unwrap().clone(),
                DimensionVariable::new("narrow", DimensionBounds::new(4, Some(8)).unwrap()),
            )
            .unwrap();
        let refined_sub = DimensionOperation::Sub(sub.rename_type_identities(&narrow_renaming).unwrap());
        let refined_key = refined_sub.encode_operation_key(&[], &mut SemanticKeyEncoder::new()).unwrap();
        assert_eq!(
            serde_json::to_value(&refined_key).unwrap(),
            serde_json::json!({
                "Arithmetic": {
                    "operation": "dimension_sub",
                    "left": { "Dynamic": 0 },
                    "right": { "Static": 2 },
                    "output_lower": 0,
                    "output_upper": 6,
                    "effects": ["OrderedAssertion"],
                }
            }),
        );
    }

    #[test]
    fn test_array_ir_operation_identity() {
        assert_identity::<ArrayIrOperation<Array>>();

        // Operations of the same variant with equal payloads are equal and hash identically.
        let add = ArrayIrOperation::<Array>::from(ArrayOperation::Add(AddOperation::new()));
        let same_add = ArrayIrOperation::<Array>::from(ArrayOperation::Add(AddOperation::new()));
        assert_eq!(add, same_add);
        assert_eq!(hash_of(&add), hash_of(&same_add));
        assert_ne!(add, ArrayIrOperation::from(ArrayOperation::Mul(MulOperation::new())));
        let bounds = DimensionBounds::positive(Some(9)).unwrap();
        let left_type = DimensionType::new("left", bounds);
        let right_type = DimensionType::new("right", bounds);
        let dimension_add = ArrayIrOperation::<Array>::from(DimensionOperation::Add(
            DimensionAddOperation::new(&left_type, &right_type).unwrap(),
        ));
        let same_dimension_add = ArrayIrOperation::<Array>::from(DimensionOperation::Add(
            DimensionAddOperation::new(&left_type, &right_type).unwrap(),
        ));
        assert_eq!(dimension_add, same_dimension_add);
        assert_eq!(hash_of(&dimension_add), hash_of(&same_dimension_add));
        assert_ne!(dimension_add, add);

        // Region-carrying marker payloads are identical within their family; their regions live on the instruction.
        let condition = ArrayIrOperation::<Array>::Condition(ConditionOperation::new());
        let same_condition = ArrayIrOperation::<Array>::Condition(ConditionOperation::new());
        assert_eq!(condition, same_condition);
        assert_eq!(hash_of(&condition), hash_of(&same_condition));
        assert_ne!(condition, add);

        // The identity distinguishes encodings, so a mixed zero constructor differs from the homogeneous one.
        let zero_type = ArrayType::scalar(DataType::F32);
        assert_ne!(
            ArrayIrOperation::<Array>::Zero(ZeroOperation::new(zero_type.clone())),
            ArrayIrOperation::Array(ArrayOperation::Zero(ZeroOperation::new(zero_type))),
        );

        // Constant payloads nested in the array member follow literal identity.
        let constant = |value: f64| {
            ArrayIrOperation::<Array>::Array(ArrayOperation::Constant(ConstantOperation::new(
                Array::scalar(value).unwrap(),
            )))
        };
        assert_eq!(constant(f64::NAN), constant(f64::NAN));
        assert_eq!(hash_of(&constant(f64::NAN)), hash_of(&constant(f64::NAN)));
        assert_ne!(constant(-0.0), constant(0.0));
        // Composite operations hash and compare by their rule definitions' immutable IDs, not their mutable caches.
        #[allow(clippy::mutable_key_type)]
        let operations = HashMap::from([(add, "array"), (dimension_add, "dimension"), (condition, "condition")]);
        assert_eq!(operations.get(&same_add), Some(&"array"));
        assert_eq!(operations.get(&same_dimension_add), Some(&"dimension"));
        assert_eq!(operations.get(&same_condition), Some(&"condition"));
        assert_eq!(operations.get(&ArrayIrOperation::<Array>::from(ArrayOperation::Mul(MulOperation::new()))), None);
    }

    #[test]
    fn test_array_ir_operation_member_kinds() {
        /// Member-kind signature of one [`ArrayIrOperation`] variant, in terms of which member kinds it consumes and
        /// produces as *values*.
        #[derive(Copy, Clone, Debug, PartialEq, Eq)]
        enum MemberKindSignature {
            /// Array-only boundary through the [`ArrayType`] operation projection or an explicit direct carrier.
            ArrayToArray,

            /// Homogeneous first-class-dimension boundary, reached through the [`DimensionType`] projection.
            DimensionToDimension,

            /// Converts a first-class dimension value into ordinary array data.
            DimensionToArrayGateway,

            /// Converts ordinary array data into a first-class dimension value.
            ArrayToDimensionGateway,

            /// Creates a new reference root initialized from ordinary array data.
            ArrayToReference,

            /// Reads or consumes ordinary array data from a reference.
            ReferenceToArray,

            /// Replaces a reference from an ordinary array and returns the previous ordinary array value.
            ReferenceAndArrayToArray,

            /// Updates a reference from an ordinary array without producing a value.
            ReferenceAndArrayToUnit,

            /// Consumes first-class dimensions as extents (or reads an array's extent as a dimension) without ever
            /// converting a value from one member kind into the other.
            DimensionMixed,

            /// Checks a Boolean array condition with optional scalar array or dimension observations and no outputs.
            AssertionToUnit,

            /// Returns each input at another type of the same member kind, never converting between member kinds.
            KindPreserving,

            /// Forwards array IR regions whose bodies may carry every admitted member kind.
            RegionForwarding,
        }

        macro_rules! check_member_kinds {
            // One case declares a variant's fixture and category, generating both exhaustive dispatch and coverage.
            ($($variant:ident => ($fixture:expr, $signature:ident $(,)?)),+ $(,)?) => {{
                /// Classifies every admitted array IR operation variant from the fixture list.
                #[deny(unreachable_patterns)]
                fn member_kind_signature(operation: &ArrayIrOperation<Array>) -> MemberKindSignature {
                    match operation {
                        $(ArrayIrOperation::$variant(_) => MemberKindSignature::$signature,)+
                    }
                }

                let operations: Vec<ArrayIrOperation<Array>> = vec![
                    $({
                        let operation: ArrayIrOperation<Array> = $fixture;
                        assert!(
                            matches!(&operation, ArrayIrOperation::$variant(_)),
                            "fixture for `{}` has the wrong variant",
                            stringify!($variant),
                        );
                        operation
                    },)+
                ];
                let signatures = operations.iter().map(member_kind_signature).collect::<Vec<_>>();

                // Exhaustive dispatch forbids omissions, and the denied unreachable-pattern lint forbids duplicates.
                assert_eq!(operations.len(), 41);
                assert_eq!(
                    signatures
                        .iter()
                        .filter(|signature| **signature == MemberKindSignature::DimensionToArrayGateway)
                        .count(),
                    2,
                );
                assert_eq!(
                    signatures
                        .iter()
                        .filter(|signature| **signature == MemberKindSignature::ArrayToDimensionGateway)
                        .count(),
                    1,
                );
                assert_eq!(
                    signatures.iter().filter(|signature| **signature == MemberKindSignature::AssertionToUnit).count(),
                    1,
                );
                assert_eq!(
                    signatures.iter().filter(|signature| **signature == MemberKindSignature::KindPreserving).count(),
                    2,
                );
                assert_eq!(
                    signatures
                        .iter()
                        .filter(|signature| **signature == MemberKindSignature::ArrayToReference)
                        .count(),
                    1,
                );
                assert_eq!(
                    signatures
                        .iter()
                        .filter(|signature| **signature == MemberKindSignature::ReferenceToArray)
                        .count(),
                    2,
                );
                assert_eq!(
                    signatures
                        .iter()
                        .filter(|signature| **signature == MemberKindSignature::ReferenceAndArrayToArray)
                        .count(),
                    1,
                );
                assert_eq!(
                    signatures
                        .iter()
                        .filter(|signature| **signature == MemberKindSignature::ReferenceAndArrayToUnit)
                        .count(),
                    3,
                );
            }};
        }

        let bounds = DimensionBounds::positive(Some(9)).unwrap();
        let first = DimensionVariable::new("first", bounds);
        let second = DimensionVariable::new("second", bounds);
        let first_type = DimensionType::from(first.clone());
        let second_type = DimensionType::from(second.clone());
        let dynamic_type = ArrayType::new(DataType::F32, Shape::new(vec![Dimension::Dynamic(first.clone())]));
        let array_ir_rules = CustomRuleRegistration::new(CustomRuleDefinition::<
            ArrayIrValue<Array>,
            ArrayIrOperation<Array>,
        >::new("ir"));
        let member_rules =
            CustomRuleRegistration::new(CustomRuleDefinition::<Array, ArrayOperation<Array>>::new("array"));
        let dynamic_integer_type = ArrayType::new(DataType::I32, Shape::new(vec![Dimension::Dynamic(first.clone())]));
        let scalar_type = ArrayType::scalar(DataType::F32);

        // This single declaration-order case list drives the exhaustive classifier and matching fixtures together.
        // Dimension comparison and conversion are the two dimension-to-data gateways; scalar conversion is the sole
        // data-to-dimension gateway. Other signatures preserve member kinds, read extents, or forward regions.
        check_member_kinds!(
            Zero => (
                ArrayIrOperation::Zero(ZeroOperation::new(dynamic_type.clone())),
                DimensionMixed,
            ),
            One => (
                ArrayIrOperation::One(OneOperation::new(dynamic_type.clone())),
                DimensionMixed,
            ),
            Iota => (
                ArrayIrOperation::Iota(IotaOperation::new(dynamic_integer_type, 0).unwrap()),
                DimensionMixed,
            ),
            Array => (
                ArrayIrOperation::Array(ArrayOperation::Add(AddOperation::new())),
                ArrayToArray,
            ),
            Dimension => (
                ArrayIrOperation::Dimension(DimensionOperation::Add(
                    DimensionAddOperation::new(&first_type, &second_type).unwrap(),
                )),
                DimensionToDimension,
            ),
            DimensionSize => (
                ArrayIrOperation::DimensionSize(DimensionSizeOperation::new(&dynamic_type, 0).unwrap()),
                DimensionMixed,
            ),
            DimensionFromScalar => (
                ArrayIrOperation::DimensionFromScalar(DimensionFromScalarOperation::new(second.clone().into())),
                ArrayToDimensionGateway,
            ),
            DimensionToScalar => (
                ArrayIrOperation::DimensionToScalar(DimensionToScalarOperation),
                DimensionToArrayGateway,
            ),
            ReferenceNew => (
                ArrayIrOperation::ReferenceNew(ReferenceNewOperation::new()),
                ArrayToReference,
            ),
            ReferenceRead => (
                ArrayIrOperation::ReferenceRead(ReferenceReadOperation::new()),
                ReferenceToArray,
            ),
            ReferenceWrite => (
                ArrayIrOperation::ReferenceWrite(ReferenceWriteOperation::new()),
                ReferenceAndArrayToUnit,
            ),
            ReferenceSwap => (
                ArrayIrOperation::ReferenceSwap(ReferenceSwapOperation::new()),
                ReferenceAndArrayToArray,
            ),
            ReferenceAddUpdate => (
                ArrayIrOperation::ReferenceAddUpdate(ReferenceAddUpdateOperation::new()),
                ReferenceAndArrayToUnit,
            ),
            ReferenceAtomicAddUpdate => (
                ArrayIrOperation::ReferenceAtomicAddUpdate(ReferenceAtomicAddUpdateOperation::new()),
                ReferenceAndArrayToUnit,
            ),
            ReferenceFreeze => (
                ArrayIrOperation::ReferenceFreeze(ReferenceFreezeOperation::new()),
                ReferenceToArray,
            ),
            ParallelAllGather => (
                ArrayIrOperation::ParallelAllGather(ParallelAllGatherOperation::new(
                    "x".to_string(),
                    2,
                    0,
                    CollectiveOptions::new(CollectiveMode::Untiled),
                    ParallelAllGatherOutputVariance::Varying,
                )),
                DimensionMixed,
            ),
            ParallelSumScatter => (
                ArrayIrOperation::ParallelSumScatter(ParallelSumScatterOperation::new(
                    "x".to_string(),
                    2,
                    0,
                    CollectiveOptions::new(CollectiveMode::Untiled),
                )),
                DimensionMixed,
            ),
            ParallelAllToAll => (
                ArrayIrOperation::ParallelAllToAll(ParallelAllToAllOperation::new(
                    "x".to_string(),
                    2,
                    0,
                    0,
                    CollectiveOptions::new(CollectiveMode::Untiled),
                )),
                DimensionMixed,
            ),
            ParallelRaggedAllToAll => (
                ArrayIrOperation::ParallelRaggedAllToAll(ParallelRaggedAllToAllOperation::new("x".to_string(), 2)),
                ArrayToArray,
            ),
            Compare => (
                ArrayIrOperation::Compare(CompareOperation::new(ComparisonDirection::LessThan)),
                DimensionToArrayGateway,
            ),
            Reshape => (
                ArrayIrOperation::Reshape(DynamicReshapeOperation::new()),
                DimensionMixed,
            ),
            Broadcast => (
                ArrayIrOperation::Broadcast(DynamicBroadcastOperation::new(vec![0])),
                DimensionMixed,
            ),
            Pad => (
                ArrayIrOperation::Pad(PadOperation::new(vec![0], vec![0], vec![0]).unwrap()),
                DimensionMixed,
            ),
            Concatenate => (
                ArrayIrOperation::Concatenate(
                    ConcatenateOperation::<ArrayIrType>::new(
                        0,
                        &[
                            ArrayType::new(DataType::F32, Shape::new(vec![Dimension::Static(2)])).into(),
                            ArrayType::new(DataType::F32, Shape::new(vec![Dimension::Static(1)])).into(),
                            DimensionValue::constant(3).unwrap().r#type().into_owned().into(),
                        ],
                    )
                    .unwrap(),
                ),
                DimensionMixed,
            ),
            DynamicSlice => (
                ArrayIrOperation::DynamicSlice(DynamicSliceOperation::<ArrayIrType>::from_rank(1)),
                DimensionMixed,
            ),
            ShardMap => (
                {
                    let body = ProgramBuilder::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new()
                        .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(Vec::new(), Vec::new(), Vec::new())
                        .unwrap();
                    let boundary = ShardMapBoundary::new(
                        LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Manual).unwrap()]).unwrap(),
                        Vec::new(),
                        Vec::new(),
                        vec!["x".to_string()],
                    )
                    .unwrap();
                    ArrayIrOperation::ShardMap(ShardMapOperation::from_program(&body, Vec::new(), boundary).unwrap())
                },
                RegionForwarding,
            ),
            Condition => (
                ArrayIrOperation::Condition(ConditionOperation::new()),
                RegionForwarding,
            ),
            While => (
                ArrayIrOperation::While(WhileOperation::new()),
                RegionForwarding,
            ),
            Scan => (
                ArrayIrOperation::Scan(ScanOperation::new(1, 4)),
                RegionForwarding,
            ),
            Rematerialize => (
                ArrayIrOperation::Rematerialize(RematerializeOperation::new(ResidualPolicyReference::new(
                    NothingSavable,
                ))),
                RegionForwarding,
            ),
            LinearCall => (
                ArrayIrOperation::LinearCall(LinearCallOperation::new(0)),
                RegionForwarding,
            ),
            Call => (
                ArrayIrOperation::Call(CallOperation::new(0)),
                RegionForwarding,
            ),
            RngBitGenerator => (
                ArrayIrOperation::RngBitGenerator(RngBitGeneratorOperation::new(
                    RandomAlgorithm::ThreeFry,
                    dynamic_type.clone(),
                )),
                DimensionMixed,
            ),
            Assert => (
                ArrayIrOperation::Assert(AssertOperation::new("dimensions must match")),
                AssertionToUnit,
            ),
            Guard => (
                ArrayIrOperation::Guard(GuardOperation::new("region", vec![dynamic_type.clone().into()])),
                KindPreserving,
            ),
            Cast => (
                ArrayIrOperation::Cast(
                    CastOperation::unchecked(dynamic_type.clone().into(), vec![dynamic_type.clone().into()]).unwrap(),
                ),
                KindPreserving,
            ),
            CustomCall => (
                ArrayIrOperation::CustomCall(
                    CustomCallOperation::new("ryft.test.identity", vec![scalar_type.clone()]),
                ),
                DimensionMixed,
            ),
            Composite => (
                ArrayIrOperation::Composite(CompositeOperation::new(array_ir_rules.reference())),
                RegionForwarding,
            ),
            CompositeTranspose => (
                ArrayIrOperation::CompositeTranspose(CompositeTransposeOperation::new(
                    array_ir_rules.reference(),
                    0,
                    Vec::new(),
                    Vec::new(),
                )),
                RegionForwarding,
            ),
            LiftedComposite => (
                ArrayIrOperation::from(ArrayOperation::Composite(CompositeOperation::new(member_rules.reference()))),
                RegionForwarding,
            ),
            LiftedCompositeTranspose => (
                ArrayIrOperation::from(ArrayOperation::CompositeTranspose(CompositeTransposeOperation::new(
                    member_rules.reference(),
                    0,
                    Vec::new(),
                    Vec::new(),
                ))),
                RegionForwarding,
            ),
        );
    }

    #[test]
    fn test_array_ir_operation_projection() {
        fn assert_projection<T: Type, O: Operation<Type = T>, Family: OperationProjection<T, Projected = O>>() {}

        assert_projection::<ArrayType, ArrayOperation<Array>, ArrayOperation<Array>>();
        assert_projection::<ArrayType, ArrayOperation<Array>, ArrayIrOperation<Array>>();
        assert_projection::<DimensionType, DimensionOperation<DimensionValue>, ArrayIrOperation<Array>>();

        let array = ArrayOperation::<Array>::Add(AddOperation::new());
        let lifted = ArrayIrOperation::from(array.clone());
        assert!(matches!(lifted, ArrayIrOperation::Array(ArrayOperation::Add(_))));
        assert_eq!(lifted.name(), array.name());
        assert_eq!(lifted.to_string(), array.to_string());

        let bounds = DimensionBounds::positive(Some(9)).unwrap();
        let left = DimensionType::new("left", bounds);
        let right = DimensionType::new("right", bounds);
        let dimension = DimensionOperation::<DimensionValue>::Add(DimensionAddOperation::new(&left, &right).unwrap());
        let lifted = ArrayIrOperation::<Array>::from(dimension.clone());
        assert!(matches!(lifted, ArrayIrOperation::Dimension(DimensionOperation::Add(_))));
        assert_eq!(lifted.name(), dimension.name());
        assert_eq!(lifted.to_string(), dimension.to_string());

        // Direct dimension payload conversion reaches the same canonical member family.
        let product = ArrayIrOperation::<Array>::from(DimensionMulOperation::new(&left, &right).unwrap());
        assert!(matches!(product, ArrayIrOperation::Dimension(DimensionOperation::Mul(_))));
    }

    #[test]
    fn test_array_ir_operation_infer_output_types() {
        let array = ArrayType::scalar(DataType::F32);
        let bounds = DimensionBounds::positive(Some(9)).unwrap();
        let left = DimensionType::new("left", bounds);
        let right = DimensionType::new("right", bounds);
        let reference = ArrayIrType::Reference(ReferenceType::new(array.clone()));
        check_operation_type_inference!(
            operation = ArrayIrOperation::<Array>::from(ArrayOperation::Add(AddOperation::new())),
            cases = [
                {
                    input_types = [array.clone().into(), array.clone().into()],
                    output_types = [array.clone().into()],
                },
                {
                    input_types = [left.clone().into(), right.clone().into()],
                    error = "expected array type but got dimension type",
                },
                {
                    input_types = [array.clone().into(), right.clone().into()],
                    error = "expected array type but got dimension type",
                },
                {
                    input_types = [reference.clone(), array.clone().into()],
                    error = "expected array type but got reference type",
                },
                {
                    input_types = [array.clone().into(), reference.clone()],
                    error = "expected array type but got reference type",
                },
            ],
        );

        // The wrapper delegates inference after projecting every input, and lifts the result back into array IR.
        let addition = ArrayIrOperation::<Array>::from(DimensionOperation::Add(
            DimensionAddOperation::new(&left, &right).unwrap(),
        ));
        let output_types = addition.infer_output_types(&[left.clone().into(), right.clone().into()], &[]).unwrap();
        let [ArrayIrType::Dimension(result)] = output_types.as_slice() else {
            panic!("expected one first-class dimension output");
        };
        // Each inference defines a fresh nominal result, so compare its authoritative bounds rather than another ID.
        assert_eq!(result.bounds(), DimensionBounds::new(2, Some(17)).unwrap());
        check_operation_type_inference!(
            operation = addition,
            cases = [
                {
                    input_types = [array.clone().into(), array.clone().into()],
                    error = "expected dimension type but got array type",
                },
                {
                    input_types = [left.into(), reference],
                    error = "expected dimension type but got reference type",
                },
            ],
        );

        // A mixed signature remains in the enclosing universe instead of projecting its array-to-dimension boundary.
        let extent = DimensionVariable::new("extent", bounds);
        let dynamic = ArrayType::new(DataType::F32, Shape::new(vec![Dimension::Dynamic(extent.clone())]));
        check_operation_type_inference!(
            operation = ArrayIrOperation::<Array>::from(DimensionSizeOperation::new(&dynamic, 0).unwrap()),
            cases = [{
                input_types = [dynamic.into()],
                output_types = [DimensionType::from(extent).into()],
            }],
        );
    }

    #[test]
    fn test_array_ir_operation_region_interfaces() {
        let array = ArrayIrType::Array(ArrayType::scalar(DataType::F32));
        let input_types = [ArrayType::scalar(DataType::Boolean).into(), array.clone()];
        let interface = RegionInterface::new(
            vec![array.clone()],
            vec![array.clone()],
            EffectClasses::single(EffectClass::OrderedIo),
        );
        let interfaces = [interface.clone(), interface];
        let payload = ConditionOperation::<ArrayIrType>::new();
        let operation = ArrayIrOperation::<Array>::Condition(payload);

        assert_eq!(operation.region_slots(), payload.region_slots());
        assert_eq!(operation.infer_output_types(&input_types, &interfaces), Ok(vec![array.clone()]));
        assert_eq!(
            operation.infer_region_input_types(&input_types, &interfaces),
            payload.infer_region_input_types(&input_types, &interfaces),
        );
        assert_eq!(operation.input_region_provenance(0, 0), payload.input_region_provenance(0, 0));
        assert_eq!(operation.output_region_provenance(0), payload.output_region_provenance(0));
    }

    #[test]
    fn test_array_ir_operation_effects() {
        // A statically proven mixed concatenate is pure. The derived dispatcher must read that payload classification
        // rather than declaring the array IR family effectful.
        let concatenate = ConcatenateOperation::<ArrayIrType>::new(
            0,
            &[
                ArrayType::new(DataType::F32, Shape::new(vec![Dimension::Static(2)])).into(),
                ArrayType::new(DataType::F32, Shape::new(vec![Dimension::Static(1)])).into(),
                DimensionValue::constant(3).unwrap().r#type().into_owned().into(),
            ],
        )
        .unwrap();
        let operation = ArrayIrOperation::<Array>::Concatenate(concatenate.clone());
        assert_eq!(operation.effects(), concatenate.effects());
        assert_eq!(operation.effects().classes(), EffectClasses::NONE);

        // A dynamic axis sum remains an ordered assertion and reaches the outer family unchanged.
        let rows = DimensionVariable::new("rows", DimensionBounds::positive(Some(9)).unwrap());
        let result = DimensionVariable::new("result", DimensionBounds::positive(Some(12)).unwrap());
        let concatenate = ConcatenateOperation::<ArrayIrType>::new(
            0,
            &[
                ArrayType::new(DataType::F32, Shape::new(vec![Dimension::Dynamic(rows)])).into(),
                ArrayType::new(DataType::F32, Shape::new(vec![Dimension::Static(1)])).into(),
                DimensionType::from(result).into(),
            ],
        )
        .unwrap();
        let operation = ArrayIrOperation::<Array>::Concatenate(concatenate.clone());
        assert_eq!(operation.effects(), concatenate.effects());
        assert_eq!(operation.effects().classes(), EffectClasses::single(EffectClass::OrderedAssertion));

        // Assertion effects reach the array IR family unchanged. Predicate proofs belong to comparison and
        // assertion staging rather than the operation's unconditional effect declaration.
        let assertion = AssertOperation::<ArrayIrType>::new("dimensions must match");
        let operation = ArrayIrOperation::<Array>::from(assertion.clone());
        assert_eq!(operation.effects(), assertion.effects());
        assert_eq!(operation.effects().classes(), EffectClasses::single(EffectClass::OrderedAssertion));
    }

    #[test]
    fn test_array_ir_operation_axes() {
        let x = CollectiveAxes::from("x");
        let xy = CollectiveAxes::from(["x", "y"]);

        // A collective of the array member family reports its axes through the projected variant.
        let permute = ParallelPermuteOperation::new(["x", "y"], 4, vec![(0, 1)]);
        let operation = ArrayIrOperation::<Array>::Array(ArrayOperation::ParallelPermute(permute));
        assert_eq!(operation.axes().as_ref(), &xy);

        // The mixed collectives, which take their result extents as dimension inputs, report their axes directly.
        let operation = ArrayIrOperation::<Array>::ParallelAllGather(ParallelAllGatherOperation::new(
            ["x", "y"],
            4,
            0,
            CollectiveOptions::default(),
            ParallelAllGatherOutputVariance::Varying,
        ));
        assert_eq!(operation.axes().as_ref(), &xy);
        let operation = ArrayIrOperation::<Array>::ParallelSumScatter(ParallelSumScatterOperation::new(
            ["x", "y"],
            4,
            0,
            CollectiveOptions::default(),
        ));
        assert_eq!(operation.axes().as_ref(), &xy);
        let operation = ArrayIrOperation::<Array>::ParallelAllToAll(ParallelAllToAllOperation::new(
            ["x", "y"],
            4,
            0,
            1,
            CollectiveOptions::default(),
        ));
        assert_eq!(operation.axes().as_ref(), &xy);
        let operation =
            ArrayIrOperation::<Array>::ParallelRaggedAllToAll(ParallelRaggedAllToAllOperation::new("x".to_string(), 4));
        assert_eq!(operation.axes().as_ref(), &x);

        // Neither an array member that is not a collective nor an operation of the array IR family itself is one, so
        // both communicate along no axis.
        let operation = ArrayIrOperation::<Array>::Array(ArrayOperation::Add(AddOperation::new()));
        assert_eq!(operation.axes().as_ref(), &CollectiveAxes::default());
        let operation = ArrayIrOperation::<Array>::from(AssertOperation::<ArrayIrType>::new("unused"));
        assert_eq!(operation.axes().as_ref(), &CollectiveAxes::default());
    }

    #[test]
    fn test_array_ir_operation_rename_type_identities() {
        let bounds = DimensionBounds::positive(Some(9)).unwrap();
        let source = DimensionVariable::new("source", bounds);
        let target = DimensionVariable::new("target", bounds);
        let mut renaming = TypeIdentityRenaming::new();
        renaming.insert(source.clone(), target.clone()).unwrap();

        // Identity-bearing payloads of a mixed constructor are renamed in the enclosing family.
        let zero = ArrayIrOperation::<Array>::from(ArrayOperation::Zero(ZeroOperation::new(ArrayType::new(
            DataType::F32,
            Shape::new(vec![Dimension::Dynamic(source.clone())]),
        ))));
        let ArrayIrOperation::Zero(zero) = zero.rename_type_identities(&renaming).unwrap() else {
            panic!("expected a renamed mixed zero operation");
        };
        assert_eq!(zero.r#type().shape().dimensions(), &[Dimension::Dynamic(target.clone())]);

        // Projected dimension payloads use the same renaming while preserving unrelated identities.
        let right = DimensionType::new("right", bounds);
        let addition = ArrayIrOperation::<Array>::from(DimensionOperation::Add(
            DimensionAddOperation::new(&DimensionType::from(source), &right).unwrap(),
        ));
        let ArrayIrOperation::Dimension(DimensionOperation::Add(addition)) =
            addition.rename_type_identities(&renaming).unwrap()
        else {
            panic!("expected a renamed dimension addition operation");
        };
        assert_eq!(addition.left_type().variable(), Some(&target));
        assert_eq!(addition.right_type(), &right);
    }

    #[test]
    fn test_array_ir_operation_type_identity_import_shared_extents() {
        let program = array_ir_shared_extent_program();
        let target_type = DimensionType::new("target", DimensionBounds::new(1, Some(5)).unwrap());
        let target_array_type = ArrayType::new(DataType::F64, Shape::new(vec![target_type.dimension().clone()]));
        let instantiated = program
            .with_instantiated_type_identities(&[target_array_type.clone().into(), target_type.clone().into()])
            .unwrap()
            .into_owned();
        assert_eq!(instantiated.input_types(), vec![target_array_type.clone().into(), target_type.clone().into()]);
        let expected_rendering = indoc! {r#"
            lambda %0:f64[target], %1:dimension<target ∈ [1, 5)> .
            let %2:dimension<1> = const 1
                %3:dimension<extent * 1 ∈ [1, 5)> = dimension_mul %1 %2
                %4:dimension<2> = dimension_add %2 %2
                %5:f64[1, extent * 1] = reshape %0 %2 %3
                %6:f64[2, extent * 1] = broadcast [output_axes=[0, 1]] %5 %4 %3
            in (%6)
        "#}
        .trim_end();
        assert_eq!(instantiated.to_string(), expected_rendering);

        // Import preserves the renamed boundary and the one arithmetic result shared by both shape consumers.
        let mut builder = ProgramBuilder::<TestValue, TestOperation>::new();
        let input = builder.add_input(target_array_type.into());
        let extent = builder.add_input(target_type.clone().into());
        let outputs = builder.splice_program(&instantiated, &[input, extent]).unwrap();
        let imported = builder
            .build::<Vec<TestValue>, Vec<TestValue>>(outputs, vec![Placeholder; 2], vec![Placeholder])
            .unwrap();
        assert_eq!(imported.to_string(), expected_rendering);
        assert_eq!(imported.input_types(), instantiated.input_types());

        // Import freshens the internal identity. The final array must refer to that new definition, whose printed
        // name alone cannot distinguish it from the source program's dimension.
        let shared_extent_id = imported.instructions()[0].outputs()[0];
        let shared_extent_type = imported.atoms()[shared_extent_id.index()].r#type();
        let expected_type = ArrayType::new(
            DataType::F64,
            Shape::new(vec![Dimension::Static(2), shared_extent_type.as_dimension_type().unwrap().dimension().clone()]),
        );
        assert_eq!(imported.output_types(), vec![expected_type.into()]);
        assert_ne!(imported.output_types(), instantiated.output_types());
        assert_eq!(
            imported.interpret(vec![
                ArrayIrValue::Array(Array::vector(vec![1.0f64, 2.0, 3.0]).unwrap()),
                ArrayIrValue::Dimension(DimensionValue::new(target_type, 3).unwrap()),
            ]),
            Ok(vec![ArrayIrValue::Array(Array::matrix(2, 3, vec![1.0f64, 2.0, 3.0, 1.0, 2.0, 3.0]).unwrap(),)]),
        );
    }

    #[test]
    fn test_array_ir_operation_interpretation() {
        let context = EagerContext::<TestValue, TestOperation>::new();

        // Representative projected array, projected dimension, and direct mixed boundaries all bind in one context.
        assert_eq!(
            context.bind(
                ArrayOperation::Add(AddOperation::new()),
                Vec::new(),
                &[
                    ArrayIrValue::Array(Array::vector(vec![1f32, 2.0]).unwrap()),
                    ArrayIrValue::Array(Array::vector(vec![3f32, 4.0]).unwrap()),
                ],
            ),
            Ok(vec![ArrayIrValue::Array(Array::vector(vec![4f32, 6.0]).unwrap())]),
        );
        let bounds = DimensionBounds::positive(Some(9)).unwrap();
        let left = DimensionType::new("left", bounds);
        let right = DimensionType::new("right", bounds);
        let output = context
            .bind(
                DimensionOperation::Add(DimensionAddOperation::new(&left, &right).unwrap()),
                Vec::new(),
                &[
                    ArrayIrValue::Dimension(DimensionValue::new(left, 3).unwrap()),
                    ArrayIrValue::Dimension(DimensionValue::new(right, 4).unwrap()),
                ],
            )
            .unwrap();
        let [ArrayIrValue::Dimension(output)] = output.as_slice() else {
            panic!("expected one dimension result");
        };
        assert_eq!(output.extent(), 7);
        assert_eq!(
            context.bind(
                DynamicReshapeOperation::new(),
                Vec::new(),
                &[
                    ArrayIrValue::Array(Array::vector(vec![1f32, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap()),
                    ArrayIrValue::Dimension(DimensionValue::constant(2).unwrap()),
                    ArrayIrValue::Dimension(DimensionValue::constant(3).unwrap()),
                ],
            ),
            Ok(vec![ArrayIrValue::Array(Array::matrix(2, 3, vec![1f32, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap())]),
        );
    }

    #[test]
    fn test_array_ir_operation_interpretation_shared_extents() {
        let program = array_ir_shared_extent_program();
        let extent_type = program.input_types()[1].as_dimension_type().unwrap().clone();
        assert_eq!(
            program.interpret(vec![
                ArrayIrValue::Array(Array::vector(vec![1.0f64, 2.0, 3.0]).unwrap()),
                ArrayIrValue::Dimension(DimensionValue::new(extent_type, 3).unwrap()),
            ]),
            Ok(vec![ArrayIrValue::Array(Array::matrix(2, 3, vec![1.0f64, 2.0, 3.0, 1.0, 2.0, 3.0]).unwrap(),)]),
        );
    }

    #[test]
    fn test_array_ir_operation_staging_member_projections() {
        let bounds = DimensionBounds::positive(Some(9)).unwrap();
        let left_type = DimensionType::new("left", bounds);
        let right_type = DimensionType::new("right", bounds);
        let addition = DimensionAddOperation::new(&left_type, &right_type).unwrap();
        let (_, program) = TracingContext::<TestValue, TestOperation>::trace(
            |(array, left, right): (
                Tracer<TracingContext<TestValue, TestOperation>>,
                Tracer<TracingContext<TestValue, TestOperation>>,
                Tracer<TracingContext<TestValue, TestOperation>>,
            )| {
                let array = ValueProjection::<ArrayType>::into_projected(array)?;
                let array_sum =
                    array.domain().bind(AddOperation::new(), Vec::new(), &[array.clone(), array])?.remove(0);
                let left = ValueProjection::<DimensionType>::into_projected(left)?;
                let right = ValueProjection::<DimensionType>::into_projected(right)?;
                let dimension_sum = left.domain().bind(addition, Vec::new(), &[left.clone(), right])?.remove(0);
                Ok((array_sum.into_value(), dimension_sum.into_value()))
            },
            (
                ArrayIrType::Array(ArrayType::scalar(DataType::F32)),
                ArrayIrType::Dimension(left_type),
                ArrayIrType::Dimension(right_type),
            ),
        )
        .unwrap();
        assert_eq!(
            program.to_string(),
            indoc! {"
                lambda %0:f32[], %1:dimension<left ∈ [1, 9)>, %2:dimension<right ∈ [1, 9)> .
                let %3:f32[] = add %0 %0
                    %4:dimension<left + right ∈ [2, 17)> = dimension_add %1 %2
                in (%3, %4)
            "}
            .trim_end(),
        );
    }

    #[test]
    fn test_array_ir_operation_staging_dimension_projection() {
        let rows = DimensionType::new("rows", DimensionBounds::new(5, Some(9)).unwrap());
        let columns = DimensionType::new("columns", DimensionBounds::new(1, Some(5)).unwrap());
        let (_, program) = EagerContext::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::trace(
            |(rows, columns)| {
                let rows = ValueProjection::<DimensionType>::into_projected(rows)?;
                let columns = ValueProjection::<DimensionType>::into_projected(columns)?;
                let padded = Add::add(&Mul::mul(&rows, &columns)?, &columns)?;
                let trimmed = padded.saturating_sub(&rows)?;
                Ok((
                    Div::div(&trimmed, &columns)?.into_value(),
                    Rem::rem(&trimmed, &columns)?.into_value(),
                    rows.dimension_pow(&columns)?.into_value(),
                    Sub::sub(&rows.dimension_maximum(&columns)?, &rows.dimension_minimum(&columns)?)?.into_value(),
                ))
            },
            (ArrayIrType::Dimension(rows), ArrayIrType::Dimension(columns)),
        )
        .unwrap();
        let expected = indoc! {"
            lambda %0:dimension<rows ∈ [5, 9)>, %1:dimension<columns ∈ [1, 5)> .
            let %2:dimension<rows * columns ∈ [5, 33)> = dimension_mul %0 %1
                %3:dimension<rows * columns + columns ∈ [6, 37)> = dimension_add %2 %1
                %4:dimension<max(0, rows * columns + columns - rows) ∈ [0, 32)> = saturating_sub %3 %0
                %5:dimension<max(0, rows * columns + columns - rows) / columns ∈ [0, 32)> = dimension_div %4 %1
                %6:dimension<max(0, rows * columns + columns - rows) % columns ∈ [0, 4)> = dimension_rem %4 %1
                %7:dimension<rows ^ columns ∈ [5, 4097)> = dimension_pow %0 %1
                %8:dimension<rows - columns ∈ [1, 8)> = dimension_sub %0 %1
            in (%5, %6, %7, %8)
        "};
        assert_eq!(program.to_string(), expected.trim_end());
    }

    #[test]
    fn test_array_ir_operation_staging_extent_dependencies() {
        // One representative mixed program: a dynamically shaped input is read with `dimension_size`, the extent is
        // combined with ordinary dimension arithmetic, and the derived extent is then consumed by two shape-carrying
        // operations as an explicit input.
        let rows = DimensionVariable::new("rows", DimensionBounds::new(1, Some(5)).unwrap());
        let input_type = ArrayType::new(DataType::F32, Shape::new(vec![Dimension::Dynamic(rows.clone())]));
        let size_operation = DimensionSizeOperation::new(&input_type, 0).unwrap();
        let size_type = size_operation.output_type().clone();
        let sum_operation = DimensionAddOperation::new(&size_type, &size_type).unwrap();
        let sum_type = sum_operation.infer_output_types(&[size_type.clone(), size_type], &[]).unwrap().remove(0);
        let one_value = DimensionValue::constant(1).unwrap();
        let concatenate_operation = ConcatenateOperation::<ArrayIrType>::new(
            0,
            &[input_type.clone().into(), input_type.clone().into(), sum_type.into()],
        )
        .unwrap();

        let mut builder = ProgramBuilder::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
        let input = builder.add_input(input_type.into());
        let one = builder.add_constant(ArrayIrValue::Dimension(one_value));
        let size = builder.add_instruction(size_operation, Vec::new(), vec![input], None).unwrap()[0];
        let sum = builder
            .add_instruction(DimensionOperation::Add(sum_operation), Vec::new(), vec![size, size], None)
            .unwrap()[0];
        let concatenated =
            builder.add_instruction(concatenate_operation, Vec::new(), vec![input, input, sum], None).unwrap()[0];
        let reshaped = builder
            .add_instruction(DynamicReshapeOperation::new(), Vec::new(), vec![concatenated, sum, one], None)
            .unwrap()[0];
        let program = builder
            .build::<ArrayIrValue<Array>, ArrayIrValue<Array>>(vec![reshaped], Placeholder, Placeholder)
            .unwrap();

        // Every derived extent is visible in the rendered program: one `dimension_size` read plus explicit input
        // edges into the shape-carrying operations. No shape is recovered from ambient or type-level metadata.
        assert_eq!(
            program.to_string(),
            indoc! {"
                lambda %0:f32[rows] .
                let %1:dimension<1> = const 1
                    %2:dimension<rows ∈ [1, 5)> = dimension_size [axis=0] %0
                    %3:dimension<rows + rows ∈ [2, 9)> = dimension_add %2 %2
                    %4:f32[rows + rows] = concatenate [axis=0, requires_runtime_assertion=true] %0 %0 %3
                    %5:f32[rows + rows, 1] = reshape %4 %3 %1
                in (%5)"},
        );

        // Drift gate: an instruction output may only *reference* a dimension identity that one of its own inputs
        // carries. A rule that recovered extents from stored metadata instead of an input edge would produce an output
        // type naming an identity that reaches the instruction through no rendered edge.
        let atoms = program.atoms();
        for instruction in program.instructions() {
            let mut input_identities = Vec::new();
            for input in instruction.inputs() {
                let r#type = atoms[input.index()].r#type();
                input_identities.extend(r#type.identities().map(|(_, identity)| identity.clone()));
            }
            for output in instruction.outputs() {
                let r#type = atoms[output.index()].r#type();
                for (position, identity) in r#type.identities() {
                    assert!(
                        position != TypeIdentityPosition::Reference || input_identities.contains(identity),
                        "instruction `{}` output type {} references identity {identity} that no input carries",
                        instruction.operation().name(),
                        r#type.as_ref(),
                    );
                }
            }
        }
    }

    #[test]
    fn test_array_ir_operation_staging_shared_extents() {
        let program = array_ir_shared_extent_program();
        // Both shape operations consume the same arithmetic output, rather than independently derived extents.
        assert_eq!(
            program.to_string(),
            indoc! {r#"
                lambda %0:f64[extent], %1:dimension<extent ∈ [1, 5)> .
                let %2:dimension<1> = const 1
                    %3:dimension<extent * 1 ∈ [1, 5)> = dimension_mul %1 %2
                    %4:dimension<2> = dimension_add %2 %2
                    %5:f64[1, extent * 1] = reshape %0 %2 %3
                    %6:f64[2, extent * 1] = broadcast [output_axes=[0, 1]] %5 %4 %3
                in (%6)
            "#}
            .trim_end(),
        );
    }

    #[test]
    fn test_array_ir_operation_staging_dimension_member_folding() {
        let value_type = DimensionType::new("value", DimensionBounds::new(2, Some(9)).unwrap());
        let one_type = DimensionValue::constant(1).unwrap().r#type().into_owned();
        let operation = DimensionMulOperation::new(&value_type, &one_type).unwrap();
        let (_, program) = TracingContext::<TestValue, TestOperation>::trace(
            |(value, one)| Ok(value.context().bind(operation, Vec::new(), &[value.clone(), one])?.remove(0)),
            (ArrayIrType::Dimension(value_type), ArrayIrType::Dimension(one_type)),
        )
        .unwrap();
        assert_eq!(
            program.to_string(),
            indoc! {"
                lambda %0:dimension<value ∈ [2, 9)>, %1:dimension<1> .
                in (%0)
            "}
            .trim_end(),
        );
    }

    #[test]
    fn test_array_ir_operation_partial_evaluation_shared_extents() {
        let program = array_ir_shared_extent_program();
        let input_types = program.input_types();
        let extent_type = input_types[1].as_dimension_type().unwrap().clone();
        let input = ArrayIrValue::Array(Array::vector(vec![1.0f64, 2.0, 3.0]).unwrap());
        let extent = ArrayIrValue::Dimension(DimensionValue::new(extent_type, 3).unwrap());
        let expected = ArrayIrValue::Array(Array::matrix(2, 3, vec![1.0f64, 2.0, 3.0, 1.0, 2.0, 3.0]).unwrap());

        // Unknown extents retain their boundary identity, and folding substitutes it into both shape consumers.
        let unknown = program
            .partially_evaluate(&[
                PartialValue::Unknown(input_types[0].clone()),
                PartialValue::Unknown(input_types[1].clone()),
            ])
            .unwrap();
        assert_eq!(
            unknown.program().to_string(),
            indoc! {r#"
                lambda %0:f64[extent], %1:dimension<extent ∈ [1, 5)> .
                let %2:dimension<1> = const 1
                    %3:f64[1, extent] = reshape %0 %2 %1
                    %4:dimension<2> = const 2
                    %5:f64[2, extent] = broadcast [output_axes=[0, 1]] %3 %4 %1
                in (%5)
            "#}
            .trim_end(),
        );
        assert_eq!(
            unknown.interpret(&EagerContext::<TestValue, TestOperation>::new(), &[input.clone(), extent.clone()],),
            Ok(vec![expected.clone()]),
        );

        // A known extent narrows the array through an entry guard before either shape operation reads its data.
        let known = program
            .partially_evaluate(&[PartialValue::Unknown(input_types[0].clone()), PartialValue::Known(extent)])
            .unwrap();
        assert_eq!(
            known.program().to_string(),
            indoc! {r#"
                lambda %0:f64[extent], %1:dimension<3> .
                let %2:f64[3], %3:dimension<3> = guard [
                    boundary="partial evaluation",
                    declared_types=[f64[extent], dimension<extent ∈ [1, 5)>],
                ] %0 %1
                    %4:dimension<1> = const 1
                    %5:f64[1, 3] = reshape %2 %4 %1
                    %6:dimension<2> = const 2
                    %7:f64[2, 3] = broadcast [output_axes=[0, 1]] %5 %6 %1
                in (%7)
            "#}
            .trim_end(),
        );
        assert_eq!(
            known.interpret(&EagerContext::<TestValue, TestOperation>::new(), std::slice::from_ref(&input)),
            Ok(vec![expected]),
        );
    }

    #[test]
    fn test_array_ir_operation_batching_shared_extents() {
        let program = array_ir_shared_extent_program();
        let extent_type = program.input_types()[1].as_dimension_type().unwrap().clone();
        let trace = TracingContext::<TestValue, TestOperation>::new();
        let packed = trace.input(
            ArrayType::new(DataType::F64, Shape::new(vec![Dimension::Static(2), extent_type.dimension().clone()]))
                .into(),
        );
        let extent = trace.input(extent_type.clone().into());
        let batch_extent = trace.constant(ArrayIrValue::Dimension(DimensionValue::constant(2).unwrap()));
        let context = BatchingContext::<_, ArrayIrBatchingPolicy>::new(trace.clone(), batch_extent);

        // Only array data gain a leading physical batch axis; the shared shape value remains replicated.
        let output = program
            .interpret_in_context(
                &context,
                vec![
                    BatchingTracer::new(context.clone(), ArrayIrBatch::new(packed, BatchAxis::new(0)).unwrap()),
                    BatchingTracer::new(context.clone(), ArrayIrBatch::replicated(extent)),
                ],
            )
            .unwrap()
            .remove(0);
        assert_eq!(output.batch().batch_axis(), BatchAxis::new(0));
        let batched = trace
            .builder()
            .borrow()
            .clone()
            .build::<Vec<TestValue>, Vec<TestValue>>(
                vec![output.into_batch().into_value().atom_id().unwrap()],
                vec![Placeholder; 2],
                vec![Placeholder],
            )
            .unwrap();
        assert_eq!(
            batched.to_string(),
            indoc! {r#"
                lambda %0:f64[2, extent], %1:dimension<extent ∈ [1, 5)> .
                let %2:dimension<2> = const 2
                    %3:dimension<1> = const 1
                    %4:dimension<2> = dimension_add %3 %3
                    %5:f64[2, 1, extent] = reshape [requires_runtime_assertion=false] %0 %2 %3 %1
                    %6:f64[2, 2, extent] = broadcast [output_axes=[0, 1, 2]] %5 %2 %4 %1
                in (%6)
            "#}
            .trim_end(),
        );
        assert_eq!(
            batched.interpret(vec![
                ArrayIrValue::Array(Array::matrix(2, 3, vec![1.0f64, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap()),
                ArrayIrValue::Dimension(DimensionValue::new(extent_type, 3).unwrap()),
            ]),
            Ok(vec![ArrayIrValue::Array(
                Array::from_elements(
                    ArrayType::new_static(DataType::F64, [2, 2, 3]),
                    &[1.0f64, 2.0, 3.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 4.0, 5.0, 6.0],
                )
                .unwrap(),
            )]),
        );
    }

    #[test]
    fn test_array_ir_operation_batching_composite_jvp() {
        // The array IR carrier batches both regions structurally and threads the first-class mapped extent into
        // them as one additional leading non-differentiated input of the batched call.
        let (program, batch_axis) = batched_array_ir_payload(
            ArrayOperation::Composite(CompositeOperation::from_rule_regions(CompositeJvpRule::Explicit, false)),
            array_ir_custom_jvp_regions(),
        );
        assert_eq!(batch_axis, BatchAxis::new(0));
        assert_eq!(
            program,
            indoc! {"
                lambda %0:dimension<batch ∈ [1, 9)>, %1:f64[batch] .
                let %2:f64[batch] = composite [non_differentiated_count=1] %0 %1 [
                    primal={
                        lambda %0:dimension<batch ∈ [1, 9)>, %1:f64[batch] .
                        let %2:f64[] = const 2.0
                            %3:f64[batch] = broadcast [output_axes=[]] %2 %0
                            %4:f64[batch] = mul %1 %3
                        in (%4)
                    },
                    jvp={
                        lambda %0:dimension<batch ∈ [1, 9)>, %1:f64[batch], %2:f64[batch] .
                        let %3:f64[] = const 2.0
                            %4:f64[] = const 3.0
                            %5:f64[batch] = broadcast [output_axes=[]] %3 %0
                            %6:f64[batch] = mul %1 %5
                            %7:f64[batch] = broadcast [output_axes=[]] %4 %0
                            %8:f64[batch] = mul %2 %7
                        in (%6, %8)
                    },
                ]
                in (%2)
            "}
            .trim_end(),
        );
    }

    #[test]
    fn test_array_ir_operation_batching_composite_vjp() {
        // The backward region receives the threaded extent ahead of its residuals, and its result cotangents align
        // with the differentiated inputs only.
        let (program, batch_axis) = batched_array_ir_payload(
            ArrayOperation::Composite(CompositeOperation::from_rule_regions(CompositeJvpRule::Absent, true)),
            array_ir_custom_vjp_regions(),
        );
        assert_eq!(batch_axis, BatchAxis::new(0));
        assert_eq!(
            program,
            indoc! {"
                lambda %0:dimension<batch ∈ [1, 9)>, %1:f64[batch] .
                let %2:f64[batch] = composite [non_differentiated_count=1] %0 %1 [
                    primal={
                        lambda %0:dimension<batch ∈ [1, 9)>, %1:f64[batch] .
                        let %2:f64[] = const 2.0
                            %3:f64[batch] = broadcast [output_axes=[]] %2 %0
                            %4:f64[batch] = mul %1 %3
                        in (%4)
                    },
                    forward={
                        lambda %0:dimension<batch ∈ [1, 9)>, %1:f64[batch] .
                        let %2:f64[] = const 2.0
                            %3:f64[batch] = broadcast [output_axes=[]] %2 %0
                            %4:f64[batch] = mul %1 %3
                        in (%4, %1)
                    },
                    backward={
                        lambda %0:dimension<batch ∈ [1, 9)>, %1:f64[batch], %2:f64[batch] .
                        let %3:f64[] = const 3.0
                            %4:f64[batch] = broadcast [output_axes=[]] %3 %0
                            %5:f64[batch] = mul %2 %4
                        in (%5)
                    },
                ]
                in (%2)
            "}
            .trim_end(),
        );
    }

    #[test]
    fn test_array_ir_operation_batching_composite() {
        // A call with both a JVP rule and reverse mode rules rebuilds all four regions around the threaded extent,
        // keeping every rule attached in region order.
        let mut regions = array_ir_custom_jvp_regions();
        regions.extend(array_ir_custom_vjp_regions().into_iter().skip(1));
        let (program, batch_axis) = batched_array_ir_payload(
            ArrayOperation::Composite(CompositeOperation::from_rule_regions(CompositeJvpRule::Explicit, true)),
            regions,
        );
        assert_eq!(batch_axis, BatchAxis::new(0));
        assert_eq!(
            program,
            indoc! {"
                lambda %0:dimension<batch ∈ [1, 9)>, %1:f64[batch] .
                let %2:f64[batch] = composite [non_differentiated_count=1] %0 %1 [
                    primal={
                        lambda %0:dimension<batch ∈ [1, 9)>, %1:f64[batch] .
                        let %2:f64[] = const 2.0
                            %3:f64[batch] = broadcast [output_axes=[]] %2 %0
                            %4:f64[batch] = mul %1 %3
                        in (%4)
                    },
                    jvp={
                        lambda %0:dimension<batch ∈ [1, 9)>, %1:f64[batch], %2:f64[batch] .
                        let %3:f64[] = const 2.0
                            %4:f64[] = const 3.0
                            %5:f64[batch] = broadcast [output_axes=[]] %3 %0
                            %6:f64[batch] = mul %1 %5
                            %7:f64[batch] = broadcast [output_axes=[]] %4 %0
                            %8:f64[batch] = mul %2 %7
                        in (%6, %8)
                    },
                    forward={
                        lambda %0:dimension<batch ∈ [1, 9)>, %1:f64[batch] .
                        let %2:f64[] = const 2.0
                            %3:f64[batch] = broadcast [output_axes=[]] %2 %0
                            %4:f64[batch] = mul %1 %3
                        in (%4, %1)
                    },
                    backward={
                        lambda %0:dimension<batch ∈ [1, 9)>, %1:f64[batch], %2:f64[batch] .
                        let %3:f64[] = const 3.0
                            %4:f64[batch] = broadcast [output_axes=[]] %3 %0
                            %5:f64[batch] = mul %2 %4
                        in (%5)
                    },
                ]
                in (%2)
            "}
            .trim_end(),
        );
    }

    #[test]
    fn test_array_ir_operation_batching_rematerialize() {
        // The body is rebuilt around the threaded extent, which becomes a leading body input, keeping the
        // rematerialization boundary intact.
        let (program, batch_axis) = batched_array_ir_payload(
            ArrayOperation::Rematerialize(RematerializeOperation::new(ResidualPolicyReference::new(NothingSavable))),
            vec![array_ir_scalar_program(1, |builder, inputs| vec![array_ir_scaled(builder, inputs[0], 2.0)])],
        );
        assert_eq!(batch_axis, BatchAxis::new(0));
        assert_eq!(
            program,
            indoc! {"
                lambda %0:dimension<batch ∈ [1, 9)>, %1:f64[batch] .
                let %2:f64[batch] = rematerialize %0 %1 [
                    body={
                        lambda %0:dimension<batch ∈ [1, 9)>, %1:f64[batch] .
                        let %2:f64[] = const 2.0
                            %3:f64[batch] = broadcast [output_axes=[]] %2 %0
                            %4:f64[batch] = mul %1 %3
                        in (%4)
                    },
                ]
                in (%2)
            "}
            .trim_end(),
        );
    }

    #[test]
    fn test_array_ir_operation_batching_linear_call() {
        // Both regions use the known scalar residual; batching threads its symbolic extent as another residual.
        let multiply = array_ir_scalar_program(2, |builder, inputs| {
            vec![
                builder
                    .add_instruction(
                        ArrayOperation::Mul(MulOperation::new()),
                        Vec::new(),
                        vec![inputs[0], inputs[1]],
                        None,
                    )
                    .unwrap()[0],
            ]
        });
        let extent_type = DimensionType::new("batch", DimensionBounds::new(1, Some(9)).unwrap());
        let trace = TracingContext::<TestValue, TestOperation>::new();
        let extent = trace.input(extent_type.clone().into());
        let mapped =
            trace.input(ArrayType::new(DataType::F64, Shape::new(vec![extent_type.dimension().clone()])).into());
        let residual = trace.constant(ArrayIrValue::Array(Array::scalar(3.0).unwrap()));
        let context = BatchingContext::<_, ArrayIrBatchingPolicy>::new(trace.clone(), extent);
        let residual =
            BatchingTracer::new(context.clone(), ArrayIrBatch::new(residual, BatchAxis::replicated()).unwrap());
        let mapped = BatchingTracer::new(context.clone(), ArrayIrBatch::new(mapped, BatchAxis::new(0)).unwrap());
        let operation = LinearCallOperation::new(1);
        let output = context
            .bind(ArrayOperation::LinearCall(operation.clone()), vec![multiply.clone(), multiply], &[residual, mapped])
            .unwrap()
            .remove(0);
        assert_eq!(output.batch().batch_axis(), BatchAxis::new(0));
        let program = trace
            .builder()
            .borrow()
            .clone()
            .build::<Vec<TestValue>, Vec<TestValue>>(
                vec![output.batch().value().atom_id().unwrap()],
                vec![Placeholder; 2],
                vec![Placeholder],
            )
            .unwrap();
        assert_eq!(
            program.to_string(),
            indoc! {"
                lambda %0:dimension<batch ∈ [1, 9)>, %1:f64[batch] .
                let %2:f64[] = const 3.0
                    %3:f64[batch] = linear_call [residual_count=2] %0 %2 %1 [
                        forward={
                            lambda %0:dimension<batch ∈ [1, 9)>, %1:f64[], %2:f64[batch] .
                            let %3:f64[batch] = broadcast [output_axes=[]] %1 %0
                                %4:f64[batch] = mul %3 %2
                            in (%4)
                        },
                        transpose={
                            lambda %0:dimension<batch ∈ [1, 9)>, %1:f64[], %2:f64[batch] .
                            let %3:f64[batch] = broadcast [output_axes=[]] %1 %0
                                %4:f64[batch] = mul %3 %2
                            in (%4)
                        },
                    ]
                in (%3)
            "}
            .trim_end(),
        );
        let [instruction] = program.instructions() else {
            panic!("expected one batched linear call");
        };
        let extent = ArrayIrValue::Dimension(DimensionValue::new(extent_type, 2).unwrap());
        let linear = ArrayIrValue::Array(Array::vector(vec![2.0f64, 5.0]).unwrap());
        assert_eq!(
            program.interpret(vec![extent.clone(), linear]),
            Ok(vec![ArrayIrValue::Array(Array::vector(vec![6.0f64, 15.0]).unwrap())]),
        );
        let transpose = program.region_ref(instruction.regions()[1]).unwrap().to_program();
        assert_eq!(
            transpose.interpret(vec![
                extent,
                ArrayIrValue::Array(Array::scalar(3.0).unwrap()),
                ArrayIrValue::Array(Array::vector(vec![1.0f64, 4.0]).unwrap()),
            ]),
            Ok(vec![ArrayIrValue::Array(Array::vector(vec![3.0f64, 12.0]).unwrap())]),
        );
    }

    #[test]
    fn test_array_ir_operation_differentiation_homogeneous() {
        // Family dispatch projects multiplication while preserving the primal and tangent input order.
        let program = array_ir_scalar_program(1, |builder, inputs| vec![array_ir_scaled(builder, inputs[0], 3.0)]);
        let differentiated = program.jvp().unwrap();
        assert_eq!(
            differentiated.to_string(),
            indoc! {"
                lambda %0:f64[], %1:f64[] .
                let %2:f64[] = const 3.0
                    %3:f64[] = mul %0 %2
                    %4:f64[] = mul %2 %1
                in (%3, %4)
            "}
            .trim_end(),
        );
        assert_eq!(
            differentiated.interpret(vec![
                ArrayIrValue::Array(Array::scalar(2.0).unwrap()),
                ArrayIrValue::Array(Array::scalar(4.0).unwrap()),
            ]),
            Ok(vec![
                ArrayIrValue::Array(Array::scalar(6.0).unwrap()),
                ArrayIrValue::Array(Array::scalar(12.0).unwrap())
            ]),
        );
    }

    #[test]
    fn test_array_ir_operation_differentiation_custom_jvp() {
        // The tangent scale of three distinguishes the attached JVP rule from the primal scale of two.
        let program = array_ir_custom_jvp_program();

        let differentiated = program.jvp().unwrap();
        assert_eq!(
            differentiated.to_string(),
            indoc! {"
                lambda %0:f64[], %1:f64[] .
                let %2:f64[] = const 2.0
                    %3:f64[] = const 3.0
                    %4:f64[] = mul %0 %2
                    %5:f64[] = mul %1 %3
                in (%4, %5)
            "}
            .trim_end(),
        );
        assert_eq!(
            differentiated.interpret(vec![
                ArrayIrValue::Array(Array::scalar(5.0).unwrap()),
                ArrayIrValue::Array(Array::scalar(1.0).unwrap()),
            ]),
            Ok(vec![
                ArrayIrValue::Array(Array::scalar(10.0).unwrap()),
                ArrayIrValue::Array(Array::scalar(3.0).unwrap())
            ]),
        );
    }

    #[test]
    fn test_array_ir_operation_differentiation_shared_extents() {
        let program = array_ir_shared_extent_program();
        let extent_type = program.input_types()[1].as_dimension_type().unwrap().clone();

        // The explicit dimensions have structural-zero tangents while both shape operations replay on live data.
        let differentiated = program.jvp().unwrap();
        assert_eq!(
            differentiated.to_string(),
            indoc! {r#"
                lambda %0:f64[extent], %1:dimension<extent ∈ [1, 5)>, %2:f64[extent] .
                let %3:dimension<1> = const 1
                    %4:dimension<2> = dimension_add %3 %3
                    %5:f64[1, extent] = reshape [requires_runtime_assertion=false] %0 %3 %1
                    %6:f64[1, extent] = linear_call [residual_count=2] %3 %1 %2 [
                        forward={
                            lambda %0:dimension<1>, %1:dimension<extent ∈ [1, 5)>, %2:f64[extent] .
                            let %3:f64[1, extent] = reshape [requires_runtime_assertion=false] %2 %0 %1
                            in (%3)
                        },
                        transpose={
                            lambda %0:dimension<1>, %1:dimension<extent ∈ [1, 5)>, %2:f64[1, extent] .
                            let %3:f64[extent] = reshape [requires_runtime_assertion=false] %2 %1
                            in (%3)
                        },
                    ]
                    %7:f64[2, extent] = broadcast [output_axes=[0, 1]] %5 %4 %1
                    %8:f64[2, extent] = linear_call [residual_count=2] %4 %1 %6 [
                        forward={
                            lambda %0:dimension<2>, %1:dimension<extent ∈ [1, 5)>, %2:f64[1, extent] .
                            let %3:f64[2, extent] = broadcast [output_axes=[0, 1]] %2 %0 %1
                            in (%3)
                        },
                        transpose={
                            lambda %0:dimension<2>, %1:dimension<extent ∈ [1, 5)>, %2:f64[2, extent] .
                            let %3:f64[extent] = reduce [kind=sum, axes=[0]] %2
                                %4:dimension<1> = constant [value=1]
                                %5:f64[1, extent] = reshape %3 %4 %1
                            in (%5)
                        },
                    ]
                in (%7, %8)
            "#}
            .trim_end(),
        );
        assert_eq!(
            differentiated.interpret(vec![
                ArrayIrValue::Array(Array::vector(vec![1.0f64, 2.0, 3.0]).unwrap()),
                ArrayIrValue::Dimension(DimensionValue::new(extent_type, 3).unwrap()),
                ArrayIrValue::Array(Array::vector(vec![4.0f64, 5.0, 6.0]).unwrap()),
            ]),
            Ok(vec![
                ArrayIrValue::Array(Array::matrix(2, 3, vec![1.0f64, 2.0, 3.0, 1.0, 2.0, 3.0]).unwrap()),
                ArrayIrValue::Array(Array::matrix(2, 3, vec![4.0f64, 5.0, 6.0, 4.0, 5.0, 6.0]).unwrap()),
            ]),
        );
    }

    #[test]
    fn test_array_ir_operation_linearization_homogeneous() {
        // Reverse mode composes the projected JVP-for-transpose and transposition rules with a known literal factor.
        let program = array_ir_scalar_program(1, |builder, inputs| vec![array_ir_scaled(builder, inputs[0], 3.0)]);
        let linearization = program.linearize().unwrap();
        let pullback = linearization.pullback().unwrap();
        assert_eq!(
            linearization.primal().to_string(),
            indoc! {"
                lambda %0:f64[] .
                let %1:f64[] = const 3.0
                    %2:f64[] = mul %0 %1
                in (%2)
            "}
            .trim_end(),
        );
        assert_eq!(
            linearization.tangent().to_string(),
            indoc! {"
                lambda %0:f64[] .
                let %1:f64[] = const 3.0
                    %2:f64[] = mul %1 %0
                in (%2)
            "}
            .trim_end(),
        );
        assert_eq!(
            pullback.program().to_string(),
            indoc! {"
                lambda %0:f64[] .
                let %1:f64[] = const 3.0
                    %2:f64[] = mul %1 %0
                in (%2)
            "}
            .trim_end(),
        );
        assert_eq!(linearization.residual_count(), 0);
        assert_eq!(
            linearization.primal().interpret(vec![ArrayIrValue::Array(Array::scalar(2.0).unwrap())]),
            Ok(vec![ArrayIrValue::Array(Array::scalar(6.0).unwrap())]),
        );
        assert_eq!(
            linearization.tangent().interpret(vec![ArrayIrValue::Array(Array::scalar(4.0).unwrap())]),
            Ok(vec![ArrayIrValue::Array(Array::scalar(12.0).unwrap())]),
        );
        assert_eq!(
            pullback.program().interpret(vec![ArrayIrValue::Array(Array::scalar(5.0).unwrap())]),
            Ok(vec![ArrayIrValue::Array(Array::scalar(15.0).unwrap())]),
        );
    }

    #[test]
    fn test_array_ir_operation_linearization_custom_jvp() {
        // Linearization keeps the custom derivative in the tangent program and its derived pullback.
        let program = array_ir_custom_jvp_program();
        let linearization = program.linearize().unwrap();
        let pullback = linearization.pullback().unwrap();
        assert_eq!(
            linearization.primal().to_string(),
            indoc! {"
                lambda %0:f64[] .
                let %1:f64[] = const 2.0
                    %2:f64[] = mul %0 %1
                in (%2)
            "}
            .trim_end(),
        );
        assert_eq!(
            linearization.tangent().to_string(),
            indoc! {"
                lambda %0:f64[] .
                let %1:f64[] = const 3.0
                    %2:f64[] = mul %0 %1
                in (%2)
            "}
            .trim_end(),
        );
        assert_eq!(
            pullback.program().to_string(),
            indoc! {"
                lambda %0:f64[] .
                let %1:f64[] = const 3.0
                    %2:f64[] = mul %1 %0
                in (%2)
            "}
            .trim_end(),
        );
        assert_eq!(linearization.residual_count(), 0);
        assert_eq!(
            linearization.primal().interpret(vec![ArrayIrValue::Array(Array::scalar(5.0).unwrap())]),
            Ok(vec![ArrayIrValue::Array(Array::scalar(10.0).unwrap())]),
        );
        assert_eq!(
            linearization.tangent().interpret(vec![ArrayIrValue::Array(Array::scalar(1.0).unwrap())]),
            Ok(vec![ArrayIrValue::Array(Array::scalar(3.0).unwrap())]),
        );
        assert_eq!(
            pullback.program().interpret(vec![ArrayIrValue::Array(Array::scalar(1.0).unwrap())]),
            Ok(vec![ArrayIrValue::Array(Array::scalar(3.0).unwrap())]),
        );
    }

    #[test]
    fn test_array_ir_operation_transposition_homogeneous() {
        // Raw transposition projects the homogeneous multiply with its literal factor held known.
        let program = array_ir_scalar_program(1, |builder, inputs| vec![array_ir_scaled(builder, inputs[0], 3.0)]);
        let transposed = program.transpose_with_respect_to(&[0], &[]).unwrap();
        assert_eq!(
            transposed.to_string(),
            indoc! {"
                lambda %0:f64[] .
                let %1:f64[] = const 3.0
                    %2:f64[] = mul %1 %0
                in (%2)
            "}
            .trim_end(),
        );
        assert_eq!(
            transposed.interpret(vec![ArrayIrValue::Array(Array::scalar(5.0).unwrap())]),
            Ok(vec![ArrayIrValue::Array(Array::scalar(15.0).unwrap())]),
        );
    }

    #[test]
    fn test_array_ir_operation_transposition_custom_jvp_primal() {
        // Raw transposition reaches the primal region before linearization replaces the custom call.
        let program = array_ir_custom_jvp_program();
        let transposed = program.transpose_with_respect_to(&[0], &[]).unwrap();
        assert_eq!(
            transposed.to_string(),
            indoc! {"
                lambda %0:f64[] .
                let %1:f64[] = const 2.0
                    %2:f64[] = mul %1 %0
                in (%2)
            "}
            .trim_end(),
        );
        assert_eq!(
            transposed.interpret(vec![ArrayIrValue::Array(Array::scalar(1.0).unwrap())]),
            Ok(vec![ArrayIrValue::Array(Array::scalar(2.0).unwrap())]),
        );
    }

    #[test]
    fn test_array_ir_operations() {
        fn requires_array_ir_operations<V: ArrayIrOperations>() {}

        requires_array_ir_operations::<ArrayIrValue<Array>>();
        requires_array_ir_operations::<Tracer<TracingContext<TestValue, TestOperation>>>();
        requires_array_ir_operations::<LinearizationTracer<EagerContext<TestValue, TestOperation>>>();

        // The bundle's member profiles make one bound enough to reach ordinary array math through projection, checked
        // dimension arithmetic, and family-native reference capabilities, with no projection bounds restated here.
        fn square_and_element_count<V: ArrayIrOperations>(value: &V) -> Result<(V, V), ProgramError> {
            // The array member carries both the fallible capability and its panicking operator sugar, so the
            // capability is named explicitly here.
            let array = ValueProjection::<ArrayType>::into_projected(value.clone())?;
            let square = ValueProjection::<ArrayType>::from_projected(Mul::mul(&array, &array)?);
            let rows = ValueProjection::<DimensionType>::into_projected(value.dimension_size(0)?)?;
            let columns = ValueProjection::<DimensionType>::into_projected(value.dimension_size(1)?)?;
            let elements = ValueProjection::<DimensionType>::from_projected(rows.mul(&columns)?);
            Ok((square, elements))
        }

        fn reference_round_trip<V: ArrayIrOperations>(value: &V) -> Result<V, ProgramError> {
            value.reference_new()?.freeze()
        }

        let input = ArrayIrValue::Array(Array::matrix(2, 3, vec![1.0f64, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap());
        let (square, elements) = square_and_element_count(&input).unwrap();
        assert_eq!(square, ArrayIrValue::Array(Array::matrix(2, 3, vec![1.0f64, 4.0, 9.0, 16.0, 25.0, 36.0]).unwrap()));
        let ArrayIrValue::Dimension(elements) = elements else {
            panic!("expected a first-class dimension member");
        };
        assert_eq!(elements.extent(), 6);
        assert_eq!(reference_round_trip(&input), Ok(input));
    }

    #[test]
    fn test_array_ir_operation_from_array_operation_constructors() {
        let scalar = ArrayType::scalar(DataType::F32);
        let extent = DimensionVariable::new("extent", DimensionBounds::positive(Some(9)).unwrap());
        let dynamic = ArrayType::new(DataType::F32, Shape::new(vec![Dimension::Dynamic(extent.clone())]));

        // Existing array zero instructions choose the mixed carrier only when their type names runtime identities.
        assert!(matches!(
            ArrayIrOperation::<Array>::from(ArrayOperation::Zero(ZeroOperation::new(scalar.clone()))),
            ArrayIrOperation::Array(ArrayOperation::Zero(operation)) if operation.r#type() == &scalar,
        ));
        assert!(matches!(
            ArrayIrOperation::<Array>::from(ArrayOperation::Zero(ZeroOperation::new(dynamic.clone()))),
            ArrayIrOperation::Zero(operation) if operation.r#type() == &dynamic,
        ));

        // Direct payload conversions apply the same static/dynamic distinction to one and iota.
        assert!(matches!(
            ArrayIrOperation::<Array>::from(OneOperation::new(scalar.clone())),
            ArrayIrOperation::Array(ArrayOperation::One(operation)) if operation.r#type() == &scalar,
        ));
        assert!(matches!(
            ArrayIrOperation::<Array>::from(OneOperation::new(dynamic.clone())),
            ArrayIrOperation::One(operation) if operation.r#type() == &dynamic,
        ));
        let static_iota = ArrayType::new_static(DataType::I32, [3]);
        assert!(matches!(
            ArrayIrOperation::<Array>::from(IotaOperation::new(static_iota.clone(), 0).unwrap()),
            ArrayIrOperation::Array(ArrayOperation::Iota(operation))
                if operation.r#type() == &static_iota && operation.dimension() == 0,
        ));
        let dynamic_iota =
            ArrayType::new(DataType::I32, Shape::new(vec![Dimension::Dynamic(extent), Dimension::Static(2)]));
        assert!(matches!(
            ArrayIrOperation::<Array>::from(IotaOperation::new(dynamic_iota.clone(), 0).unwrap()),
            ArrayIrOperation::Iota(operation)
                if operation.r#type() == &dynamic_iota && operation.dimension() == 0,
        ));
    }

    #[test]
    fn test_array_ir_operation_from_array_operation_homogeneous_inputs() {
        let array_type = ArrayType::new_static(DataType::F32, [2]);
        let scalar_type = ArrayType::scalar(DataType::F32);
        let output_type = ArrayIrType::Array(ArrayType::new_static(DataType::F32, [4]));

        // Existing homogeneous instructions retain their original inputs. The mixed payload constructors require
        // additional extent inputs, so their direct `From` implementations cannot lift these instructions.
        let pad =
            ArrayIrOperation::<Array>::from(ArrayOperation::Pad(PadOperation::new(vec![1], vec![1], vec![0]).unwrap()));
        assert!(matches!(pad, ArrayIrOperation::Array(ArrayOperation::Pad(_))));
        assert_eq!(
            pad.infer_output_types(&[array_type.clone().into(), scalar_type.into()], &[]),
            Ok(vec![output_type.clone()]),
        );
        let concatenate = ArrayIrOperation::<Array>::from(ArrayOperation::Concatenate(
            ConcatenateOperation::<ArrayType>::new(0, 1).unwrap(),
        ));
        assert!(matches!(concatenate, ArrayIrOperation::Array(ArrayOperation::Concatenate(_))));
        assert_eq!(
            concatenate.infer_output_types(&[array_type.clone().into(), array_type.into()], &[]),
            Ok(vec![output_type]),
        );
    }

    #[test]
    fn test_array_ir_operation_from_array_operation_regions() {
        // Member control-flow operations promote to their direct array IR carriers, preserving every semantic and
        // lowering attribute.
        assert!(matches!(
            ArrayIrOperation::<Array>::from(ArrayOperation::Condition(ConditionOperation::new())),
            ArrayIrOperation::Condition(_),
        ));
        let while_operation =
            WhileOperation::new().with_iteration_bound(7).unwrap().with_pipeline_stages(NonZeroUsize::MIN);
        let promoted_while = ArrayIrOperation::<Array>::from(ArrayOperation::While(while_operation));
        assert!(matches!(
            promoted_while,
            ArrayIrOperation::While(operation)
                if operation.iteration_bound() == while_operation.iteration_bound()
                    && operation.pipeline_stages() == while_operation.pipeline_stages(),
        ));
        let scan_operation = ScanOperation::<ArrayType>::new(1, 4).with_reverse(true).with_unroll(2).unwrap();
        let promoted_scan = ArrayIrOperation::<Array>::from(ArrayOperation::Scan(scan_operation));
        let ArrayIrOperation::Scan(promoted_scan) = promoted_scan else {
            panic!("expected a direct array IR scan operation");
        };
        assert_eq!(promoted_scan.carry_count(), 1);
        assert_eq!(promoted_scan.iteration_count(), &Dimension::Static(4));
        assert!(promoted_scan.reverse());
        assert_eq!(promoted_scan.unroll(), 2);

        // Every region-carrying array payload has an array IR carrier, so none of them reaches the region-free
        // projected `Array` variant. Composite calls preserve their rule layout and non-differentiated input split.
        // Rematerialization preserves its policy's identity, optimization barrier, and differentiation state.
        for jvp_rule in [CompositeJvpRule::Absent, CompositeJvpRule::Explicit, CompositeJvpRule::Derived] {
            for has_vjp_rule in [false, true] {
                let operation = CompositeOperation::from_rule_regions(jvp_rule, has_vjp_rule)
                    .with_non_differentiated_count(2)
                    .unwrap();
                assert!(matches!(
                    TestOperation::from(ArrayOperation::Composite(operation)),
                    ArrayIrOperation::Composite(operation)
                        if operation.jvp_rule() == jvp_rule
                            && operation.has_vjp_rule() == has_vjp_rule
                            && operation.non_differentiated_count() == 2,
                ));
            }
        }
        let policy = ResidualPolicyReference::<ArrayType>::new(DotsSavable);
        assert!(matches!(
            TestOperation::from(ArrayOperation::Rematerialize(
                RematerializeOperation::new(policy.clone())
                    .with_optimization_barrier(RematerializationOptimizationBarrier::None)
                    .with_differentiated(true),
            )),
            ArrayIrOperation::Rematerialize(operation)
                if operation.policy().id() == policy.id()
                    && operation.policy().name() == DOTS_SAVABLE_POLICY_NAME
                    && operation.optimization_barrier() == &RematerializationOptimizationBarrier::None
                    && operation.differentiated(),
        ));
        assert!(matches!(
            TestOperation::from(ArrayOperation::LinearCall(LinearCallOperation::new(1))),
            ArrayIrOperation::LinearCall(operation) if operation.residual_count() == 1,
        ));

        // A carrier with an attached backward rule maps its stored tangent types into the array IR type universe and
        // follows its region into the native carrier variant.
        let scalar_type = ArrayType::scalar(DataType::F64);
        let promoted = TestOperation::from(ArrayOperation::CompositeTranspose(
            CompositeTransposeOperation::from_backward_region(1, vec![scalar_type.clone()], vec![scalar_type.clone()]),
        ));
        let ArrayIrOperation::CompositeTranspose(promoted) = promoted else {
            panic!("expected a promoted array IR composite carrier");
        };
        assert_eq!(
            promoted,
            CompositeTransposeOperation::from_backward_region(
                1,
                vec![ArrayIrType::Array(scalar_type.clone())],
                vec![ArrayIrType::Array(scalar_type)],
            ),
        );
    }

    #[test]
    fn test_array_ir_operation_from_reference_operations() {
        assert!(matches!(
            ArrayIrOperation::<Array>::from(ReferenceNewOperation::<ArrayType, ArrayIrType>::new()),
            ArrayIrOperation::ReferenceNew(_),
        ));
        assert!(matches!(
            ArrayIrOperation::<Array>::from(
                ReferenceReadOperation::<ArrayType, ArrayIrType, ArrayReferenceTransform>::new(),
            ),
            ArrayIrOperation::ReferenceRead(_),
        ));
        assert!(matches!(
            ArrayIrOperation::<Array>::from(
                ReferenceWriteOperation::<ArrayType, ArrayIrType, ArrayReferenceTransform>::new()
            ),
            ArrayIrOperation::ReferenceWrite(_),
        ));
        assert!(matches!(
            ArrayIrOperation::<Array>::from(
                ReferenceSwapOperation::<ArrayType, ArrayIrType, ArrayReferenceTransform>::new(),
            ),
            ArrayIrOperation::ReferenceSwap(_),
        ));
        assert!(matches!(
            ArrayIrOperation::<Array>::from(ReferenceAddUpdateOperation::<
                ArrayType,
                ArrayIrType,
                ArrayReferenceTransform,
            >::new()),
            ArrayIrOperation::ReferenceAddUpdate(_),
        ));
        assert!(matches!(
            ArrayIrOperation::<Array>::from(ReferenceAtomicAddUpdateOperation::<
                ArrayType,
                ArrayIrType,
                ArrayReferenceTransform,
            >::new()),
            ArrayIrOperation::ReferenceAtomicAddUpdate(_),
        ));
        assert!(matches!(
            ArrayIrOperation::<Array>::from(ReferenceFreezeOperation::<ArrayType, ArrayIrType>::new()),
            ArrayIrOperation::ReferenceFreeze(_),
        ));
    }

    #[test]
    fn test_array_ir_operation_encode() {
        let mut encoder = SerializationEncoder::new();

        // Homogeneous array and dimension members wrap `SerializedArrayOperation` and `SerializedDimensionOperation`,
        // preserving distinct array vs mixed control-flow carriers.
        let array_condition = ArrayIrOperation::<Array>::Array(ArrayOperation::Condition(ConditionOperation::new()));
        let mixed_condition = ArrayIrOperation::<Array>::Condition(ConditionOperation::new());
        let array_condition_wire = array_condition.encode(&[], &mut encoder).unwrap();
        let mixed_condition_wire = mixed_condition.encode(&[], &mut encoder).unwrap();
        assert_eq!(serde_json::to_value(&array_condition_wire).unwrap(), serde_json::json!({ "Array": "Condition" }));
        assert_eq!(serde_json::to_value(&mixed_condition_wire).unwrap(), serde_json::json!("Condition"));

        // Every portable variant encodes into a stable JSON record whose tag names the variant, including the mixed
        // cast record whose declared types are array IR member records.
        for (operation, input_types, expected_json) in portable_array_ir_operations() {
            let wire = operation.encode(&input_types, &mut encoder).unwrap();
            assert_eq!(serde_json::to_value(&wire).unwrap(), expected_json);
        }
    }

    #[test]
    fn test_array_ir_operation_decode() {
        let vector_f32 = ArrayType::new_static(DataType::F32, [2]);
        let mut encoder = SerializationEncoder::new();
        let decoder = SerializationDecoder::new(vec![]);

        // Array and mixed control-flow carriers decode to their own variants.
        let array_condition = ArrayIrOperation::<Array>::Array(ArrayOperation::Condition(ConditionOperation::new()));
        let mixed_condition = ArrayIrOperation::<Array>::Condition(ConditionOperation::new());
        let array_condition_wire = array_condition.encode(&[], &mut encoder).unwrap();
        let mixed_condition_wire = mixed_condition.encode(&[], &mut encoder).unwrap();
        assert_eq!(ArrayIrOperation::decode(array_condition_wire, &[], &decoder), Ok(array_condition));
        assert_eq!(ArrayIrOperation::decode(mixed_condition_wire, &[], &decoder), Ok(mixed_condition));

        let bound_while_array = WhileOperation::<ArrayType>::new().with_iteration_bound(Some(4)).unwrap();
        let bound_while_mixed = WhileOperation::<ArrayIrType>::new().with_iteration_bound(Some(4)).unwrap();
        let array_while = ArrayIrOperation::<Array>::Array(ArrayOperation::While(bound_while_array));
        let mixed_while = ArrayIrOperation::<Array>::While(bound_while_mixed);
        let array_while_wire = array_while.encode(&[], &mut encoder).unwrap();
        let mixed_while_wire = mixed_while.encode(&[], &mut encoder).unwrap();
        assert_eq!(ArrayIrOperation::decode(array_while_wire, &[], &decoder), Ok(array_while));
        assert_eq!(ArrayIrOperation::decode(mixed_while_wire, &[], &decoder), Ok(mixed_while));

        // Every portable variant decodes from its stable JSON record, and from its own encoding, to an equal operation.
        for (operation, input_types, json) in portable_array_ir_operations() {
            let wire = serde_json::from_value::<SerializedArrayIrOperation>(json).unwrap();
            assert_eq!(
                ArrayIrOperation::decode(wire, &input_types, &SerializationDecoder::new(vec![])),
                Ok(operation.clone()),
            );
            let wire = operation.encode(&input_types, &mut encoder).unwrap();
            assert_eq!(ArrayIrOperation::decode(wire, &input_types, &SerializationDecoder::new(vec![])), Ok(operation),);
        }

        // Verify a full `SerializedProgram` roundtrip with reference transforms.
        let mut builder = ProgramBuilder::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
        let reference = builder.add_input(ArrayIrType::Reference(ReferenceType::new(vector_f32)));
        let constant = builder.add_constant(ArrayIrValue::Array(Array::scalar(3.0f32).unwrap()));
        let slice_transform = ArrayReferenceTransform::Slice { axes: vec![ArraySliceAxis::new(1, 1, 1)] };
        let index_transform =
            ArrayReferenceTransform::Index { axis: 0, index: ArrayReferenceTransformIndex::Static(0) };
        builder
            .add_instruction(
                ArrayIrOperation::ReferenceWrite(
                    ReferenceWriteOperation::new()
                        .with_transforms(vec![slice_transform.clone(), index_transform.clone()]),
                ),
                vec![],
                vec![reference, constant],
                None,
            )
            .unwrap();
        let read = builder
            .add_instruction(
                ArrayIrOperation::ReferenceRead(ReferenceReadOperation::new()),
                vec![],
                vec![reference],
                None,
            )
            .unwrap()[0];
        let program = builder
            .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(
                vec![read],
                vec![Placeholder],
                vec![Placeholder],
            )
            .unwrap();
        let mut program_encoder = SerializationEncoder::new();
        let wire_program = program.encode(&mut program_encoder).unwrap();
        let program_json = serde_json::to_string(&wire_program).unwrap();
        let reparsed: SerializedProgram<ArrayIrValue<Array>, ArrayIrOperation<Array>> =
            serde_json::from_str(&program_json).unwrap();
        let program_decoder = SerializationDecoder::from_variables(program_encoder.into_variables()).unwrap();
        let decoded_program =
            Program::<ArrayIrValue<Array>, ArrayIrOperation<Array>, _, _>::decode(reparsed, &program_decoder).unwrap();
        assert_eq!(
            decoded_program.entry_region().instructions()[0]
                .operation()
                .reference_access_descriptor(0)
                .unwrap()
                .transforms(),
            &[slice_transform, index_transform],
        );
        let decoded_const = match &decoded_program.entry_region().atoms()[1] {
            Atom::Constant(value) => value,
            _ => panic!("expected constant atom"),
        };
        assert!(decoded_const.literal_eq(&ArrayIrValue::Array(Array::scalar(3.0f32).unwrap())));
    }

    #[test]
    fn test_array_ir_operation_decode_dimension_from_scalar() {
        // Symbolic output dimensions resolve through the shared variable table, and the runtime check requirement
        // roundtrips whether or not the input type proves the check unnecessary.
        let checked_inputs = [ArrayIrType::Array(ArrayType::scalar(DataType::I64))];
        let proven_inputs = [ArrayIrType::Array(ArrayType::scalar(DataType::U8))];
        let variable = DimensionVariable::new("extent", DimensionBounds::new(0, None).unwrap());
        let checked = DimensionFromScalarOperation::new(variable.into());
        let proven = checked.clone().with_input_types(&proven_inputs).unwrap();
        for (operation, requires_runtime_assertion) in [(checked, true), (proven, false)] {
            assert_eq!(operation.requires_runtime_assertion(), requires_runtime_assertion);
            let operation = ArrayIrOperation::<Array>::DimensionFromScalar(operation);
            let mut encoder = SerializationEncoder::new();
            let wire = operation.encode(&proven_inputs, &mut encoder).unwrap();
            assert_eq!(
                wire,
                SerializedArrayIrOperation::DimensionFromScalar {
                    output_type: SerializedDimension::Dynamic(0),
                    requires_runtime_assertion,
                },
            );
            let json = serde_json::to_string(&wire).unwrap();
            let decoder = SerializationDecoder::from_variables(encoder.into_variables()).unwrap();
            let decoded = ArrayIrOperation::<Array>::decode(
                serde_json::from_str::<SerializedArrayIrOperation>(&json).unwrap(),
                &proven_inputs,
                &decoder,
            )
            .unwrap();
            let mut expected = DimensionFromScalarOperation::new(DimensionType::from(decoder.variable(0).unwrap()));
            if !requires_runtime_assertion {
                expected = expected.with_input_types(&proven_inputs).unwrap();
            }
            assert_eq!(decoded, ArrayIrOperation::DimensionFromScalar(expected));

            // A record without the check is rejected by type inference for an input type that does not prove it
            // unnecessary, which is how program decoding rejects a forged record.
            if !requires_runtime_assertion {
                assert_eq!(
                    decoded.infer_output_types(&checked_inputs, &[]),
                    Err(TypeError::invalid(
                        "`dimension_from_scalar` was constructed without a runtime assertion, but input type \
                         `i64[]` requires one",
                    )),
                );
            }
        }

        // Static output dimensions roundtrip without variable table entries, and out-of-bounds variable indices fail.
        let static_operation = ArrayIrOperation::DimensionFromScalar(DimensionFromScalarOperation::new(
            DimensionType::from(Dimension::Static(4)),
        ));
        let static_wire = static_operation.encode(&[], &mut SerializationEncoder::new()).unwrap();
        assert_eq!(
            static_wire,
            SerializedArrayIrOperation::DimensionFromScalar {
                output_type: SerializedDimension::Static(4),
                requires_runtime_assertion: true,
            },
        );
        assert_eq!(
            ArrayIrOperation::decode(static_wire, &[], &SerializationDecoder::new(Vec::new())),
            Ok(static_operation),
        );
        assert_eq!(
            ArrayIrOperation::<Array>::decode(
                SerializedArrayIrOperation::DimensionFromScalar {
                    output_type: SerializedDimension::Dynamic(0),
                    requires_runtime_assertion: true,
                },
                &[],
                &SerializationDecoder::new(Vec::new()),
            ),
            Err(SerializationError::invalid("dimension identity 0 is out of bounds")),
        );
    }

    #[test]
    fn test_array_ir_operation_decode_mixed_runtime_assertions() {
        let pair = ArrayIrType::Array(ArrayType::new_static(DataType::F32, [2]));
        let scalar = ArrayIrType::Array(ArrayType::scalar(DataType::F32));
        let extent_2 = ArrayIrType::Dimension(DimensionType::from(Dimension::Static(2)));
        let extent_3 = ArrayIrType::Dimension(DimensionType::from(Dimension::Static(3)));
        let extent_4 = ArrayIrType::Dimension(DimensionType::from(Dimension::Static(4)));
        let dynamic_var = DimensionVariable::new("n", DimensionBounds::positive(Some(8)).unwrap());
        let dynamic_array = ArrayIrType::Array(ArrayType::new(DataType::F32, Shape::new(vec![dynamic_var.into()])));
        let other_var = DimensionVariable::new("m", DimensionBounds::positive(Some(8)).unwrap());
        let other_extent = ArrayIrType::Dimension(DimensionType::from(other_var));

        let proven_reshape = ArrayIrOperation::<Array>::Reshape(
            DynamicReshapeOperation::new().with_input_types(&[pair.clone(), extent_2.clone()]).unwrap(),
        );
        let conservative_reshape = ArrayIrOperation::<Array>::Reshape(DynamicReshapeOperation::new());
        let proven_pad = ArrayIrOperation::<Array>::Pad(
            PadOperation::new(vec![1], vec![0], vec![0])
                .unwrap()
                .with_input_types(&[pair.clone(), scalar.clone(), extent_3.clone()])
                .unwrap(),
        );
        let conservative_pad = ArrayIrOperation::<Array>::Pad(PadOperation::new(vec![1], vec![0], vec![0]).unwrap());
        let proven_concat = ArrayIrOperation::<Array>::Concatenate(
            ConcatenateOperation::<ArrayIrType>::new(0, &[pair.clone(), pair.clone(), extent_4.clone()]).unwrap(),
        );
        let conservative_concat = ArrayIrOperation::<Array>::Concatenate(ConcatenateOperation::<ArrayIrType>::from(
            ConcatenateOperation::<ArrayType>::new(0, 1).unwrap(),
        ));
        let slice_inputs =
            vec![pair.clone(), ArrayIrType::Dimension(DimensionType::from(Dimension::Static(0))), extent_2.clone()];
        let proven_slice = ArrayIrOperation::<Array>::DynamicSlice(
            DynamicSliceOperation::<ArrayIrType>::from_rank(1).with_input_types(&slice_inputs).unwrap(),
        );
        let conservative_slice =
            ArrayIrOperation::<Array>::DynamicSlice(DynamicSliceOperation::<ArrayIrType>::from_rank(1));

        for (proven, conservative, inputs, expected_proven_json, expected_conservative_json) in [
            (
                proven_reshape.clone(),
                conservative_reshape,
                vec![pair.clone(), extent_2],
                serde_json::json!({ "Reshape": { "requires_runtime_assertion": false, "output_sharding": null } }),
                serde_json::json!({ "Reshape": { "requires_runtime_assertion": true, "output_sharding": null } }),
            ),
            (
                proven_pad.clone(),
                conservative_pad,
                vec![pair.clone(), scalar.clone(), extent_3],
                serde_json::json!({
                    "Pad": {
                        "edge_padding_low": [1],
                        "edge_padding_high": [0],
                        "interior_padding": [0],
                        "requires_runtime_assertion": false,
                    }
                }),
                serde_json::json!({
                    "Pad": {
                        "edge_padding_low": [1],
                        "edge_padding_high": [0],
                        "interior_padding": [0],
                        "requires_runtime_assertion": true,
                    }
                }),
            ),
            (
                proven_concat.clone(),
                conservative_concat,
                vec![pair.clone(), pair, extent_4],
                serde_json::json!({ "Concatenate": { "axis": 0, "requires_runtime_assertion": false } }),
                serde_json::json!({ "Concatenate": { "axis": 0, "requires_runtime_assertion": true } }),
            ),
            (
                proven_slice.clone(),
                conservative_slice,
                slice_inputs,
                serde_json::json!({
                    "DynamicSlice": {
                        "sizes": [],
                        "strides": [1],
                        "bounds": "Checked",
                        "allow_negative_indices": true,
                        "requires_runtime_assertion": false,
                    }
                }),
                serde_json::json!({
                    "DynamicSlice": {
                        "sizes": [],
                        "strides": [1],
                        "bounds": "Checked",
                        "allow_negative_indices": true,
                        "requires_runtime_assertion": true,
                    }
                }),
            ),
        ] {
            let mut encoder = SerializationEncoder::new();
            let proven_wire = proven.encode(&inputs, &mut encoder).unwrap();
            let conservative_wire = conservative.encode(&inputs, &mut encoder).unwrap();
            assert_eq!(serde_json::to_value(&proven_wire).unwrap(), expected_proven_json);
            assert_eq!(serde_json::to_value(&conservative_wire).unwrap(), expected_conservative_json);
            let decoder = SerializationDecoder::new(vec![]);
            assert_eq!(ArrayIrOperation::decode(proven_wire, &inputs, &decoder), Ok(proven));
            assert_eq!(ArrayIrOperation::decode(conservative_wire, &inputs, &decoder), Ok(conservative));
        }

        // Forged records without a runtime assertion decode, and type inference rejects them for inputs that do not
        // prove what the assertion would have checked.
        let decoder = SerializationDecoder::new(vec![]);
        let mut encoder = SerializationEncoder::new();
        for (forged, unproven_inputs, expected_error) in [
            (
                proven_reshape,
                vec![dynamic_array.clone(), other_extent.clone()],
                "`reshape` was constructed without a runtime element-count check but these input types require one",
            ),
            (
                proven_pad,
                vec![dynamic_array.clone(), scalar, other_extent.clone()],
                "`pad` was constructed without a runtime extent check but these input types require one",
            ),
            (
                proven_concat,
                vec![dynamic_array.clone(), dynamic_array.clone(), other_extent.clone()],
                "`concatenate` was constructed for an input signature that proves its result extent, but the provided \
                 input types require a runtime extent check",
            ),
            (
                proven_slice,
                vec![dynamic_array, other_extent.clone(), other_extent],
                "`dynamic_slice` was constructed without a runtime window check but these input types require one",
            ),
        ] {
            let wire = forged.encode(&[], &mut encoder).unwrap();
            let decoded = ArrayIrOperation::decode(wire, &unproven_inputs, &decoder).unwrap();
            assert_eq!(decoded, forged);
            assert_eq!(decoded.infer_output_types(&unproven_inputs, &[]), Err(TypeError::invalid(expected_error)));
        }
    }

    #[test]
    fn test_array_ir_operation_encode_operation_key() {
        let scalar = ArrayType::scalar(DataType::F32);
        let custom_call = CustomCallOperation::new("ffi_kernel", vec![scalar.clone()])
            .with_attribute("alpha", f32::from_bits(0x7fc0_0002))
            .with_input_layouts([Some(Layout::Strided(StridedLayout::new(vec![])))])
            .with_input_output_alias(0, 0)
            .unwrap();
        let array_custom = ArrayIrOperation::<Array>::Array(ArrayOperation::CustomCall(custom_call.clone()));
        let mixed_custom = ArrayIrOperation::<Array>::CustomCall(custom_call);
        let array_custom_json =
            serde_json::to_value(array_custom.encode_operation_key(&[], &mut SemanticKeyEncoder::new()).unwrap())
                .unwrap();
        let mixed_custom_json =
            serde_json::to_value(mixed_custom.encode_operation_key(&[], &mut SemanticKeyEncoder::new()).unwrap())
                .unwrap();
        assert_ne!(array_custom_json, mixed_custom_json);
        let custom_call_json = serde_json::json!({
            "target": "ffi_kernel",
            "attributes": [["alpha", { "F32": 0x7fc0_0002 }]],
            "input_layouts": [{ "Strided": { "strides": [] } }],
            "input_output_aliases": [{ "input_index": 0, "output_index": 0 }],
            "output_types": [{ "data_type": "F32", "shape": [], "layout": null, "memory": "Device", "sharding": null }],
            "effect_class": null,
            "batching": "Rejected",
        });
        assert_eq!(array_custom_json, serde_json::json!({ "Array": { "CustomCall": custom_call_json } }));
        assert_eq!(mixed_custom_json, serde_json::json!({ "CustomCall": custom_call_json }));

        // Mixed payloads with a wire record use it as their key record, while dimension members and guards use
        // their dedicated key records.
        let condition_key = ArrayIrOperation::<Array>::Condition(ConditionOperation::new())
            .encode_operation_key(&[], &mut SemanticKeyEncoder::new())
            .unwrap();
        assert_eq!(serde_json::to_value(&condition_key).unwrap(), serde_json::json!({ "Wire": "Condition" }));

        // The iteration bound changes results. The pipeline stage count only changes scheduling.
        let bounded = WhileOperation::new().with_iteration_bound(4).unwrap();
        let pipelined = ArrayIrOperation::<Array>::While(bounded.with_pipeline_stages(NonZeroUsize::MIN));
        assert_eq!(
            pipelined.encode_operation_key(&[], &mut SemanticKeyEncoder::new()).unwrap(),
            ArrayIrOperationKey::Wire(SerializedArrayIrOperation::While(bounded)),
        );

        let dynamic_slice_key =
            ArrayIrOperation::<Array>::DynamicSlice(DynamicSliceOperation::<ArrayIrType>::from_rank(1))
                .encode_operation_key(&[], &mut SemanticKeyEncoder::new())
                .unwrap();
        assert_eq!(
            serde_json::to_value(&dynamic_slice_key).unwrap(),
            serde_json::json!({
                "Wire": {
                    "DynamicSlice": {
                        "sizes": [],
                        "strides": [1],
                        "bounds": "Checked",
                        "allow_negative_indices": true,
                        "requires_runtime_assertion": true,
                    },
                },
            }),
        );
        let dimension_key =
            ArrayIrOperation::<Array>::Dimension(DimensionOperation::SaturatingSub(SaturatingSubOperation::new()))
                .encode_operation_key(&[], &mut SemanticKeyEncoder::new())
                .unwrap();
        assert_eq!(
            serde_json::to_value(&dimension_key).unwrap(),
            serde_json::json!({ "Dimension": { "Wire": "SaturatingSub" } }),
        );
        let guard_key = ArrayIrOperation::<Array>::Guard(GuardOperation::new(
            "region",
            vec![ArrayIrType::Array(ArrayType::new_static(DataType::F32, [2]))],
        ))
        .encode_operation_key(&[], &mut SemanticKeyEncoder::new())
        .unwrap();
        assert_eq!(
            serde_json::to_value(&guard_key).unwrap(),
            serde_json::json!({
                "Guard": {
                    "boundary": "region",
                    "variables": [],
                    "declared_types": [
                        {
                            "Array": {
                                "data_type": "F32",
                                "shape": [{ "Static": 2 }],
                                "layout": null,
                                "memory": "Device",
                                "sharding": null,
                            },
                        },
                    ],
                    "retained_identities": [],
                },
            }),
        );

        // Attached composites distinguish `Array`, `Composite`, and `LiftedComposite` carriers.
        let array_attached = serde_json::to_value(
            ArrayIrOperation::<Array>::Array(ArrayOperation::Composite(CompositeOperation::from_rule_regions(
                CompositeJvpRule::Explicit,
                true,
            )))
            .encode_operation_key(&[], &mut SemanticKeyEncoder::new())
            .unwrap(),
        )
        .unwrap();
        let mixed_attached = serde_json::to_value(
            ArrayIrOperation::<Array>::Composite(CompositeOperation::from_rule_regions(
                CompositeJvpRule::Explicit,
                true,
            ))
            .encode_operation_key(&[], &mut SemanticKeyEncoder::new())
            .unwrap(),
        )
        .unwrap();
        let lifted_attached = serde_json::to_value(
            ArrayIrOperation::<Array>::LiftedComposite(CompositeOperation::from_rule_regions(
                CompositeJvpRule::Explicit,
                true,
            ))
            .encode_operation_key(&[], &mut SemanticKeyEncoder::new())
            .unwrap(),
        )
        .unwrap();
        assert_ne!(array_attached, mixed_attached);
        assert_ne!(mixed_attached, lifted_attached);
        assert_ne!(array_attached, lifted_attached);
        let attached_json = serde_json::json!({
            "Attached": { "non_differentiated_count": 0, "jvp_rule": "Explicit", "has_vjp_rule": true },
        });
        assert_eq!(array_attached, serde_json::json!({ "Array": { "Composite": attached_json } }));
        assert_eq!(mixed_attached, serde_json::json!({ "Composite": attached_json }));
        assert_eq!(lifted_attached, serde_json::json!({ "LiftedComposite": attached_json }));

        // Named composites encode by key, while unnamed retained rules, `rematerialize`, and `composite_transpose`
        // fail with exact typed errors.
        let named_rules = CustomRuleRegistration::new(
            CustomRuleDefinition::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new("named").with_named_composite(
                NamedComposite::new(
                    CompositeKey::new("ryft.tests.named", 1).with_attribute("flag", true),
                    |types: &[ArrayIrType]| Ok(types.to_vec()),
                    |inputs: &[Tracer<TracingContext<ArrayIrValue<Array>, ArrayIrOperation<Array>>>]| {
                        Ok(inputs.to_vec())
                    },
                ),
            ),
        );
        let named_call = ArrayIrOperation::Composite(CompositeOperation::new(named_rules.reference()));
        let named_key = named_call.encode_operation_key(&[], &mut SemanticKeyEncoder::new()).unwrap();
        assert_eq!(
            serde_json::to_value(&named_key).unwrap(),
            serde_json::json!({
                "Composite": {
                    "Retained": {
                        "key": {
                            "name": "ryft.tests.named",
                            "version": 1,
                            "attributes": [["flag", { "Boolean": true }]],
                        },
                        "scope": {
                            "named_axes": [],
                            "default_mesh": null,
                            "manual_axes": [],
                            "capture_placement": "Preserve",
                        },
                        "non_differentiated_count": 0,
                        "batching": null,
                        "discharged": false,
                        "kept_outputs": null,
                    },
                },
            }),
        );
        let unnamed_rules = CustomRuleRegistration::new(CustomRuleDefinition::<
            ArrayIrValue<Array>,
            ArrayIrOperation<Array>,
        >::new("unnamed"));
        assert!(matches!(
            ArrayIrOperation::Composite(CompositeOperation::new(unnamed_rules.reference()))
                .encode_operation_key(&[], &mut SemanticKeyEncoder::new()),
            Err(SerializationError::Type(TypeError::Invalid { message }))
                if message == "`composite` operations with retained rules have no semantic key encoding, because the identity of their rules is local to the process",
        ));
        let rematerialize = ArrayIrOperation::<Array>::Rematerialize(RematerializeOperation::new(
            ResidualPolicyReference::new(NothingSavable),
        ));
        assert!(matches!(
            rematerialize.encode_operation_key(&[], &mut SemanticKeyEncoder::new()),
            Err(SerializationError::Type(TypeError::Invalid { message }))
                if message == "`rematerialize` operations have no semantic key encoding, because the identity of their residual policies is local to the process",
        ));
        let transpose_carrier = ArrayIrOperation::<Array>::CompositeTranspose(
            CompositeTransposeOperation::from_backward_region(0, vec![scalar.clone().into()], vec![scalar.into()]),
        );
        assert!(matches!(
            transpose_carrier.encode_operation_key(&[], &mut SemanticKeyEncoder::new()),
            Err(SerializationError::Type(TypeError::Invalid { message }))
                if message == "`composite_transpose` operations have no semantic key encoding",
        ));

        // Variables stored only in payloads are keyed by their positions and not by their diagnostic names.
        let bounds = DimensionBounds::positive(Some(8)).unwrap();
        let var_a = DimensionVariable::new("alpha", bounds);
        let var_b = DimensionVariable::new("beta", bounds);
        let scan_a = ArrayIrOperation::<Array>::Scan(ScanOperation::new(0, Dimension::Dynamic(var_a.clone())));
        let scan_b = ArrayIrOperation::<Array>::Scan(ScanOperation::new(0, Dimension::Dynamic(var_b.clone())));
        assert_eq!(
            scan_a.encode_operation_key(&[], &mut SemanticKeyEncoder::new()),
            scan_b.encode_operation_key(&[], &mut SemanticKeyEncoder::new()),
        );
        let rng_a = ArrayIrOperation::<Array>::RngBitGenerator(RngBitGeneratorOperation::new(
            RandomAlgorithm::ThreeFry,
            ArrayType::new(DataType::U32, Shape::new(vec![Dimension::Dynamic(var_a.clone())])),
        ));
        let rng_b = ArrayIrOperation::<Array>::RngBitGenerator(RngBitGeneratorOperation::new(
            RandomAlgorithm::ThreeFry,
            ArrayType::new(DataType::U32, Shape::new(vec![Dimension::Dynamic(var_b.clone())])),
        ));
        assert_eq!(
            rng_a.encode_operation_key(&[], &mut SemanticKeyEncoder::new()),
            rng_b.encode_operation_key(&[], &mut SemanticKeyEncoder::new()),
        );
        let call_a = ArrayIrOperation::<Array>::Call(
            CallOperation::new(0)
                .with_callee_type_signature(&[], &[ArrayIrType::Dimension(DimensionType::from(var_a))])
                .unwrap(),
        );
        let call_b = ArrayIrOperation::<Array>::Call(
            CallOperation::new(0)
                .with_callee_type_signature(&[], &[ArrayIrType::Dimension(DimensionType::from(var_b))])
                .unwrap(),
        );
        assert_eq!(
            call_a.encode_operation_key(&[], &mut SemanticKeyEncoder::new()),
            call_b.encode_operation_key(&[], &mut SemanticKeyEncoder::new()),
        );

        // The diagnostic names of the formal identities of a callee do not affect the key of a call that forwards them.
        let forwarding_call = |formal_name: &str| {
            let formal = DimensionType::new(formal_name, bounds);
            let local = DimensionType::new("local", bounds);
            ArrayIrOperation::<Array>::Call(
                CallOperation::new(0)
                    .with_callee_type_signature(
                        &[ArrayIrType::Dimension(formal.clone())],
                        &[ArrayIrType::Dimension(formal), ArrayIrType::Dimension(local)],
                    )
                    .unwrap(),
            )
        };
        let forwarding_key =
            forwarding_call("alpha").encode_operation_key(&[], &mut SemanticKeyEncoder::new()).unwrap();
        assert_eq!(
            forwarding_call("beta").encode_operation_key(&[], &mut SemanticKeyEncoder::new()),
            Ok(forwarding_key.clone()),
        );
        assert_eq!(
            serde_json::to_value(&forwarding_key).unwrap(),
            serde_json::json!({
                "Call": {
                    "capture_count": 0,
                    "output_types": {
                        "inputs": [{ "Dimension": { "Dynamic": 0 } }],
                        "outputs": [{ "Dimension": { "Dynamic": 0 } }, { "Dimension": { "Dynamic": 1 } }],
                    },
                    "input_shardings": null,
                    "output_shardings": null,
                    "keeps_input_placements": false,
                    "prunes_unused_inputs": false,
                    "derived_input_shardings": null,
                },
            }),
        );

        // `CallOperation` carrying `mesh` or `function_mesh` has neither a wire record nor a semantic key.
        let logical_mesh = LogicalMesh::new(vec![MeshAxis::new("x", 1, MeshAxisType::Explicit).unwrap()]).unwrap();
        let device_mesh = DeviceMesh::new(logical_mesh, vec![Device::new(0, 0)]).unwrap();
        let mesh_call =
            ArrayIrOperation::<Array>::Call(CallOperation::new(0).with_boundary(Some(&device_mesh), vec![], vec![]));
        let fn_mesh_call = ArrayIrOperation::<Array>::Call(CallOperation::new(0).with_function_mesh(&device_mesh));
        for call in [mesh_call, fn_mesh_call] {
            assert_eq!(
                call.encode(&[], &mut SerializationEncoder::new()),
                Err(SerializationError::unsupported("`call`")),
            );
            assert_eq!(
                call.encode_operation_key(&[], &mut SemanticKeyEncoder::new()),
                Err(SerializationError::unsupported("`call`")),
            );
        }
    }
}
