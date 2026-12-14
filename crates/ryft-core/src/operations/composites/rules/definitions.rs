use std::borrow::Cow;
use std::collections::{HashMap, HashSet};
use std::fmt::{Debug, Display};
use std::hash::{Hash, Hasher};
use std::marker::PhantomData;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, Weak};
use std::thread::ThreadId;

use serde::Serialize;

use crate::arrays::{ArrayType, DataType, ShardingDimension};
use crate::axes::NamedAxis;
use crate::batching::{
    BatchAxis, BatchableType, BatchedProgram, BatchingError, BatchingLevel, BatchingPolicy, DiagonalBatchingPolicy,
    ProgramBatchingOutputAxesPolicy, RecursiveBatchingPolicy,
};
use crate::contexts::StagingContext;
use crate::differentiation::{
    CotangentAccumulator, CotangentBatchingPolicy, CotangentDestinationKind, DifferentiableOperation,
    DifferentiableType, DifferentiationError, ResidualZeroProvider, TransposableOperation, TransposedProgramCotangent,
    TranspositionContext,
};
use crate::operations::arithmetic::{Add, AddOperation};
use crate::operations::collectives::{CollectiveOperation, HiddenAxes};
use crate::operations::composites::describe_composite;
use crate::operations::composites::operations::COMPOSITE_OPERATION_NAME;
use crate::operations::composites::rules::specializations::CustomRuleDerivation;
use crate::operations::composites::rules::{
    CustomRuleBatchedOutputs, CustomRuleDerivedDefinitionKey, CustomRuleSpecializationRequest, CustomRuleTracer,
};
use crate::operations::control_flow::scan::{ScanOperation, ScanType};
use crate::operations::references::{ReferenceAddUpdateOperation, ReferenceNewOperation};
use crate::parameters::Parameter;
use crate::partial::{PartialEvaluationContext, PartialValue, PartiallyEvaluatableOperation};
use crate::programs::{
    MaybeZero, Operation, OperationProvider, Program, ProgramError, ReferenceAccessOperation, ReferenceDischargePolicy,
    ReferenceDischargeableOperation, ReferenceDischargeableType, ReferenceMemberType, ReferenceTransform,
    ReferenceType, Type, Typed, Value, f64_bits,
};
use crate::tracing::{TracingContext, TracingScope};

/// Next process-unique identity assigned to a [`CustomRuleDefinition`].
static NEXT_CUSTOM_RULE_DEFINITION_ID: AtomicU64 = AtomicU64::new(0);

/// Value of one semantic attribute of a [`CompositeKey`]. Scalars compose into ordered sequences and explicit optional
/// values, whose structure is part of their identity. Each named composite validates the structure and scalar kinds
/// that its attributes require. Integer values have a fixed range that includes every signed and unsigned 64-bit value.
/// Floating-point values compare and hash by their IEEE bits, so that `0.0` and `-0.0`, or two NaN payloads, are
/// distinct. Their [`Debug`] representation also preserves those bits for semantic-key encoding, while [`Display`]
/// prints their numerical values.
///
/// [`From`] conversions compose through vectors, tuples of up to 12 elements, and optional values. Tuples become
/// sequences in element order, and `()` becomes an empty sequence. For example, an optional dropout rate and seed
/// becomes an optional sequence without requiring an attribute variant dedicated to dropout.
///
/// ```rust
/// # use ryft_core::CompositeAttribute;
/// let dropout = CompositeAttribute::from(Some((0.25f64, u64::MAX)));
/// assert_eq!(dropout.to_string(), "some([0.25, 18446744073709551615])");
/// assert_ne!(CompositeAttribute::from(None::<i64>), CompositeAttribute::from(Some(None::<i64>)));
/// ```
#[derive(Clone, Serialize)]
pub enum CompositeAttribute {
    Boolean(bool),
    Integer(i128),
    Float(#[serde(with = "f64_bits")] f64),
    DataType(DataType),
    Sequence(Vec<Self>),
    Optional(Option<Box<Self>>),
}

impl Debug for CompositeAttribute {
    #[inline]
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Boolean(value) => formatter.debug_tuple("Boolean").field(value).finish(),
            Self::Integer(value) => formatter.debug_tuple("Integer").field(value).finish(),
            Self::Float(value) => formatter.debug_tuple("Float").field(&value.to_bits()).finish(),
            Self::DataType(value) => formatter.debug_tuple("DataType").field(value).finish(),
            Self::Sequence(values) => formatter.debug_tuple("Sequence").field(values).finish(),
            Self::Optional(value) => formatter.debug_tuple("Optional").field(value).finish(),
        }
    }
}

impl Display for CompositeAttribute {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        // Renderings of named composite calls contain this representation and structural deduplication compares those
        // renderings, so it distinguishes every attribute that equality distinguishes, including NaN payloads.
        match self {
            Self::Boolean(value) => write!(formatter, "{value}"),
            Self::Integer(value) => write!(formatter, "{value}"),
            Self::Float(value) if value.is_nan() => write!(formatter, "nan({:#018x})", value.to_bits()),
            Self::Float(value) => write!(formatter, "{value:?}"),
            Self::DataType(value) => write!(formatter, "{value}"),
            Self::Sequence(values) => {
                formatter.write_str("[")?;
                for (index, value) in values.iter().enumerate() {
                    if index > 0 {
                        formatter.write_str(", ")?;
                    }
                    write!(formatter, "{value}")?;
                }
                formatter.write_str("]")
            }
            Self::Optional(None) => formatter.write_str("none"),
            Self::Optional(Some(value)) => write!(formatter, "some({value})"),
        }
    }
}

impl PartialEq for CompositeAttribute {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Boolean(left), Self::Boolean(right)) => left == right,
            (Self::Integer(left), Self::Integer(right)) => left == right,
            (Self::Float(left), Self::Float(right)) => left.to_bits() == right.to_bits(),
            (Self::DataType(left), Self::DataType(right)) => left == right,
            (Self::Sequence(left), Self::Sequence(right)) => left == right,
            (Self::Optional(left), Self::Optional(right)) => left == right,
            _ => false,
        }
    }
}

impl Eq for CompositeAttribute {}

impl Hash for CompositeAttribute {
    #[inline]
    fn hash<H: Hasher>(&self, state: &mut H) {
        std::mem::discriminant(self).hash(state);
        match self {
            Self::Boolean(value) => value.hash(state),
            Self::Integer(value) => value.hash(state),
            Self::Float(value) => value.to_bits().hash(state),
            Self::DataType(value) => value.hash(state),
            Self::Sequence(values) => values.hash(state),
            Self::Optional(value) => value.hash(state),
        }
    }
}

impl From<bool> for CompositeAttribute {
    #[inline]
    fn from(value: bool) -> Self {
        Self::Boolean(value)
    }
}

/// Implements a lossless integer conversion into [`CompositeAttribute`].
macro_rules! impl_composite_attribute_from_integer {
    // This branch converts one integer type whose complete range fits in `i128`.
    ($type:ty) => {
        impl From<$type> for CompositeAttribute {
            #[inline]
            fn from(value: $type) -> Self {
                Self::Integer(value as i128)
            }
        }
    };
}

impl_composite_attribute_from_integer!(i8);
impl_composite_attribute_from_integer!(i16);
impl_composite_attribute_from_integer!(i32);
impl_composite_attribute_from_integer!(i64);
impl_composite_attribute_from_integer!(i128);
impl_composite_attribute_from_integer!(isize);
impl_composite_attribute_from_integer!(u8);
impl_composite_attribute_from_integer!(u16);
impl_composite_attribute_from_integer!(u32);
impl_composite_attribute_from_integer!(u64);
impl_composite_attribute_from_integer!(usize);

impl From<f64> for CompositeAttribute {
    #[inline]
    fn from(value: f64) -> Self {
        Self::Float(value)
    }
}

impl From<DataType> for CompositeAttribute {
    #[inline]
    fn from(value: DataType) -> Self {
        Self::DataType(value)
    }
}

impl<T: Into<CompositeAttribute>> From<Vec<T>> for CompositeAttribute {
    #[inline]
    fn from(values: Vec<T>) -> Self {
        Self::Sequence(values.into_iter().map(Into::into).collect())
    }
}

/// Implements conversion from a tuple into an ordered [`CompositeAttribute::Sequence`].
macro_rules! impl_composite_attribute_from_tuple {
    // This branch converts the empty tuple into an empty sequence.
    () => {
        impl From<()> for CompositeAttribute {
            #[inline]
            fn from(_: ()) -> Self {
                Self::Sequence(Vec::new())
            }
        }
    };

    // This branch converts each element of one non-empty tuple in order.
    ($($type:ident:$index:tt),+ $(,)?) => {
        impl<$($type: Into<CompositeAttribute>),+> From<($($type,)+)> for CompositeAttribute {
            #[inline]
            fn from(values: ($($type,)+)) -> Self {
                Self::Sequence(vec![$(values.$index.into()),+])
            }
        }
    };
}

impl_composite_attribute_from_tuple!();
impl_composite_attribute_from_tuple!(T0:0);
impl_composite_attribute_from_tuple!(T0:0, T1:1);
impl_composite_attribute_from_tuple!(T0:0, T1:1, T2:2);
impl_composite_attribute_from_tuple!(T0:0, T1:1, T2:2, T3:3);
impl_composite_attribute_from_tuple!(T0:0, T1:1, T2:2, T3:3, T4:4);
impl_composite_attribute_from_tuple!(T0:0, T1:1, T2:2, T3:3, T4:4, T5:5);
impl_composite_attribute_from_tuple!(T0:0, T1:1, T2:2, T3:3, T4:4, T5:5, T6:6);
impl_composite_attribute_from_tuple!(T0:0, T1:1, T2:2, T3:3, T4:4, T5:5, T6:6, T7:7);
impl_composite_attribute_from_tuple!(T0:0, T1:1, T2:2, T3:3, T4:4, T5:5, T6:6, T7:7, T8:8);
impl_composite_attribute_from_tuple!(T0:0, T1:1, T2:2, T3:3, T4:4, T5:5, T6:6, T7:7, T8:8, T9:9);
impl_composite_attribute_from_tuple!(T0:0, T1:1, T2:2, T3:3, T4:4, T5:5, T6:6, T7:7, T8:8, T9:9, T10:10);
impl_composite_attribute_from_tuple!(T0:0, T1:1, T2:2, T3:3, T4:4, T5:5, T6:6, T7:7, T8:8, T9:9, T10:10, T11:11);

impl<T: Into<CompositeAttribute>> From<Option<T>> for CompositeAttribute {
    #[inline]
    fn from(value: Option<T>) -> Self {
        Self::Optional(value.map(|value| Box::new(value.into())))
    }
}

/// Semantic identity of a named composite computation, given by a stable name, a version that changes whenever the
/// semantics change, and ordered attributes. Two computations with equal keys at equal typed boundaries compute the
/// same function, so backends may share one lowering between them and recognize the computation by its key (e.g., to
/// replace it with a fused kernel). The typed boundary is not part of the key. The key also stands for the rules of
/// the definitions that it names, which is why the semantic key of a call records it in place of them.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize)]
pub struct CompositeKey {
    /// Stable semantic name (e.g., `ryft.dot_product_attention`).
    name: Cow<'static, str>,

    /// Semantic version, which changes whenever the semantics of the named computation change.
    version: u32,

    /// Semantic attributes in their named order.
    attributes: Vec<(Cow<'static, str>, CompositeAttribute)>,
}

impl CompositeKey {
    /// Creates a new [`CompositeKey`] without any attributes.
    ///
    /// # Parameters
    ///
    ///   - `name`: Stable semantic name of the computation.
    ///   - `version`: Semantic version of the computation.
    #[inline]
    pub fn new<N: Into<Cow<'static, str>>>(name: N, version: u32) -> Self {
        Self { name: name.into(), version, attributes: Vec::new() }
    }

    /// Returns this [`CompositeKey`] with the provided attribute appended. Attributes keep the order in which they are
    /// added, which is part of the identity, so every constructor of a given key must add them in the same order.
    /// Values convert through [`CompositeAttribute`], so scalars, sequences, and optional values can be supplied
    /// directly.
    #[inline]
    pub fn with_attribute<N: Into<Cow<'static, str>>, V: Into<CompositeAttribute>>(
        mut self,
        name: N,
        value: V,
    ) -> Self {
        self.attributes.push((name.into(), value.into()));
        self
    }

    /// Returns the semantic name of this key.
    #[inline]
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Returns the semantic version of this key.
    #[inline]
    pub fn version(&self) -> u32 {
        self.version
    }

    /// Returns the semantic attributes of this key in their named order.
    #[inline]
    pub fn attributes(&self) -> &[(Cow<'static, str>, CompositeAttribute)] {
        &self.attributes
    }
}

impl Display for CompositeKey {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(formatter, "{}.v{}", self.name, self.version)?;
        if !self.attributes.is_empty() {
            write!(formatter, " {{")?;
            for (index, (name, value)) in self.attributes.iter().enumerate() {
                if index > 0 {
                    write!(formatter, ", ")?;
                }
                write!(formatter, "{name} = {value}")?;
            }
            write!(formatter, "}}")?;
        }
        Ok(())
    }
}

/// Retained body `x ↦ y` of a [`NamedComposite`], which receives every input of a call and returns its outputs. The
/// definition traces it lazily, once per input types, when a call with those input types is first staged. Keeping
/// operation bounds on [`Self::apply`] lets a definition retain the body without an `O: Operation` bound, avoiding a
/// cycle with the operation family that contains its calls.
///
/// Note that closures with the corresponding signature implement this trait automatically. Consumers can use
/// [`NamedComposite::body`] to access the retained callback for custom tracing.
pub trait CompositeBody<V, O>: Send + Sync {
    /// Applies this body to the provided inputs in their tracing context. The caller supplies any named-axis bindings
    /// and validates the outputs against [`NamedComposite::output_types`]. Calling this function directly does not
    /// consult or populate the definition's specialization caches.
    ///
    /// # Errors
    ///
    /// Returns the [`ProgramError`] reported by the body.
    fn apply(&self, inputs: &[CustomRuleTracer<V, O>]) -> Result<Vec<CustomRuleTracer<V, O>>, ProgramError>
    where
        V: Value,
        O: Operation<Type = V::Type>,
        TracingContext<V, O>: StagingContext<Type = V::Type, Constant = V, Operation = O>;
}

impl<V: Value, O: Operation<Type = V::Type>, F> CompositeBody<V, O> for F
where
    F: Fn(&[CustomRuleTracer<V, O>]) -> Result<Vec<CustomRuleTracer<V, O>>, ProgramError> + Send + Sync,
    TracingContext<V, O>: StagingContext<Type = V::Type, Constant = V, Operation = O>,
{
    #[inline]
    fn apply(&self, inputs: &[CustomRuleTracer<V, O>]) -> Result<Vec<CustomRuleTracer<V, O>>, ProgramError> {
        self(inputs)
    }
}

/// Named computation that a [`CustomRuleDefinition`] optionally specifies, analogous to a StableHLO `composite`,
/// which consists of a [`CompositeKey`] that gives it semantic identity, an output type rule, and a body (i.e.,
/// its decomposition). Definitions with equal keys in one operation family and with equal scopes are the same
/// computation. Their bodies and rules implement one contract, which is an obligation on whoever constructs them
/// that the key cannot verify. Backends rely on it to replace calls by key and to index the functions that they emit
/// for calls by key (e.g., the XLA backend), so a computation whose body or rules change requires a new key (e.g., a
/// new version). A display label never establishes this identity, and neither does a matching body. Equal keys do not
/// share definitions, though. Whoever constructs a definition registers it and owns its body and specialization caches,
/// so calls share them by reusing that registration (e.g., by holding one [`Composite`](crate::Composite) value across
/// calls).
///
/// Any backend may replace the calls of a named computation with its own implementation of that contract (e.g., a
/// fused kernel), and calls that no backend replaces run or lower their body. A computation that should only ever run
/// a particular implementation encodes that choice in its key (e.g., as an attribute) for the backends that recognize
/// it to enforce.
///
/// The output type rule validates the inputs of calls and determines their outputs, whose types must be functions of
/// the input types (i.e., they cannot define identities, such as data-dependent extents), because every call shares
/// the body. The body is traced once per input types and cached with the definition, and calls attach that cached
/// program as a shared region (refer to [`CompositeOperation`](crate::CompositeOperation)), so a call with cached input
/// types never traces the body again. Input types include their type identities, so calls whose inputs have fresh
/// symbolic extents (e.g., in a new trace) trace the body again for those identities.
#[allow(clippy::type_complexity)]
pub struct NamedComposite<V: Typed + Parameter, O> {
    /// Semantic identity.
    key: CompositeKey,

    /// Output type rule, which validates the input types of a call and returns its output types.
    output_types: Arc<dyn Fn(&[V::Type]) -> Result<Vec<V::Type>, ProgramError> + Send + Sync>,

    /// Body.
    body: Arc<dyn CompositeBody<V, O>>,
}

impl<V: Typed + Parameter, O> NamedComposite<V, O> {
    /// Creates a new [`NamedComposite`] with the provided key, output type rule, and body. The output type rule must
    /// accept exactly the input types for which the body is defined and return the types of the body's outputs, which
    /// are validated whenever the body is traced.
    #[inline]
    pub fn new<T, B>(key: CompositeKey, output_types: T, body: B) -> Self
    where
        V: Value,
        O: Operation<Type = V::Type>,
        T: 'static + Fn(&[V::Type]) -> Result<Vec<V::Type>, ProgramError> + Send + Sync,
        B: 'static + Fn(&[CustomRuleTracer<V, O>]) -> Result<Vec<CustomRuleTracer<V, O>>, ProgramError> + Send + Sync,
        TracingContext<V, O>: StagingContext<Type = V::Type, Constant = V, Operation = O>,
    {
        Self { key, output_types: Arc::new(output_types), body: Arc::new(body) }
    }

    /// Returns the semantic identity (i.e., [`CompositeKey`]) of this [`NamedComposite`].
    #[inline]
    pub fn key(&self) -> &CompositeKey {
        &self.key
    }

    /// Returns the output types of a call with the provided input types.
    ///
    /// # Errors
    ///
    /// Returns the [`ProgramError`] of the output type rule when it rejects the input types.
    #[inline]
    pub fn output_types(&self, input_types: &[V::Type]) -> Result<Vec<V::Type>, ProgramError> {
        (self.output_types)(input_types)
    }

    /// Returns the retained body callback of this [`NamedComposite`] for custom tracing. The [`Arc`] can be cloned
    /// to retain the callback independently. Applying it directly requires the caller to supply any named-axis
    /// bindings and validate its outputs against [`Self::output_types`], and does not use specialization caches.
    #[inline]
    pub fn body(&self) -> &Arc<dyn CompositeBody<V, O>> {
        &self.body
    }
}

impl<V: Typed + Parameter, O> Debug for NamedComposite<V, O> {
    #[inline]
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.debug_struct("NamedComposite").field("key", &self.key).finish_non_exhaustive()
    }
}

// The retained rules are stored behind the following object-safe traits rather than behind `dyn Fn` types because their
// signatures mention tracing contexts, which require `O: Operation`. Keeping that requirement on the functions leaves
// `CustomRuleDefinition` and the operations free of an `O: Operation` bound, which would otherwise form a cycle with
// the payload bounds of any operation family that contains them.

/// Retained custom Jacobian-Vector Product (JVP) rule `(p, x, ẋ) ↦ (y, ẏ)`. It receives every primal input (i.e., the
/// non-differentiated inputs `p` followed by the differentiated inputs `x`) and the tangents of the differentiated
/// inputs only, and returns the primal outputs together with their tangents.
pub trait CustomJvpRule<V, O>: Send + Sync {
    /// Applies this rule to the provided primal inputs and differentiated input tangents.
    fn apply(
        &self,
        primals: &[CustomRuleTracer<V, O>],
        tangents: &[CustomRuleTracer<V, O>],
    ) -> Result<(Vec<CustomRuleTracer<V, O>>, Vec<CustomRuleTracer<V, O>>), ProgramError>
    where
        V: Value,
        O: Operation<Type = V::Type>,
        TracingContext<V, O>: StagingContext<Type = V::Type, Constant = V, Operation = O>;
}

impl<V: Value, O: Operation<Type = V::Type>, F> CustomJvpRule<V, O> for F
where
    F: Fn(
            &[CustomRuleTracer<V, O>],
            &[CustomRuleTracer<V, O>],
        ) -> Result<(Vec<CustomRuleTracer<V, O>>, Vec<CustomRuleTracer<V, O>>), ProgramError>
        + Send
        + Sync,
    TracingContext<V, O>: StagingContext<Type = V::Type, Constant = V, Operation = O>,
{
    #[inline]
    fn apply(
        &self,
        primals: &[CustomRuleTracer<V, O>],
        tangents: &[CustomRuleTracer<V, O>],
    ) -> Result<(Vec<CustomRuleTracer<V, O>>, Vec<CustomRuleTracer<V, O>>), ProgramError> {
        self(primals, tangents)
    }
}

/// Retained custom Jacobian-Vector Product (JVP) rule `(p, x, ẋ) ↦ (y, ẏ)` that receives the structural zeros of its
/// input tangents as [`MaybeZero::Zero`] leaves instead of materialized zeros, so that it can skip the work that they
/// would otherwise require, and that returns its output tangents as [`MaybeZero`]s, so that it can declare an output
/// tangent to be a structural zero without computing it. It is otherwise identical to [`CustomJvpRule`].
pub trait CustomSymbolicZeroJvpRule<V, O>: Send + Sync {
    /// Applies this rule to the provided primal inputs and differentiated input tangents.
    fn apply(
        &self,
        primals: &[CustomRuleTracer<V, O>],
        tangents: &[MaybeZero<CustomRuleTracer<V, O>>],
    ) -> Result<(Vec<CustomRuleTracer<V, O>>, Vec<MaybeZero<CustomRuleTracer<V, O>>>), ProgramError>
    where
        V: Value,
        O: Operation<Type = V::Type>,
        TracingContext<V, O>: StagingContext<Type = V::Type, Constant = V, Operation = O>;
}

impl<V: Value, O: Operation<Type = V::Type>, F> CustomSymbolicZeroJvpRule<V, O> for F
where
    F: Fn(
            &[CustomRuleTracer<V, O>],
            &[MaybeZero<CustomRuleTracer<V, O>>],
        ) -> Result<(Vec<CustomRuleTracer<V, O>>, Vec<MaybeZero<CustomRuleTracer<V, O>>>), ProgramError>
        + Send
        + Sync,
    TracingContext<V, O>: StagingContext<Type = V::Type, Constant = V, Operation = O>,
{
    #[inline]
    fn apply(
        &self,
        primals: &[CustomRuleTracer<V, O>],
        tangents: &[MaybeZero<CustomRuleTracer<V, O>>],
    ) -> Result<(Vec<CustomRuleTracer<V, O>>, Vec<MaybeZero<CustomRuleTracer<V, O>>>), ProgramError> {
        self(primals, tangents)
    }
}

/// Retained custom Vector-Jacobian Product (VJP) forward rule `(p, x) ↦ (y, r)`, which returns the primal outputs
/// together with the residuals that the backward rule consumes.
pub trait CustomVjpForwardRule<V, O>: Send + Sync {
    /// Applies this rule to the provided primal inputs.
    fn apply(
        &self,
        primals: &[CustomRuleTracer<V, O>],
    ) -> Result<(Vec<CustomRuleTracer<V, O>>, Vec<CustomRuleTracer<V, O>>), ProgramError>
    where
        V: Value,
        O: Operation<Type = V::Type>,
        TracingContext<V, O>: StagingContext<Type = V::Type, Constant = V, Operation = O>;
}

impl<V: Value, O: Operation<Type = V::Type>, F> CustomVjpForwardRule<V, O> for F
where
    F: Fn(
            &[CustomRuleTracer<V, O>],
        ) -> Result<(Vec<CustomRuleTracer<V, O>>, Vec<CustomRuleTracer<V, O>>), ProgramError>
        + Send
        + Sync,
    TracingContext<V, O>: StagingContext<Type = V::Type, Constant = V, Operation = O>,
{
    #[inline]
    fn apply(
        &self,
        primals: &[CustomRuleTracer<V, O>],
    ) -> Result<(Vec<CustomRuleTracer<V, O>>, Vec<CustomRuleTracer<V, O>>), ProgramError> {
        self(primals)
    }
}

/// Retained custom Vector-Jacobian Product (VJP) backward rule `(p, r, ȳ) ↦ x̄`. It receives the known leading inputs
/// (i.e., the non-differentiated inputs `p` followed by the residuals `r`) and one materialized cotangent seed per
/// output, and it returns one cotangent per differentiated input. This is the primary reverse mode form: it is a pure
/// function of its inputs, like any other traced program, and transposition adds its results to whatever destination
/// each differentiated input's cotangent has. The explicit tracing context lets structured adapters replay a rule
/// even when its boundary has no leading inputs or seeds.
pub trait CustomVjpBackwardRule<V, O>: Send + Sync {
    /// Applies this rule to the provided leading inputs and output cotangent seeds.
    fn apply(
        &self,
        context: &TracingContext<V, O>,
        leading_inputs: &[CustomRuleTracer<V, O>],
        seeds: &[CustomRuleTracer<V, O>],
    ) -> Result<Vec<CustomRuleTracer<V, O>>, ProgramError>
    where
        V: Value,
        O: Operation<Type = V::Type>,
        TracingContext<V, O>: StagingContext<Type = V::Type, Constant = V, Operation = O>;
}

impl<V: Value, O: Operation<Type = V::Type>, F> CustomVjpBackwardRule<V, O> for F
where
    F: Fn(
            &TracingContext<V, O>,
            &[CustomRuleTracer<V, O>],
            &[CustomRuleTracer<V, O>],
        ) -> Result<Vec<CustomRuleTracer<V, O>>, ProgramError>
        + Send
        + Sync,
    TracingContext<V, O>: StagingContext<Type = V::Type, Constant = V, Operation = O>,
{
    #[inline]
    fn apply(
        &self,
        context: &TracingContext<V, O>,
        leading_inputs: &[CustomRuleTracer<V, O>],
        seeds: &[CustomRuleTracer<V, O>],
    ) -> Result<Vec<CustomRuleTracer<V, O>>, ProgramError> {
        self(context, leading_inputs, seeds)
    }
}

/// Retained custom Vector-Jacobian Product (VJP) backward rule `(p, r, ȳ) ↦ x̄` that receives its structural-zero
/// output cotangent seeds as [`MaybeZero::Zero`] leaves instead of materialized zeros, so that it can skip the work
/// that they would otherwise require, and that returns its input cotangents as [`MaybeZero`]s, so that it can declare
/// an input cotangent to be a structural zero without computing it. It is otherwise identical to
/// [`CustomVjpBackwardRule`].
pub trait CustomSymbolicZeroVjpBackwardRule<V, O>: Send + Sync {
    /// Applies this rule to the provided leading inputs and output cotangent seeds.
    fn apply(
        &self,
        context: &TracingContext<V, O>,
        leading_inputs: &[CustomRuleTracer<V, O>],
        seeds: &[MaybeZero<CustomRuleTracer<V, O>>],
    ) -> Result<Vec<MaybeZero<CustomRuleTracer<V, O>>>, ProgramError>
    where
        V: Value,
        O: Operation<Type = V::Type>,
        TracingContext<V, O>: StagingContext<Type = V::Type, Constant = V, Operation = O>;
}

impl<V: Value, O: Operation<Type = V::Type>, F> CustomSymbolicZeroVjpBackwardRule<V, O> for F
where
    F: Fn(
            &TracingContext<V, O>,
            &[CustomRuleTracer<V, O>],
            &[MaybeZero<CustomRuleTracer<V, O>>],
        ) -> Result<Vec<MaybeZero<CustomRuleTracer<V, O>>>, ProgramError>
        + Send
        + Sync,
    TracingContext<V, O>: StagingContext<Type = V::Type, Constant = V, Operation = O>,
{
    #[inline]
    fn apply(
        &self,
        context: &TracingContext<V, O>,
        leading_inputs: &[CustomRuleTracer<V, O>],
        seeds: &[MaybeZero<CustomRuleTracer<V, O>>],
    ) -> Result<Vec<MaybeZero<CustomRuleTracer<V, O>>>, ProgramError> {
        self(context, leading_inputs, seeds)
    }
}

/// Retained accumulating custom Vector-Jacobian Product (VJP) backward rule. It is invoked while transposing a
/// [`CompositeTransposeOperation`](crate::CompositeTransposeOperation) with the known leading inputs (i.e., `p`
/// followed by the residuals `r`), the output cotangent seeds, and one [`CotangentAccumulator`] per carrier input,
/// and it submits the contributions of the differentiated inputs to their accumulators. A single rule therefore serves
/// returned, caller-buffer, and ignored destinations, and can, for example, update only the affected entries of a
/// caller-provided buffer instead of returning a full-sized cotangent.
pub trait CustomVjpAccumulatingBackwardRule<V, O>: Send + Sync {
    /// Applies this rule in the provided transposition context.
    fn apply(
        &self,
        context: &mut TranspositionContext<V, O>,
        inputs: &[PartialValue<CustomRuleTracer<V, O>>],
        seeds: &[MaybeZero<CustomRuleTracer<V, O>>],
        accumulators: &[CotangentAccumulator],
    ) -> Result<(), ProgramError>
    where
        V: Value,
        O: Operation<Type = V::Type>,
        TracingContext<V, O>: StagingContext<Type = V::Type, Constant = V, Operation = O>;
}

impl<V: Value, O: Operation<Type = V::Type>, F> CustomVjpAccumulatingBackwardRule<V, O> for F
where
    F: Fn(
            &mut TranspositionContext<V, O>,
            &[PartialValue<CustomRuleTracer<V, O>>],
            &[MaybeZero<CustomRuleTracer<V, O>>],
            &[CotangentAccumulator],
        ) -> Result<(), ProgramError>
        + Send
        + Sync,
    TracingContext<V, O>: StagingContext<Type = V::Type, Constant = V, Operation = O>,
{
    #[inline]
    fn apply(
        &self,
        context: &mut TranspositionContext<V, O>,
        inputs: &[PartialValue<CustomRuleTracer<V, O>>],
        seeds: &[MaybeZero<CustomRuleTracer<V, O>>],
        accumulators: &[CotangentAccumulator],
    ) -> Result<(), ProgramError> {
        self(context, inputs, seeds, accumulators)
    }
}

/// Retained custom batching rule, which batches a call of a [`CustomRuleDefinition`] instead of structurally batching
/// its primal region. It receives the call's batched inputs, their batch axes, the batching level, and the level's
/// boundary inputs (e.g., a first-class batch extent), and it returns the batched outputs together with their batch
/// axes.
pub trait CustomBatchingRule<V: Typed, O>: Send + Sync {
    /// Applies this rule to the provided batched inputs.
    fn apply(
        &self,
        inputs: &[CustomRuleTracer<V, O>],
        input_axes: &[BatchAxis],
        level: &BatchingLevel<V::Type>,
        boundary_inputs: &[CustomRuleTracer<V, O>],
    ) -> Result<(Vec<CustomRuleTracer<V, O>>, Vec<BatchAxis>), ProgramError>
    where
        V: Value,
        O: Operation<Type = V::Type>,
        TracingContext<V, O>: StagingContext<Type = V::Type, Constant = V, Operation = O>;
}

impl<V: Value, O: Operation<Type = V::Type>, F> CustomBatchingRule<V, O> for F
where
    F: Fn(
            &[CustomRuleTracer<V, O>],
            &[BatchAxis],
            &BatchingLevel<V::Type>,
            &[CustomRuleTracer<V, O>],
        ) -> Result<(Vec<CustomRuleTracer<V, O>>, Vec<BatchAxis>), ProgramError>
        + Send
        + Sync,
    TracingContext<V, O>: StagingContext<Type = V::Type, Constant = V, Operation = O>,
{
    #[inline]
    fn apply(
        &self,
        inputs: &[CustomRuleTracer<V, O>],
        input_axes: &[BatchAxis],
        level: &BatchingLevel<V::Type>,
        boundary_inputs: &[CustomRuleTracer<V, O>],
    ) -> Result<(Vec<CustomRuleTracer<V, O>>, Vec<BatchAxis>), ProgramError> {
        self(inputs, input_axes, level, boundary_inputs)
    }
}

/// Operations with which the derived batching rules of a broadcast sensitive custom batching rule recover exact
/// per-item tangents (refer to [`CustomRuleDefinition::with_broadcast_sensitive_batching_rule`]).
pub(super) trait CustomRuleBroadcastSensitivity<V, O>: Send + Sync {
    /// Returns the elements of `value` whose indices along two of its batch axes of equal extent agree (refer to
    /// [`DiagonalBatchingPolicy::diagonal`]).
    fn diagonal(
        &self,
        value: &CustomRuleTracer<V, O>,
        kept_axis: usize,
        removed_axis: usize,
    ) -> Result<CustomRuleTracer<V, O>, ProgramError>
    where
        V: Value,
        O: Operation<Type = V::Type>,
        TracingContext<V, O>: StagingContext<Type = V::Type, Constant = V, Operation = O>;

    /// Returns the sum of two values of the same type, after aligning their manual variation (refer to
    /// [`ManualVariationAlignment`](crate::ManualVariationAlignment)).
    fn add(
        &self,
        left: &CustomRuleTracer<V, O>,
        right: &CustomRuleTracer<V, O>,
    ) -> Result<CustomRuleTracer<V, O>, ProgramError>
    where
        V: Value,
        O: Operation<Type = V::Type>,
        TracingContext<V, O>: StagingContext<Type = V::Type, Constant = V, Operation = O>;
}

/// [`CustomRuleBroadcastSensitivity`] that takes diagonals with the canonical batching policy of the family's type
/// universe and adds values with the [`Add`] capability. The two contributions that it adds are tangents produced by
/// different rule programs, so the capability aligns their manual variation before binding the addition.
struct PolicyBroadcastSensitivity<V, O>(PhantomData<fn() -> (V, O)>);

impl<V, O> CustomRuleBroadcastSensitivity<V, O> for PolicyBroadcastSensitivity<V, O>
where
    V: Value<Type: BatchableType<Policy: DiagonalBatchingPolicy<TracingContext<V, O>>>>,
    O: Operation<Type = V::Type>,
    CustomRuleTracer<V, O>: Add<V::Type>,
    TracingContext<V, O>: StagingContext<Type = V::Type, Constant = V, Operation = O>,
{
    #[inline]
    fn diagonal(
        &self,
        value: &CustomRuleTracer<V, O>,
        kept_axis: usize,
        removed_axis: usize,
    ) -> Result<CustomRuleTracer<V, O>, ProgramError> {
        Ok(<<V::Type as BatchableType>::Policy as DiagonalBatchingPolicy<TracingContext<V, O>>>::diagonal(
            value.context(),
            value,
            kept_axis,
            removed_axis,
        )?)
    }

    #[inline]
    fn add(
        &self,
        left: &CustomRuleTracer<V, O>,
        right: &CustomRuleTracer<V, O>,
    ) -> Result<CustomRuleTracer<V, O>, ProgramError> {
        <CustomRuleTracer<V, O> as Add<V::Type>>::add(left, right)
    }
}

/// Forward mode differentiation rule of a [`CustomRuleDefinition`].
pub enum CustomRuleJvp<V, O> {
    /// Retained custom Jacobian-Vector Product (JVP) rule that receives materialized input tangents.
    Rule(Arc<dyn CustomJvpRule<V, O>>),

    /// Retained custom Jacobian-Vector Product (JVP) rule that receives structural-zero input tangents.
    SymbolicZeroRule(Arc<dyn CustomSymbolicZeroJvpRule<V, O>>),

    /// Jacobian-Vector Product (JVP) derived from the primal region of each call, which is an explicit registration
    /// choice (i.e., never a fallback for a missing rule).
    Derived,
}

/// Borrowed retained Jacobian-Vector Product (JVP) rule of a [`CustomRuleDefinition`],
/// as applied by its forward mode differentiation specializations.
pub(super) enum CustomRuleJvpRule<'r, V, O> {
    /// Rule that receives materialized input tangents.
    Materialized(&'r Arc<dyn CustomJvpRule<V, O>>),

    /// Rule that receives structural-zero input tangents.
    SymbolicZeros(&'r Arc<dyn CustomSymbolicZeroJvpRule<V, O>>),
}

/// Reverse mode differentiation rules of a [`CustomRuleDefinition`].
pub struct CustomRuleVjp<V: Typed + Parameter, O> {
    /// Retained forward rule `(p, x) ↦ (y, r)`.
    forward: Arc<dyn CustomVjpForwardRule<V, O>>,

    /// Retained backward rule.
    backward: CustomRuleVjpBackward<V, O>,

    /// Transposition of a backward-rule specialization source program with respect to the provided inputs and
    /// destination kinds, returning the transposed program and the representation of each selected input's cotangent
    /// (refer to [`TransposedProgram`](crate::TransposedProgram)), so that the cotangents that a backward rule
    /// declares to be structural zeros stay structural zeros instead of being materialized. The reverse mode rule
    /// builders capture it where the operation family's transposition bounds are known, because requiring them on the
    /// carrier's own transposition rule would form a cycle with the family's payload bounds.
    #[allow(clippy::type_complexity)]
    pub(super) transposer: Arc<
        dyn Fn(
                &Program<V, O, Vec<V>, Vec<V>>,
                &[usize],
                &[CotangentDestinationKind],
            )
                -> Result<(Program<V, O, Vec<V>, Vec<V>>, Vec<TransposedProgramCotangent>), DifferentiationError>
            + Send
            + Sync,
    >,
}

impl<V: Typed + Parameter, O> CustomRuleVjp<V, O> {
    /// Returns the retained forward rule, which computes the primal outputs and residuals from the primal inputs.
    #[inline]
    pub fn forward(&self) -> &(dyn 'static + CustomVjpForwardRule<V, O>) {
        self.forward.as_ref()
    }

    /// Returns the retained backward rule, including whether it receives materialized or structural zero seeds or
    /// accumulates its contributions directly into cotangent destinations.
    #[inline]
    pub fn backward(&self) -> &CustomRuleVjpBackward<V, O> {
        &self.backward
    }
}

/// Retained custom Vector-Jacobian Product (VJP) backward rule of a [`CustomRuleDefinition`].
pub enum CustomRuleVjpBackward<V, O> {
    /// Pure backward differentiation rule that receives materialized seeds.
    Pure(Arc<dyn CustomVjpBackwardRule<V, O>>),

    /// Pure backward differentiation rule that receives structural-zero seeds.
    PureWithSymbolicZeros(Arc<dyn CustomSymbolicZeroVjpBackwardRule<V, O>>),

    /// Accumulating backward differentiation rule.
    Accumulating(Arc<dyn CustomVjpAccumulatingBackwardRule<V, O>>),
}

/// Batching rule of a [`CustomRuleBatching`].
enum CustomRuleBatchingRule<V: Typed + Parameter, O> {
    /// Retained custom batching rule.
    Custom(Arc<dyn CustomBatchingRule<V, O>>),

    /// Derivation of the definition from a source definition, whose batching rule the definition's calls apply in
    /// derived form.
    Derived(CustomRuleDerivation<V, O>),
}

/// Custom batching rule of a [`CustomRuleDefinition`], together with what the batching rules of the definitions
/// derived from it need.
pub struct CustomRuleBatching<V: Typed + Parameter, O> {
    /// Rule that batches calls instead of structurally batching their primal regions.
    rule: CustomRuleBatchingRule<V, O>,

    /// Forward mode differentiation of a traced rule program with respect to the provided inputs, returning its fused
    /// Jacobian-Vector Product (JVP) program (refer to [`Program::jvp_with_respect_to`]). The batching rules of derived
    /// definitions (refer to [`CustomRuleDerivation`]) differentiate the batched programs of their source's batching
    /// rule with it. [`CustomRuleDefinition::with_batching_rule`] captures it where the operation family's
    /// differentiation bounds are known, because requiring them on the operations' own rules would form a cycle with
    /// the family's payload bounds.
    #[allow(clippy::type_complexity)]
    pub(super) differentiator: Arc<
        dyn Fn(
                // Program to differentiate.
                &Program<V, O, Vec<V>, Vec<V>>,
                // Indices of the inputs with respect to which the program is differentiated.
                &[usize],
            ) -> Result<Program<V, O, Vec<V>, Vec<V>>, DifferentiationError>
            + Send
            + Sync,
    >,

    /// Operations with which the batching rules of the definitions derived from this definition recover exact per-item
    /// tangents, present when [`Self::rule`] depends on its input batch axes (refer to
    /// [`CustomRuleDefinition::with_broadcast_sensitive_batching_rule`]).
    pub(super) broadcast_sensitivity: Option<Arc<dyn CustomRuleBroadcastSensitivity<V, O>>>,
}

impl<V: Typed + Parameter, O> CustomRuleBatching<V, O> {
    /// Creates the batching rule of a derived definition, inheriting the differentiation and broadcast sensitivity
    /// support of this rule while applying the provided derivation.
    pub(super) fn new_derived(&self, derivation: CustomRuleDerivation<V, O>) -> Self {
        Self {
            rule: CustomRuleBatchingRule::Derived(derivation),
            differentiator: self.differentiator.clone(),
            broadcast_sensitivity: self.broadcast_sensitivity.clone(),
        }
    }

    /// Returns the retained custom batching callback when this is a source definition's rule. A derived definition
    /// instead applies a derivative of its source's rule and returns [`None`] here (refer to [`Self::is_derived`]).
    #[inline]
    pub fn rule(&self) -> Option<&(dyn 'static + CustomBatchingRule<V, O>)> {
        match &self.rule {
            CustomRuleBatchingRule::Custom(rule) => Some(rule.as_ref()),
            CustomRuleBatchingRule::Derived(_) => None,
        }
    }

    /// Returns whether this batching rule is derived from a source definition's rule. Such a rule differentiates the
    /// source rule instead of retaining a separate custom callback.
    #[inline]
    pub fn is_derived(&self) -> bool {
        matches!(self.rule, CustomRuleBatchingRule::Derived(_))
    }

    /// Returns whether broadcast-sensitive handling was configured for this rule through
    /// [`CustomRuleDefinition::with_broadcast_sensitive_batching_rule`]. Derived rules inherit this setting, which
    /// enables them to recover exact per-item tangents when broadcasting replicated inputs changes the source rule's
    /// per-item numerical behavior. This reports the configuration without inspecting the callback's behavior.
    #[inline]
    pub fn is_broadcast_sensitive(&self) -> bool {
        self.broadcast_sensitivity.is_some()
    }

    /// Returns the derivation that a derived definition's batching rule applies, or [`None`] for a retained custom
    /// callback. The derivation remains internal because its specialization keys are internal.
    #[inline]
    pub(super) fn derivation(&self) -> Option<&CustomRuleDerivation<V, O>> {
        match &self.rule {
            CustomRuleBatchingRule::Custom(_) => None,
            CustomRuleBatchingRule::Derived(derivation) => Some(derivation),
        }
    }
}

/// Operation family `Self` over values `V` whose programs the reverse mode rules of a [`CustomRuleDefinition`] (refer
/// to [`CustomRuleDefinition::with_vjp`]) can serve: the family transposes the programs that apply the rules, and it
/// provides the zeros, reference allocations, reference updates, and additions with which transposition delivers
/// cotangents to their destinations (including caller-provided buffers). It names those requirements once for every
/// reverse mode rule builder, and it is implemented for every family that satisfies them.
pub trait CustomVjpOperation<V: Value<Type: ReferenceMemberType>>:
    Operation<Type = V::Type>
    + TransposableOperation<V, Self>
    + ResidualZeroProvider<V::Type, Operation = Self>
    + ReferenceAccessOperation<Transform: ReferenceTransform<Referent = <V::Type as ReferenceMemberType>::Referent>>
    + OperationProvider<
        V::Type,
        ReferenceNewOperation<<V::Type as ReferenceMemberType>::Referent, V::Type>,
        Operation = Self,
    > + OperationProvider<
        V::Type,
        ReferenceAddUpdateOperation<
            <V::Type as ReferenceMemberType>::Referent,
            V::Type,
            <Self as ReferenceAccessOperation>::Transform,
        >,
        Operation = Self,
    > + OperationProvider<V::Type, AddOperation<V::Type>, Operation = Self>
where
    TracingContext<V, Self>: StagingContext<Type = V::Type, Constant = V, Operation = Self>,
{
}

impl<V: Value<Type: ReferenceMemberType>, O> CustomVjpOperation<V> for O
where
    O: Operation<Type = V::Type>
        + TransposableOperation<V, O>
        + ResidualZeroProvider<V::Type, Operation = O>
        + ReferenceAccessOperation<Transform: ReferenceTransform<Referent = <V::Type as ReferenceMemberType>::Referent>>
        + OperationProvider<
            V::Type,
            ReferenceNewOperation<<V::Type as ReferenceMemberType>::Referent, V::Type>,
            Operation = O,
        > + OperationProvider<
            V::Type,
            ReferenceAddUpdateOperation<
                <V::Type as ReferenceMemberType>::Referent,
                V::Type,
                <O as ReferenceAccessOperation>::Transform,
            >,
            Operation = O,
        > + OperationProvider<V::Type, AddOperation<V::Type>, Operation = O>,
    TracingContext<V, O>: StagingContext<Type = V::Type, Constant = V, Operation = O>,
{
}

/// Shared definition of a custom rule set whose derivative rules are retained callbacks that are traced lazily, on
/// the first request of each specialization, and which optionally specifies a named computation that its calls compute
/// (i.e., a [`NamedComposite`]). A definition is registered once and shared by every call that uses it, and two
/// definitions are the same rule set exactly when they are the same definition (i.e., identity is a process-unique
/// identifier assigned at construction rather than structural), including definitions of named computations with equal
/// keys. [`Self::name`] is a display label for rendering and diagnostics only, and distinct definitions may share it.
///
/// Specialization is deterministic and repeatable but not exactly-once: eviction, retries after a failed
/// specialization, concurrent cold requests, and requests made after the registration handle was dropped may invoke
/// a rule again, so rules must not depend on mutable state outside their key. Host-side side effects of a rule (e.g.,
/// counting its invocations) are not program effects.
///
/// # Ownership
///
/// The specialized programs are not stored in the definition, because a program that calls the definition (e.g., a
/// rule that calls its own definition, directly or through other definitions) would then keep the definition alive
/// forever. They are stored in caches owned by the [`CustomRuleRegistration`](crate::CustomRuleRegistration) handle,
/// while calls and rules refer to the definition through a [`CustomRuleReference`](crate::CustomRuleReference), which
/// holds the definition strongly and the caches only weakly. The strong references therefore always point from programs
/// to definitions and from the handle to the caches, and never back from a definition to a program. Refer to
/// [`CustomRuleRegistration`](crate::CustomRuleRegistration) for how rules must refer to definitions.
pub struct CustomRuleDefinition<V: Typed + Parameter, O> {
    /// Process-unique identity of this definition.
    id: u64,

    /// Human-readable label used for rendering and diagnostics.
    name: Cow<'static, str>,

    /// Scope (i.e., the named axes, the default mesh, and the enclosing manual axes) in which every rule is traced.
    scope: TracingScope,

    /// Optional named computation that the calls of this definition compute, which definitions derived from
    /// this definition never inherit because they describe other computations.
    named_composite: Option<NamedComposite<V, O>>,

    /// Optional forward mode differentiation rule.
    jvp: Option<CustomRuleJvp<V, O>>,

    /// Optional reverse mode differentiation rules.
    vjp: Option<CustomRuleVjp<V, O>>,

    /// Whether reverse mode differentiation defers the forward rule of [`Self::vjp`] to the backward pass,
    /// which has no effect without reverse mode rules.
    deferred_forward: bool,

    /// Optional structural batching of a traced rule program at one recorded level with the provided input batch
    /// axes. Each output is aligned to its required batch axis, or keeps its natural axis when the requirement is
    /// [`None`]. The result is the batched program, which consumes the level's boundary inputs before the source
    /// program's inputs, together with its output batch axes. Without it, batched calls can be executed but not
    /// differentiated. [`Self::with_batching_support`] captures it where the operation family's batching bounds are
    /// known, because requiring them on the operations' own rules would form a cycle with the family's payload bounds.
    #[allow(clippy::type_complexity)]
    structural_batcher: Option<
        Arc<
            dyn Fn(
                    &Program<V, O, Vec<V>, Vec<V>>,
                    &[BatchAxis],
                    &[Option<BatchAxis>],
                    &BatchingLevel<<V as Typed>::Type>,
                    CustomRuleBatchedOutputs,
                ) -> Result<(Program<V, O, Vec<V>, Vec<V>>, Vec<BatchAxis>), BatchingError>
                + Send
                + Sync,
        >,
    >,

    /// Optional construction of the scan with which calls are batched sequentially when there is no custom batching
    /// rule. It receives the batch extent (i.e., the scan's trip count), the number of carries (i.e., replicated
    /// inputs), the batch axis placement, and the number of stacked outputs, and returns the scan operation and the
    /// type of the slice index that the scan body receives first. [`Self::with_sequential_batching`] captures it where
    /// the family's scan bounds are known, because requiring them on the operations' own rules would restrict every
    /// family that contains the operations to scannable types.
    #[allow(clippy::type_complexity)]
    sequential_batching_scan: Option<
        Arc<
            dyn Fn(usize, usize, &ShardingDimension, usize) -> Result<(O, <V as Typed>::Type), ProgramError>
                + Send
                + Sync,
        >,
    >,

    /// Optional batch axes of the outputs of batched calls, which default to mapping every output at axis 0.
    batched_output_axes: Option<Vec<BatchAxis>>,

    /// Optional mesh axes that the retained rules may communicate along, which definitions derived from this
    /// definition inherit. Refer to [`Self::with_rule_axes`] for more information.
    rule_axes: Option<Vec<String>>,

    /// Validation of every traced rule program against [`Self::rule_axes`] (i.e., `validate_rule_axes` for the
    /// operation family), which is set exactly when the rule axes are declared. It is captured where the family's
    /// [`CollectiveOperation`] implementation is known, because requiring that implementation on the operations'
    /// own rules would form a cycle with the payload bounds of the families that contain them.
    #[allow(clippy::type_complexity)]
    rule_validator: Option<fn(&Self, &str, &Program<V, O, Vec<V>, Vec<V>>) -> Result<(), ProgramError>>,

    /// Optional custom batching rule, which is a derivation for the definitions derived from a definition that has one.
    batching_rule: Option<CustomRuleBatching<V, O>>,

    /// Optional reference discharge of a traced rule program whose call was discharged, replacing its local reference
    /// state with explicitly threaded values. Without it, discharged calls can be differentiated only when their rule
    /// programs contain no reference state. [`Self::with_reference_discharge`] captures it where the operation family's
    /// discharge bounds are known, because requiring them on the operations' own rules would form a cycle with the
    /// family's payload bounds and would exclude families without references.
    #[allow(clippy::type_complexity)]
    discharger: Option<
        Arc<dyn Fn(Program<V, O, Vec<V>, Vec<V>>) -> Result<Program<V, O, Vec<V>, Vec<V>>, ProgramError> + Send + Sync>,
    >,

    /// Specializations that each thread is producing without a cache (i.e., after the registration handle was
    /// dropped), which reject recursive production exactly as a [`SpecializationCache`](crate::SpecializationCache)
    /// does. The markers contain static keys only, so they never retain a program.
    uncached_specializations: Mutex<HashSet<(ThreadId, CustomRuleSpecializationRequest<V::Type>)>>,

    /// Definitions derived from this definition, held weakly so that a derived definition that some call still holds
    /// keeps its identity whether or not its registration is alive, while a derived definition, which holds this
    /// definition strongly, never forms a cycle with it.
    derived_definitions: Mutex<HashMap<CustomRuleDerivedDefinitionKey, Weak<CustomRuleDefinition<V, O>>>>,
}

impl<V: Typed<Type: Eq + Hash> + Parameter, O> CustomRuleDefinition<V, O> {
    /// Creates a new [`CustomRuleDefinition`] with the provided label and no derivative rules.
    #[inline]
    pub fn new<N: Into<Cow<'static, str>>>(name: N) -> Self {
        Self {
            id: NEXT_CUSTOM_RULE_DEFINITION_ID.fetch_add(1, Ordering::Relaxed),
            name: name.into(),
            scope: TracingScope::default(),
            named_composite: None,
            jvp: None,
            vjp: None,
            deferred_forward: false,
            structural_batcher: None,
            sequential_batching_scan: None,
            batched_output_axes: None,
            rule_axes: None,
            rule_validator: None,
            batching_rule: None,
            discharger: None,
            uncached_specializations: Mutex::new(HashSet::new()),
            derived_definitions: Mutex::new(HashMap::new()),
        }
    }

    /// Creates a definition derived from this definition, inheriting its scope and transform support. The derived
    /// definition uses its primal region for forward mode and the provided derived batching rule, with no reverse mode
    /// rules or explicit output batch axes of its own.
    pub(super) fn new_derived(&self, name: String, batching_rule: Option<CustomRuleBatching<V, O>>) -> Self {
        Self {
            scope: self.scope.clone(),
            jvp: Some(CustomRuleJvp::Derived),
            structural_batcher: self.structural_batcher.clone(),
            sequential_batching_scan: self.sequential_batching_scan.clone(),
            rule_axes: self.rule_axes.clone(),
            rule_validator: self.rule_validator,
            batching_rule,
            discharger: self.discharger.clone(),
            ..Self::new(name)
        }
    }

    /// Returns this [`CustomRuleDefinition`] with the provided [`TracingScope`] (i.e., the named axes, the default
    /// mesh, and the enclosing manual axes) in which every rule is traced, so that the rules resolve the names bound,
    /// the default mesh, and the manual axes where the calls that apply them are made (e.g., an `axis_index` over the
    /// axis of an enclosing batching level, or a `shard_map` that must not make an enclosing manual axis manual again).
    /// The rules are traced lazily and in fresh traces, which see an empty scope otherwise. The definitions that are
    /// derived from this definition trace their rules in the same scope.
    #[inline]
    pub fn with_scope(mut self, scope: TracingScope) -> Self {
        self.scope = scope;
        self
    }

    /// Returns this [`CustomRuleDefinition`] with the provided named computation (refer to [`NamedComposite`]),
    /// whose calls this definition then describes, and with the name of its key as the definition's label, so that
    /// the rendering of its calls depends on the key rather than on the construction.
    #[inline]
    pub fn with_named_composite(mut self, named_composite: NamedComposite<V, O>) -> Self {
        self.name = Cow::Owned(named_composite.key().name().to_owned());
        self.named_composite = Some(named_composite);
        self
    }

    /// Returns this [`CustomRuleDefinition`] with the provided forward mode differentiation rule, replacing any
    /// previously configured forward mode rule (including a JVP derived from the primal). The rule implements
    /// `(p, x, ẋ) ↦ (y, ẏ)`: it receives every primal input (i.e., the non-differentiated inputs `p` followed by the
    /// differentiated inputs `x`) and one tangent per differentiated input, in which structural zeros are materialized,
    /// and it returns the primal outputs followed by one tangent per output.
    #[inline]
    pub fn with_jvp<R>(mut self, rule: R) -> Self
    where
        V: Value,
        O: Operation<Type = V::Type>,
        R: 'static
            + Fn(
                &[CustomRuleTracer<V, O>],
                &[CustomRuleTracer<V, O>],
            ) -> Result<(Vec<CustomRuleTracer<V, O>>, Vec<CustomRuleTracer<V, O>>), ProgramError>
            + Send
            + Sync,
        TracingContext<V, O>: StagingContext<Type = V::Type, Constant = V, Operation = O>,
    {
        self.jvp = Some(CustomRuleJvp::Rule(Arc::new(rule)));
        self
    }

    /// Returns this [`CustomRuleDefinition`] with the provided forward mode rule, replacing any previously configured
    /// forward mode rule. The rule is used as the rule of [`Self::with_jvp`], except that it receives each structurally
    /// zero input tangent as a [`MaybeZero::Zero`] rather than as a materialized zero, which lets it skip the work that
    /// the zero would otherwise require, and that it returns each output tangent as a [`MaybeZero`], so that it can
    /// declare an output tangent to be a structural zero (e.g., that of an output that does not depend on the
    /// differentiated inputs). Each pattern of structurally zero input tangents is a separate specialization of the
    /// rule. A structural-zero output tangent is materialized at the boundary of the specialization program, from the
    /// primal outputs and inputs, as a zero-producing operation, which forward mode differentiation recognizes as a
    /// structural zero again when it replays the program.
    #[inline]
    pub fn with_symbolic_zero_jvp<R>(mut self, rule: R) -> Self
    where
        V: Value,
        O: Operation<Type = V::Type>,
        R: 'static
            + Fn(
                &[CustomRuleTracer<V, O>],
                &[MaybeZero<CustomRuleTracer<V, O>>],
            )
                -> Result<(Vec<CustomRuleTracer<V, O>>, Vec<MaybeZero<CustomRuleTracer<V, O>>>), ProgramError>
            + Send
            + Sync,
        TracingContext<V, O>: StagingContext<Type = V::Type, Constant = V, Operation = O>,
    {
        self.jvp = Some(CustomRuleJvp::SymbolicZeroRule(Arc::new(rule)));
        self
    }

    /// Returns this [`CustomRuleDefinition`] with a forward mode rule derived from the primal region of each call,
    /// replacing any previously configured forward mode rule. This is how a rule set that only customizes reverse
    /// mode (or batching) keeps ordinary forward mode differentiation, which a missing rule never provides implicitly:
    /// forward mode then differentiates the primal region, reusable linearization partitions that derivative once, and
    /// reverse mode transposes it unless reverse mode rules take precedence.
    #[inline]
    pub fn with_jvp_from_primal(mut self) -> Self {
        self.jvp = Some(CustomRuleJvp::Derived);
        self
    }

    /// Returns this [`CustomRuleDefinition`] with the provided reverse mode forward rule `(p, x) ↦ (y, r)` and pure
    /// backward rule `(p, r, ȳ) ↦ x̄`. The forward rule receives every primal input and returns the primal outputs
    /// followed by the residuals `r`. The backward rule receives the known leading inputs (i.e., the non-differentiated
    /// inputs `p` followed by the residuals) and one cotangent seed per output, in which structural zeros are
    /// materialized, and it returns one cotangent per differentiated input, which transposition adds to whatever
    /// destination that input's cotangent has.
    #[inline]
    pub fn with_vjp<F, B>(self, forward: F, backward: B) -> Self
    where
        V: 'static + Value<Type: DifferentiableType + ReferenceMemberType>,
        O: 'static + CustomVjpOperation<V>,
        F: 'static
            + Fn(
                &[CustomRuleTracer<V, O>],
            ) -> Result<(Vec<CustomRuleTracer<V, O>>, Vec<CustomRuleTracer<V, O>>), ProgramError>
            + Send
            + Sync,
        B: 'static
            + Fn(
                &[CustomRuleTracer<V, O>],
                &[CustomRuleTracer<V, O>],
            ) -> Result<Vec<CustomRuleTracer<V, O>>, ProgramError>
            + Send
            + Sync,
        TracingContext<V, O>: StagingContext<Type = V::Type, Constant = V, Operation = O>,
    {
        self.with_vjp_in_context(forward, move |_, leading_inputs, seeds| backward(leading_inputs, seeds))
    }

    /// Installs reverse mode differentiation rules whose backward adapter receives materialized seeds and the trace in
    /// which it must replay. Structured adapters need that trace when neither leading inputs nor seeds can supply it.
    #[inline]
    pub(in crate::operations::composites) fn with_vjp_in_context<F, B>(mut self, forward: F, backward: B) -> Self
    where
        V: 'static + Value<Type: DifferentiableType + ReferenceMemberType>,
        O: 'static + CustomVjpOperation<V>,
        F: 'static
            + Fn(
                &[CustomRuleTracer<V, O>],
            ) -> Result<(Vec<CustomRuleTracer<V, O>>, Vec<CustomRuleTracer<V, O>>), ProgramError>
            + Send
            + Sync,
        B: 'static
            + Fn(
                &TracingContext<V, O>,
                &[CustomRuleTracer<V, O>],
                &[CustomRuleTracer<V, O>],
            ) -> Result<Vec<CustomRuleTracer<V, O>>, ProgramError>
            + Send
            + Sync,
        TracingContext<V, O>: StagingContext<Type = V::Type, Constant = V, Operation = O>,
    {
        self.vjp = Some(CustomRuleVjp {
            forward: Arc::new(forward),
            backward: CustomRuleVjpBackward::Pure(Arc::new(backward)),
            transposer: Arc::new(transpose_backward_source_program::<V, O>),
        });
        self
    }

    /// Returns this [`CustomRuleDefinition`] with the provided reverse mode forward rule `(p, x) ↦ (y, r)` and pure
    /// backward rule `(p, r, ȳ) ↦ x̄`. The rules are used as the rules of [`Self::with_vjp`], except that the backward
    /// rule receives each structural-zero seed as a [`MaybeZero::Zero`] rather than as a materialized zero, and that
    /// it returns each input cotangent as a [`MaybeZero`], so that it can declare an input cotangent to be a structural
    /// zero (e.g., that of an input that it treats as a parameter). Transposition contributes nothing to the
    /// destination of a structural-zero cotangent, so the cotangent stays a structural zero through the transposed
    /// program (refer to [`TransposedProgramCotangent::Zero`]) unless its consumer materializes it.
    #[inline]
    pub fn with_symbolic_zero_vjp<F, B>(self, forward: F, backward: B) -> Self
    where
        V: 'static + Value<Type: DifferentiableType + ReferenceMemberType>,
        O: 'static + CustomVjpOperation<V>,
        F: 'static
            + Fn(
                &[CustomRuleTracer<V, O>],
            ) -> Result<(Vec<CustomRuleTracer<V, O>>, Vec<CustomRuleTracer<V, O>>), ProgramError>
            + Send
            + Sync,
        B: 'static
            + Fn(
                &[CustomRuleTracer<V, O>],
                &[MaybeZero<CustomRuleTracer<V, O>>],
            ) -> Result<Vec<MaybeZero<CustomRuleTracer<V, O>>>, ProgramError>
            + Send
            + Sync,
        TracingContext<V, O>: StagingContext<Type = V::Type, Constant = V, Operation = O>,
    {
        self.with_symbolic_zero_vjp_in_context(forward, move |_, leading_inputs, seeds| backward(leading_inputs, seeds))
    }

    /// Installs reverse mode differentiation rules whose backward adapter receives symbolic seeds and the trace
    /// in which it must replay, including when every seed is structural zero and there are no leading inputs.
    #[inline]
    pub(in crate::operations::composites) fn with_symbolic_zero_vjp_in_context<F, B>(
        mut self,
        forward: F,
        backward: B,
    ) -> Self
    where
        V: 'static + Value<Type: DifferentiableType + ReferenceMemberType>,
        O: 'static + CustomVjpOperation<V>,
        F: 'static
            + Fn(
                &[CustomRuleTracer<V, O>],
            ) -> Result<(Vec<CustomRuleTracer<V, O>>, Vec<CustomRuleTracer<V, O>>), ProgramError>
            + Send
            + Sync,
        B: 'static
            + Fn(
                &TracingContext<V, O>,
                &[CustomRuleTracer<V, O>],
                &[MaybeZero<CustomRuleTracer<V, O>>],
            ) -> Result<Vec<MaybeZero<CustomRuleTracer<V, O>>>, ProgramError>
            + Send
            + Sync,
        TracingContext<V, O>: StagingContext<Type = V::Type, Constant = V, Operation = O>,
    {
        self.vjp = Some(CustomRuleVjp {
            forward: Arc::new(forward),
            backward: CustomRuleVjpBackward::PureWithSymbolicZeros(Arc::new(backward)),
            transposer: Arc::new(transpose_backward_source_program::<V, O>),
        });
        self
    }

    /// Returns this [`CustomRuleDefinition`] with the provided reverse mode forward rule `(p, x) ↦ (y, r)` and
    /// accumulating backward rule. The forward rule is used as the forward rule of [`Self::with_vjp`]. The backward
    /// rule is invoked while its carrier is transposed, with the [`TranspositionContext`], the carrier's inputs (i.e.,
    /// the known leading inputs followed by the differentiated inputs' tangents), the output cotangent seeds, and one
    /// [`CotangentAccumulator`] per carrier input, and it submits the contributions of the differentiated inputs to
    /// their accumulators. A single rule therefore serves returned, caller-buffer, and ignored destinations, and it
    /// can, for example, update only the affected entries of a caller-provided buffer instead of returning a
    /// full-sized cotangent.
    #[inline]
    pub fn with_accumulating_vjp<F, B>(mut self, forward: F, backward: B) -> Self
    where
        V: 'static + Value<Type: DifferentiableType + ReferenceMemberType>,
        O: 'static + CustomVjpOperation<V>,
        F: 'static
            + Fn(
                &[CustomRuleTracer<V, O>],
            ) -> Result<(Vec<CustomRuleTracer<V, O>>, Vec<CustomRuleTracer<V, O>>), ProgramError>
            + Send
            + Sync,
        B: 'static
            + Fn(
                &mut TranspositionContext<V, O>,
                &[PartialValue<CustomRuleTracer<V, O>>],
                &[MaybeZero<CustomRuleTracer<V, O>>],
                &[CotangentAccumulator],
            ) -> Result<(), ProgramError>
            + Send
            + Sync,
        TracingContext<V, O>: StagingContext<Type = V::Type, Constant = V, Operation = O>,
    {
        self.vjp = Some(CustomRuleVjp {
            forward: Arc::new(forward),
            backward: CustomRuleVjpBackward::Accumulating(Arc::new(backward)),
            transposer: Arc::new(transpose_backward_source_program::<V, O>),
        });
        self
    }

    /// Returns this [`CustomRuleDefinition`] with its reverse mode differentiation forward rule deferred to the
    /// backward pass (i.e., the analogue of JAX's `custom_vjp(..., optimize_remat=True)`). Reverse mode then computes
    /// the outputs of a call with its primal region, which is cheaper than the forward rule whenever the residuals cost
    /// extra work, and stages a [`CompositeTransposeOperation`](crate::CompositeTransposeOperation) carrier whose
    /// leading inputs are the call's own inputs rather than the residuals. Transposing that carrier replays the
    /// forward rule on those inputs to recover the residuals and then applies the backward rule. The call's inputs are
    /// therefore the only values that its derivative keeps alive between the two passes, which residual policies (e.g.,
    /// that of a [`RematerializeOperation`](crate::RematerializeOperation)) save or recompute like any other value, and
    /// the forward rule runs only once, in the backward pass.
    ///
    /// The swap applies whenever reverse mode partitions a call, and it has no effect on a definition without reverse
    /// mode rules (refer to [`Self::with_vjp`]). A call whose unused outputs were pruned (refer to
    /// [`Program::into_pruned`]) is differentiated without the swap, because only the forward rule computes the pruned
    /// outputs, whose cotangent seeds the backward rule receives.
    ///
    /// # Errors
    ///
    /// The forward rule runs in the backward pass, where its effects would execute out of order, so reverse mode
    /// rejects a call whose traced forward rule has effects (e.g., a `print` or a reference update) with a
    /// [`ProgramError::UnsupportedOperation`] that names this function. Batching a carrier with a deferred
    /// forward rule (i.e., batching a derivative after it is taken but before it is transposed) is rejected with
    /// a [`BatchingError::UnsupportedOperation`], while batching a call before it is differentiated is supported.
    #[inline]
    pub fn with_deferred_forward_rule(mut self) -> Self {
        self.deferred_forward = true;
        self
    }

    /// Returns this [`CustomRuleDefinition`] with support for differentiating batched calls. Batching a call records
    /// its batching level without tracing any rule, and a later derivative request traces the rule at the unbatched
    /// types (sharing that specialization with unbatched calls) and structurally batches the traced program once per
    /// recorded level. Without this, batched calls still execute their primal but reject differentiation, and the
    /// derivatives of a custom batching rule cannot be batched (refer to [`Self::with_batching_rule`]).
    pub fn with_batching_support(mut self) -> Self
    where
        V: Value<Type: DifferentiableType + BatchableType>,
        <V::Type as BatchableType>::Policy:
            RecursiveBatchingPolicy<TracingContext<V, O>> + CotangentBatchingPolicy<TracingContext<V, O>>,
        O: Operation<Type = V::Type>,
        TracingContext<V, O>: StagingContext<Type = V::Type, Constant = V, Operation = O>,
    {
        self.structural_batcher = Some(Arc::new(|program, input_axes, output_axes, level, outputs| {
            // Align every required output first (a replicated alignment request keeps the natural axis), then adapt
            // the policy boundary, collapsing any output that is still mapped while its requirement is replicated.
            let batched = <<V::Type as BatchableType>::Policy as RecursiveBatchingPolicy<TracingContext<V, O>>>::batch_program_at_level(
                level,
                program.entry_region_ref(),
                input_axes,
                ProgramBatchingOutputAxesPolicy::AlignEachTo(
                    output_axes.iter().map(|axis| axis.unwrap_or_default()).collect(),
                ),
            )?;
            let required_output_axes = output_axes
                .iter()
                .zip(batched.output_axes())
                .map(|(required, natural)| required.unwrap_or(*natural))
                .collect::<Vec<_>>();
            let adapted =
                <<V::Type as BatchableType>::Policy as BatchingPolicy<TracingContext<V, O>>>::adapt_batched_program(
                    batched,
                    Some(required_output_axes.as_slice()),
                    |context, output, axis| {
                        match outputs {
                            CustomRuleBatchedOutputs::Values => Err(BatchingError::InvalidBatchMetadata {
                                message: format!(
                                    "a custom rule output is mapped along axis {axis} but its batched layout requires \
                                     it to be replicated",
                                ),
                            }),
                            CustomRuleBatchedOutputs::Cotangents => {
                                <<V::Type as BatchableType>::Policy as CotangentBatchingPolicy<TracingContext<V, O>>>::sum_mapped_cotangents(
                                    context, output, axis,
                                )
                            }
                        }
                    },
                )?;
            Ok(adapted.into_parts())
        }));
        self
    }

    /// Returns this [`CustomRuleDefinition`] with the provided batch axes for the outputs of batched calls, one per
    /// output. They default to mapping every output at axis 0, which is always valid but may broadcast outputs that are
    /// replicated across the batch. Declared axes apply at every batching level: the primal is aligned to them when a
    /// call is batched, and each derivative rule is validated against them when it is first traced at that level.
    #[inline]
    pub fn with_batched_output_axes(mut self, output_axes: Vec<BatchAxis>) -> Self {
        self.batched_output_axes = Some(output_axes);
        self
    }

    /// Returns this [`CustomRuleDefinition`] with a declaration of the mesh axes that its retained rules (i.e., its
    /// forward mode, reverse mode, and batching rules) may communicate along, where an empty list declares that they
    /// communicate along no mesh axis. The rules are traced only when a transform requests them, so analyses that must
    /// prove that a call does not use an axis (refer to [`CollectiveOperation::hidden_axes`]) assume that an undeclared
    /// definition's rules communicate along every axis, and that a declared definition's rules communicate along the
    /// declared axes only. The declaration covers the rules only, because the primal region of every call is inspected
    /// directly. The definitions derived from this definition (e.g., for the derived calls of its forward mode
    /// derivatives) inherit it, because their rules are derived from these rules.
    ///
    /// The declaration exists only to let batching release manual axes (e.g., the batching of an enclosing
    /// `shard_map`), so it promises everything that releasing another manual axis requires of the rules.
    /// They communicate only along the declared mesh axes, and they have no effect that runs once per device (i.e.,
    /// any effect other than an [`EffectClass::OrderedAssertion`](crate::EffectClass::OrderedAssertion) or the
    /// [`EffectClass::OrderedState`](crate::EffectClass::OrderedState) of structured reference effects, such as I/O or
    /// opaque state) anywhere in their region closure, including the dormant rule regions of the operations that they
    /// call, because every device along a manual axis runs its own occurrence of such an effect, which releasing the
    /// axis would eliminate. A body with such an effect can never have an axis released, so a definition whose rules
    /// have one gains nothing from a declaration and must leave its rule axes undeclared. Its axes then stay manual
    /// and its effects keep running once per device.
    ///
    /// # Errors
    ///
    /// The declaration is checked rather than trusted. Every rule program is validated when it is traced, before it
    /// is cached or used, so the request that traces a rule (e.g., a derivative or batching request) fails with a
    /// [`ProgramError::UnsupportedOperation`] when the rule has an effect that runs once per device, communicates along
    /// a mesh axis of the definition's scope (i.e., one of its manual axes or [`NamedAxis::Mesh`] bindings, whereas a
    /// batch axis is not restricted) that is not declared, or calls an operation whose hidden axes are unknown or
    /// include an axis that is not declared (e.g., another composite whose rule axes are not declared).
    #[inline]
    pub fn with_rule_axes<A: Into<String>, I: IntoIterator<Item = A>>(self, axis_names: I) -> Self
    where
        V: Value,
        O: Operation<Type = V::Type> + CollectiveOperation,
    {
        self.with_validated_rule_axes(axis_names.into_iter().map(Into::into).collect(), validate_rule_axes::<V, O>)
    }

    /// Returns this [`CustomRuleDefinition`] with the provided rule axes and their validator, which must be
    /// [`validate_rule_axes`] for the operation family. A [`Composite`](crate::Composite) captures that validator
    /// where it declares its rule axes, because the registration of its definitions cannot require the family's
    /// [`CollectiveOperation`] implementation without requiring it of every caller. Refer to [`Self::with_rule_axes`]
    /// for more information.
    #[allow(clippy::type_complexity)]
    #[inline]
    pub(crate) fn with_validated_rule_axes(
        mut self,
        axis_names: Vec<String>,
        validator: fn(&Self, &str, &Program<V, O, Vec<V>, Vec<V>>) -> Result<(), ProgramError>,
    ) -> Self {
        self.rule_axes = Some(axis_names);
        self.rule_validator = Some(validator);
        self
    }

    /// Returns this [`CustomRuleDefinition`] with the provided custom batching rule, which batches its calls instead
    /// of structurally batching their primal regions (i.e., the analogue of JAX's `custom_vmap`). The rule receives the
    /// call's batched inputs, their batch axes, the batching level, and the level's boundary inputs (e.g., a first-class
    /// batch extent), and it returns the batched outputs together with their batch axes. It is traced when a call is
    /// batched, once per batching level and input signature, and its program becomes the batched call's primal region,
    /// so it also determines the batch axes of the call's outputs (instead of [`Self::with_batched_output_axes`]). Each
    /// output, unbatched along the batch axis that the rule declares for it, must have the type of the corresponding
    /// output of the call's primal region, which is validated when the call is batched.
    ///
    /// Batching a call with this rule preserves the call and its derivative rules: derivative requests of a
    /// batched call still trace the derivative rules at the unbatched types and batch them structurally (refer to
    /// [`Self::with_batching_support`]), aligning their outputs to the batch axes that the rule declared, while a
    /// forward mode rule derived from the primal differentiates the rule's batched program. The rule is responsible
    /// for computing the batched primal consistently with those derivative rules.
    ///
    /// When the forward mode rule is derived from the primal, differentiating an unbatched call stages a derived call
    /// whose batching applies the derivative of this rule, which may apply the rule with every input replicated. This
    /// function therefore also captures the family's differentiation of traced programs, which is why it requires the
    /// family's differentiation bounds. Batching those derivatives also requires [`Self::with_batching_support`],
    /// which this function cannot configure without the family's batching bounds. Without it, the first request
    /// that batches such a derivative is rejected with a diagnostic that names it.
    #[inline]
    pub fn with_batching_rule<R>(mut self, rule: R) -> Self
    where
        V: Value<Type: DifferentiableType>,
        O: Operation<Type = V::Type>
            + PartiallyEvaluatableOperation<TracingContext<V, O>>
            + DifferentiableOperation<TracingContext<V, O>>
            + DifferentiableOperation<PartialEvaluationContext<TracingContext<V, O>>>
            + ResidualZeroProvider<V::Type, Operation = O>,
        R: 'static
            + Fn(
                &[CustomRuleTracer<V, O>],
                &[BatchAxis],
                &BatchingLevel<V::Type>,
                &[CustomRuleTracer<V, O>],
            ) -> Result<(Vec<CustomRuleTracer<V, O>>, Vec<BatchAxis>), ProgramError>
            + Send
            + Sync,
        TracingContext<V, O>: StagingContext<Type = V::Type, Constant = V, Operation = O>,
    {
        self.batching_rule = Some(CustomRuleBatching {
            rule: CustomRuleBatchingRule::Custom(Arc::new(rule)),
            differentiator: Arc::new(|program, input_indices| program.jvp_with_respect_to(input_indices)),
            broadcast_sensitivity: None,
        });
        self
    }

    /// Returns this [`CustomRuleDefinition`] with the provided custom batching rule, which is used as the rule of
    /// [`Self::with_batching_rule`] except that its per-item numerical behavior may change when a replicated input is
    /// broadcast (e.g., a rule that applies a different approximation when an input is replicated). A batching rule
    /// that only computes the batched primal gives the same values whether a replicated input is broadcast or not,
    /// so the derived batching rules of a call whose forward mode rule is derived from its primal apply it with a
    /// replicated primal broadcast when that primal's tangent is mapped. For a broadcast sensitive rule, they instead
    /// apply it once, at the primal inputs' own batch axes, and recover the per-item tangents of such inputs from the
    /// outer product of their mapped tangents with the rule's batch (i.e., by batching the rule's derivative with
    /// respect to them over a second level of the same extent and taking the diagonal of the two batch axes; refer to
    /// [`DiagonalBatchingPolicy`]). This costs as many applications of that derivative as the batch has items, which
    /// is why it is not the default (refer to [`Self::with_batching_rule`]).
    #[inline]
    pub fn with_broadcast_sensitive_batching_rule<R>(self, rule: R) -> Self
    where
        V: 'static
            + Value<Type: DifferentiableType + BatchableType<Policy: DiagonalBatchingPolicy<TracingContext<V, O>>>>,
        O: 'static
            + Operation<Type = V::Type>
            + PartiallyEvaluatableOperation<TracingContext<V, O>>
            + DifferentiableOperation<TracingContext<V, O>>
            + DifferentiableOperation<PartialEvaluationContext<TracingContext<V, O>>>
            + ResidualZeroProvider<V::Type, Operation = O>,
        R: 'static
            + Fn(
                &[CustomRuleTracer<V, O>],
                &[BatchAxis],
                &BatchingLevel<V::Type>,
                &[CustomRuleTracer<V, O>],
            ) -> Result<(Vec<CustomRuleTracer<V, O>>, Vec<BatchAxis>), ProgramError>
            + Send
            + Sync,
        CustomRuleTracer<V, O>: Add<V::Type>,
        TracingContext<V, O>: StagingContext<Type = V::Type, Constant = V, Operation = O>,
    {
        let mut definition = self.with_batching_rule(rule);
        if let Some(batching_rule) = &mut definition.batching_rule {
            batching_rule.broadcast_sensitivity = Some(Arc::new(PolicyBroadcastSensitivity(PhantomData)));
        }
        definition
    }

    /// Returns this [`CustomRuleDefinition`] with sequential batching, which batches each call by looping over its
    /// batch items with a [`ScanOperation`] whose body applies the unbatched call to one item, instead of structurally
    /// batching its primal region (i.e., the Ryft analogue of JAX's
    /// [`sequential_vmap`](https://docs.jax.dev/en/latest/_autosummary/jax.custom_batching.sequential_vmap.html)).
    /// The mapped inputs are moved to axis `0` and become the scan's stacked inputs, the replicated inputs become
    /// invariant carries, and every output is mapped at axis `0`. Batching therefore replaces the call with the scan,
    /// rather than preserving the call around a batched primal region, and the derivatives of the batched call are
    /// those of the scan: its body differentiates the unbatched call with its own rules, one batch item at a time.
    /// A forward mode rule derived from the primal stays sequential when its derivative is batched after it is taken,
    /// because differentiating an unbatched call stages a derived call that is itself batched sequentially. A custom
    /// batching rule (refer to [`Self::with_batching_rule`]) takes precedence over sequential batching. The batch
    /// extent must be statically known, including for a first-class dimension, and the batch axis must be unnamed
    /// because the scan does not bind named collectives across its items for the primal or derivative rules.
    #[inline]
    pub fn with_sequential_batching(mut self) -> Self
    where
        V: Value<Type: ScanType>,
        O: Operation<Type = V::Type> + From<ScanOperation<V::Type>>,
    {
        self.sequential_batching_scan = Some(Arc::new(|length, carry_count, axis_sharding, stacked_output_count| {
            let scan = ScanOperation::<V::Type>::new(carry_count, length)
                .with_stacked_axis_shardings(vec![axis_sharding.clone(); stacked_output_count]);
            Ok((O::from(scan), ArrayType::scalar(DataType::I64).into()))
        }));
        self
    }

    /// Returns this [`CustomRuleDefinition`] with support for differentiating calls whose reference state was
    /// discharged (refer to [`Program::discharge_references`]). Discharging a call discharges the local reference state
    /// of its primal region immediately, and each rule program traced for that call later is discharged before it is
    /// cached or replayed, so that the call's derivatives contain no reference state either. Without this support, a
    /// discharged call whose traced rule programs contain reference state rejects differentiation.
    #[inline]
    pub fn with_reference_discharge<P>(mut self) -> Self
    where
        V: Value<Type: ReferenceDischargeableType<Policy = P> + From<P::Referent>>,
        V::Type: From<ReferenceType<P::Referent>>,
        O: Operation<Type = V::Type> + ReferenceDischargeableOperation<TracingContext<V, O>, P>,
        P: ReferenceDischargePolicy<TracingContext<V, O>>,
        TracingContext<V, O>: StagingContext<Type = V::Type, Constant = V, Operation = O>,
        for<'t> &'t ReferenceType<P::Referent>: TryFrom<&'t V::Type>,
    {
        self.discharger = Some(Arc::new(|program: Program<V, O, Vec<V>, Vec<V>>| {
            program.discharge_references::<P>(0)?.into_program_without_external_references()
        }));
        self
    }

    /// Returns the process-unique identity of this [`CustomRuleDefinition`]. Two definitions may share a name, but
    /// their identities differ even when their rules are otherwise identical.
    #[inline]
    pub fn id(&self) -> u64 {
        self.id
    }

    /// Returns the display label of this [`CustomRuleDefinition`], borrowed without cloning it, which rendering and
    /// diagnostics use. It never identifies the definition: distinct definitions may share it, and the label of a named
    /// computation is the name of its key. Refer to [`Self::with_named_composite`] for more information.
    #[inline]
    pub fn name(&self) -> &str {
        self.name.as_ref()
    }

    /// Returns the [`TracingScope`] (i.e., the named axes, the default mesh, and the enclosing manual axes) in which
    /// the rules of this [`CustomRuleDefinition`] are traced.
    #[inline]
    pub fn scope(&self) -> &TracingScope {
        &self.scope
    }

    /// Returns the named computation that the calls of this [`CustomRuleDefinition`] compute, or [`None`]
    /// for a definition whose identity is its process-unique [`Self::id`] only.
    #[inline]
    pub fn named_composite(&self) -> Option<&NamedComposite<V, O>> {
        self.named_composite.as_ref()
    }

    /// Returns the configured forward mode rule, or [`None`] when no forward mode rule is configured. An explicit
    /// choice to derive the rule from the primal is represented by [`CustomRuleJvp::Derived`].
    #[inline]
    pub fn jvp(&self) -> Option<&CustomRuleJvp<V, O>> {
        self.jvp.as_ref()
    }

    /// Returns the configured reverse mode forward and backward rules, or [`None`] when they are not configured.
    #[inline]
    pub fn vjp(&self) -> Option<&CustomRuleVjp<V, O>> {
        self.vjp.as_ref()
    }

    /// Returns whether reverse mode is configured to defer the forward rule to the backward pass. This flag has no
    /// effect when no reverse mode rules are configured.
    #[inline]
    pub fn deferred_forward(&self) -> bool {
        self.deferred_forward
    }

    /// Returns the retained callback for structurally batching a rule program, or [`None`] when structural batching
    /// support is not configured. The callback aligns outputs to the requested axes and applies the selected
    /// [`CustomRuleBatchedOutputs`] policy to replicated outputs.
    #[allow(clippy::type_complexity)]
    #[inline]
    pub fn structural_batcher(
        &self,
    ) -> Option<
        &(
             dyn 'static
                 + Fn(
            &Program<V, O, Vec<V>, Vec<V>>,
            &[BatchAxis],
            &[Option<BatchAxis>],
            &BatchingLevel<V::Type>,
            CustomRuleBatchedOutputs,
        ) -> Result<(Program<V, O, Vec<V>, Vec<V>>, Vec<BatchAxis>), BatchingError>
                 + Send
                 + Sync
         ),
    > {
        self.structural_batcher.as_deref()
    }

    /// Returns the retained scan constructor for sequential batching, or [`None`] when sequential batching is not
    /// configured. The constructor receives the batch extent, carry count, batch axis sharding, and stacked output
    /// count, and returns the scan operation and its slice index type.
    #[allow(clippy::type_complexity)]
    #[inline]
    pub fn sequential_batching_scan(
        &self,
    ) -> Option<
        &(
             dyn 'static
                 + Fn(usize, usize, &ShardingDimension, usize) -> Result<(O, V::Type), ProgramError>
                 + Send
                 + Sync
         ),
    > {
        self.sequential_batching_scan.as_deref()
    }

    /// Returns the declared batch axes of batched call outputs, or [`None`] when every output defaults to axis 0.
    #[inline]
    pub fn batched_output_axes(&self) -> Option<&[BatchAxis]> {
        self.batched_output_axes.as_deref()
    }

    /// Returns the mesh axes that the retained rules may communicate along, or [`None`] when they are not declared.
    /// Refer to [`Self::with_rule_axes`] for more information.
    #[inline]
    pub fn rule_axes(&self) -> Option<&[String]> {
        self.rule_axes.as_deref()
    }

    /// Returns the configured custom batching rule and its support for derived definitions, or [`None`] when there
    /// is no custom batching rule.
    #[inline]
    pub fn batching_rule(&self) -> Option<&CustomRuleBatching<V, O>> {
        self.batching_rule.as_ref()
    }

    /// Returns the retained callback for discharging a rule program's reference state, or [`None`] when reference
    /// discharge support is not configured. The callback replaces local reference state with explicitly threaded
    /// values and rejects external references.
    #[allow(clippy::type_complexity)]
    #[inline]
    pub fn discharger(
        &self,
    ) -> Option<
        &(
             dyn 'static
                 + Fn(Program<V, O, Vec<V>, Vec<V>>) -> Result<Program<V, O, Vec<V>, Vec<V>>, ProgramError>
                 + Send
                 + Sync
         ),
    > {
        self.discharger.as_deref()
    }

    /// Returns `true` if this [`CustomRuleDefinition`] has a forward mode rule or reverse mode rules.
    #[inline]
    pub fn has_derivative_rules(&self) -> bool {
        self.jvp.is_some() || self.vjp.is_some()
    }

    /// Returns whether any thread is producing an uncached specialization of this definition, which tests typically
    /// use to observe that a failed or reentrant request leaves no production behind.
    #[inline]
    pub fn has_uncached_specializations(&self) -> bool {
        !self.uncached_specializations.lock().expect("custom rule in-flight mutex is poisoned").is_empty()
    }

    /// Returns the internal recursion markers for uncached specialization. Callers must release the lock before
    /// producing a specialization and remove their marker on completion, failure, or unwinding.
    pub(super) fn uncached_specializations(
        &self,
    ) -> &Mutex<HashSet<(ThreadId, CustomRuleSpecializationRequest<V::Type>)>> {
        &self.uncached_specializations
    }

    /// Returns the weak registry of derived definitions. Callers reuse live definitions by key and must not retain a
    /// derived definition strongly in this registry, because each derived definition retains its source.
    pub(super) fn derived_definitions(
        &self,
    ) -> &Mutex<HashMap<CustomRuleDerivedDefinitionKey, Weak<CustomRuleDefinition<V, O>>>> {
        &self.derived_definitions
    }

    /// Returns `program` discharged when `discharged` is set. A program without reference state needs no discharge,
    /// which also makes definitions without discharge support usable for discharged calls whose rules keep no reference
    /// state.
    pub(super) fn discharge_if(
        &self,
        discharged: bool,
        program: Program<V, O, Vec<V>, Vec<V>>,
    ) -> Result<Program<V, O, Vec<V>, Vec<V>>, DifferentiationError>
    where
        V: Value,
        O: Operation<Type = V::Type>,
        TracingContext<V, O>: StagingContext<Type = V::Type, Constant = V, Operation = O>,
    {
        let has_reference_state =
            program.regions().iter().flat_map(|region| region.atoms()).any(|atom| atom.r#type().is_reference());
        if !discharged || !has_reference_state {
            return Ok(program);
        }
        let Some(discharger) = &self.discharger else {
            return Err(ProgramError::UnsupportedOperation {
                message: format!(
                    "{} cannot differentiate a call whose reference state was discharged, because its rule programs \
                     contain reference state and its definition has no reference discharge support",
                    describe_composite(COMPOSITE_OPERATION_NAME, self.name.as_ref()),
                ),
            }
            .into());
        };
        Ok(discharger(program)?)
    }

    /// Validates `program`, which was just traced from this definition's `rule` rule (e.g., `"JVP"` or `"backward"`,
    /// which diagnostics name), against the declaration of its rule axes before the program is cached or used. A
    /// definition without a declaration accepts every rule program. Refer to [`Self::with_rule_axes`] for the checks.
    pub(crate) fn validate_rule_program(
        &self,
        rule: &str,
        program: &Program<V, O, Vec<V>, Vec<V>>,
    ) -> Result<(), ProgramError> {
        match self.rule_validator {
            Some(validator) => validator(self, rule, program),
            None => Ok(()),
        }
    }
}

impl<V: Typed<Type: Eq + Hash> + Parameter, O> Debug for CustomRuleDefinition<V, O> {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mut debug = formatter.debug_struct("CustomRuleDefinition");
        debug.field("name", &self.name);
        if let Some(named_composite) = &self.named_composite {
            debug.field("key", named_composite.key());
        }
        debug
            .field("has_jvp", &matches!(self.jvp, Some(CustomRuleJvp::Rule(_) | CustomRuleJvp::SymbolicZeroRule(_))))
            .field("derives_jvp_from_primal", &matches!(self.jvp, Some(CustomRuleJvp::Derived)))
            .field("has_vjp", &self.vjp.is_some())
            .finish_non_exhaustive()
    }
}

/// Transposes the source program of an unbatched backward-rule specialization with respect to the inputs at
/// `input_indices`, whose cotangents have the provided destination kinds, and returns the transposed program together
/// with the representation of each selected input's cotangent. Structural-zero cotangents (e.g., those that a backward
/// rule declares with [`MaybeZero::Zero`]) are not materialized, so they consume no output of the transposed program
/// and reach the carrier as [`TransposedProgramCotangent::Zero`]s, which contribute nothing to their destinations.
fn transpose_backward_source_program<V, O>(
    program: &Program<V, O, Vec<V>, Vec<V>>,
    input_indices: &[usize],
    destination_kinds: &[CotangentDestinationKind],
) -> Result<(Program<V, O, Vec<V>, Vec<V>>, Vec<TransposedProgramCotangent>), DifferentiationError>
where
    V: Value<Type: DifferentiableType + ReferenceMemberType>,
    O: CustomVjpOperation<V>,
    TracingContext<V, O>: StagingContext<Type = V::Type, Constant = V, Operation = O>,
{
    let transposed = program.entry_region_ref().transpose(input_indices, &[], destination_kinds)?;
    let cotangents = transposed.cotangents().to_vec();
    Ok((Arc::unwrap_or_clone(transposed.into_program()), cotangents))
}

/// Validates `program`, which was just traced from the `rule` rule of `definition`, against the rule axes that
/// `definition` declares (refer to [`CustomRuleDefinition::with_rule_axes`]). No instruction in the region closure
/// of the program, including dormant rule regions, may have an effect that runs once per device (refer to
/// [`device_count_sensitive_effect_class`](crate::EffectsSummary::device_count_sensitive_effect_class)),
/// every mesh axis that one of its instructions communicates along must be declared, and every hidden axis of its
/// instructions must be known and declared. Mesh axes are those of the definition's [`TracingScope`] (i.e., its manual
/// axes and its [`NamedAxis::Mesh`] bindings), while an axis that the scope binds only to a batching level, or does not
/// bind at all, cannot be released by batching a manual region and is therefore not restricted.
pub(crate) fn validate_rule_axes<V, O>(
    definition: &CustomRuleDefinition<V, O>,
    rule: &str,
    program: &Program<V, O, Vec<V>, Vec<V>>,
) -> Result<(), ProgramError>
where
    V: Value<Type: Eq + Hash>,
    O: Operation<Type = V::Type> + CollectiveOperation,
{
    let declared_axes = definition.rule_axes().unwrap_or_default();
    let violation = |reason: String| ProgramError::UnsupportedOperation {
        message: format!(
            "{} {} rule {}, which the rule axes declared with `with_rule_axes` do not allow",
            describe_composite(COMPOSITE_OPERATION_NAME, definition.name()),
            rule,
            reason,
        ),
    };

    // Every device along a manual axis runs its own occurrence of such an effect, and a later transform may activate
    // the dormant rule regions that `Program::effects` excludes, so the whole closure is scanned.
    if let Some(effect_class) = program
        .entry_region_ref()
        .instructions_in_closure()
        .find_map(|(_, instruction)| instruction.operation().effects().summary().device_count_sensitive_effect_class())
    {
        return Err(violation(format!("has the `{effect_class:?}` effect")));
    }

    let scope = definition.scope();
    let is_mesh_axis = |axis_name: &String| {
        scope.manual_axes().iter().any(|(name, _)| name == axis_name)
            || scope
                .named_axes()
                .iter()
                .any(|(name, axis)| name == axis_name && matches!(axis, NamedAxis::Mesh { .. }))
    };
    for (_, instruction) in program.entry_region_ref().instructions_in_closure() {
        let operation = instruction.operation();
        let axes = operation.axes();
        if let Some(axis_name) =
            axes.names().iter().find(|axis_name| is_mesh_axis(axis_name) && !declared_axes.contains(axis_name))
        {
            return Err(violation(format!("communicates along mesh axis `{axis_name}`")));
        }
        match operation.hidden_axes() {
            HiddenAxes::None => {}
            HiddenAxes::Named(axis_names) => {
                if let Some(axis_name) = axis_names.iter().find(|axis_name| !declared_axes.contains(axis_name)) {
                    return Err(violation(format!(
                        "calls `{}`, whose rules may communicate along axis `{}`",
                        operation.name(),
                        axis_name,
                    )));
                }
            }
            HiddenAxes::Unknown => {
                return Err(violation(format!(
                    "calls `{}`, whose rules may communicate along any axis",
                    operation.name(),
                )));
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

    use indoc::indoc;
    use pretty_assertions::assert_eq;

    use crate::arrays::{
        Array, ArrayIrOperation, ArrayIrType, ArrayIrValue, ArrayOperation, ArrayType, DataType, ShardingDimension,
    };
    use crate::axes::{AxisError, NamedAxis};
    use crate::batching::BatchingLevelExtent;
    use crate::differentiation::{CotangentDestinationKind, TransposedProgramCotangent};
    use crate::operations::collectives::axis_index::AxisIndex;
    use crate::operations::composites::rules::registrations::CustomRuleRegistration;
    use crate::operations::composites::rules::specializations::{CustomRuleSource, CustomRuleSpecializer};
    use crate::operations::composites::rules::{
        CustomRuleBackwardSpecializationKey, CustomRuleBatchingLevel, CustomRuleBatchingSpecializationKey,
        CustomRuleDerivationKind, CustomRuleForwardSpecializationKey,
    };
    use crate::operations::composites::tests::{
        MemberDefinition, RuleCounters, TestDefinition, call_jvp, cube_definition,
    };
    use crate::operations::manipulation::conversions::ConvertElementType;
    use crate::operations::references::{ReferenceAddUpdate, ReferenceNew, ReferenceRead};
    use crate::programs::TypeError;

    use super::*;

    /// Returns the specialization key of an unbatched and undischarged call with the provided input and output types,
    /// whose differentiated inputs (i.e., all of them) have the provided tangent activity.
    fn unbatched_key<T>(
        input_types: Vec<T>,
        output_types: Vec<T>,
        tangent_activity: Vec<bool>,
    ) -> CustomRuleForwardSpecializationKey<T> {
        CustomRuleForwardSpecializationKey {
            input_types,
            output_types,
            kept_outputs: None,
            non_differentiated_count: 0,
            tangent_activity,
            levels: Vec::new(),
            discharged: false,
        }
    }

    /// Returns the specialization key of the unbatched backward rule of a call without non-differentiated inputs or
    /// seed extents, whose output seeds have the provided types and whose input cotangents are all returned.
    fn backward_key(
        leading_input_types: Vec<ArrayType>,
        input_tangent_types: Vec<ArrayType>,
        seed_types: Vec<Option<ArrayType>>,
    ) -> CustomRuleBackwardSpecializationKey<ArrayType> {
        CustomRuleBackwardSpecializationKey {
            leading_input_types,
            seed_extent_count: 0,
            destination_kinds: vec![CotangentDestinationKind::Return; input_tangent_types.len()],
            input_tangent_types,
            output_tangent_types: vec![ArrayType::scalar(DataType::F64)],
            seed_types,
            levels: Vec::new(),
            discharged: false,
        }
    }

    /// Returns the specialization key of the custom batching rule of an undischarged call with one `f64[]` input that
    /// is batched along axis 0 over 3 batch items.
    fn batching_key() -> CustomRuleBatchingSpecializationKey<ArrayType> {
        CustomRuleBatchingSpecializationKey {
            level: BatchingLevel::new(BatchingLevelExtent::Static(3), None, ShardingDimension::Replicated),
            boundary_input_types: Vec::new(),
            input_types: vec![ArrayType::new_static(DataType::F64, [3])],
            unbatched_input_types: vec![ArrayType::scalar(DataType::F64)],
            input_axes: vec![BatchAxis::new(0)],
            discharged: false,
        }
    }

    /// Returns the key of the definition derived for the Jacobian-Vector Product (JVP) of a call with one active input
    /// and one output.
    fn jvp_derivation_key() -> CustomRuleDerivedDefinitionKey {
        CustomRuleDerivedDefinitionKey {
            kind: CustomRuleDerivationKind::Jvp,
            input_count: 1,
            active_input_indices: vec![0],
            output_tangent_mask: vec![true],
        }
    }

    /// Returns a definition with the identity batching rule `x ↦ x` and a forward mode rule derived from its primal, so
    /// that the definitions derived from it for the derivatives of its calls have derived batching rules.
    fn identity_batching_definition() -> MemberDefinition {
        MemberDefinition::new("identity")
            .with_jvp_from_primal()
            .with_batching_support()
            .with_batching_rule(|inputs, input_axes, _, _| Ok((inputs.to_vec(), input_axes.to_vec())))
    }

    #[test]
    fn test_composite_attribute_from() {
        assert_eq!(CompositeAttribute::from(true), CompositeAttribute::Boolean(true));
        assert_eq!(CompositeAttribute::from(DataType::F32), CompositeAttribute::DataType(DataType::F32));
        assert_eq!(CompositeAttribute::from(i128::MIN), CompositeAttribute::Integer(i128::MIN));
        assert_eq!(CompositeAttribute::from(i128::MAX), CompositeAttribute::Integer(i128::MAX));
        assert_eq!(CompositeAttribute::from(u64::MAX), CompositeAttribute::Integer(18446744073709551615));
        assert_eq!(CompositeAttribute::from(usize::MAX), CompositeAttribute::Integer(usize::MAX as i128));
        assert_eq!(CompositeAttribute::from(isize::MIN), CompositeAttribute::Integer(isize::MIN as i128));

        // Each structural conversion composes with the scalar conversions, including the full range of a seed.
        assert_eq!(
            CompositeAttribute::from(Some((0.5f64, u64::MAX))),
            CompositeAttribute::Optional(Some(Box::new(CompositeAttribute::Sequence(vec![
                CompositeAttribute::Float(0.5),
                CompositeAttribute::Integer(18446744073709551615),
            ])))),
        );
        assert_eq!(
            CompositeAttribute::from(vec![vec![-1i64], Vec::new()]),
            CompositeAttribute::Sequence(vec![
                CompositeAttribute::Sequence(vec![CompositeAttribute::Integer(-1)]),
                CompositeAttribute::Sequence(Vec::new()),
            ]),
        );
        assert_eq!(
            CompositeAttribute::from(Some(None::<u64>)),
            CompositeAttribute::Optional(Some(Box::new(CompositeAttribute::Optional(None)))),
        );
        assert_ne!(CompositeAttribute::from(3), CompositeAttribute::from(Some(3)));
        assert_ne!(CompositeAttribute::from(None::<u64>), CompositeAttribute::from(Some(None::<u64>)));
    }

    #[test]
    fn test_composite_attribute_from_tuple() {
        // Every supported arity preserves element order, including the empty and singleton tuples.
        let tuples = [
            CompositeAttribute::from(()),
            CompositeAttribute::from((0,)),
            CompositeAttribute::from((0, 1)),
            CompositeAttribute::from((0, 1, 2)),
            CompositeAttribute::from((0, 1, 2, 3)),
            CompositeAttribute::from((0, 1, 2, 3, 4)),
            CompositeAttribute::from((0, 1, 2, 3, 4, 5)),
            CompositeAttribute::from((0, 1, 2, 3, 4, 5, 6)),
            CompositeAttribute::from((0, 1, 2, 3, 4, 5, 6, 7)),
            CompositeAttribute::from((0, 1, 2, 3, 4, 5, 6, 7, 8)),
            CompositeAttribute::from((0, 1, 2, 3, 4, 5, 6, 7, 8, 9)),
            CompositeAttribute::from((0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10)),
            CompositeAttribute::from((0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11)),
        ];
        for (length, attribute) in tuples.into_iter().enumerate() {
            assert_eq!(
                attribute,
                CompositeAttribute::Sequence(
                    (0..length).map(|value| CompositeAttribute::Integer(value as i128)).collect()
                ),
            );
        }

        // Heterogeneous tuples compose recursively with optional values and nested tuples.
        assert_eq!(
            CompositeAttribute::from((true, Some((DataType::F32, 0.5f64, u64::MAX)), None::<()>)),
            CompositeAttribute::Sequence(vec![
                CompositeAttribute::Boolean(true),
                CompositeAttribute::Optional(Some(Box::new(CompositeAttribute::Sequence(vec![
                    CompositeAttribute::DataType(DataType::F32),
                    CompositeAttribute::Float(0.5),
                    CompositeAttribute::Integer(18446744073709551615),
                ])))),
                CompositeAttribute::Optional(None),
            ]),
        );
    }

    #[test]
    fn test_composite_attribute_debug() {
        assert_eq!(format!("{:?}", CompositeAttribute::Float(0.5)), "Float(4602678819172646912)");
        assert_eq!(
            format!("{:?}", CompositeAttribute::from(Some((0.5f64, 7u64)))),
            "Optional(Some(Sequence([Float(4602678819172646912), Integer(7)])))",
        );
        assert_eq!(format!("{:?}", CompositeAttribute::from(Some(None::<u64>))), "Optional(Some(Optional(None)))");
        assert_eq!(
            format!("{:?}", CompositeAttribute::from(vec![true, false])),
            "Sequence([Boolean(true), Boolean(false)])"
        );
        assert_eq!(format!("{:?}", CompositeAttribute::from(DataType::F32)), "DataType(F32)");
    }

    #[test]
    fn test_composite_attribute_display() {
        assert_eq!(CompositeAttribute::from(vec![vec![vec![1usize], vec![0]], vec![]]).to_string(), "[[[1], [0]], []]");
        assert_eq!(CompositeAttribute::DataType(DataType::F32).to_string(), DataType::F32.to_string());
        assert_eq!(CompositeAttribute::Boolean(true).to_string(), "true");
        assert_eq!(CompositeAttribute::Integer(-3).to_string(), "-3");
        assert_eq!(CompositeAttribute::Float(0.25).to_string(), "0.25");
        assert_eq!(CompositeAttribute::Float(-0.0).to_string(), "-0.0");
        assert_eq!(
            CompositeAttribute::Float(f64::from_bits(0x7ff8_0000_0000_0001)).to_string(),
            "nan(0x7ff8000000000001)"
        );
        assert_eq!(CompositeAttribute::from(None::<f64>).to_string(), "none");
        assert_eq!(CompositeAttribute::from(Some(3)).to_string(), "some(3)");
        assert_eq!(CompositeAttribute::from(Some((0.5f64, 7u64))).to_string(), "some([0.5, 7])");
        assert_eq!(CompositeAttribute::from(Some(None::<u64>)).to_string(), "some(none)");
    }

    #[test]
    fn test_composite_attribute_equality_and_hashing() {
        let positive_zero = CompositeAttribute::Float(0.0);
        let negative_zero = CompositeAttribute::Float(-0.0);
        let positive_infinity = CompositeAttribute::Float(f64::INFINITY);
        let negative_infinity = CompositeAttribute::Float(f64::NEG_INFINITY);
        let first_nan = CompositeAttribute::Float(f64::from_bits(0x7ff8_0000_0000_0001));
        let second_nan = CompositeAttribute::Float(f64::from_bits(0x7ff8_0000_0000_0002));
        let attributes = HashSet::from([
            positive_zero.clone(),
            negative_zero.clone(),
            positive_infinity.clone(),
            negative_infinity.clone(),
            first_nan.clone(),
            second_nan.clone(),
            first_nan.clone(),
        ]);
        assert_eq!(attributes.len(), 6);
        assert!(attributes.contains(&positive_zero));
        assert!(attributes.contains(&negative_zero));
        assert!(attributes.contains(&positive_infinity));
        assert!(attributes.contains(&negative_infinity));
        assert!(attributes.contains(&first_nan));
        assert!(attributes.contains(&second_nan));
        assert_ne!(CompositeAttribute::Integer(1), CompositeAttribute::Float(1.0));
        assert_ne!(CompositeAttribute::from(vec![1, 2]), CompositeAttribute::from(vec![2, 1]));
        assert_ne!(CompositeAttribute::from(Vec::<i64>::new()), CompositeAttribute::from(None::<i64>));

        // Bitwise identity applies recursively, including when a NaN is nested inside an optional pair.
        let nested = CompositeAttribute::from(Some((f64::from_bits(0x7ff8_0000_0000_0001), u64::MAX)));
        let repeated = CompositeAttribute::from(Some((f64::from_bits(0x7ff8_0000_0000_0001), u64::MAX)));
        let attributes = HashMap::from([(nested, "dropout")]);
        assert_eq!(attributes.get(&repeated), Some(&"dropout"));
    }

    #[test]
    fn test_composite_attribute_serialization() {
        let nan_a = f64::from_bits(0x7ff8_0000_0000_0001);
        let nan_b = f64::from_bits(0x7ff8_0000_0000_0002);

        // Distinct attributes have distinct encodings, including those that differ only in a NaN payload.
        let attributes = [
            CompositeAttribute::Boolean(true),
            CompositeAttribute::Integer(i128::MIN),
            CompositeAttribute::Integer(i128::MAX),
            CompositeAttribute::Float(-0.0),
            CompositeAttribute::Float(nan_a),
            CompositeAttribute::DataType(DataType::BF16),
            CompositeAttribute::Sequence(vec![
                CompositeAttribute::Boolean(false),
                CompositeAttribute::Float(-0.0),
                CompositeAttribute::Float(nan_b),
            ]),
            CompositeAttribute::Optional(None),
            CompositeAttribute::Optional(Some(Box::new(CompositeAttribute::Sequence(vec![
                CompositeAttribute::Float(nan_a),
                CompositeAttribute::DataType(DataType::F32),
            ])))),
        ];
        let encodings = attributes.iter().map(|attribute| serde_json::to_string(attribute).unwrap());
        assert_eq!(encodings.collect::<HashSet<_>>().len(), attributes.len());

        // Floating-point attributes serialize their exact IEEE 754 `u64` bit patterns.
        assert_eq!(
            serde_json::to_value(CompositeAttribute::Float(-0.0)).unwrap(),
            serde_json::json!({ "Float": (-0.0f64).to_bits() }),
        );
        assert_ne!(
            serde_json::to_value(CompositeAttribute::Float(nan_a)).unwrap(),
            serde_json::to_value(CompositeAttribute::Float(nan_b)).unwrap(),
        );
    }

    #[test]
    fn test_composite_key() {
        let key = CompositeKey::new("ryft.example", 2)
            .with_attribute("causal", true)
            .with_attribute("scale", Some(0.125f64));
        assert_eq!(key.name(), "ryft.example");
        assert_eq!(key.version(), 2);
        assert_eq!(
            key.attributes().iter().map(|(name, value)| (name.as_ref(), value.clone())).collect::<Vec<_>>(),
            vec![("causal", CompositeAttribute::Boolean(true)), ("scale", CompositeAttribute::from(Some(0.125f64))),],
        );
        assert_eq!(key.to_string(), "ryft.example.v2 {causal = true, scale = some(0.125)}");
        assert_eq!(CompositeKey::new("ryft.example", 2).to_string(), "ryft.example.v2");
    }

    #[test]
    fn test_composite_key_equality() {
        // Floating point attributes compare by their IEEE bits, and the version and attribute order are part of the
        // identity.
        let key = |value: f64| CompositeKey::new("ryft.example", 0).with_attribute("x", Some(value));
        let positive_zero = key(0.0);
        let negative_zero = key(-0.0);
        assert_eq!(positive_zero, key(0.0));
        assert_ne!(positive_zero, negative_zero);
        assert_eq!(key(f64::NAN), key(f64::NAN));
        assert_ne!(CompositeKey::new("ryft.example", 0), CompositeKey::new("ryft.example", 1));
        assert_ne!(
            CompositeKey::new("ryft.example", 0)
                .with_attribute("a", CompositeAttribute::Boolean(true))
                .with_attribute("b", CompositeAttribute::Boolean(false)),
            CompositeKey::new("ryft.example", 0)
                .with_attribute("b", CompositeAttribute::Boolean(false))
                .with_attribute("a", CompositeAttribute::Boolean(true)),
        );
        let keys = HashSet::from([positive_zero.clone(), negative_zero.clone(), key(0.0)]);
        assert_eq!(keys.len(), 2);
        assert!(keys.contains(&positive_zero));
        assert!(keys.contains(&negative_zero));
    }

    #[test]
    fn test_composite_key_serialization() {
        let empty_key = CompositeKey::new("ryft.example", 1);
        assert_eq!(
            serde_json::to_value(&empty_key).unwrap(),
            serde_json::json!({
                "name": "ryft.example",
                "version": 1,
                "attributes": [],
            }),
        );

        // Serialization preserves IEEE floating-point bit patterns, attribute order, and data types.
        let complex_key = CompositeKey::new("ryft.example", 3)
            .with_attribute("flag", true)
            .with_attribute("count", -42i128)
            .with_attribute("zero", -0.0f64)
            .with_attribute("nan", f64::from_bits(0x7ff8_0000_0000_0007))
            .with_attribute("data_type", DataType::BF16)
            .with_attribute("nested", Some((0.5f64, None::<i64>)));
        assert_eq!(
            serde_json::to_value(&complex_key).unwrap(),
            serde_json::json!({
                "name": "ryft.example",
                "version": 3,
                "attributes": [
                    ["flag", { "Boolean": true }],
                    ["count", { "Integer": -42 }],
                    ["zero", { "Float": (-0.0f64).to_bits() }],
                    ["nan", { "Float": 0x7ff8_0000_0000_0007u64 }],
                    ["data_type", { "DataType": "BF16" }],
                    ["nested", { "Optional": { "Sequence": [{ "Float": 0.5f64.to_bits() }, { "Optional": null }] } }],
                ],
            }),
        );
    }

    #[test]
    fn test_custom_rule_vjp_forward() {
        // The forward rule of the cube returns its output `x³` followed by the residual `x²`.
        let counters = Arc::new(RuleCounters::default());
        let definition = cube_definition(&counters, false, true);
        let forward = definition.vjp().unwrap().forward();
        let (_, program) = TracingContext::<Array, ArrayOperation<Array>>::trace(
            |primals: Vec<CustomRuleTracer<Array, ArrayOperation<Array>>>| {
                let (outputs, residuals) = forward.apply(&primals)?;
                Ok(outputs.into_iter().chain(residuals).collect::<Vec<_>>())
            },
            vec![ArrayType::scalar(DataType::F64)],
        )
        .unwrap();
        assert_eq!(
            program.to_string(),
            indoc! {"
                lambda %0:f64[] .
                let %1:f64[] = mul %0 %0
                    %2:f64[] = mul %1 %0
                in (%2, %1)
            "}
            .trim_end(),
        );
        assert_eq!(counters.counts(), (0, 1, 0));
    }

    #[test]
    fn test_custom_rule_vjp_backward() {
        // The backward rule keeps the form with which it was configured.
        let counters = Arc::new(RuleCounters::default());
        let pure = cube_definition(&counters, false, true);
        assert!(matches!(pure.vjp().unwrap().backward(), CustomRuleVjpBackward::Pure(_)));
        let symbolic_zero = TestDefinition::new("identity")
            .with_symbolic_zero_vjp(|primals| Ok((primals.to_vec(), Vec::new())), |_, seeds| Ok(seeds.to_vec()));
        assert!(matches!(symbolic_zero.vjp().unwrap().backward(), CustomRuleVjpBackward::PureWithSymbolicZeros(_)));
        let accumulating = TestDefinition::new("identity")
            .with_accumulating_vjp(|primals| Ok((primals.to_vec(), Vec::new())), |_, _, _, _| Ok(()));
        assert!(matches!(accumulating.vjp().unwrap().backward(), CustomRuleVjpBackward::Accumulating(_)));
        assert_eq!(counters.counts(), (0, 0, 0));
    }

    #[test]
    fn test_custom_rule_batching_rule() {
        // A definition's own batching rule is its retained callback (here, the identity along the input batch axes),
        // while a definition derived from it applies a derivative of that rule and retains no callback of its own.
        let registration = CustomRuleRegistration::new(identity_batching_definition());
        let rule = registration.definition().batching_rule().unwrap().rule().unwrap();
        let level = BatchingLevel::new(BatchingLevelExtent::Static(3), None, ShardingDimension::Replicated);
        let mut output_axes = Vec::new();
        let (_, program) = TracingContext::<Array, ArrayOperation<Array>>::trace(
            |inputs: Vec<CustomRuleTracer<Array, ArrayOperation<Array>>>| {
                let (outputs, axes) = rule.apply(&inputs, &[BatchAxis::new(0)], &level, &[])?;
                output_axes = axes;
                Ok(outputs)
            },
            vec![ArrayType::new_static(DataType::F64, [3])],
        )
        .unwrap();
        assert_eq!(output_axes, vec![BatchAxis::new(0)]);
        assert_eq!(
            program.to_string(),
            indoc! {"
                lambda %0:f64[3] .
                in (%0)
            "}
            .trim_end(),
        );
        let derived = registration.reference().derived(jvp_derivation_key()).unwrap();
        assert!(derived.definition().batching_rule().unwrap().rule().is_none());
    }

    #[test]
    fn test_custom_rule_batching_is_derived() {
        // A definition's own batching rule is not derived, while that of a definition derived from it is.
        let registration = CustomRuleRegistration::new(identity_batching_definition());
        assert!(!registration.definition().batching_rule().unwrap().is_derived());
        let derived = registration.reference().derived(jvp_derivation_key()).unwrap();
        assert!(derived.definition().batching_rule().unwrap().is_derived());
    }

    #[test]
    fn test_custom_rule_definition_new() {
        // A new definition has its label and no rules, so every request for a rule is rejected.
        let definition = TestDefinition::new("cube");
        assert_eq!(definition.name(), "cube");
        assert_eq!(definition.scope(), &TracingScope::default());
        assert!(definition.jvp().is_none());
        assert!(definition.vjp().is_none());
        assert!(!definition.deferred_forward());
        assert!(definition.structural_batcher().is_none());
        assert!(definition.sequential_batching_scan().is_none());
        assert_eq!(definition.batched_output_axes(), None);
        assert!(definition.batching_rule().is_none());
        assert!(definition.discharger().is_none());
        let registration = CustomRuleRegistration::new(definition);
        let reference = registration.reference();
        let scalar_type = ArrayType::scalar(DataType::F64);
        let key = unbatched_key(vec![scalar_type.clone()], vec![scalar_type.clone()], vec![true]);
        assert!(matches!(
            reference.jvp_specialization(key.clone()),
            Err(DifferentiationError::Program(ProgramError::UnsupportedOperation { message }))
                if message == "`composite` `cube` has no forward mode (i.e., JVP) rule",
        ));
        assert!(matches!(
            reference.forward_specialization(key),
            Err(DifferentiationError::Program(ProgramError::UnsupportedOperation { message }))
                if message == "`composite` `cube` has no reverse mode forward rule",
        ));
        assert!(matches!(
            reference.backward_specialization(backward_key(
                vec![scalar_type.clone()],
                vec![scalar_type.clone()],
                vec![Some(scalar_type)],
            )),
            Err(DifferentiationError::Program(ProgramError::UnsupportedOperation { message }))
                if message == "`composite_transpose` `cube` has no backward rule",
        ));
        assert!(matches!(
            reference.batching_rule_specialization(batching_key()),
            Err(DifferentiationError::Program(ProgramError::UnsupportedOperation { message }))
                if message == "`composite` `cube` has no custom batching rule",
        ));
        assert!(matches!(
            reference.sequential_batching_scan(3, 0, &ShardingDimension::Replicated, 1),
            Err(DifferentiationError::Program(ProgramError::UnsupportedOperation { message }))
                if message == "`composite` `cube` does not batch its calls sequentially",
        ));
    }

    #[test]
    fn test_custom_rule_definition_with_scope() {
        // Every rule is traced in the scope, so a forward mode rule that scales its tangent by the index along the
        // batch axis `batch` resolves that axis.
        let scope = TracingScope::new(vec![("batch".to_string(), NamedAxis::Batched { size: Some(3) })], None);
        let definition = || {
            MemberDefinition::new("scaled").with_jvp(|primals, tangents| {
                let index = primals[0].context().axis_index("batch")?.convert_element_type(DataType::F64)?;
                Ok((primals.to_vec(), vec![tangents[0].clone() * index]))
            })
        };
        let scalar_type = ArrayType::scalar(DataType::F64);
        let key = unbatched_key(vec![scalar_type.clone()], vec![scalar_type], vec![true]);
        let registration = CustomRuleRegistration::new(definition().with_scope(scope.clone()));
        let specialization = registration.reference().jvp_specialization(key.clone()).unwrap();
        assert_eq!(
            specialization.program.to_string(),
            indoc! {"
                lambda %0:f64[], %1:f64[] .
                let %2:u64[] = axis_index [axis_name=\"batch\"]
                    %3:f64[] = convert_element_type [data_type=f64] %2
                    %4:f64[] = mul %1 %3
                in (%0, %4)
            "}
            .trim_end(),
        );

        // Without the scope, the fresh trace of the rule cannot resolve the batch axis.
        assert!(matches!(
            CustomRuleRegistration::new(definition()).reference().jvp_specialization(key),
            Err(DifferentiationError::Program(ProgramError::Axis(AxisError::UnboundAxisName { name })))
                if name == "batch",
        ));

        // The definitions derived from the definition inherit its scope.
        let registration = CustomRuleRegistration::new(identity_batching_definition().with_scope(scope.clone()));
        let derived = registration.reference().derived(jvp_derivation_key()).unwrap();
        assert_eq!(derived.definition().scope(), &scope);
    }

    #[test]
    fn test_custom_rule_definition_with_jvp() {
        // The rule receives every primal input and one tangent per differentiated input, in which an inactive tangent
        // is a materialized zero that the specialization stages itself.
        let counters = Arc::new(RuleCounters::default());
        let registration = CustomRuleRegistration::new(cube_definition(&counters, true, false));
        let scalar_type = ArrayType::scalar(DataType::F64);
        let specialization = registration
            .reference()
            .jvp_specialization(unbatched_key(vec![scalar_type.clone()], vec![scalar_type], vec![false]))
            .unwrap();
        assert_eq!(
            specialization.program.to_string(),
            indoc! {"
                lambda %0:f64[] .
                let %1:f64[] = zero [type=f64[]]
                    %2:f64[] = mul %0 %0
                    %3:f64[] = mul %2 %0
                    %4:f64[] = mul %2 %1
                in (%3, %4)
            "}
            .trim_end(),
        );
        assert_eq!(counters.counts(), (1, 0, 0));

        // The rule replaces any previously configured forward mode rule, including a JVP derived from the primal.
        let replaced = TestDefinition::new("identity")
            .with_jvp_from_primal()
            .with_jvp(|primals, tangents| Ok((primals.to_vec(), tangents.to_vec())));
        assert!(matches!(replaced.jvp(), Some(CustomRuleJvp::Rule(_))));
    }

    #[test]
    fn test_custom_rule_definition_with_symbolic_zero_jvp() {
        // The rule of `(x, y) ↦ xy` receives the inactive tangents as structural zeros, which it skips, and declares
        // the output tangent a structural zero when every input tangent is one. The specialization materializes that
        // zero at its boundary.
        let zero_tangents = Arc::new(AtomicUsize::new(0));
        let registration = CustomRuleRegistration::new(TestDefinition::new("product").with_symbolic_zero_jvp({
            let zero_tangents = zero_tangents.clone();
            move |primals, tangents| {
                let (x, y) = (&primals[0], &primals[1]);
                let tangent = [(&tangents[0], y), (&tangents[1], x)]
                    .into_iter()
                    .filter_map(|(tangent, factor)| match tangent {
                        MaybeZero::Value(tangent) => Some(tangent.clone() * factor.clone()),
                        MaybeZero::Zero(_) => {
                            zero_tangents.fetch_add(1, Ordering::SeqCst);
                            None
                        }
                    })
                    .reduce(|left, right| left + right);
                let tangent = match tangent {
                    Some(tangent) => MaybeZero::Value(tangent),
                    None => MaybeZero::Zero(x.r#type().into_owned()),
                };
                Ok((vec![x.clone() * y.clone()], vec![tangent]))
            }
        }));
        let scalar_type = ArrayType::scalar(DataType::F64);
        let key = |tangent_activity| {
            unbatched_key(vec![scalar_type.clone(), scalar_type.clone()], vec![scalar_type.clone()], tangent_activity)
        };
        let specialization = registration.reference().jvp_specialization(key(vec![true, false])).unwrap();
        assert_eq!(
            specialization.program.to_string(),
            indoc! {"
                lambda %0:f64[], %1:f64[], %2:f64[] .
                let %3:f64[] = mul %2 %1
                    %4:f64[] = mul %0 %1
                in (%4, %3)
            "}
            .trim_end(),
        );
        assert_eq!(zero_tangents.load(Ordering::SeqCst), 1);
        let specialization = registration.reference().jvp_specialization(key(vec![false, false])).unwrap();
        assert_eq!(
            specialization.program.to_string(),
            indoc! {"
                lambda %0:f64[], %1:f64[] .
                let %2:f64[] = mul %0 %1
                    %3:f64[] = zero [type=f64[]]
                in (%2, %3)
            "}
            .trim_end(),
        );
        assert_eq!(zero_tangents.load(Ordering::SeqCst), 3);
    }

    #[test]
    fn test_custom_rule_definition_with_jvp_from_primal() {
        // A forward mode rule derived from the primal is not traced by the definition. Forward mode differentiates the
        // primal region of each call instead, which computes the true derivative `3x²` of the cube.
        let counters = Arc::new(RuleCounters::default());
        let registration = CustomRuleRegistration::new(cube_definition(&counters, true, false).with_jvp_from_primal());
        let scalar_type = ArrayType::scalar(DataType::F64);
        assert!(matches!(
            registration.reference().jvp_specialization(unbatched_key(
                vec![scalar_type.clone()],
                vec![scalar_type],
                vec![true],
            )),
            Err(DifferentiationError::Program(ProgramError::UnsupportedOperation { message }))
                if message == "`composite` `cube` has no forward mode (i.e., JVP) rule",
        ));
        assert_eq!(
            call_jvp(&registration, Array::scalar(2f64).unwrap(), Array::scalar(1f64).unwrap()),
            Ok((vec![Array::scalar(8f64).unwrap()], vec![Array::scalar(12f64).unwrap()])),
        );
        assert_eq!(counters.counts(), (0, 0, 0));
    }

    #[test]
    fn test_custom_rule_definition_with_vjp() {
        // The backward rule receives one materialized seed per output, so a structural-zero seed reaches it as a zero
        // that the specialization stages itself, which leaves the specialization without a seed input. The rule's
        // cotangent of the differentiated input is `2x²ȳ` with the residual `x²`.
        let counters = Arc::new(RuleCounters::default());
        let registration = CustomRuleRegistration::new(cube_definition(&counters, false, true));
        let scalar_type = ArrayType::scalar(DataType::F64);
        let backward = registration
            .reference()
            .backward_specialization(backward_key(vec![scalar_type.clone()], vec![scalar_type], vec![None]))
            .unwrap();
        assert_eq!(backward.cotangents, vec![TransposedProgramCotangent::Output]);
        assert_eq!(
            backward.program.to_string(),
            indoc! {"
                lambda %0:f64[] .
                let %1:f64[] = zero [type=f64[]]
                    %2:f64[] = mul %0 %1
                    %3:f64[] = add %2 %2
                in (%3)
            "}
            .trim_end(),
        );
        assert_eq!(counters.counts(), (0, 0, 1));
    }

    #[test]
    fn test_custom_rule_definition_with_symbolic_zero_vjp() {
        // The backward rule of `(x, y) ↦ xy` treats `y` as a parameter, declaring its cotangent a structural zero, and
        // returns structural zeros for a structural-zero seed. Structural-zero cotangents consume no program output.
        let registration = CustomRuleRegistration::new(TestDefinition::new("product").with_symbolic_zero_vjp(
            |primals| Ok((vec![primals[0].clone() * primals[1].clone()], vec![primals[1].clone()])),
            |leading_inputs, seeds| {
                let zero = MaybeZero::Zero(leading_inputs[0].r#type().into_owned());
                match &seeds[0] {
                    MaybeZero::Value(seed) => {
                        Ok(vec![MaybeZero::Value(seed.clone() * leading_inputs[0].clone()), zero])
                    }
                    MaybeZero::Zero(_) => Ok(vec![zero.clone(), zero]),
                }
            },
        ));
        let scalar_type = ArrayType::scalar(DataType::F64);
        let key = |seed_type| {
            backward_key(vec![scalar_type.clone()], vec![scalar_type.clone(), scalar_type.clone()], vec![seed_type])
        };
        let backward = registration.reference().backward_specialization(key(Some(scalar_type.clone()))).unwrap();
        assert_eq!(backward.cotangents, vec![TransposedProgramCotangent::Output, TransposedProgramCotangent::Zero]);
        assert_eq!(
            backward.program.to_string(),
            indoc! {"
                lambda %0:f64[], %1:f64[] .
                let %2:f64[] = mul %0 %1
                in (%2)
            "}
            .trim_end(),
        );
        let backward = registration.reference().backward_specialization(key(None)).unwrap();
        assert_eq!(backward.cotangents, vec![TransposedProgramCotangent::Zero, TransposedProgramCotangent::Zero]);
        assert_eq!(
            backward.program.to_string(),
            indoc! {"
                lambda %0:f64[] .
                in ()
            "}
            .trim_end(),
        );
    }

    #[test]
    fn test_custom_rule_definition_with_accumulating_vjp() {
        // The backward rule of the cube submits the contribution `x²ȳ` of its differentiated input to that input's
        // accumulator, which follows the accumulators of the leading inputs (here, the residual `x²`).
        let invocations = Arc::new(AtomicUsize::new(0));
        let registration = CustomRuleRegistration::new(TestDefinition::new("cube").with_accumulating_vjp(
            |primals| {
                let square = primals[0].clone() * primals[0].clone();
                Ok((vec![square.clone() * primals[0].clone()], vec![square]))
            },
            {
                let invocations = invocations.clone();
                move |context, inputs, seeds, accumulators| {
                    invocations.fetch_add(1, Ordering::SeqCst);
                    let (Some(residual), MaybeZero::Value(seed)) = (inputs[0].as_known(), &seeds[0]) else {
                        return Ok(());
                    };
                    accumulators[1].accumulate(context, MaybeZero::Value(residual.clone() * seed.clone()))?;
                    Ok(())
                }
            },
        ));
        let scalar_type = ArrayType::scalar(DataType::F64);
        let backward = registration
            .reference()
            .backward_specialization(backward_key(
                vec![scalar_type.clone()],
                vec![scalar_type.clone()],
                vec![Some(scalar_type)],
            ))
            .unwrap();
        assert_eq!(backward.cotangents, vec![TransposedProgramCotangent::Output]);
        assert_eq!(
            backward.program.to_string(),
            indoc! {"
                lambda %0:f64[], %1:f64[] .
                let %2:f64[] = mul %1 %0
                in (%2)
            "}
            .trim_end(),
        );
        assert_eq!(invocations.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn test_custom_rule_definition_with_deferred_forward_rule() {
        // The deferral applies only to a definition with reverse mode rules, and configuring it traces no rule.
        let counters = Arc::new(RuleCounters::default());
        assert!(
            CustomRuleRegistration::new(cube_definition(&counters, false, true).with_deferred_forward_rule())
                .reference()
                .defers_forward(),
        );
        assert!(!CustomRuleRegistration::new(cube_definition(&counters, false, true)).reference().defers_forward());
        assert!(
            !CustomRuleRegistration::new(cube_definition(&counters, true, false).with_deferred_forward_rule())
                .reference()
                .defers_forward(),
        );
        assert_eq!(counters.counts(), (0, 0, 0));
    }

    #[test]
    fn test_custom_rule_definition_with_batching_support() {
        // A batched specialization structurally batches the specialization traced at the unbatched types, which it
        // shares with unbatched calls, and aligns each output and tangent to the output axes of its level.
        let counters = Arc::new(RuleCounters::default());
        let registration = CustomRuleRegistration::new(cube_definition(&counters, true, false));
        let scalar_type = ArrayType::scalar(DataType::F64);
        let key = CustomRuleForwardSpecializationKey {
            levels: vec![CustomRuleBatchingLevel {
                level: BatchingLevel::new(BatchingLevelExtent::Static(3), None, ShardingDimension::Replicated),
                boundary_input_count: 0,
                input_axes: vec![BatchAxis::new(0)],
                output_axes: vec![BatchAxis::new(0)],
            }],
            ..unbatched_key(vec![scalar_type.clone()], vec![scalar_type.clone()], vec![true])
        };
        let specialization = registration.reference().jvp_specialization(key.clone()).unwrap();
        assert_eq!(specialization.output_axes, vec![BatchAxis::new(0), BatchAxis::new(0)]);
        assert_eq!(
            specialization.program.to_string(),
            indoc! {"
                lambda %0:f64[3], %1:f64[3] .
                let %2:f64[3] = mul %0 %0
                    %3:f64[3] = mul %2 %0
                    %4:f64[3] = mul %2 %1
                in (%3, %4)
            "}
            .trim_end(),
        );
        assert_eq!(counters.counts(), (1, 0, 0));

        // An output that stays mapped while its batched layout requires it to be replicated is rejected, unless the
        // outputs are the cotangents of replicated inputs, which the batcher sums along their batch axis instead.
        let (_, square) = TracingContext::<Array, ArrayOperation<Array>>::trace(
            |inputs: Vec<CustomRuleTracer<Array, ArrayOperation<Array>>>| {
                Ok(vec![inputs[0].clone() * inputs[0].clone()])
            },
            vec![scalar_type],
        )
        .unwrap();
        let batcher = registration.definition().structural_batcher().unwrap();
        let level = BatchingLevel::new(BatchingLevelExtent::Static(3), None, ShardingDimension::Replicated);
        let replicated = [Some(BatchAxis::replicated())];
        assert!(matches!(
            batcher(&square, &[BatchAxis::new(0)], &replicated, &level, CustomRuleBatchedOutputs::Values),
            Err(BatchingError::InvalidBatchMetadata { message })
                if message == "a custom rule output is mapped along axis 0 but its batched layout requires it to be \
                               replicated",
        ));
        let (summed, output_axes) =
            batcher(&square, &[BatchAxis::new(0)], &replicated, &level, CustomRuleBatchedOutputs::Cotangents).unwrap();
        assert_eq!(output_axes, vec![BatchAxis::replicated()]);
        assert_eq!(
            summed.to_string(),
            indoc! {"
                lambda %0:f64[3] .
                let %1:f64[3] = mul %0 %0
                    %2:f64[] = reduce [kind=sum, axes=[0]] %1
                in (%2)
            "}
            .trim_end(),
        );

        // Without batching support, batched calls cannot be differentiated.
        let unsupported = CustomRuleRegistration::new(
            TestDefinition::new("cube").with_jvp(|primals, tangents| Ok((primals.to_vec(), tangents.to_vec()))),
        );
        assert!(matches!(
            unsupported.reference().jvp_specialization(key),
            Err(DifferentiationError::Program(ProgramError::UnsupportedOperation { message }))
                if message == "`composite` `cube` cannot differentiate a batched call because its definition has no \
                               batching support (refer to `CustomRuleDefinition::with_batching_support`)",
        ));
    }

    #[test]
    fn test_custom_rule_definition_with_batched_output_axes() {
        let output_axes = vec![BatchAxis::replicated(), BatchAxis::new(0)];
        let definition = TestDefinition::new("pair")
            .with_batched_output_axes(vec![BatchAxis::new(0), BatchAxis::replicated()])
            .with_batched_output_axes(output_axes.clone());
        assert_eq!(definition.batched_output_axes(), Some(output_axes.as_slice()));
    }

    #[test]
    fn test_custom_rule_definition_with_rule_axes() {
        // A later declaration replaces an earlier one, an empty declaration differs from no declaration, and the
        // definitions derived from a definition inherit its declaration, because their rules derive from its rules.
        let definition = TestDefinition::new("pair").with_rule_axes(["y"]).with_rule_axes(["x", "z"]);
        assert_eq!(definition.rule_axes(), Some(["x".to_string(), "z".to_string()].as_slice()));
        assert_eq!(TestDefinition::new("pair").with_rule_axes(Vec::<String>::new()).rule_axes(), Some([].as_slice()));
        let derived = definition.new_derived("jvp(pair)".to_string(), None);
        assert_eq!(derived.rule_axes(), Some(["x".to_string(), "z".to_string()].as_slice()));
        assert_eq!(TestDefinition::new("pair").new_derived("jvp(pair)".to_string(), None).rule_axes(), None);
    }

    #[test]
    fn test_custom_rule_definition_with_batching_rule() {
        // The rule becomes the definition's own batching rule, which is not broadcast sensitive.
        let definition = MemberDefinition::new("square")
            .with_batching_rule(|inputs, input_axes, _, _| Ok((inputs.to_vec(), input_axes.to_vec())));
        let batching_rule = definition.batching_rule().unwrap();
        assert!(!batching_rule.is_derived());
        assert!(batching_rule.broadcast_sensitivity.is_none());

        // The rule replaces any previously configured batching rule, including the broadcast sensitivity of one.
        let replaced = MemberDefinition::new("identity")
            .with_broadcast_sensitive_batching_rule(|inputs, input_axes, _, _| {
                Ok((inputs.to_vec(), input_axes.to_vec()))
            })
            .with_batching_rule(|inputs, input_axes, _, _| Ok((inputs.to_vec(), input_axes.to_vec())));
        assert!(replaced.batching_rule().unwrap().broadcast_sensitivity.is_none());

        // The rule must declare one batch axis per output.
        let registration = CustomRuleRegistration::new(
            MemberDefinition::new("square").with_batching_rule(|inputs, _, _, _| Ok((inputs.to_vec(), Vec::new()))),
        );
        assert!(matches!(
            registration.reference().batching_rule_specialization(batching_key()),
            Err(DifferentiationError::Program(ProgramError::Type(TypeError::Invalid { message })))
                if message == "`composite` `square` batching rule returned 1 outputs but 0 output batch axes",
        ));
    }

    #[test]
    fn test_custom_rule_definition_with_broadcast_sensitive_batching_rule() {
        // The rule batches calls exactly as a plain batching rule does, and it records the operations with which the
        // derived definitions recover exact per-item tangents (refer to the `CustomRuleDerivation` tests).
        let registration =
            CustomRuleRegistration::new(MemberDefinition::new("square").with_broadcast_sensitive_batching_rule(
                |inputs, input_axes, _, _| Ok((vec![inputs[0].clone() * inputs[0].clone()], input_axes.to_vec())),
            ));
        assert!(registration.definition().batching_rule().unwrap().broadcast_sensitivity.is_some());
        let specialization = registration.reference().batching_rule_specialization(batching_key()).unwrap();
        assert_eq!(specialization.output_axes, vec![BatchAxis::new(0)]);
        assert_eq!(
            specialization.program.to_string(),
            indoc! {"
                lambda %0:f64[3] .
                let %1:f64[3] = mul %0 %0
                in (%1)
            "}
            .trim_end(),
        );
    }

    #[test]
    fn test_custom_rule_definition_with_sequential_batching() {
        // Sequential batching loops over the batch items with a scan that carries the replicated inputs and stacks the
        // outputs, whose body receives an `i64[]` slice index first.
        let definition = MemberDefinition::new("square").with_sequential_batching();
        let scan = definition.sequential_batching_scan().unwrap();
        let (operation, index_type) = scan(3, 1, &ShardingDimension::Replicated, 2).unwrap();
        assert_eq!(operation.to_string(), "scan [carry_count=1, iteration_count=3, reverse=false]");
        assert_eq!(index_type, ArrayType::scalar(DataType::I64));
    }

    #[test]
    fn test_custom_rule_definition_with_reference_discharge() {
        // The JVP rule `(x, ẋ) ↦ (2x, 2ẋ)` keeps local reference state, which the specializations of discharged calls
        // discharge when the definition supports it and keep otherwise.
        let definition = || {
            CustomRuleDefinition::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new("doubled").with_jvp(
                |primals, tangents| {
                    let output = primals[0].reference_new()?;
                    output.add_update(&primals[0])?;
                    let tangent = tangents[0].reference_new()?;
                    tangent.add_update(&tangents[0])?;
                    Ok((vec![output.read()?], vec![tangent.read()?]))
                },
            )
        };
        let scalar_type: ArrayIrType = ArrayType::scalar(DataType::F32).into();
        let key = |discharged| CustomRuleForwardSpecializationKey {
            discharged,
            ..unbatched_key(vec![scalar_type.clone()], vec![scalar_type.clone()], vec![true])
        };
        let supported = CustomRuleRegistration::new(definition().with_reference_discharge());
        let discharged = supported.reference().jvp_specialization(key(true)).unwrap();
        assert_eq!(
            discharged.program.to_string(),
            indoc! {"
                lambda %0:f32[], %1:f32[] .
                let %2:f32[] = add %0 %0
                    %3:f32[] = add %1 %1
                in (%2, %3)
            "}
            .trim_end(),
        );
        let undischarged = supported.reference().jvp_specialization(key(false)).unwrap();
        assert_eq!(
            undischarged.program.to_string(),
            indoc! {"
                lambda %0:f32[], %1:f32[] .
                let %2:ref<f32[]> = reference_new %0
                    () = reference_add_update %2 %0
                    %3:ref<f32[]> = reference_new %1
                    () = reference_add_update %3 %1
                    %4:f32[] = reference_read %2
                    %5:f32[] = reference_read %3
                in (%4, %5)
            "}
            .trim_end(),
        );

        // Without discharge support, the specializations of discharged calls cannot keep the reference state.
        let unsupported = CustomRuleRegistration::new(definition());
        assert!(matches!(
            unsupported.reference().jvp_specialization(key(true)),
            Err(DifferentiationError::Program(ProgramError::UnsupportedOperation { message }))
                if message == "`composite` `doubled` cannot differentiate a call whose reference state was \
                               discharged, because its rule programs contain reference state and its definition has \
                               no reference discharge support",
        ));
    }

    #[test]
    fn test_custom_rule_definition_id() {
        // Equally named definitions are distinct rule sets, and configuring a definition keeps its identity.
        let definition = TestDefinition::new("cube");
        let id = definition.id();
        assert_ne!(TestDefinition::new("cube").id(), id);
        assert_eq!(definition.with_jvp_from_primal().id(), id);
    }

    #[test]
    fn test_custom_rule_definition_name() {
        // The label is the one with which the definition was created, whether from a static or an owned string.
        assert_eq!(TestDefinition::new("cube").name(), "cube");
        assert_eq!(TestDefinition::new(String::from("square")).name(), "square");
    }

    #[test]
    fn test_custom_rule_definition_scope() {
        let scope = TracingScope::new(vec![("batch".to_string(), NamedAxis::Batched { size: Some(3) })], None);
        assert_eq!(TestDefinition::new("cube").scope(), &TracingScope::default());
        assert_eq!(TestDefinition::new("cube").with_scope(scope.clone()).scope(), &scope);
    }

    #[test]
    fn test_custom_rule_definition_jvp() {
        // The forward mode rule keeps the form with which it was configured.
        let counters = Arc::new(RuleCounters::default());
        assert!(TestDefinition::new("cube").jvp().is_none());
        assert!(matches!(cube_definition(&counters, true, false).jvp(), Some(CustomRuleJvp::Rule(_))));
        assert!(matches!(
            TestDefinition::new("identity")
                .with_symbolic_zero_jvp(|primals, tangents| Ok((primals.to_vec(), tangents.to_vec())))
                .jvp(),
            Some(CustomRuleJvp::SymbolicZeroRule(_)),
        ));
        assert!(matches!(TestDefinition::new("cube").with_jvp_from_primal().jvp(), Some(CustomRuleJvp::Derived)));
        assert_eq!(counters.counts(), (0, 0, 0));
    }

    #[test]
    fn test_custom_rule_definition_vjp() {
        // A definition has reverse mode rules only once they are configured, whether or not it has a forward mode rule.
        let counters = Arc::new(RuleCounters::default());
        assert!(cube_definition(&counters, true, false).vjp().is_none());
        assert!(cube_definition(&counters, false, true).vjp().is_some());
        assert_eq!(counters.counts(), (0, 0, 0));
    }

    #[test]
    fn test_custom_rule_definition_deferred_forward() {
        // The deferral is recorded even for a definition without reverse mode rules, on which it has no effect.
        assert!(!TestDefinition::new("cube").deferred_forward());
        assert!(TestDefinition::new("cube").with_deferred_forward_rule().deferred_forward());
    }

    #[test]
    fn test_custom_rule_definition_structural_batcher() {
        assert!(TestDefinition::new("cube").structural_batcher().is_none());
        assert!(TestDefinition::new("cube").with_batching_support().structural_batcher().is_some());
    }

    #[test]
    fn test_custom_rule_definition_sequential_batching_scan() {
        assert!(MemberDefinition::new("square").sequential_batching_scan().is_none());
        assert!(MemberDefinition::new("square").with_sequential_batching().sequential_batching_scan().is_some());
    }

    #[test]
    fn test_custom_rule_definition_batched_output_axes() {
        let output_axes = vec![BatchAxis::new(0), BatchAxis::replicated()];
        assert_eq!(TestDefinition::new("pair").batched_output_axes(), None);
        let definition = TestDefinition::new("pair").with_batched_output_axes(output_axes.clone());
        assert_eq!(definition.batched_output_axes(), Some(output_axes.as_slice()));
    }

    #[test]
    fn test_custom_rule_definition_rule_axes() {
        assert_eq!(TestDefinition::new("pair").rule_axes(), None);
        assert_eq!(TestDefinition::new("pair").with_rule_axes(["x"]).rule_axes(), Some(["x".to_string()].as_slice()));
    }

    #[test]
    fn test_custom_rule_definition_batching_rule() {
        assert!(identity_batching_definition().batching_rule().is_some());
        assert!(MemberDefinition::new("identity").with_batching_support().batching_rule().is_none());
    }

    #[test]
    fn test_custom_rule_definition_discharger() {
        let definition = CustomRuleDefinition::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new("doubled");
        assert!(definition.discharger().is_none());
        assert!(definition.with_reference_discharge().discharger().is_some());
    }

    #[test]
    fn test_custom_rule_definition_has_derivative_rules() {
        // Forward mode rules, including one derived from the primal, and reverse mode rules are derivative rules, while
        // batching rules are not.
        let counters = Arc::new(RuleCounters::default());
        assert!(!cube_definition(&counters, false, false).has_derivative_rules());
        assert!(cube_definition(&counters, true, false).has_derivative_rules());
        assert!(cube_definition(&counters, false, true).has_derivative_rules());
        assert!(TestDefinition::new("cube").with_jvp_from_primal().has_derivative_rules());
        assert!(
            !TestDefinition::new("identity")
                .with_batching_rule(|inputs, input_axes, _, _| Ok((inputs.to_vec(), input_axes.to_vec())))
                .has_derivative_rules(),
        );
        assert_eq!(counters.counts(), (0, 0, 0));
    }

    #[test]
    fn test_custom_rule_definition_has_uncached_specializations() {
        // A specialization that is requested after the registration handle was dropped is produced without a cache,
        // so it is in flight while its rule is traced, and it is no longer in flight once it was produced.
        let observed = Arc::new(AtomicBool::new(false));
        let registration = CustomRuleRegistration::new_cyclic(|this| {
            let (this, observed) = (this.clone(), observed.clone());
            TestDefinition::new("identity").with_jvp(move |primals, tangents| {
                observed.store(this.upgrade()?.definition().has_uncached_specializations(), Ordering::SeqCst);
                Ok((primals.to_vec(), tangents.to_vec()))
            })
        });
        let reference = registration.reference();
        let scalar_type = ArrayType::scalar(DataType::F64);
        let key = unbatched_key(vec![scalar_type.clone()], vec![scalar_type], vec![true]);
        reference.jvp_specialization(key.clone()).unwrap();
        assert!(!observed.load(Ordering::SeqCst));
        assert!(!reference.definition().has_uncached_specializations());
        drop(registration);
        reference.jvp_specialization(key).unwrap();
        assert!(observed.load(Ordering::SeqCst));
        assert!(!reference.definition().has_uncached_specializations());
    }

    #[test]
    fn test_custom_rule_definition_debug() {
        // The rendering names the definition and summarizes its derivative rules.
        let counters = Arc::new(RuleCounters::default());
        assert_eq!(
            format!("{:?}", TestDefinition::new("cube")),
            "CustomRuleDefinition { name: \"cube\", has_jvp: false, derives_jvp_from_primal: false, has_vjp: false, \
             .. }",
        );
        assert_eq!(
            format!("{:?}", cube_definition(&counters, true, true)),
            "CustomRuleDefinition { name: \"cube\", has_jvp: true, derives_jvp_from_primal: false, has_vjp: true, \
             .. }",
        );
        assert_eq!(
            format!("{:?}", TestDefinition::new("cube").with_jvp_from_primal()),
            "CustomRuleDefinition { name: \"cube\", has_jvp: false, derives_jvp_from_primal: true, has_vjp: false, \
             .. }",
        );
    }
}
