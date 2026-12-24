use std::borrow::Cow;
use std::hash::{Hash, Hasher};
use std::sync::{Arc, LazyLock};

use serde::Serialize;

use ryft_core::{
    ArrayType, DeviceMesh, Dimension, DimensionBounds, DimensionValue, DimensionVariable, DispatchInputs,
    DispatchKeyDifference, ProgramError, ReferenceType, RegionKey, Shape, Sharding, SpecializationCache, Typed,
};

use crate::compilation::domains::apply_shardings;
use crate::compilation::options::{CompilationOptions, InputExtentBucketing, PjrtCompilationOptionsExtension};
use crate::compilation::persistence::{PersistentArraySignature, PersistentInvocationMetadata};
use crate::compilation::programs::LoweredProgram;
use crate::compilation::{BoundarySide, CompilationError};
use crate::sessions::targets::TargetIdentity;
use crate::{Constant, Error, Operation, Type, Value};

/// Version of the schema used by canonical compilation keys.
const PERSISTENT_KEY_SCHEMA_VERSION: u32 = 1;

/// Build identity shared by lowering, cache keys, and executable compatibility validation.
pub(crate) static COMPILER_IDENTITY: LazyLock<String> = LazyLock::new(|| {
    format!(
        "ryft-xla/{}/openxla/{}-{}/jax/{}",
        env!("CARGO_PKG_VERSION"),
        ryft_xla_sys::XLA_COMMIT,
        ryft_xla_sys::XLA_BUILD,
        ryft_xla_sys::JAX_COMMIT,
    )
});

/// Opaque key of a retained Just-In-Time (JIT) compilation specialization, derived by [`Session`](crate::Session).
/// Exact dispatch preserves nominal [`DimensionVariable`] identity and shares its type slice with the effective staged
/// signature, so keying a call costs no deep type clone. Dispatch with [`InputExtentBucketing`] instead uses a
/// structural signature over allocation bounds, numbering dimension variables by first occurrence. Calls routed to the
/// same bucket share one staged and compiled specialization. Bucketed keys exclude diagnostic names, which survive only
/// in the effective staged types. Bucketing with [static shapes](InputExtentBucketing::with_static_shapes) creates no
/// dimension variables and dispatches exactly on the types at the bounds.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct DispatchKey {
    /// Signature component of this key.
    kind: DispatchKeyKind,

    /// Runtime placements of the public inputs of an executable specialization whose inputs are placed over auto mesh
    /// axes, which their types never record and which the input placements of its [`CompilationOptions`] carry, or
    /// [`None`] when no input is.
    placements: Option<Arc<[Option<Sharding>]>>,
}

impl DispatchKey {
    /// Creates a [`DispatchKey`] without runtime placements.
    fn new(kind: DispatchKeyKind) -> Self {
        Self { kind, placements: None }
    }

    /// Derives the retained dispatch key, the effective staged input types, and any
    /// options specialized on input placements for one dispatch request. This function implements
    /// [`CompilationDomain::dispatch_signature`](ryft_core::CompilationDomain::dispatch_signature)
    /// for [`Session`](crate::Session).
    pub(super) fn signature(
        inputs: DispatchInputs<'_, Value>,
        options: &CompilationOptions,
    ) -> Result<(Self, Arc<[Type]>, Option<CompilationOptions>), Error> {
        let mut inputs = match inputs {
            DispatchInputs::Call(mut inputs) => {
                // Available runtime values inform the staged types. The enclosing call determines actual placement.
                for (input_type, input) in &mut inputs {
                    if let (Type::Array(array_type), Some(Value::Array(array))) = (&*input_type, *input)
                        && let Some(relocated_type) = array.relocatable_input_type(array_type)
                    {
                        *input_type = Type::Array(relocated_type);
                    }
                }
                let (key, input_types) = normalize_dispatch_signature(inputs, options, None)?;
                return Ok((key, input_types, None));
            }
            DispatchInputs::Values(inputs) => inputs,
        };

        // A relocatable input is specialized for the same type as in a staged call. The executable signature for
        // other inputs records runtime placements that name auto mesh axes, which the input types omit.
        let mut placements = None::<Vec<Option<Sharding>>>;
        for (index, (input_type, input)) in inputs.iter_mut().enumerate() {
            let placement = match (*input, &*input_type) {
                (Value::Array(array), Type::Array(array_type)) => match array.relocatable_input_type(array_type) {
                    Some(relocated_type) => {
                        *input_type = Type::Array(relocated_type);
                        None
                    }
                    None => array.sharding().references_auto_axis().then(|| array.sharding().clone()),
                },
                (Value::Array(array), _) => array.sharding().references_auto_axis().then(|| array.sharding().clone()),
                _ => None,
            };

            match (placement, &mut placements) {
                (Some(placement), placements) => {
                    placements.get_or_insert_with(|| vec![None; index]).push(Some(placement))
                }
                (None, Some(placements)) => placements.push(None),
                (None, None) => {}
            }
        }

        let (key, input_types) = normalize_dispatch_signature(inputs, options, options.input_extent_bucketing())?;
        let Some(placements) = placements.filter(|_| options.input_shardings().is_none()) else {
            return Ok((key, input_types, None));
        };
        let placements: Arc<[_]> = placements.into();
        let options = options.clone().with_input_placements(Arc::clone(&placements));
        Ok((Self { placements: Some(placements), ..key }, input_types, Some(options)))
    }

    /// Describes the ways in which this key differs from a `retained` key,
    /// for the explanations of dispatch misses that [`Session`](crate::Session) produces through
    /// [`CompilationDomain::dispatch_key_differences`](ryft_core::CompilationDomain::dispatch_key_differences). Exact
    /// keys report each input whose type differs, including types that render identically but differ in the identities
    /// of their dimension variables, which [`ArrayType`] equality compares. Bucketed keys report the carriers, ranks,
    /// and bucket bounds that differ for each input, and a different pattern of variable sharing. Keys under different
    /// dispatch policies report only that difference. Each input whose runtime placement over auto mesh axes differs
    /// is reported as well.
    pub(super) fn differences(&self, retained: &Self) -> Vec<DispatchKeyDifference> {
        let mut differences = Vec::new();
        match (&self.kind, &retained.kind) {
            (DispatchKeyKind::Exact(input_types), DispatchKeyKind::Exact(retained_input_types)) => {
                for (index, (input_type, retained_input_type)) in
                    input_types.iter().zip(retained_input_types.iter()).enumerate()
                {
                    if input_type == retained_input_type {
                        continue;
                    }

                    let (rendered, retained_rendered) = (input_type.to_string(), retained_input_type.to_string());

                    let description = if rendered == retained_rendered {
                        format!(
                            "the type is `{rendered}` now and before, but with different dimension variable identities",
                        )
                    } else {
                        format!("the type is `{rendered}` now and `{retained_rendered}` before")
                    };

                    differences.push(DispatchKeyDifference::new(Some(index), description));
                }

                if input_types.len() != retained_input_types.len() {
                    differences.push(DispatchKeyDifference::new(
                        None,
                        format!("there are {} inputs now and {} before", input_types.len(), retained_input_types.len()),
                    ));
                }
            }
            (DispatchKeyKind::Bucketed(signature), DispatchKeyKind::Bucketed(retained_signature)) => {
                let render_dimension =
                    |signature: &BucketedDispatchSignature, dimension: &BucketedDimensionKey| match dimension {
                        BucketedDimensionKey::Static(extent) => format!("{extent}"),
                        BucketedDimensionKey::Variable(index) => {
                            let (lower, upper) = signature.variables[*index];
                            DimensionBounds::new(lower, upper).unwrap().to_string()
                        }
                    };

                let mut bounds_agree = true;
                for (index, (input, retained_input)) in
                    signature.input_types.iter().zip(&retained_signature.input_types).enumerate()
                {
                    if input.carrier != retained_input.carrier {
                        bounds_agree = false;
                        differences.push(DispatchKeyDifference::new(
                            Some(index),
                            format!(
                                "the type without its shape is `{}` now and `{}` before",
                                input.carrier, retained_input.carrier,
                            ),
                        ));
                    }

                    if input.dimensions.len() != retained_input.dimensions.len() {
                        bounds_agree = false;
                        differences.push(DispatchKeyDifference::new(
                            Some(index),
                            format!(
                                "the rank is {} now and {} before",
                                input.dimensions.len(),
                                retained_input.dimensions.len(),
                            ),
                        ));
                        continue;
                    }

                    for (axis, (dimension, retained_dimension)) in
                        input.dimensions.iter().zip(&retained_input.dimensions).enumerate()
                    {
                        let (bounds, retained_bounds) = (
                            render_dimension(signature, dimension),
                            render_dimension(retained_signature, retained_dimension),
                        );
                        if bounds != retained_bounds {
                            bounds_agree = false;
                            differences.push(DispatchKeyDifference::new(
                                Some(index),
                                format!("axis {axis} is bucketed to `{bounds}` now and `{retained_bounds}` before"),
                            ));
                        }
                    }
                }

                if signature.input_types.len() != retained_signature.input_types.len() {
                    differences.push(DispatchKeyDifference::new(
                        None,
                        format!(
                            "there are {} inputs now and {} before",
                            signature.input_types.len(),
                            retained_signature.input_types.len(),
                        ),
                    ));
                } else if bounds_agree && signature != retained_signature {
                    // Equal carriers and bounds leave only the variable indices, which record which axes share one
                    // dimension variable.
                    differences.push(DispatchKeyDifference::new(
                        None,
                        "the inputs share dimension variables across their axes differently now than before",
                    ));
                }
            }
            (DispatchKeyKind::Exact(_), DispatchKeyKind::Bucketed(_)) => {
                differences
                    .push(DispatchKeyDifference::new(None, "the dispatch policy is exact now and bucketed before"));
            }
            (DispatchKeyKind::Bucketed(_), DispatchKeyKind::Exact(_)) => {
                differences
                    .push(DispatchKeyDifference::new(None, "the dispatch policy is bucketed now and exact before"));
            }
        }

        if self.placements != retained.placements {
            let placement = |placements: &Option<Arc<[Option<Sharding>]>>, index: usize| {
                placements.as_ref().and_then(|placements| placements.get(index).cloned().flatten())
            };

            let input_count = [&self.placements, &retained.placements]
                .into_iter()
                .flatten()
                .map(|placements| placements.len())
                .max()
                .unwrap_or_default();

            for index in 0..input_count {
                let (placement, retained_placement) =
                    (placement(&self.placements, index), placement(&retained.placements, index));
                if placement != retained_placement {
                    let render = |placement: Option<Sharding>| {
                        placement.map_or_else(|| "none".to_string(), |placement| format!("`{placement}`"))
                    };

                    differences.push(DispatchKeyDifference::new(
                        Some(index),
                        format!(
                            "the runtime placement over auto mesh axes is {} now and {} before",
                            render(placement),
                            render(retained_placement),
                        ),
                    ));
                }
            }
        }

        differences
    }
}

/// Internal representation of [`DispatchKey`].
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
enum DispatchKeyKind {
    /// Exact runtime abstract signature used when bucketing is disabled, shared with the effective staged types.
    Exact(Arc<[Type]>),

    /// Bounded signature using canonical variable indices when bucketing is enabled.
    Bucketed(BucketedDispatchSignature),
}

/// Bounded input signature with dimension variables numbered by first occurrence, used as the key of retained dispatch.
/// Dimension variables are numbered by first occurrence across the whole input signature under [`DimensionVariable`]
/// identity, and only their bounds are retained. Two bucketed signatures are therefore equal exactly when they agree on
/// every input's data type, layout, sharding, memory space, rank, static extent of each axis, and pattern of variable
/// sharing across axes with matching bounds, regardless of how the variables are named.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct BucketedDispatchSignature {
    /// `(lower, upper)` bounds of each distinct dimension variable, in the order of their first occurrence.
    variables: Vec<(usize, Option<usize>)>,

    /// Bucketed input array types with their shapes rewritten into patterns of variable indices.
    input_types: Vec<BucketedArrayTypeKey>,
}

/// Exact process-local compilation key for an XLA lowering. This key carries the complete StableHLO computation and
/// the executable contract retained by [`LoweredProgram`]. Equal keys share a native executable. Each invocation
/// retains its own device assignment and dimension identities. Dynamic dimensions are numbered by first occurrence,
/// so diagnostic variable names do not affect identity. Compilation options, shardings, committed outputs, target
/// facts, runtime requirements, and effect metadata remain part of the key. This complete compilation identity is
/// distinct from a [`DispatchKey`], which selects a retained specialization.
///
/// The session's in-memory cache requires an exact match of the invocation contract. Disk caching and artifact
/// exchange use [`LoweredProgram::persistent_compilation_key`] to identify executables across processes and runs.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct CompilationKey(Arc<[u8]>);

impl CompilationKey {
    /// Returns the complete canonical compilation contract, compared and hashed without reducing it to a fingerprint.
    #[inline]
    pub fn bytes(&self) -> &[u8] {
        &self.0
    }
}

impl LoweredProgram {
    /// Encodes the complete compilation contract as a deterministic in-memory cache key.
    ///
    /// # Errors
    ///
    /// Returns [`ProgramError::UnsupportedOperation`] for a program without a target identity,
    /// and [`CompilationError::EncodingFailed`] when the key cannot be encoded.
    pub fn compilation_key(&self) -> Result<CompilationKey, Error> {
        let identity = self.required_identity()?;
        let compilation_options = self.invocation().pjrt_compilation_options().encode_canonical();
        let bytes = self.compute_compilation_key(identity, self.stable_hlo(), compilation_options.as_slice(), false)?;
        Ok(CompilationKey(bytes.into()))
    }

    /// Encodes the compilation contract that addresses executables on disk and in artifact exchanges. The key uses
    /// the digest of the module without debug locations and canonicalizes diagnostic-only compiler options and flags.
    /// Lowerings that differ only in diagnostics share one entry whose executable carries the debug metadata of the
    /// lowering that wrote it. Where executables can run on other devices of the same kinds, the key identifies the
    /// mesh and device assignment by position. Loading binds the executable to the requesting devices.
    ///
    /// # Errors
    ///
    /// Returns [`ProgramError::UnsupportedOperation`] for a program without a target identity,
    /// and [`CompilationError::EncodingFailed`] when the key cannot be encoded.
    pub fn persistent_compilation_key(&self) -> Result<Vec<u8>, Error> {
        let identity = self.required_identity()?;
        let positional_devices = identity.identifies_devices_by_position();
        let compilation_options = self.invocation().pjrt_compilation_options().encode_persistent(positional_devices);
        let location_free_digest = hex::encode(self.digest());
        self.compute_compilation_key(
            identity,
            &location_free_digest,
            compilation_options.as_slice(),
            positional_devices,
        )
    }

    /// Encodes the shared wire record for the selected module representation, options, and device identity policy.
    fn compute_compilation_key(
        &self,
        identity: &TargetIdentity,
        module: &str,
        compilation_options: &[u8],
        positional_devices: bool,
    ) -> Result<Vec<u8>, Error> {
        let invocation = self.invocation();
        let key = PersistentKey {
            schema_version: PERSISTENT_KEY_SCHEMA_VERSION,
            module,
            compilation_options,
            signature: PersistentArraySignature::encode(
                invocation.logical_input_types(),
                invocation.logical_output_types(),
                true,
            )?,
            invocation: PersistentInvocationMetadata::encode(invocation, positional_devices)?,
            identity,
            kernel_runtimes: invocation
                .kernel_runtimes()
                .iter()
                .map(|runtime| runtime.provider().identifier())
                .collect(),
        };
        serde_json::to_vec(&key).map_err(|error| {
            Error::Compilation(CompilationError::EncodingFailed {
                reason: format!("persistent compilation key: {error}"),
            })
        })
    }
}

/// Common view of an owned [`EagerDispatchKey`] and a borrowed [`EagerDispatchQuery`]. Both forms are compared and
/// hashed through `dyn EagerDispatchKeyView`, so that equal keys and queries hash alike and an owned key can be
/// [borrowed](std::borrow::Borrow) as a view for lookups in the eager dispatch cache.
trait EagerDispatchKeyView {
    /// Returns the applied operation.
    fn operation(&self) -> &Operation;

    /// Returns the keys of the regions attached to the application, in the order that the operation defines.
    fn regions(&self) -> &[RegionKey<Constant, Operation>];

    /// Returns the number of inputs of the application.
    fn input_count(&self) -> usize;

    /// Returns the input at `index`, which must be smaller than [`Self::input_count`].
    fn input(&self, index: usize) -> EagerDispatchInputRef<'_>;

    /// Returns the mesh that the eager lowering compiles against, if it is not derived from the operation alone.
    fn mesh(&self) -> Option<&DeviceMesh>;
}

impl PartialEq for dyn EagerDispatchKeyView + '_ {
    fn eq(&self, other: &Self) -> bool {
        self.operation() == other.operation()
            && self.regions() == other.regions()
            && self.input_count() == other.input_count()
            && (0..self.input_count()).all(|index| self.input(index) == other.input(index))
            && self.mesh() == other.mesh()
    }
}

impl Eq for dyn EagerDispatchKeyView + '_ {}

impl Hash for dyn EagerDispatchKeyView + '_ {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.operation().hash(state);
        self.regions().hash(state);
        self.input_count().hash(state);
        (0..self.input_count()).for_each(|index| self.input(index).hash(state));
        self.mesh().hash(state);
    }
}

/// Key of the eager dispatch cache of a [`Session`](crate::Session), which maps one eager operation application
/// directly to its compiled program so that a repeated application skips tracing, lowering, and the construction of
/// compilation keys. The key must capture everything that the eager lowering reads besides the session itself, whose
/// client, and thus [`Target`](crate::Target), is fixed. That is the operation including all of its attributes, the
/// contents of every attached region (e.g., of `condition`, `while`, `scan`, `call`, or `shard_map` operations), the
/// runtime type of every array input including its sharding, the extent of every dimension input, because eager binding
/// bakes dimension inputs into the traced program as constants, and the device mesh that the lowering compiles against.
/// The default compilation options of the session are immutable, so they are not part of the key. Attached regions are
/// keyed by their contents, as [`RegionKey`] describes, so applications whose closures are traced afresh on every call
/// still hit the cache when they trace to the same regions. Instruction provenance is not part of a [`RegionKey`], so
/// applications that differ only in provenance share one compiled program, whose debug locations are those of the first
/// application.
///
/// Keys are compared and hashed through [`EagerDispatchKeyView`], which they share with the borrowed
/// [`EagerDispatchQuery`] that eager dispatch uses to look up hits. Cache hits skip tracing and lowering while
/// execution still uses the invoking session's effect scope and runtime resources.
#[derive(Clone)]
pub(crate) struct EagerDispatchKey {
    /// Applied operation, compared and hashed with all of its attributes.
    operation: Operation,

    /// Keys of the regions attached to the application, in the order that the operation defines.
    regions: Arc<[RegionKey<Constant, Operation>]>,

    /// Inputs of the application, in order.
    inputs: Arc<[EagerDispatchInput]>,

    /// Mesh that eager lowering compiles against when it is not derived from the operation alone. It is the mesh of
    /// the first array input if there is one, and otherwise the mesh of the session, if it has one. It is [`None`]
    /// only for an operation without array inputs in a session without a mesh, whose mesh is then determined by the
    /// operation and the session's client.
    mesh: Option<DeviceMesh>,
}

impl EagerDispatchKey {
    /// Creates the owned key of one eager operation application after a borrowed lookup misses.
    /// `inputs` contains only arrays and dimensions admitted by the caller.
    #[inline]
    pub(crate) fn new(
        operation: Operation,
        regions: Arc<[RegionKey<Constant, Operation>]>,
        inputs: &[Value],
        mesh: Option<DeviceMesh>,
    ) -> Self {
        let inputs = inputs
            .iter()
            .map(|input| match EagerDispatchInputRef::for_value(input) {
                EagerDispatchInputRef::Array(r#type, sharding) => {
                    EagerDispatchInput::Array(r#type.into_owned(), sharding.clone())
                }
                EagerDispatchInputRef::Dimension(dimension) => EagerDispatchInput::Dimension(dimension.clone()),
            })
            .collect();
        Self { operation, regions, inputs, mesh }
    }
}

impl PartialEq for EagerDispatchKey {
    fn eq(&self, other: &Self) -> bool {
        (self as &dyn EagerDispatchKeyView) == (other as &dyn EagerDispatchKeyView)
    }
}

impl Eq for EagerDispatchKey {}

impl Hash for EagerDispatchKey {
    fn hash<H: Hasher>(&self, state: &mut H) {
        (self as &dyn EagerDispatchKeyView).hash(state);
    }
}

impl EagerDispatchKeyView for EagerDispatchKey {
    fn operation(&self) -> &Operation {
        &self.operation
    }

    fn regions(&self) -> &[RegionKey<Constant, Operation>] {
        &self.regions
    }

    fn input_count(&self) -> usize {
        self.inputs.len()
    }

    fn input(&self, index: usize) -> EagerDispatchInputRef<'_> {
        match &self.inputs[index] {
            EagerDispatchInput::Array(r#type, sharding) => {
                EagerDispatchInputRef::Array(Cow::Borrowed(r#type), sharding)
            }
            EagerDispatchInput::Dimension(dimension) => EagerDispatchInputRef::Dimension(dimension),
        }
    }

    fn mesh(&self) -> Option<&DeviceMesh> {
        self.mesh.as_ref()
    }
}

impl<'o> std::borrow::Borrow<dyn EagerDispatchKeyView + 'o> for EagerDispatchKey {
    fn borrow(&self) -> &(dyn EagerDispatchKeyView + 'o) {
        self
    }
}

/// One input of an [`EagerDispatchKey`].
#[derive(Clone)]
enum EagerDispatchInput {
    /// Array input, keyed by its runtime [`ArrayType`], including its sharding, and by its runtime placement, which
    /// also covers the auto mesh axes that its type never records.
    Array(ArrayType, Sharding),

    /// Dimension input, keyed by its extent, which is how [`DimensionValue`]s compare.
    Dimension(DimensionValue),
}

/// Borrowed form of one [`EagerDispatchInput`], which owned keys and borrowed queries compare and hash alike.
#[derive(PartialEq, Eq, Hash)]
enum EagerDispatchInputRef<'o> {
    /// Array input, keyed by its runtime [`ArrayType`], including its sharding, and by its runtime placement.
    Array(Cow<'o, ArrayType>, &'o Sharding),

    /// Dimension input, keyed by its extent, which is how [`DimensionValue`]s compare.
    Dimension(&'o DimensionValue),
}

impl<'o> EagerDispatchInputRef<'o> {
    /// Returns the key input for an admitted eager array or dimension value.
    fn for_value(input: &'o Value) -> Self {
        match input {
            Value::Array(array) => Self::Array(array.r#type(), array.sharding()),
            Value::Dimension(dimension) => Self::Dimension(dimension.value()),
            Value::Reference(_) => unreachable!("reference inputs are rejected before the dispatch cache lookup"),
        }
    }
}

/// Borrowed [`EagerDispatchKey`] over the inputs of one eager application, used to look up cache hits without building
/// an owned key.
pub(crate) struct EagerDispatchQuery<'o> {
    /// Applied operation.
    operation: &'o Operation,

    /// Keys of the regions attached to the application, in the order that the operation defines.
    regions: &'o [RegionKey<Constant, Operation>],

    /// Inputs of the application, which contain no references.
    inputs: &'o [Value],

    /// Mesh that the eager lowering compiles against, as documented on [`EagerDispatchKey`].
    mesh: Option<&'o DeviceMesh>,
}

impl<'o> EagerDispatchQuery<'o> {
    /// Creates a query that borrows the inputs of one eager operation application.
    pub(crate) fn new(
        operation: &'o Operation,
        regions: &'o [RegionKey<Constant, Operation>],
        inputs: &'o [Value],
        mesh: Option<&'o DeviceMesh>,
    ) -> Self {
        Self { operation, regions, inputs, mesh }
    }

    /// Returns the cached artifact for this query using its borrowed key view.
    pub(crate) fn lookup<Artifact: Clone>(
        &self,
        cache: &SpecializationCache<EagerDispatchKey, Artifact>,
    ) -> Option<Artifact> {
        cache.get(self as &dyn EagerDispatchKeyView)
    }
}

impl EagerDispatchKeyView for EagerDispatchQuery<'_> {
    fn operation(&self) -> &Operation {
        self.operation
    }

    fn regions(&self) -> &[RegionKey<Constant, Operation>] {
        self.regions
    }

    fn input_count(&self) -> usize {
        self.inputs.len()
    }

    fn input(&self, index: usize) -> EagerDispatchInputRef<'_> {
        EagerDispatchInputRef::for_value(&self.inputs[index])
    }

    fn mesh(&self) -> Option<&DeviceMesh> {
        self.mesh
    }
}

/// One bucketed input array type split into a carrier without a shape and a shape pattern of canonical variable
/// indices.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct BucketedArrayTypeKey {
    /// Array type with an empty shape, retaining data type, layout, sharding, and memory identity.
    carrier: ArrayType,

    /// Static extent or canonical variable index of each axis, which also fix the array's rank.
    dimensions: Vec<BucketedDimensionKey>,
}

/// One static extent or canonical variable index of a [`BucketedArrayTypeKey`].
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
enum BucketedDimensionKey {
    /// Exact extent of an axis that the bucketing policy does not select.
    Static(usize),

    /// Index of the axis' dimension variable in [`BucketedDispatchSignature::variables`].
    Variable(usize),
}

/// Stable cache key payload covering the complete executable and the Application Binary Interface (ABI) of external
/// references. How an invocation assigns its output devices belongs to each request for the executable, so it is not
/// part of the key.
#[derive(Serialize)]
struct PersistentKey<'o> {
    /// Version of this persistent record schema.
    schema_version: u32,

    /// Textual StableHLO and Shardy module submitted to PJRT, or the hexadecimal SHA-256 digest of that module without
    /// debug locations for a persistent key.
    module: &'o str,

    /// Canonical encoding of the complete PJRT compilation options, or of those that affect generated code for a
    /// persistent key.
    compilation_options: &'o [u8],

    /// Logical array types with shared dynamic dimension variables, without the diagnostic names of the variables.
    signature: PersistentArraySignature,

    /// Invocation contract of the executable.
    invocation: PersistentInvocationMetadata,

    /// Identity of the target and of the compiler that the executable is compiled for.
    identity: &'o TargetIdentity,

    /// Separates private launchers from identical hand-authored modules in memory and on disk. Only the requesting
    /// lowering can supply the launchers themselves.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    kernel_runtimes: Vec<&'o str>,
}

/// Encodes one boundary's input and output types using the canonical numbering of dimension variables of the persistent
/// signature. [`ArrayType`] equality compares dimension variable identities, and neither two structurally identical
/// lowerings nor one lowering and the executable restored for it from a cache share variable identities. Boundary
/// compatibility must therefore be compared through the same canonical form without identities that the compilation
/// cache key uses.
pub(super) fn canonical_boundary_types(input_types: &[ArrayType], output_types: &[ArrayType]) -> Vec<u8> {
    // Neither encoding a canonical signature nor serializing the plain persistent data model can fail.
    serde_json::to_vec(&PersistentArraySignature::encode(input_types, output_types, true).unwrap()).unwrap()
}

/// Applies input sharding declarations, automatic layout requests, and optional executable bucketing.
fn normalize_dispatch_signature<T>(
    mut inputs: Vec<(Type, T)>,
    options: &CompilationOptions,
    bucketing: Option<&InputExtentBucketing>,
) -> Result<(DispatchKey, Arc<[Type]>), Error> {
    apply_shardings(inputs.iter_mut().map(|(r#type, _)| r#type), options.input_shardings(), BoundarySide::Input)?;

    // A dispatcher's input types can come from concrete arrays. Their storage order is incidental when the executable
    // chooses its own input layout and converts each call's buffers to match.
    for ((r#type, _), automatic) in inputs.iter_mut().zip(options.automatic_input_layouts()) {
        if *automatic {
            match r#type {
                Type::Array(array) => *array = array.clone().with_layout(None),
                Type::Reference(reference) => {
                    *reference = ReferenceType::new(reference.referent().clone().with_layout(None))
                }
                Type::Dimension(_) => {}
            }
        }
    }

    // Bucket the effective input types in place and number dimension variables by first occurrence.
    let bucketed = if let Some(bucketing) = bucketing {
        if !bucketing.has_static_shapes() && options.mesh().devices().len() > 1 {
            return Err(Error::Compilation(CompilationError::InvalidOptions {
                reason: "input-extent bucketing with dynamic shapes is unsupported on multi-device meshes because it \
                         requires disabling the Shardy partitioner; use `InputExtentBucketing::with_static_shapes`"
                    .to_string(),
            }));
        }

        // Each axis that the policy names must be an axis of an input, and of only one bucketed dimension.
        let dimensions = bucketing.dimensions();
        for (dimension_index, (axes, _)) in dimensions.iter().enumerate() {
            for (axis_index, &(input_index, axis)) in axes.iter().enumerate() {
                let Some((r#type, _)) = inputs.get(input_index) else {
                    return Err(Error::Compilation(CompilationError::InvalidOptions {
                        reason: format!(
                            "input-extent bucketing selects input {input_index}, but the input count is {}",
                            inputs.len(),
                        ),
                    }));
                };
                if let Type::Array(array_type) = r#type
                    && axis >= array_type.rank()
                {
                    return Err(Error::Compilation(CompilationError::InvalidOptions {
                        reason: format!(
                            "input-extent bucketing selects axis {axis} of input {input_index}, which has rank {}",
                            array_type.rank(),
                        ),
                    }));
                }
                if axes[..axis_index].contains(&(input_index, axis))
                    || dimensions[..dimension_index].iter().any(|(axes, _)| axes.contains(&(input_index, axis)))
                {
                    return Err(Error::Compilation(CompilationError::InvalidOptions {
                        reason: format!(
                            "input-extent bucketing selects axis {axis} of input {input_index} more than once",
                        ),
                    }));
                }
            }
        }

        // The axes of one bucketed dimension share the staged dimension that its first axis creates.
        let mut staged_dimensions = vec![None::<(usize, usize, usize, Dimension)>; dimensions.len()];
        let mut variables = Vec::<DimensionVariable>::new();
        let mut bucketed_input_types = Vec::with_capacity(inputs.len());
        for (input_index, (r#type, _)) in inputs.iter_mut().enumerate() {
            let array_type = match r#type {
                Type::Array(array_type) => array_type,
                Type::Dimension(_) => {
                    return Err(Error::Compilation(CompilationError::InvalidOptions {
                        reason: format!(
                            "input-extent bucketing only supports array inputs, but input {input_index} has \
                             first-class dimension type `{type}`",
                        ),
                    }));
                }
                Type::Reference(_) => {
                    return Err(Error::Compilation(CompilationError::UnsupportedReferenceAbi {
                        reason: format!(
                            "external reference input {input_index} does not support input-extent bucketing"
                        ),
                    }));
                }
            };

            let mut bucketed_dimensions = Vec::with_capacity(array_type.rank());
            for (axis, dimension) in array_type.shape().dimensions().iter().enumerate() {
                let dimension_index = dimensions.iter().position(|(axes, _)| axes.contains(&(input_index, axis)));
                let Dimension::Static(extent) = dimension else {
                    if dimension_index.is_some() {
                        return Err(Error::Compilation(CompilationError::InvalidOptions {
                            reason: format!(
                                "input-extent bucketing selects axis {axis} of input {input_index}, which is already \
                                 dynamic",
                            ),
                        }));
                    }
                    bucketed_dimensions.push(dimension.clone());
                    continue;
                };
                if let Some(dimension_index) = dimension_index
                    && let Some((first_input_index, first_axis, first_extent, staged_dimension)) =
                        &staged_dimensions[dimension_index]
                {
                    if first_extent != extent {
                        return Err(ProgramError::InvalidArgument {
                            message: format!(
                                "input {input_index} axis {axis} has extent {extent}, but it is bucketed together \
                                 with input {first_input_index} axis {first_axis}, which has extent {first_extent}",
                            ),
                        }
                        .into());
                    }
                    bucketed_dimensions.push(staged_dimension.clone());
                    continue;
                }

                let rule = dimension_index.map(|index| &dimensions[index].1).or(bucketing.default_bucketing());
                let Some(rule) = rule else {
                    bucketed_dimensions.push(Dimension::Static(*extent));
                    continue;
                };

                let upper_bound = rule.bound(*extent).and_then(|bound| bound.checked_add(1)).ok_or_else(|| {
                    ProgramError::InvalidArgument {
                        message: format!(
                            "cannot select a finite input-extent bucket for input {input_index} axis {axis} with \
                             extent {extent}",
                        ),
                    }
                })?;

                let staged_dimension = if bucketing.has_static_shapes() {
                    Dimension::Static(upper_bound - 1)
                } else {
                    Dimension::Dynamic(DimensionVariable::new(
                        format!("input_{input_index}_axis_{axis}"),
                        DimensionBounds::new(0, Some(upper_bound))?,
                    ))
                };

                if let Some(dimension_index) = dimension_index {
                    staged_dimensions[dimension_index] = Some((input_index, axis, *extent, staged_dimension.clone()));
                }

                bucketed_dimensions.push(staged_dimension);
            }

            *array_type = array_type.clone().with_shape(Shape::new(bucketed_dimensions));

            // Types with static shapes identify their bucket on their own, so they need no structural key.
            if bucketing.has_static_shapes() {
                continue;
            }

            bucketed_input_types.push(BucketedArrayTypeKey {
                carrier: array_type.clone().with_shape(Shape::new(Vec::new())),
                dimensions: array_type
                    .shape()
                    .dimensions()
                    .iter()
                    .map(|dimension| match dimension {
                        Dimension::Static(extent) => BucketedDimensionKey::Static(*extent),
                        Dimension::Dynamic(variable) => {
                            let index =
                                variables.iter().position(|existing| existing == variable).unwrap_or_else(|| {
                                    variables.push(variable.clone());
                                    variables.len() - 1
                                });
                            BucketedDimensionKey::Variable(index)
                        }
                    })
                    .collect(),
            });
        }

        (!bucketing.has_static_shapes()).then(|| {
            let variables =
                variables.iter().map(|variable| (variable.bounds().lower(), variable.bounds().upper())).collect();
            BucketedDispatchSignature { variables, input_types: bucketed_input_types }
        })
    } else {
        None
    };

    // The projection retains the exact length, so collecting allocates the shared type slice directly.
    let input_types: Arc<[_]> = inputs.into_iter().map(|(r#type, _)| r#type).collect();
    let kind = bucketed.map_or_else(|| DispatchKeyKind::Exact(input_types.clone()), DispatchKeyKind::Bucketed);
    Ok((DispatchKey::new(kind), input_types))
}

#[cfg(test)]
mod tests {
    use std::borrow::Borrow;
    use std::collections::HashMap;
    use std::num::NonZeroUsize;

    use pretty_assertions::assert_eq;
    use sha2::{Digest, Sha256};

    use ryft_core::{
        AddOperation, BatchAxis, BatchAxisSpecification, CompilationCacheDomain, CompilationDomain, CompilationTracer,
        Compile, CompiledFunctionDispatcher as CoreCompiledFunctionDispatcher, Context, CustomCallOperation, DataType,
        Device, Dimension as CoreDimension, DimensionFromScalar, DimensionType, DynamicBroadcastOperation, Layout,
        LogicalMesh, Memory, MeshAxis, MeshAxisType, MulOperation, PartialEvaluationContext, PartialEvaluationValue,
        PartialTracer, Place, Placeholder, ProgramBuilder, Provenance, ProvenanceScope, ReduceOperation, ReductionKind,
        ShardingDimension, Sin, StaticShape, TiledLayout, TypeError, ValueProjection, batch_in_parent,
        differentiate_in_parent_at,
    };
    use ryft_pjrt::protos::OptionValue;

    #[cfg(feature = "cuda-13")]
    use ryft_core::CompiledFunction as CoreCompiledFunction;

    use crate::compilation::functions::{ArrayCompilationTracer, CompiledFunction, compile, jit, stage};
    use crate::compilation::options::ExtentBucketing;
    use crate::sessions::tests::{domain_mesh, f32_vector, program_array, read_first_shard, replicated_scalar_type};
    use crate::tests::{cpu_client, execution_client, hash_of, values_to_bytes};
    use crate::{
        Array, CustomCallOperationExtension, Dimension, FromPjrt, LoweringOptions, ProgramLoweringExtension,
        RuntimeRequirement, Session,
    };

    #[cfg(feature = "cuda-13")]
    use crate::sessions::tests::replicated_vector_type;
    #[cfg(feature = "cuda-13")]
    use crate::tests::cuda_client;

    use super::*;

    /// Traces the sum of `value` broadcast to the data-derived `extent` that `size` selects, from the inputs
    /// `[size, value]`.
    fn trace_data_derived(
        extent: DimensionVariable,
        inputs: Vec<CompilationTracer<Session>>,
    ) -> Result<CompilationTracer<Session>, Error> {
        let [size, value] = inputs.as_slice() else {
            return Err(ProgramError::InvalidInputCount { expected: 2, actual: inputs.len() }.into());
        };
        let dimension = size.to_dimension(extent)?;
        let broadcast = size
            .context()
            .bind(DynamicBroadcastOperation::new(Vec::new()), Vec::new(), &[value.clone(), dimension])?
            .remove(0);
        Ok(size
            .context()
            .bind(ReduceOperation::new(vec![0], ReductionKind::Sum), Vec::new(), &[broadcast])?
            .remove(0))
    }

    #[test]
    fn test_dispatch_key_signature() {
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let input = Value::Array(
            Array::from_host_buffer(
                &session,
                ArrayType::new_static(DataType::F32, [3]),
                mesh.clone(),
                None,
                values_to_bytes(&[1.0f32, 2.0, 3.0]),
            )
            .unwrap(),
        );
        let input_types = vec![input.r#type().into_owned()];
        let options = CompilationOptions::new(mesh.clone())
            .with_input_extent_bucketing(InputExtentBucketing::every_axis(ExtentBucketing::PowerOfTwo));

        // Calls preserve exact declared types without executable bucketing, and `Session::dispatch_signature`
        // delegates to `DispatchKey::signature`.
        let (key, staged_types, specialized_options) =
            DispatchKey::signature(DispatchInputs::Call(vec![(input_types[0].clone(), None)]), &options).unwrap();
        assert_eq!(key, DispatchKey::new(DispatchKeyKind::Exact(input_types.clone().into())));
        assert_eq!(staged_types.as_ref(), input_types.as_slice());
        assert_eq!(specialized_options, None);
        assert_eq!(
            Session::dispatch_signature(DispatchInputs::Call(vec![(input_types[0].clone(), Some(&input))]), &options),
            Ok((key.clone(), staged_types, specialized_options)),
        );

        // Equal dispatch keys hash alike and match in map lookups, while distinct signatures do not.
        let scalar_key =
            DispatchKey::new(DispatchKeyKind::Exact(vec![Type::Array(ArrayType::scalar(DataType::F32))].into()));
        assert_eq!(key, key.clone());
        assert_eq!(hash_of(&key), hash_of(&key.clone()));
        assert_ne!(key, scalar_key);
        let entries = HashMap::from([(key.clone(), "vector")]);
        assert_eq!(entries.get(&key), Some(&"vector"));
        assert_eq!(entries.get(&scalar_key), None);
        assert!(!format!("{key:?}").is_empty());

        // A missing value leaves the first input's declaration in place, while an uncommitted value relocates.
        let array = program_array(&input);
        let declared = array.r#type().into_owned();
        let normalized = declared.clone().with_sharding(None).unwrap();
        assert_ne!(normalized, declared);
        let relocated = Value::Array(array.clone().with_committed(false));
        let (_, staged_types, _) = DispatchKey::signature(
            DispatchInputs::Call(vec![
                (Type::Array(declared.clone()), None),
                (Type::Array(declared.clone()), Some(&relocated)),
            ]),
            &options,
        )
        .unwrap();
        assert_eq!(staged_types.as_ref(), &[Type::Array(declared), Type::Array(normalized)]);

        // First-class dimension inputs carry no runtime placement under exact dispatch.
        let dimension = Value::Dimension(Dimension::new(DimensionValue::constant(3).unwrap(), session));
        let dimension_type = dimension.r#type().into_owned();
        let (dimension_key, dimension_types, dimension_options) = DispatchKey::signature(
            DispatchInputs::Values(vec![(dimension_type.clone(), &dimension)]),
            &CompilationOptions::new(mesh),
        )
        .unwrap();
        assert_eq!(dimension_key, DispatchKey::new(DispatchKeyKind::Exact(vec![dimension_type.clone()].into())));
        assert_eq!(dimension_types.as_ref(), &[dimension_type]);
        assert_eq!(dimension_options, None);

        // Concrete runtime array inputs select executable input extent bucketing when configured.
        let (bucketed_key, executable_types, specialized_options) =
            DispatchKey::signature(DispatchInputs::Values(vec![(input_types[0].clone(), &input)]), &options).unwrap();
        assert_eq!(
            bucketed_key,
            normalize_dispatch_signature(
                vec![(input_types[0].clone(), ())],
                &options,
                options.input_extent_bucketing(),
            )
            .unwrap()
            .0,
        );
        let [Type::Array(array_type)] = executable_types.as_ref() else {
            panic!("the executable signature must contain one array");
        };
        let [CoreDimension::Dynamic(extent)] = array_type.shape().dimensions() else {
            panic!("runtime values must select input extent bucketing");
        };
        assert_eq!(extent.name(), "input_0_axis_0");
        assert_eq!(extent.bounds(), DimensionBounds::new(0, Some(5)).unwrap());
        assert_eq!(specialized_options, None);
    }

    #[test]
    fn test_dispatch_key_signature_runtime_placements() {
        let client = cpu_client(2);
        let mesh = domain_mesh(client, "x", 2);
        let session = Session::builder().client(client).build().unwrap();
        let replicated = Sharding::replicated(mesh.logical_mesh().clone(), 1);
        let tiled = Sharding::new(mesh.logical_mesh().clone(), vec![ShardingDimension::sharded(["x"])]).unwrap();
        let replicated_input = Value::Array(
            Array::from_host_buffer(
                &session,
                ArrayType::new_static(DataType::F32, [4]),
                mesh.clone(),
                Some(replicated.clone()),
                values_to_bytes(&[1.0f32, 2.0, 3.0, 4.0]),
            )
            .unwrap(),
        );
        let tiled_input = Value::Array(
            Array::from_host_buffer(
                &session,
                ArrayType::new_static(DataType::F32, [4]),
                mesh.clone(),
                Some(tiled.clone()),
                values_to_bytes(&[1.0f32, 2.0, 3.0, 4.0]),
            )
            .unwrap(),
        );
        assert_eq!(replicated_input.r#type(), tiled_input.r#type());
        let input_type = replicated_input.r#type().into_owned();
        let options = CompilationOptions::new(mesh);
        let (replicated_key, replicated_types, replicated_options) =
            DispatchKey::signature(DispatchInputs::Values(vec![(input_type.clone(), &replicated_input)]), &options)
                .unwrap();
        let (tiled_key, tiled_types, tiled_options) =
            DispatchKey::signature(DispatchInputs::Values(vec![(input_type.clone(), &tiled_input)]), &options).unwrap();
        assert_ne!(replicated_key, tiled_key);
        assert_eq!(replicated_types, tiled_types);
        assert_eq!(replicated_options, None);
        assert_eq!(tiled_options, Some(options.clone().with_input_placements(vec![Some(tiled.clone())].into())));

        let (_, _, mixed_options) = DispatchKey::signature(
            DispatchInputs::Values(vec![
                (input_type.clone(), &replicated_input),
                (input_type.clone(), &tiled_input),
                (input_type.clone(), &replicated_input),
            ]),
            &options,
        )
        .unwrap();
        assert_eq!(mixed_options, Some(options.clone().with_input_placements(vec![None, Some(tiled), None].into())));

        // An uncommitted split along an auto axis relocates instead of recording its incidental placement over auto
        // mesh axes.
        let one_device_mesh = domain_mesh(cpu_client(1), "x", 1);
        let one_device_session = Session::builder().client(cpu_client(1)).build().unwrap();
        let one_device_split =
            Sharding::new(one_device_mesh.logical_mesh().clone(), vec![ShardingDimension::sharded(["x"])]).unwrap();
        let uncommitted_split = Array::from_host_buffer(
            &one_device_session,
            ArrayType::new_static(DataType::F32, [4]),
            one_device_mesh.clone(),
            Some(one_device_split),
            values_to_bytes(&[1.0f32, 2.0, 3.0, 4.0]),
        )
        .unwrap()
        .with_committed(false);
        let uncommitted_type = uncommitted_split.r#type().into_owned();
        let uncommitted_value = Value::Array(uncommitted_split);
        let (_, relocated_types, relocated_options) = DispatchKey::signature(
            DispatchInputs::Values(vec![(Type::Array(uncommitted_type.clone()), &uncommitted_value)]),
            &CompilationOptions::new(one_device_mesh),
        )
        .unwrap();
        assert_eq!(relocated_types.as_ref(), &[Type::Array(uncommitted_type.with_sharding(None).unwrap())]);
        assert_eq!(relocated_options, None);

        let call_signature =
            DispatchKey::signature(DispatchInputs::Call(vec![(input_type.clone(), Some(&tiled_input))]), &options)
                .unwrap();
        assert_eq!(call_signature, (replicated_key.clone(), replicated_types, None));

        // A declared sharding override determines placement instead of the actual placement of either input.
        let options = options.with_input_shardings(vec![replicated]);
        let replicated_signature =
            DispatchKey::signature(DispatchInputs::Values(vec![(input_type.clone(), &replicated_input)]), &options)
                .unwrap();
        let tiled_signature =
            DispatchKey::signature(DispatchInputs::Values(vec![(input_type, &tiled_input)]), &options).unwrap();
        assert_eq!(replicated_signature, tiled_signature);
        assert_eq!(replicated_signature.0, replicated_key);
        assert_eq!(replicated_signature.2, None);

        let unsharded = program_array(&tiled_input).r#type().into_owned().with_sharding(None).unwrap();
        let call_signature =
            DispatchKey::signature(DispatchInputs::Call(vec![(Type::Array(unsharded), Some(&tiled_input))]), &options)
                .unwrap();
        assert_eq!(call_signature, tiled_signature);
    }

    #[test]
    fn test_dispatch_key_signature_relocation_preserves_declared_dimensions() {
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let array = f32_vector(&session, &mesh, &[1.0, 2.0]).with_committed(false);
        let extent = DimensionVariable::new("n", DimensionBounds::new(1, Some(5)).unwrap());
        let declared = array.r#type().into_owned().with_shape(Shape::new(vec![extent.into()]));
        let expected = Type::Array(declared.clone().with_sharding(None).unwrap());
        let input = Value::Array(array);
        let options = CompilationOptions::new(mesh);

        // Both paths strip the incidental sharding from the declaration and keep its symbolic extent.
        for inputs in [
            DispatchInputs::Call(vec![(Type::Array(declared.clone()), Some(&input))]),
            DispatchInputs::Values(vec![(Type::Array(declared), &input)]),
        ] {
            let (_, input_types, _) = DispatchKey::signature(inputs, &options).unwrap();
            assert_eq!(input_types.as_ref(), std::slice::from_ref(&expected));
        }
    }

    #[test]
    fn test_dispatch_key_signature_keeps_mixed_call_inputs_aligned() {
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let uncommitted = f32_vector(&session, &mesh, &[1.0, 2.0]).with_committed(false);
        let declared = uncommitted.r#type().into_owned();
        let normalized = declared.clone().with_sharding(None).unwrap();
        assert_ne!(declared, normalized);

        // Only the inputs with concrete values lose their incidental placement.
        let expected = [declared.clone(), normalized.clone(), declared.clone(), normalized, declared.clone()];
        let dispatcher = jit::<(), Vec<ArrayType>, ArrayType, _>(
            move |(), inputs: Vec<ArrayCompilationTracer>| {
                assert_eq!(inputs.iter().map(|input| input.r#type().into_owned()).collect::<Vec<_>>(), expected);
                Ok(inputs[1].clone())
            },
            &session,
            CompilationOptions::new(mesh),
        );
        let context = PartialEvaluationContext::new(session.clone());
        let unknown = |index| context.unknown_input(Type::Array(declared.clone()), index);
        let known = || PartialEvaluationValue::known(Value::Array(uncommitted.clone()));
        let inputs = [unknown(0), known(), unknown(1), known(), unknown(2)]
            .into_iter()
            .map(|value| {
                ValueProjection::<ArrayType>::into_projected(PartialTracer::new(context.clone(), value)).unwrap()
            })
            .collect::<Vec<_>>();
        dispatcher.call_in_context(&context, (), inputs).unwrap();
    }

    #[test]
    fn test_dispatch_key_signature_validates_declared_sharding_before_call_normalization() {
        let client = cpu_client(1);
        let device = Device::from_pjrt(&client.addressable_devices().unwrap()[0]).unwrap();
        let logical_mesh = LogicalMesh::new(vec![MeshAxis::new("x", 1, MeshAxisType::Explicit).unwrap()]).unwrap();
        let mesh = DeviceMesh::new(logical_mesh, vec![device]).unwrap();
        let session = Session::builder().client(client).build().unwrap();
        let values = [1.0f32, 2.0];

        // The declaration names a sharding that the concrete input satisfies. A relocatable input loses that sharding
        // when staged, so validating the normalized type would reject this valid input.
        let array = f32_vector(&session, &mesh, &values).with_committed(false);
        let declared = array.r#type().into_owned();
        assert_eq!(declared.sharding(), Some(array.sharding()));
        let normalized = Type::Array(declared.clone().with_sharding(None).unwrap());
        let dispatcher: CoreCompiledFunctionDispatcher<Session, (), Type, Type, _> = session.jit_with_options(
            move |(), input: CompilationTracer<Session>| {
                assert_eq!(input.r#type().as_ref(), &normalized);
                Ok(input)
            },
            CompilationOptions::new(mesh),
        );
        let declared_type = declared.clone();
        let dispatcher = dispatcher.with_staged_input_types(Some(Type::Array(declared))).unwrap();
        let input = Value::Array(array);
        let called = dispatcher.call((), input.clone()).unwrap();
        let executed = dispatcher.execute((), input).unwrap();
        let called = program_array(&called);
        let executed = program_array(&executed);
        assert_eq!(called.mesh(), executed.mesh());
        assert_eq!(called.sharding(), executed.sharding());
        assert_eq!(called.is_committed(), executed.is_committed());
        assert_eq!(called.copy_to_host().unwrap().elements::<f32>().unwrap(), values);
        assert_eq!(executed.copy_to_host().unwrap().elements::<f32>().unwrap(), values);

        let other_mesh = domain_mesh(client, "other", 1);
        let incompatible = f32_vector(&session, &other_mesh, &values).with_committed(false);
        let message = format!(
            "compilation input `$` has type `{}`, which does not refine its declared staged type `{}`",
            Type::Array(incompatible.r#type().into_owned()),
            Type::Array(declared_type),
        );
        let incompatible = Value::Array(incompatible);
        let expected_error = Error::from(ProgramError::from(TypeError::invalid(message)));
        assert_eq!(dispatcher.call((), incompatible.clone()).unwrap_err(), expected_error);
        assert_eq!(dispatcher.execute((), incompatible).unwrap_err(), expected_error);
    }

    #[test]
    fn test_dispatch_key_signature_reuses_automatic_layout_across_input_storage_orders() {
        let client = cpu_client(1);
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let options = CompilationOptions::new(mesh.clone())
            .with_automatic_input_layouts(vec![true])
            .with_automatic_output_layouts(vec![true]);
        let dispatcher = jit::<(), ArrayType, ArrayType, _>(|(), x| Ok(x), &session, options.clone());
        let row_major = Layout::Tiled(TiledLayout::new(vec![1, 0], vec![]));
        let declared = ArrayType::new_static(DataType::F32, [2, 3]).with_layout(row_major.clone());
        let restricted: CoreCompiledFunctionDispatcher<Session, (), Type, Type, _> =
            session.jit_with_options(|(), x| Ok(x), options);
        let restricted = restricted.with_staged_input_types(Some(Type::Array(declared.clone()))).unwrap();
        let elements = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0];
        for order in [[1, 0], [0, 1]] {
            let layout = Layout::Tiled(TiledLayout::new(order.to_vec(), vec![]));
            let r#type = ArrayType::new_static(DataType::F32, [2, 3]).with_layout(layout);
            let input =
                Array::from_host_buffer(&session, r#type, mesh.clone(), None, values_to_bytes(&elements)).unwrap();

            // A separately declared staged type still checks the incoming array before layout normalization.
            let admitted = restricted.execute((), Value::Array(input.clone()));
            if input.layout() == Some(&row_major) {
                assert!(program_array(&admitted.unwrap()).layout().is_some());
            } else {
                let message = format!(
                    "compilation input `$` has type `{}`, which does not refine its declared staged type `{}`",
                    Type::Array(input.r#type().into_owned()),
                    Type::Array(declared.clone()),
                );
                assert_eq!(admitted.unwrap_err(), Error::from(ProgramError::from(TypeError::invalid(message))));
            }

            let output = dispatcher.execute((), input).unwrap();
            assert!(output.layout().is_some());
            assert_eq!(output.copy_to_host().unwrap().elements::<f32>().unwrap(), elements);
        }
        assert_eq!(dispatcher.statistics().dispatch_misses, 1);
        assert_eq!(dispatcher.statistics().dispatch_hits, 1);
    }

    #[test]
    fn test_dispatch_key_signature_relocates_uncommitted_inputs() {
        // A `jit` dispatcher and a function compiled ahead of time for the type that the dispatcher specializes for
        // agree, at a direct execution and at an eager call, for every input and every mesh of the function, which is
        // named, so an eager call runs on it as an execution does. An uncommitted input whose type records nothing
        // beyond replication moves there, and the function compiled ahead of time is compiled for its type without a
        // sharding. A committed anonymous input is admitted on the same device. The mesh of the function still rejects
        // incompatible devices and a split over another logical mesh. Each observation includes the runtime sharding of
        // the output, because eager calls and executions of one dispatcher must view an uncommitted input alike. An
        // eager call that specialized on the canonical mesh of the input device would reject a placement onto a bare
        // device that the other entry points accept.
        let client = cpu_client(2);
        let session = Session::builder().client(client).build().unwrap();
        let devices = client
            .addressable_devices()
            .unwrap()
            .iter()
            .map(|device| Device::from_pjrt(device).unwrap())
            .collect::<Vec<_>>();
        let vector_type = ArrayType::new_static(DataType::F32, [2]);
        let bytes = values_to_bytes(&[1.0f32, 2.0]);
        let mesh = |name: &str, axis_type: MeshAxisType, devices: Vec<Device>| {
            let logical_mesh = LogicalMesh::new(vec![MeshAxis::new(name, devices.len(), axis_type).unwrap()]).unwrap();
            DeviceMesh::new(logical_mesh, devices).unwrap()
        };
        let split = |axis_type: MeshAxisType| {
            let mesh = mesh("x", axis_type, devices.clone());
            let sharding = Sharding::new(mesh.logical_mesh().clone(), vec![ShardingDimension::sharded(["x"])]).unwrap();
            Array::from_host_buffer(&session, vector_type.clone(), mesh, Some(sharding), bytes.clone()).unwrap()
        };
        let uncommitted = Array::from_host_buffer(&session, vector_type.clone(), None, None, bytes.clone()).unwrap();
        let one_device_split = |committed: bool| {
            let mesh = mesh("x", MeshAxisType::Auto, vec![devices[0]]);
            let sharding = Sharding::new(mesh.logical_mesh().clone(), vec![ShardingDimension::sharded(["x"])]).unwrap();
            let array = Array::from_host_buffer(&session, vector_type.clone(), mesh, Some(sharding), bytes.clone());
            array.unwrap().with_committed(committed)
        };
        let inputs = [
            ("uncommitted", uncommitted.clone()),
            ("committed here", uncommitted.to_placement(&session, devices[0]).unwrap()),
            ("committed elsewhere", uncommitted.to_placement(&session, devices[1]).unwrap()),
            ("split along an auto axis", split(MeshAxisType::Auto)),
            ("split along an explicit axis", split(MeshAxisType::Explicit)),
            ("split along an auto axis of one device", one_device_split(true)),
            ("uncommitted split along an auto axis of one device", one_device_split(false)),
        ];
        let meshes = [
            ("named here", mesh("q", MeshAxisType::Explicit, vec![devices[0]])),
            ("named elsewhere", mesh("q", MeshAxisType::Explicit, vec![devices[1]])),
            ("two devices", mesh("x", MeshAxisType::Auto, devices.clone())),
            ("one device", mesh("x", MeshAxisType::Auto, vec![devices[0]])),
        ];
        let observe = |result: Result<Array, Error>| {
            result
                .map(|array| {
                    let devices = array.mesh().devices().iter().map(|device| device.id()).collect::<Vec<_>>();
                    let values = array.copy_to_host().unwrap().elements::<f32>().unwrap();
                    (devices, array.is_committed(), values, array.sharding().to_string())
                })
                .map_err(|error| error.to_string())
        };
        let mut uncommitted_rows = Vec::new();
        let mut split_rows = Vec::new();
        let mut committed_rows = Vec::new();
        let mut rejected_rows = Vec::new();
        for (mesh_name, mesh) in &meshes {
            let dispatcher =
                jit::<(), ArrayType, ArrayType, _>(|(), x| Ok(x), &session, CompilationOptions::new(mesh.clone()));
            for (input_name, input) in &inputs {
                let compiled_type =
                    if input.is_committed() { input.r#type().into_owned() } else { vector_type.clone() };
                let execution = observe(dispatcher.execute((), input.clone()));
                let call = observe(dispatcher.call((), input.clone()));
                match compile::<ArrayType, ArrayType, _>(
                    |x| x,
                    compiled_type,
                    &session,
                    CompilationOptions::new(mesh.clone()),
                ) {
                    Ok(compiled) => {
                        let compiled_execution = observe(compiled.executable().execute(&session, input.clone()));
                        let compiled_call = observe(compiled.call(input.clone()).map_err(Error::from));

                        // A dispatcher without input overrides keeps the placement of a committed split along an auto
                        // axis because it specializes on runtime input placements, whereas a function compiled for the
                        // input's declared type replicates it, so the runtime shardings are compared below instead.
                        let placed = |observation: &Result<_, String>| {
                            observation.clone().map(|(devices, committed, values, _)| (devices, committed, values))
                        };
                        assert_eq!(
                            (placed(&execution), placed(&call)),
                            (placed(&compiled_execution), placed(&compiled_call)),
                            "{mesh_name}, {input_name}",
                        );
                    }
                    // The mesh of the function rejects the type of a committed input or of a split over another
                    // logical mesh, ahead of time and at a direct execution of the dispatcher alike, and an eager call
                    // of the dispatcher rejects it too because it runs on that mesh and keeps the input's sharding.
                    Err(error) => {
                        assert_eq!(execution, Err(error.to_string()), "{mesh_name}, {input_name}");
                    }
                }
                if call.is_err() {
                    rejected_rows.push((*mesh_name, *input_name, call.clone()));
                } else if input.is_committed() && input.mesh().logical_mesh() == &LogicalMesh::single_device() {
                    committed_rows.push((*mesh_name, execution.clone(), call.clone()));
                }
                if !input.is_committed() {
                    uncommitted_rows.push((*mesh_name, *input_name, execution, call));
                } else if *input_name == "split along an auto axis of one device" {
                    split_rows.push((*mesh_name, execution, call));
                }
            }
        }

        // Placing an uncommitted input onto the bare device of a mesh of one device commits the output there at every
        // entry point alike.
        let mut placement_rows = Vec::new();
        for (mesh_name, mesh) in &meshes[..2] {
            let device = mesh.devices()[0];
            let context = session.with_device_mesh(mesh.clone());
            let dispatcher = jit::<(), ArrayType, ArrayType, _>(
                move |(), x: ArrayCompilationTracer| Ok(x.place(&device, None)?),
                &session,
                CompilationOptions::new(mesh.clone()),
            );
            let compiled = compile::<ArrayType, ArrayType, _>(
                move |x: ArrayCompilationTracer| x.place(&device, None).unwrap(),
                vector_type.clone(),
                &session,
                CompilationOptions::new(mesh.clone()),
            )
            .unwrap();
            let observations = [
                observe(dispatcher.execute((), uncommitted.clone())),
                observe(dispatcher.call((), uncommitted.clone())),
                observe(dispatcher.call_in_context(&context, (), uncommitted.clone())),
                observe(compiled.executable().execute(&session, uncommitted.clone())),
                observe(compiled.call(uncommitted.clone()).map_err(Error::from)),
            ];
            assert!(
                observations.iter().all(|observation| *observation == observations[0]),
                "{mesh_name}: {observations:#?}",
            );
            placement_rows.push((*mesh_name, observations[0].clone()));
        }
        let values = vec![1.0f32, 2.0];
        let placed = |device: usize| Ok((vec![device], true, values.clone(), "{mesh<['q'=1:explicit]>, [{}]}".into()));
        assert_eq!(placement_rows, vec![("named here", placed(0)), ("named elsewhere", placed(1))]);

        // An execution and an eager call place an uncommitted input on the named mesh of the function and commit the
        // output there, as JAX does under `set_mesh`. A split of an uncommitted input along an auto axis is
        // relocatable, so neither keeps it, whereas both keep the split of a committed one.
        let on = |devices: Vec<usize>, committed: bool, sharding: &str| {
            Ok::<_, String>((devices, committed, values.clone(), sharding.to_string()))
        };
        let canonical_split = on(vec![0], true, "{mesh<['x'=1:auto]>, [{}]}");
        let named = |device: usize| on(vec![device], true, "{mesh<['q'=1:explicit]>, [{}]}");
        assert_eq!(
            committed_rows,
            vec![
                ("named here", named(0), named(0)),
                ("named elsewhere", named(1), named(1)),
                ("one device", canonical_split.clone(), canonical_split.clone()),
            ],
        );
        let one_device_split = "uncommitted split along an auto axis of one device";
        let both_devices = on(vec![0, 1], true, "{mesh<['x'=2:auto]>, [{}]}");
        assert_eq!(
            uncommitted_rows,
            vec![
                ("named here", "uncommitted", named(0), named(0)),
                ("named here", one_device_split, named(0), named(0)),
                ("named elsewhere", "uncommitted", named(1), named(1)),
                ("named elsewhere", one_device_split, named(1), named(1)),
                ("two devices", "uncommitted", both_devices.clone(), both_devices.clone()),
                ("two devices", one_device_split, both_devices.clone(), both_devices),
                ("one device", "uncommitted", canonical_split.clone(), canonical_split.clone()),
                ("one device", one_device_split, canonical_split.clone(), canonical_split),
            ],
        );
        let kept_split = on(vec![0], true, "{mesh<['x'=1:auto]>, [{'x'}]}");
        assert_eq!(split_rows.last(), Some(&("one device", kept_split.clone(), kept_split)));
        let committed_to = |actual: &str, required: &str| {
            Err::<(Vec<usize>, bool, Vec<f32>, String), _>(format!(
                "input 0 is committed to devices {actual}, but the executable requires {required}",
            ))
        };
        let other_topology = Err::<(Vec<usize>, bool, Vec<f32>, String), _>(
            "mesh mismatch; expected `LogicalMesh { axes: [MeshAxis { name: \"q\", size: 1, type: Explicit }] }` \
             but got `LogicalMesh { axes: [MeshAxis { name: \"x\", size: 1, type: Auto }] }`"
                .to_string(),
        );
        let (auto_split, explicit_split, committed_split) =
            ("split along an auto axis", "split along an explicit axis", "split along an auto axis of one device");
        assert_eq!(
            rejected_rows,
            vec![
                ("named here", "committed elsewhere", committed_to("[1]", "[0]")),
                ("named here", auto_split, committed_to("[0, 1]", "[0]")),
                ("named here", explicit_split, committed_to("[0, 1]", "[0]")),
                ("named here", committed_split, other_topology),
                ("named elsewhere", "committed here", committed_to("[0]", "[1]")),
                ("named elsewhere", auto_split, committed_to("[0, 1]", "[1]")),
                ("named elsewhere", explicit_split, committed_to("[0, 1]", "[1]")),
                ("named elsewhere", committed_split, committed_to("[0]", "[1]")),
                ("two devices", "committed here", committed_to("[0]", "[0, 1]")),
                ("two devices", "committed elsewhere", committed_to("[1]", "[0, 1]")),
                ("two devices", committed_split, committed_to("[0]", "[0, 1]")),
                ("one device", "committed elsewhere", committed_to("[1]", "[0]")),
                ("one device", auto_split, committed_to("[0, 1]", "[0]")),
                ("one device", explicit_split, committed_to("[0, 1]", "[0]")),
            ],
        );
    }

    #[test]
    fn test_dispatch_key_signature_relocates_uncommitted_inputs_under_transforms() {
        // A call of a `jit` dispatcher under JVP, batching, or partial evaluation with a known input sees the runtime
        // value that the transform wraps (i.e., the primal of a dual, the packed value of a batch, or a known partial
        // evaluation value), so it specializes an uncommitted input for its type without a sharding and places it on
        // the named mesh of one device, as `.call` does. Specializing for the canonical upload mesh instead would
        // reject the input with a mesh mismatch both on the device where the input lives and on another one.
        let client = cpu_client(2);
        let session = Session::builder().client(client).build().unwrap();
        let values = vec![1.0f32, 2.0];
        let vector_type = ArrayType::new_static(DataType::F32, [2]);
        let uncommitted = Array::from_host_buffer(&session, vector_type, None, None, values_to_bytes(&values)).unwrap();
        let observe = |result: Result<Array, String>| {
            result.map(|array| {
                let devices = array.mesh().devices().iter().map(|device| device.id()).collect::<Vec<_>>();
                let values = array.copy_to_host().unwrap().elements::<f32>().unwrap();
                (devices, array.is_committed(), values, array.sharding().to_string())
            })
        };
        let program_error = |error: Error| ProgramError::InvalidArgument { message: error.to_string() };
        for index in [0, 1] {
            let device = Device::from_pjrt(&client.addressable_devices().unwrap()[index]).unwrap();
            let logical_mesh = LogicalMesh::new(vec![MeshAxis::new("q", 1, MeshAxisType::Explicit).unwrap()]).unwrap();
            let mesh = DeviceMesh::new(logical_mesh, vec![device]).unwrap();
            let place = move |(), x: ArrayCompilationTracer| -> Result<ArrayCompilationTracer, Error> {
                Ok(x.place(&device, None)?)
            };
            let dispatcher = jit::<(), ArrayType, ArrayType, _>(place, &session, CompilationOptions::new(mesh));
            let call = dispatcher.call((), uncommitted.clone()).map_err(|error| error.to_string());
            let (primal, tangent) = match differentiate_in_parent_at(uncommitted.clone())
                .jvp(uncommitted.clone(), |x| dispatcher.call((), x).map_err(program_error))
            {
                Ok((primal, tangent)) => (Ok(primal), Ok(tangent)),
                Err(error) => (Err(error.to_string()), Err(error.to_string())),
            };
            let batched = batch_in_parent(
                |x| dispatcher.call((), x).map_err(program_error),
                uncommitted.clone(),
                BatchAxis::new(0),
                BatchAxis::new(0),
                BatchAxisSpecification::default(),
            )
            .map_err(|error| error.to_string());
            let context = PartialEvaluationContext::new(session.clone());
            let known = PartialEvaluationValue::known(Value::Array(uncommitted.clone()));
            let known = ValueProjection::<ArrayType>::into_projected(PartialTracer::new(context.clone(), known));
            let partial = dispatcher
                .call_in_context(&context, (), known.unwrap())
                .map_err(|error| error.to_string())
                .and_then(|output| output.into_value().into_value().map_err(|error| error.to_string()))
                .and_then(|output| match output.as_known() {
                    Some(Value::Array(array)) => Ok(array.clone()),
                    _ => Err("expected a known array".to_string()),
                });
            let expected = Ok((vec![index], true, values.clone(), "{mesh<['q'=1:explicit]>, [{}]}".to_string()));
            assert_eq!(observe(call), expected.clone());
            assert_eq!(
                [primal, tangent, batched, partial].map(observe),
                [expected.clone(), expected.clone(), expected.clone(), expected],
                "device {index}",
            );
        }
    }

    #[test]
    fn test_dispatch_key_signature_reuses_power_of_two_specializations() {
        let client = cpu_client(1);
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap().with_device_mesh(mesh.clone());
        let function: CoreCompiledFunctionDispatcher<Session, (), Type, Type, _> = session.jit_with_options(
            |(), input: CompilationTracer<Session>| {
                let context = input.context().clone();
                Ok(context.bind(AddOperation::new(), Vec::new(), &[input.clone(), input])?.remove(0))
            },
            CompilationOptions::new(mesh.clone())
                .with_input_extent_bucketing(InputExtentBucketing::every_axis(ExtentBucketing::PowerOfTwo)),
        );
        let call = |values: &[f32]| {
            let input = f32_vector(&session, &mesh, values);
            function.execute((), Value::Array(input)).unwrap()
        };

        let three = call(&[1.0, 2.0, 3.0]);
        assert_eq!(program_array(&three).shape(), StaticShape::new(vec![3]));
        assert_eq!(read_first_shard::<f32>(client, program_array(&three)), vec![2.0, 4.0, 6.0]);
        let four = call(&[1.0, 2.0, 3.0, 4.0]);
        assert_eq!(program_array(&four).shape(), StaticShape::new(vec![4]));
        assert_eq!(read_first_shard::<f32>(client, program_array(&four)), vec![2.0, 4.0, 6.0, 8.0]);
        let five = call(&[1.0, 2.0, 3.0, 4.0, 5.0]);
        assert_eq!(program_array(&five).shape(), StaticShape::new(vec![5]));
        assert_eq!(read_first_shard::<f32>(client, program_array(&five)), vec![2.0, 4.0, 6.0, 8.0, 10.0]);

        let statistics = function.statistics();
        assert_eq!(statistics.dispatch_hits, 1);
        assert_eq!(statistics.dispatch_misses, 2);
        assert_eq!(statistics.traces, 2);
        assert_eq!(statistics.lowerings, 2);
        assert_eq!(statistics.compilation_requests, 2);
        assert_eq!(function.executable_specialization_count(), 2);

        // The session caches the two specializations alone. The inputs that are below their bounds, which here are
        // those with the shapes `[3]` and `[5]`, are padded on the host, which compiles nothing.
        assert_eq!(session.cached_program_count(), 2);
    }

    #[test]
    fn test_dispatch_key_signature_reuses_specializations_of_selected_axes() {
        let client = cpu_client(1);
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap().with_device_mesh(mesh.clone());
        let bucketing =
            InputExtentBucketing::new().with_axes([(0, 0), (1, 0)], ExtentBucketing::Boundaries([4, 16].into()));
        let function: CoreCompiledFunctionDispatcher<Session, (), (Type, Type), Type, _> = session.jit_with_options(
            |(), (left, right): (CompilationTracer<Session>, CompilationTracer<Session>)| {
                let context = left.context().clone();
                Ok(context.bind(AddOperation::new(), Vec::new(), &[left, right])?.remove(0))
            },
            CompilationOptions::new(mesh.clone()).with_input_extent_bucketing(bucketing),
        );
        let matrix = |rows: usize, value: f32| {
            let r#type = ArrayType::new_static(DataType::F32, [rows, 2])
                .with_sharding(Sharding::replicated(mesh.logical_mesh().clone(), 2))
                .unwrap();
            let bytes = values_to_bytes(&vec![value; rows * 2]);
            Value::Array(Array::from_host_buffer(&session, r#type, mesh.clone(), None, bytes.as_slice()).unwrap())
        };

        // The function adds its inputs, which requires their row counts to be equal, so their row axes are bucketed
        // together. Calls with 3 and with 4 rows share the specialization of the first bucket.
        let three = function.execute((), (matrix(3, 1.0), matrix(3, 10.0))).unwrap();
        assert_eq!(program_array(&three).shape(), StaticShape::new(vec![3, 2]));
        assert_eq!(read_first_shard::<f32>(client, program_array(&three)), vec![11.0; 6]);
        let four = function.execute((), (matrix(4, 1.0), matrix(4, 10.0))).unwrap();
        assert_eq!(program_array(&four).shape(), StaticShape::new(vec![4, 2]));
        assert_eq!(read_first_shard::<f32>(client, program_array(&four)), vec![11.0; 8]);
        let five = function.execute((), (matrix(5, 1.0), matrix(5, 10.0))).unwrap();
        assert_eq!(program_array(&five).shape(), StaticShape::new(vec![5, 2]));
        assert_eq!(read_first_shard::<f32>(client, program_array(&five)), vec![11.0; 10]);

        let statistics = function.statistics();
        assert_eq!(statistics.dispatch_hits, 1);
        assert_eq!(statistics.dispatch_misses, 2);
        assert_eq!(function.executable_specialization_count(), 2);

        // The session caches the two specializations alone. The inputs that are below their bounds, which here are
        // those with the shapes `[3, 2]` and `[5, 2]`, are padded on the host along the row axis, which compiles
        // nothing.
        assert_eq!(session.cached_program_count(), 2);

        // Axes that are bucketed together must have the same extent, and an extent above every boundary has no bucket.
        assert_eq!(
            function.execute((), (matrix(3, 1.0), matrix(2, 10.0))).unwrap_err(),
            Error::from(ProgramError::InvalidArgument {
                message: "input 1 axis 0 has extent 2, but it is bucketed together with input 0 axis 0, which has \
                          extent 3"
                    .to_string(),
            }),
        );
        assert_eq!(
            function.execute((), (matrix(17, 1.0), matrix(17, 10.0))).unwrap_err(),
            Error::from(ProgramError::InvalidArgument {
                message: "cannot select a finite input-extent bucket for input 0 axis 0 with extent 17".to_string(),
            }),
        );
    }

    #[test]
    fn test_dispatch_key_signature_reuses_static_specializations_on_several_devices() {
        // Each row belongs to one device. The column axis is bucketed, so padding keeps every element on its device.
        let client = cpu_client(2);
        let mesh = domain_mesh(client, "x", 2);
        let session = Session::builder().client(client).build().unwrap().with_device_mesh(mesh.clone());
        let bucketing = InputExtentBucketing::new()
            .with_axes([(0, 1)], ExtentBucketing::Boundaries([4, 8].into()))
            .with_static_shapes();
        let function: CoreCompiledFunctionDispatcher<Session, (), Type, Type, _> = session.jit_with_options(
            |(), input: CompilationTracer<Session>| {
                let context = input.context().clone();
                Ok(context.bind(AddOperation::new(), Vec::new(), &[input.clone(), input])?.remove(0))
            },
            CompilationOptions::new(mesh.clone()).with_input_extent_bucketing(bucketing),
        );
        let split = Sharding::new(
            mesh.logical_mesh().clone(),
            vec![ShardingDimension::sharded(["x"]), ShardingDimension::replicated()],
        )
        .unwrap();
        let input = |columns: usize| {
            let r#type = ArrayType::new_static(DataType::F32, [2, columns]);
            let bytes = values_to_bytes(&(1..=2 * columns).map(|value| value as f32).collect::<Vec<_>>());
            Value::Array(Array::from_host_buffer(&session, r#type, mesh.clone(), Some(split.clone()), bytes).unwrap())
        };

        // Outputs have the extent at the bound, and the calls with three and four columns share a specialization.
        let three = function.execute((), input(3)).unwrap();
        assert_eq!(program_array(&three).shape(), StaticShape::new(vec![2, 4]));
        assert_eq!(program_array(&three).sharding(), &split);
        assert_eq!(
            program_array(&three).copy_to_host().unwrap().elements::<f32>().unwrap(),
            vec![2.0, 4.0, 6.0, 0.0, 8.0, 10.0, 12.0, 0.0],
        );
        let four = function.execute_async((), input(4)).r#await().unwrap();
        assert_eq!(
            program_array(&four).copy_to_host().unwrap().elements::<f32>().unwrap(),
            vec![2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 14.0, 16.0],
        );
        let five = function.execute((), input(5)).unwrap();
        assert_eq!(program_array(&five).shape(), StaticShape::new(vec![2, 8]));
        let statistics = function.statistics();
        assert_eq!((statistics.dispatch_hits, statistics.dispatch_misses), (1, 2));

        // The session caches the two specializations alone, because it pads these small inputs on the host.
        assert_eq!(session.cached_program_count(), 2);
    }

    #[test]
    fn test_dispatch_key_signature_reuses_static_specializations_for_uneven_splits() {
        // Three elements over two devices have shards with different shapes, which no program can take as an input.
        // Calls accept them whether the session pads them on the host or on the devices.
        let client = cpu_client(2);
        let mesh = domain_mesh(client, "x", 2);
        let split = Sharding::new(mesh.logical_mesh().clone(), vec![ShardingDimension::sharded(["x"])]).unwrap();
        let bucketing = InputExtentBucketing::every_axis(ExtentBucketing::PowerOfTwo).with_static_shapes();
        let options = CompilationOptions::new(mesh.clone()).with_input_extent_bucketing(bucketing);
        for limit in [usize::MAX, 0] {
            let session = Session::builder()
                .client(client)
                .host_padding_byte_limit(limit)
                .build()
                .unwrap()
                .with_device_mesh(mesh.clone());
            let function: CoreCompiledFunctionDispatcher<Session, (), Type, Type, _> = session.jit_with_options(
                |(), input: CompilationTracer<Session>| {
                    let context = input.context().clone();
                    Ok(context.bind(AddOperation::new(), Vec::new(), &[input.clone(), input])?.remove(0))
                },
                options.clone(),
            );
            let input = |values: &[f32]| {
                let r#type = ArrayType::new_static(DataType::F32, [values.len()]);
                let bytes = values_to_bytes(values);
                Value::Array(
                    Array::from_host_buffer(&session, r#type, mesh.clone(), Some(split.clone()), bytes).unwrap(),
                )
            };
            let three = function.execute((), input(&[1.0, 2.0, 3.0])).unwrap();
            assert_eq!(program_array(&three).sharding(), &split, "{limit}");
            let elements = program_array(&three).copy_to_host().unwrap().elements::<f32>().unwrap();
            assert_eq!(elements, vec![2.0, 4.0, 6.0, 0.0], "{limit}");
            let four = function.execute((), input(&[1.0, 2.0, 3.0, 4.0])).unwrap();
            let elements = program_array(&four).copy_to_host().unwrap().elements::<f32>().unwrap();
            assert_eq!(elements, vec![2.0, 4.0, 6.0, 8.0], "{limit}");
            assert_eq!(function.statistics().dispatch_misses, 1, "{limit}");
        }
    }

    #[test]
    fn test_dispatch_key_signature_reuses_one_specialization_for_data_derived_extents() {
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap().with_device_mesh(mesh.clone());
        let scalar_i64 = replicated_scalar_type(&mesh, DataType::I64);
        let scalar_f32 = replicated_scalar_type(&mesh, DataType::F32);
        let extent = DimensionVariable::new("extent", DimensionBounds::new(1, Some(5)).unwrap());
        let function: CoreCompiledFunctionDispatcher<Session, (), Vec<Type>, Type, _> = session.jit_with_options(
            move |(), inputs| trace_data_derived(extent.clone(), inputs),
            CompilationOptions::new(mesh.clone()),
        );

        let call = |size: i64| {
            let size = Array::from_host_buffer(
                &session,
                scalar_i64.clone(),
                mesh.clone(),
                None,
                size.to_ne_bytes().as_slice(),
            )
            .unwrap();
            let value = Array::from_host_buffer(
                &session,
                scalar_f32.clone(),
                mesh.clone(),
                None,
                2.0f32.to_ne_bytes().as_slice(),
            )
            .unwrap();
            function.execute((), vec![Value::Array(size), Value::Array(value)]).unwrap()
        };

        assert_eq!(read_first_shard::<f32>(client, program_array(&call(2))), vec![4.0]);
        assert_eq!(read_first_shard::<f32>(client, program_array(&call(4))), vec![8.0]);
        let statistics = function.statistics();
        assert_eq!(statistics.dispatch_misses, 1);
        assert_eq!(statistics.dispatch_hits, 1);
        assert_eq!(statistics.traces, 1);
        assert_eq!(statistics.lowerings, 1);
        assert_eq!(statistics.compilation_requests, 1);
        assert_eq!(function.executable_specialization_count(), 1);
        assert_eq!(session.cached_program_count(), 1);
    }

    #[cfg(feature = "cuda-13")]
    #[test]
    fn test_dispatch_key_signature_reuses_one_specialization_for_bounded_dynamic_programs_on_cuda() {
        let client = cuda_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap().with_device_mesh(mesh.clone());
        let extent = DimensionVariable::new("extent", DimensionBounds::new(1, Some(8)).unwrap());
        let dynamic_type = ArrayType::new(DataType::F32, Shape::new(vec![extent.into()]))
            .with_sharding(Sharding::replicated(mesh.logical_mesh().clone(), 1))
            .unwrap();
        let staged = stage::<ArrayType, ArrayType, _>(
            |input| input.clone() + input,
            dynamic_type,
            CompilationOptions::new(mesh.clone()),
        )
        .unwrap()
        .into_inner();
        let compiled: CoreCompiledFunction<Session, Type, Type> =
            staged.lower(&session).unwrap().compile(&session).unwrap();
        assert_eq!(session.cached_program_count(), 1);

        for size in [4usize, 7] {
            let input_type = replicated_vector_type(&mesh, size);
            let values = (0..size).map(|value| value as f32).collect::<Vec<_>>();
            let input = Array::from_host_buffer(
                &session,
                input_type,
                mesh.clone(),
                None,
                values_to_bytes(values.as_slice()).as_slice(),
            )
            .unwrap();
            for _ in 0..2 {
                let output = compiled.executable().execute(&session, Value::Array(input.clone())).unwrap();
                let Value::Array(output) = output else {
                    panic!("array-only compiled function returned a first-class dimension");
                };
                output.block_until_ready().unwrap();
                assert_eq!(output.shape().as_slice(), &[size]);
                assert_eq!(
                    read_first_shard::<f32>(client, &output),
                    values.iter().map(|value| value * 2.0).collect::<Vec<_>>(),
                );
                // The input is padded on the host, which compiles nothing, so every launch reuses the loaded bounded
                // executable alone.
                assert_eq!(session.cached_program_count(), 1);
            }
        }

        // The same plugin route also accepts an extent born from device data inside the program. The gateway's
        // ordered bounds assertion and the reduction's dynamic masking both survive compilation, and the scalar input
        // values select different logical extents without producing another retained specialization.
        let scalar_i64 = replicated_scalar_type(&mesh, DataType::I64);
        let scalar_f32 = replicated_scalar_type(&mesh, DataType::F32);
        let extent = DimensionVariable::new("data_extent", DimensionBounds::new(1, Some(8)).unwrap());
        let function: CoreCompiledFunctionDispatcher<Session, (), Vec<Type>, Type, _> = session.jit_with_options(
            move |(), inputs| trace_data_derived(extent.clone(), inputs),
            CompilationOptions::new(mesh.clone()),
        );
        let call = |size: i64| {
            let size = Array::from_host_buffer(
                &session,
                scalar_i64.clone(),
                mesh.clone(),
                None,
                size.to_ne_bytes().as_slice(),
            )
            .unwrap();
            let value = Array::from_host_buffer(
                &session,
                scalar_f32.clone(),
                mesh.clone(),
                None,
                2.0f32.to_ne_bytes().as_slice(),
            )
            .unwrap();
            function.execute((), vec![Value::Array(size), Value::Array(value)])
        };
        assert_eq!(read_first_shard::<f32>(client, program_array(&call(4).unwrap())), vec![8.0]);
        assert_eq!(read_first_shard::<f32>(client, program_array(&call(7).unwrap())), vec![14.0]);
        let invalid = call(8).unwrap();
        let error = program_array(&invalid).block_until_ready().unwrap_err();
        assert!(
            error.to_string().contains(
                "`dimension_from_scalar` failed: input dimension `data_extent` = 8 is outside its declared bounds \
                 [1, 8)",
            ),
            "{error}",
        );
        assert_eq!(function.executable_specialization_count(), 1);
        assert_eq!(function.statistics().dispatch_misses, 1);
        assert_eq!(function.statistics().dispatch_hits, 2);
    }

    #[test]
    fn test_dispatch_key_differences() {
        let exact = |input_types: Vec<ArrayType>| {
            DispatchKey::new(DispatchKeyKind::Exact(input_types.into_iter().map(Type::Array).collect()))
        };
        let bucketed = |variables: Vec<(usize, Option<usize>)>,
                        input_types: Vec<(DataType, Vec<BucketedDimensionKey>)>| {
            DispatchKey::new(DispatchKeyKind::Bucketed(BucketedDispatchSignature {
                variables,
                input_types: input_types
                    .into_iter()
                    .map(|(data_type, dimensions)| BucketedArrayTypeKey {
                        carrier: ArrayType::scalar(data_type),
                        dimensions,
                    })
                    .collect(),
            }))
        };

        // Equal exact keys have no differences, and exact keys report each differing input and any arity mismatch.
        let vector = exact(vec![ArrayType::new_static(DataType::F32, [2]), ArrayType::new_static(DataType::F32, [4])]);
        assert_eq!(vector.differences(&vector), Vec::new());
        assert_eq!(
            vector.differences(&exact(vec![
                ArrayType::new_static(DataType::F32, [3]),
                ArrayType::new_static(DataType::F32, [4]),
            ])),
            vec![DispatchKeyDifference::new(Some(0), "the type is `f32[2]` now and `f32[3]` before")],
        );
        assert_eq!(
            exact(vec![ArrayType::new_static(DataType::F32, [2])]).differences(&vector),
            vec![DispatchKeyDifference::new(None, "there are 1 inputs now and 2 before")],
        );

        // Types that render identically can still differ in the identities of their dimension variables.
        let bounds = DimensionBounds::non_negative(Some(4)).unwrap();
        let dynamic = || {
            ArrayType::new(DataType::F32, Shape::new(vec![CoreDimension::Dynamic(DimensionVariable::new("n", bounds))]))
        };
        let dynamic_type = dynamic();
        assert_eq!(
            exact(vec![dynamic_type.clone()]).differences(&exact(vec![dynamic()])),
            vec![DispatchKeyDifference::new(
                Some(0),
                format!(
                    "the type is `{dynamic_type}` now and before, but with different dimension variable identities",
                ),
            )],
        );

        // Bucketed keys report carrier, rank, static and variable axis bounds, arity, and changes in variable sharing.
        let single_bucketed = bucketed(
            vec![(0, Some(3))],
            vec![(DataType::F32, vec![BucketedDimensionKey::Variable(0), BucketedDimensionKey::Static(4)])],
        );
        assert_eq!(single_bucketed.differences(&single_bucketed), Vec::new());
        assert_eq!(
            single_bucketed.differences(&bucketed(
                vec![(0, Some(5))],
                vec![(DataType::F64, vec![BucketedDimensionKey::Variable(0), BucketedDimensionKey::Static(8)])],
            )),
            vec![
                DispatchKeyDifference::new(Some(0), "the type without its shape is `f32[]` now and `f64[]` before"),
                DispatchKeyDifference::new(Some(0), "axis 0 is bucketed to `[0, 3)` now and `[0, 5)` before"),
                DispatchKeyDifference::new(Some(0), "axis 1 is bucketed to `4` now and `8` before"),
            ],
        );
        assert_eq!(
            single_bucketed.differences(&bucketed(
                vec![(0, Some(5))],
                vec![(DataType::F32, vec![BucketedDimensionKey::Variable(0)])],
            )),
            vec![DispatchKeyDifference::new(Some(0), "the rank is 2 now and 1 before")],
        );
        assert_eq!(
            bucketed(
                vec![(0, Some(3))],
                vec![
                    (DataType::F32, vec![BucketedDimensionKey::Variable(0)]),
                    (DataType::F32, vec![BucketedDimensionKey::Variable(0)]),
                ],
            )
            .differences(&bucketed(vec![(0, Some(3))], vec![(DataType::F32, vec![BucketedDimensionKey::Variable(0)])])),
            vec![DispatchKeyDifference::new(None, "there are 2 inputs now and 1 before")],
        );
        assert_eq!(
            bucketed(
                vec![(0, Some(3))],
                vec![(DataType::F32, vec![BucketedDimensionKey::Variable(0), BucketedDimensionKey::Variable(0)])],
            )
            .differences(&bucketed(
                vec![(0, Some(3)), (0, Some(3))],
                vec![(DataType::F32, vec![BucketedDimensionKey::Variable(0), BucketedDimensionKey::Variable(1)])],
            )),
            vec![DispatchKeyDifference::new(
                None,
                "the inputs share dimension variables across their axes differently now than before",
            )],
        );

        // Keys under different dispatch policies report only the policy change in either direction.
        assert_eq!(
            vector.differences(&single_bucketed),
            vec![DispatchKeyDifference::new(None, "the dispatch policy is exact now and bucketed before")],
        );
        assert_eq!(
            single_bucketed.differences(&vector),
            vec![DispatchKeyDifference::new(None, "the dispatch policy is bucketed now and exact before")],
        );

        // Runtime placements over auto mesh axes are reported per input, and `Session::dispatch_key_differences`
        // delegates to `DispatchKey::differences`.
        let logical_mesh = LogicalMesh::new(vec![
            MeshAxis::new("x", 2, MeshAxisType::Auto).unwrap(),
            MeshAxis::new("y", 2, MeshAxisType::Auto).unwrap(),
        ])
        .unwrap();
        let sharding_x = Sharding::new(logical_mesh.clone(), vec![ShardingDimension::sharded(["x"])]).unwrap();
        let sharding_y = Sharding::new(logical_mesh, vec![ShardingDimension::sharded(["y"])]).unwrap();
        let placed_now = DispatchKey {
            placements: Some(vec![Some(sharding_x.clone()), Some(sharding_y.clone())].into()),
            ..vector.clone()
        };
        let placed_before = DispatchKey {
            placements: Some(vec![None, Some(sharding_x.clone()), Some(sharding_y.clone())].into()),
            ..vector
        };
        let expected_placement_differences = vec![
            DispatchKeyDifference::new(
                Some(0),
                format!("the runtime placement over auto mesh axes is `{sharding_x}` now and none before"),
            ),
            DispatchKeyDifference::new(
                Some(1),
                format!("the runtime placement over auto mesh axes is `{sharding_y}` now and `{sharding_x}` before"),
            ),
            DispatchKeyDifference::new(
                Some(2),
                format!("the runtime placement over auto mesh axes is none now and `{sharding_y}` before"),
            ),
        ];
        assert_eq!(placed_now.differences(&placed_before), expected_placement_differences);
        assert_eq!(Session::dispatch_key_differences(&placed_now, &placed_before), expected_placement_differences);
    }

    #[test]
    fn test_compilation_key_bytes() {
        let first = CompilationKey(b"first-key".as_slice().into());
        let same = CompilationKey(b"first-key".as_slice().into());
        let second = CompilationKey(b"second-key".as_slice().into());

        assert_eq!(first.bytes(), b"first-key");
        assert_eq!(first, first.clone());
        assert_eq!(first, same);
        assert_eq!(hash_of(&first), hash_of(&same));
        assert_ne!(first, second);
        assert_ne!(hash_of(&first), hash_of(&second));
        assert!(!format!("{first:?}").is_empty());

        let entries = HashMap::from([(first, "cached")]);
        assert_eq!(entries.get(&same), Some(&"cached"));
        assert_eq!(entries.get(&second), None);
    }

    #[test]
    fn test_lowered_program_compilation_key() {
        let client = cpu_client(1);
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap().with_device_mesh(mesh.clone());
        let input_type = ArrayType::new(DataType::F32, Shape::new(vec![CoreDimension::Static(4)]))
            .with_sharding(Sharding::replicated(mesh.logical_mesh().clone(), 1))
            .unwrap();
        let staged = stage::<ArrayType, ArrayType, _>(|x| x.sin().unwrap(), input_type, CompilationOptions::new(mesh))
            .unwrap()
            .into_inner();
        let lowered_function = staged.lower(&session).unwrap();
        let lowered = lowered_function.lowered_program();
        let key = lowered.compilation_key().unwrap();
        let independent_session = Session::builder().client(client).build().unwrap();
        assert_eq!(session.compilation_key(lowered), Ok(key.clone()));
        assert_eq!(independent_session.compilation_key(lowered), Ok(key.clone()));

        let module = lowered.stable_hlo();
        let decoded: serde_json::Value = serde_json::from_slice(key.bytes()).unwrap();
        assert_eq!(decoded["schema_version"], PERSISTENT_KEY_SCHEMA_VERSION);
        assert_eq!(decoded["invocation"]["runtime_requirements"], serde_json::json!([]));
        let identity = &decoded["identity"];
        assert_eq!(identity["compiler_identity"], COMPILER_IDENTITY.as_str());
        let native_build = format!("{}-{}", ryft_xla_sys::XLA_COMMIT, ryft_xla_sys::XLA_BUILD);
        assert!(identity["compiler_identity"].as_str().unwrap().contains(&native_build));
        assert!(identity["compiler_identity"].as_str().unwrap().contains(ryft_xla_sys::JAX_COMMIT));
        assert_eq!(identity["platform_name"], client.platform_name().unwrap().as_ref());
        assert!(decoded["compilation_options"].as_array().is_some_and(|bytes| !bytes.is_empty()));
        assert_eq!(decoded["module"], module);
        assert!(module.contains("stablehlo.sine"));

        // A program lowered for a remote device has no target identity and cannot produce a compilation key.
        let mlir_program = staged.lifted_program().unwrap().to_mlir("main", &LoweringOptions::new()).unwrap();
        let remote = LoweredProgram::new(mlir_program, lowered.invocation().clone(), Arc::new([]));
        assert_eq!(
            remote.compilation_key(),
            Err(Error::from(ProgramError::UnsupportedOperation {
                message: "a program lowered for a device of another process has no target identity, so this process \
                          cannot compile it"
                    .to_string(),
            })),
        );
    }

    #[test]
    fn test_lowered_program_compilation_key_includes_runtime_requirements() {
        let client = cpu_client(1);
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap().with_device_mesh(mesh.clone());
        let array_type = ArrayType::new_static(DataType::F32, [4])
            .with_sharding(Sharding::replicated(mesh.logical_mesh().clone(), 1))
            .unwrap();
        let lower = |requirements| {
            let mut builder = ProgramBuilder::<Constant, Operation>::new();
            let input = builder.add_input(array_type.clone().into());
            let operation = CustomCallOperation::new("ryft.test.runtime", vec![array_type.clone()])
                .with_runtime_requirements(requirements)
                .unwrap();
            let output = builder.add_instruction(operation, Vec::new(), vec![input], None).unwrap()[0];
            let program = builder
                .build::<Vec<Constant>, Vec<Constant>>(vec![output], vec![Placeholder], vec![Placeholder])
                .unwrap();
            session.lower_program(&program, 0, &CompilationOptions::new(mesh.clone())).unwrap()
        };
        let requirement = RuntimeRequirement::new("test.runtime", 1).unwrap();
        let first = lower(vec![requirement.clone()]);
        let duplicate = lower(vec![requirement.clone(), requirement]);
        let changed_abi = lower(vec![RuntimeRequirement::new("test.runtime", 2).unwrap()]);
        let changed_identifier = lower(vec![RuntimeRequirement::new("test.other", 1).unwrap()]);

        assert_eq!(first.stable_hlo(), changed_abi.stable_hlo());
        assert_eq!(first.stable_hlo(), changed_identifier.stable_hlo());
        assert_eq!(first.compilation_key().unwrap(), duplicate.compilation_key().unwrap());
        assert_ne!(first.compilation_key().unwrap(), changed_abi.compilation_key().unwrap());
        assert_ne!(first.compilation_key().unwrap(), changed_identifier.compilation_key().unwrap());
    }

    #[test]
    fn test_lowered_program_compilation_key_includes_committed_outputs() {
        let client = cpu_client(2);
        let device = Device::from_pjrt(&client.addressable_devices().unwrap()[0]).unwrap();
        let mesh = DeviceMesh::new(LogicalMesh::single_device(), vec![device]).unwrap();
        let vector_type = ArrayType::new_static(DataType::F32, [4]);
        let memory_placement = |x: ArrayCompilationTracer| x.place(&Memory::Device, None).unwrap();

        // A placement that only names the memory where a device array already is lowers to nothing, so the function
        // that requests it lowers to the module of the identity, while committing every output of that function.
        let session = Session::builder().client(client).build().unwrap();
        let lower = |function: fn(ArrayCompilationTracer) -> ArrayCompilationTracer| {
            let staged =
                stage::<ArrayType, ArrayType, _>(function, vector_type.clone(), CompilationOptions::new(mesh.clone()))
                    .unwrap()
                    .into_inner();
            staged.lower(&session).unwrap().lowered_program().clone()
        };
        let placed = lower(memory_placement);
        let identity = lower(|x| x);
        assert_eq!(placed.stable_hlo(), identity.stable_hlo());
        assert_eq!(
            (placed.invocation().logical_committed_outputs(), identity.invocation().logical_committed_outputs()),
            (&[true][..], &[false][..]),
        );
        assert_ne!(placed.compilation_key().unwrap(), identity.compilation_key().unwrap());

        // An eager call therefore commits the outputs of each function as its direct execution does, whichever of the
        // two functions the compilation cache of the session sees first.
        for placed_first in [false, true] {
            let session = Session::builder().client(client).build().unwrap();
            let compile_function =
                |function: fn(ArrayCompilationTracer) -> ArrayCompilationTracer| -> CompiledFunction<ArrayType, ArrayType> {
                    compile(function, vector_type.clone(), &session, CompilationOptions::new(mesh.clone())).unwrap()
                };
            let input =
                Array::from_host_buffer(&session, vector_type.clone(), None, None, values_to_bytes(&[1.0f32; 4]))
                    .unwrap();
            let functions = if placed_first {
                [(true, compile_function(memory_placement)), (false, compile_function(|x| x))]
            } else {
                [(false, compile_function(|x| x)), (true, compile_function(memory_placement))]
            };
            for (committed, function) in functions {
                assert_eq!(function.executable().execute(&session, input.clone()).unwrap().is_committed(), committed);
                assert_eq!(function.call(input.clone()).unwrap().is_committed(), committed);
            }
        }
    }

    #[test]
    fn test_lowered_program_compilation_key_of_zero_data_type_identities() {
        let client = cpu_client(1);
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap().with_device_mesh(mesh.clone());
        let zero_type = ArrayType::new_static(DataType::Zero, [3])
            .with_sharding(Sharding::replicated(mesh.logical_mesh().clone(), 1))
            .unwrap();
        let lower = |input_type: ArrayType, options: CompilationOptions| {
            let staged = stage::<ArrayType, ArrayType, _>(|input| input, input_type, options).unwrap().into_inner();
            staged.lower(&session).unwrap().lowered_program().clone()
        };
        let identity = lower(zero_type.clone(), CompilationOptions::new(mesh.clone()));

        // An input of the zero data type has no buffer to donate, so a request to donate it is dropped and leaves the
        // compilation identity unchanged.
        let donated = lower(zero_type.clone(), CompilationOptions::new(mesh.clone()).with_donation_flags(true));
        assert_eq!(donated.invocation().donation_flags(), &[false]);
        assert_eq!(session.compilation_key(&donated).unwrap(), session.compilation_key(&identity).unwrap());

        // Boolean values retain executable `i1` inputs and outputs while the identity over the zero data type has an
        // empty executable signature. Their retained logical metadata also keeps their compilation identities distinct.
        let boolean = lower(zero_type.with_data_type(DataType::Boolean), CompilationOptions::new(mesh));
        assert_ne!(session.compilation_key(&boolean).unwrap(), session.compilation_key(&identity).unwrap());
    }

    #[test]
    fn test_lowered_program_persistent_compilation_key() {
        let client = cpu_client(1);
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap().with_device_mesh(mesh.clone());
        let input_type = ArrayType::new(DataType::F32, Shape::new(vec![CoreDimension::Static(4)]))
            .with_sharding(Sharding::replicated(mesh.logical_mesh().clone(), 1))
            .unwrap();
        let lower_with_options = |options: CompilationOptions| {
            stage::<ArrayType, ArrayType, _>(|x| x.sin().unwrap(), input_type.clone(), options)
                .unwrap()
                .into_inner()
                .lower(&session)
                .unwrap()
                .lowered_program()
                .clone()
        };
        let lowered = lower_with_options(CompilationOptions::new(mesh.clone()));

        // Disk entries and persistent profile keys use this canonical record byte for byte.
        let invocation = lowered.invocation();
        let identity = lowered.required_identity().unwrap();
        let positional_devices = identity.identifies_devices_by_position();
        let expected = serde_json::to_vec(&PersistentKey {
            schema_version: 1,
            module: &hex::encode(Sha256::digest(lowered.stable_hlo())),
            compilation_options: &invocation.pjrt_compilation_options().encode_persistent(positional_devices),
            signature: PersistentArraySignature::encode(
                invocation.logical_input_types(),
                invocation.logical_output_types(),
                true,
            )
            .unwrap(),
            invocation: PersistentInvocationMetadata::encode(invocation, positional_devices).unwrap(),
            identity,
            kernel_runtimes: Vec::new(),
        })
        .unwrap();
        assert_eq!(lowered.persistent_compilation_key().unwrap(), expected);
        assert_eq!(session.persistent_cache_key(&lowered), Ok(Some(expected.clone())));
        let record: serde_json::Value = serde_json::from_slice(&expected).unwrap();
        assert_eq!(record["invocation"].get("input_dimensions"), None);
        assert_eq!(record["invocation"].get("output_dimensions"), None);

        // Diagnostic-only compiler option overrides stay in the exact key while being excluded from the persistent
        // key, whereas options that affect generated code change both.
        let diagnostic = lower_with_options(
            CompilationOptions::new(mesh.clone())
                .with_pjrt_compilation_option_override("xla_dump_to", OptionValue::StringField("/tmp/hlo".to_string())),
        );
        let code_affecting = lower_with_options(
            CompilationOptions::new(mesh)
                .with_pjrt_compilation_option_override("xla_cpu_enable_fast_math", OptionValue::BoolField(false)),
        );
        assert_ne!(diagnostic.compilation_key().unwrap(), lowered.compilation_key().unwrap());
        assert_eq!(diagnostic.persistent_compilation_key().unwrap(), expected);
        assert_ne!(code_affecting.compilation_key().unwrap(), lowered.compilation_key().unwrap());
        assert_ne!(code_affecting.persistent_compilation_key().unwrap(), expected);

        // A program lowered for a remote device has no target identity and cannot produce a persistent key.
        let mut builder = ProgramBuilder::<Constant, Operation>::new();
        let input = builder.add_input(input_type.into());
        let program = builder
            .build::<Vec<Constant>, Vec<Constant>>(vec![input], vec![Placeholder], vec![Placeholder])
            .unwrap();
        let mlir_program = program.to_mlir("main", &LoweringOptions::new()).unwrap();
        let remote = LoweredProgram::new(mlir_program, lowered.invocation().clone(), Arc::new([]));
        assert_eq!(
            remote.persistent_compilation_key(),
            Err(Error::from(ProgramError::UnsupportedOperation {
                message: "a program lowered for a device of another process has no target identity, so this process \
                          cannot compile it"
                    .to_string(),
            })),
        );
    }

    #[test]
    fn test_lowered_program_persistent_compilation_key_ignores_provenance() {
        let client = cpu_client(1);
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap().with_device_mesh(mesh.clone());
        let array_type = ArrayType::new_static(DataType::F32, [4])
            .with_sharding(Sharding::replicated(mesh.logical_mesh().clone(), 1))
            .unwrap();
        let lower = |provenance: Option<Provenance>| {
            let mut builder = ProgramBuilder::<Constant, Operation>::new();
            let input = builder.add_input(array_type.clone().into());
            let output = builder.add_instruction(AddOperation::new(), Vec::new(), vec![input, input], provenance);
            let output = output.unwrap()[0];
            let program = builder
                .build::<Vec<Constant>, Vec<Constant>>(vec![output], vec![Placeholder], vec![Placeholder])
                .unwrap();
            session.lower_program(&program, 0, &CompilationOptions::new(mesh.clone())).unwrap()
        };
        let scope = |name: &str| Some(Provenance::scope(ProvenanceScope::new(name), Provenance::unknown()));
        let unscoped = lower(None);
        let first = lower(scope("first"));
        let second = lower(scope("second"));

        // Modules with provenance print their locations, and the digest of their text without debug information is
        // the digest of the text of the module without provenance.
        assert_ne!(first.stable_hlo(), second.stable_hlo());
        let unscoped_digest: [u8; 32] = Sha256::digest(unscoped.stable_hlo()).into();
        assert_eq!(unscoped.digest(), &unscoped_digest);
        assert_eq!(first.digest(), &unscoped_digest);
        assert_eq!(second.digest(), &unscoped_digest);

        // The exact keys differ, so the in-memory cache keeps the locations of each lowering, while the persistent
        // keys agree, so the disk cache and the artifact exchange share one executable.
        let unscoped_key = unscoped.compilation_key().unwrap();
        let first_key = first.compilation_key().unwrap();
        let second_key = second.compilation_key().unwrap();
        assert_ne!(first_key, second_key);
        assert_ne!(first_key, unscoped_key);
        let persistent = first.persistent_compilation_key().unwrap();
        assert_eq!(persistent, second.persistent_compilation_key().unwrap());
        assert_eq!(persistent, unscoped.persistent_compilation_key().unwrap());
    }

    #[test]
    fn test_lowered_program_persistent_compilation_key_identifies_devices_by_position() {
        let client = cpu_client(4);
        let devices = client
            .addressable_devices()
            .unwrap()
            .into_iter()
            .map(|device| Device::from_pjrt(device).unwrap())
            .collect::<Vec<_>>();
        let session = Session::builder().client(client).build().unwrap();
        let lower = |axis: &str, devices: &[Device]| {
            let axis = MeshAxis::new(axis, devices.len(), MeshAxisType::Explicit).unwrap();
            let mesh = DeviceMesh::new(LogicalMesh::new(vec![axis]).unwrap(), devices.to_vec()).unwrap();
            let array_type = ArrayType::new_static(DataType::F32, [4])
                .with_sharding(Sharding::replicated(mesh.logical_mesh().clone(), 1))
                .unwrap();
            let mut builder = ProgramBuilder::<Constant, Operation>::new();
            let input = builder.add_input(array_type.into());
            let output = builder.add_instruction(AddOperation::new(), Vec::new(), vec![input, input], None).unwrap()[0];
            let program = builder
                .build::<Vec<Constant>, Vec<Constant>>(vec![output], vec![Placeholder], vec![Placeholder])
                .unwrap();
            session.lower_program(&program, 0, &CompilationOptions::new(mesh)).unwrap()
        };
        let first = lower("x", &devices[..2]);
        let second = lower("x", &devices[2..]);

        // The exact keys name the devices, so the in-memory cache keeps one executable per pair of devices, while the
        // persistent keys of CPU executables name positions, so the disk cache and the artifact exchange share one.
        assert_ne!(first.compilation_key().unwrap(), second.compilation_key().unwrap());
        let persistent = first.persistent_compilation_key().unwrap();
        assert_eq!(persistent, second.persistent_compilation_key().unwrap());

        // Another logical mesh or another device count changes the persistent key.
        assert_ne!(persistent, lower("y", &devices[2..]).persistent_compilation_key().unwrap());
        assert_ne!(persistent, lower("x", &devices[..3]).persistent_compilation_key().unwrap());
    }

    #[test]
    fn test_eager_dispatch_key_new() {
        let client = cpu_client(2);
        let mesh = domain_mesh(client, "x", 2);
        let session = Session::builder().client(client).build().unwrap();
        let add_operation = Operation::Array(AddOperation::new().into());
        let mul_operation = Operation::Array(MulOperation::new().into());
        let replicated = Sharding::replicated(mesh.logical_mesh().clone(), 1);
        let sharded = Sharding::new(mesh.logical_mesh().clone(), vec![ShardingDimension::sharded(["x"])]).unwrap();
        let replicated_array = Value::Array(
            Array::from_host_buffer(
                &session,
                ArrayType::new_static(DataType::F32, [4]),
                mesh.clone(),
                Some(replicated),
                values_to_bytes(&[1.0f32, 2.0, 3.0, 4.0]),
            )
            .unwrap(),
        );
        let sharded_array = Value::Array(
            Array::from_host_buffer(
                &session,
                ArrayType::new_static(DataType::F32, [4]),
                mesh.clone(),
                Some(sharded),
                values_to_bytes(&[1.0f32, 2.0, 3.0, 4.0]),
            )
            .unwrap(),
        );
        assert_eq!(replicated_array.r#type(), sharded_array.r#type());

        let region_key = |operation: Operation, provenance: Option<Provenance>| {
            let mut builder = ProgramBuilder::<Constant, Operation>::new();
            let input = builder.add_input(ArrayType::scalar(DataType::F32).into());
            let output = builder.add_instruction(operation, Vec::new(), vec![input, input], provenance).unwrap()[0];
            let program = builder
                .build::<Vec<Constant>, Vec<Constant>>(vec![output], vec![Placeholder], vec![Placeholder])
                .unwrap();
            program.entry_region_ref().key()
        };
        let add_region = region_key(
            add_operation.clone(),
            Some(Provenance::scope(ProvenanceScope::new("first"), Provenance::unknown())),
        );
        let add_region_renamed = region_key(
            add_operation.clone(),
            Some(Provenance::scope(ProvenanceScope::new("second"), Provenance::unknown())),
        );
        let mul_region = region_key(mul_operation.clone(), None);

        let inputs = [
            replicated_array.clone(),
            Value::Dimension(Dimension::new(DimensionValue::constant(2).unwrap(), session.clone())),
        ];
        let key = EagerDispatchKey::new(add_operation.clone(), Arc::from([add_region]), &inputs, Some(mesh.clone()));
        let same_key =
            EagerDispatchKey::new(add_operation.clone(), Arc::from([add_region_renamed]), &inputs, Some(mesh.clone()));

        // Equal keys, including regions that differ only in provenance, compare and hash alike.
        assert!(key == key.clone());
        assert!(key == same_key);
        assert_eq!(hash_of(&key), hash_of(&same_key));
        let borrowed_view: &dyn EagerDispatchKeyView = key.borrow();
        assert_eq!(hash_of(borrowed_view), hash_of(&key));

        // Operation, attached regions, input arity, runtime placement over auto axes, dimension extent, and mesh all
        // participate in key identity.
        let different_operation =
            EagerDispatchKey::new(mul_operation, same_key.regions.clone(), &inputs, Some(mesh.clone()));
        let different_region =
            EagerDispatchKey::new(add_operation.clone(), Arc::from([mul_region]), &inputs, Some(mesh.clone()));
        let different_input_count =
            EagerDispatchKey::new(add_operation.clone(), same_key.regions.clone(), &inputs[..1], Some(mesh.clone()));
        let different_auto_sharding = EagerDispatchKey::new(
            add_operation.clone(),
            same_key.regions.clone(),
            &[sharded_array, inputs[1].clone()],
            Some(mesh.clone()),
        );
        let different_dimension = EagerDispatchKey::new(
            add_operation.clone(),
            same_key.regions.clone(),
            &[replicated_array, Value::Dimension(Dimension::new(DimensionValue::constant(3).unwrap(), session))],
            Some(mesh),
        );
        let without_mesh = EagerDispatchKey::new(add_operation, same_key.regions.clone(), &inputs, None);
        for other in [
            different_operation,
            different_region,
            different_input_count,
            different_auto_sharding,
            different_dimension,
            without_mesh,
        ] {
            assert!(key != other);
            assert_ne!(hash_of(&key), hash_of(&other));
        }
    }

    #[test]
    fn test_eager_dispatch_query_lookup() {
        let client = cpu_client(2);
        let mesh = domain_mesh(client, "x", 2);
        let session = Session::builder().client(client).build().unwrap();
        let operation = Operation::Array(AddOperation::new().into());
        let other_operation = Operation::Array(MulOperation::new().into());
        let replicated = Sharding::replicated(mesh.logical_mesh().clone(), 1);
        let sharded = Sharding::new(mesh.logical_mesh().clone(), vec![ShardingDimension::sharded(["x"])]).unwrap();
        let replicated_array = Value::Array(
            Array::from_host_buffer(
                &session,
                ArrayType::new_static(DataType::F32, [4]),
                mesh.clone(),
                Some(replicated),
                values_to_bytes(&[1.0f32, 2.0, 3.0, 4.0]),
            )
            .unwrap(),
        );
        let sharded_array = Value::Array(
            Array::from_host_buffer(
                &session,
                ArrayType::new_static(DataType::F32, [4]),
                mesh.clone(),
                Some(sharded),
                values_to_bytes(&[1.0f32, 2.0, 3.0, 4.0]),
            )
            .unwrap(),
        );
        let inputs = [
            replicated_array.clone(),
            Value::Dimension(Dimension::new(DimensionValue::constant(2).unwrap(), session.clone())),
        ];
        let mut builder = ProgramBuilder::<Constant, Operation>::new();
        let region_input = builder.add_input(ArrayType::scalar(DataType::F32).into());
        let region = builder
            .build::<Vec<Constant>, Vec<Constant>>(vec![region_input], vec![Placeholder], vec![Placeholder])
            .unwrap()
            .entry_region_ref()
            .key();
        let regions = [region.clone()];
        let query = EagerDispatchQuery::new(&operation, &regions, &inputs, Some(&mesh));
        let key = EagerDispatchKey::new(operation.clone(), Arc::from([region]), &inputs, Some(mesh.clone()));
        let query_hash = hash_of(&query as &dyn EagerDispatchKeyView);

        // Owned keys borrow as views that equal, and hash like, the queries that they were built from.
        let borrowed_key: &dyn EagerDispatchKeyView = key.borrow();
        assert!(borrowed_key == &query as &dyn EagerDispatchKeyView);
        assert_eq!(hash_of(borrowed_key), query_hash);
        assert_eq!(hash_of(&key), query_hash);

        let cache = SpecializationCache::new(1);
        assert_eq!(query.lookup(&cache), None);
        cache.get_or_try_insert_with(key.clone(), || Ok::<_, Error>(7usize)).unwrap();
        assert_eq!(query.lookup(&cache), Some(7));

        // Queries that differ in any component miss without allocating an owned key.
        let sharded_inputs = [sharded_array, inputs[1].clone()];
        let other_dimension_inputs =
            [replicated_array, Value::Dimension(Dimension::new(DimensionValue::constant(3).unwrap(), session))];
        for miss in [
            EagerDispatchQuery::new(&other_operation, &regions, &inputs, Some(&mesh)),
            EagerDispatchQuery::new(&operation, &[], &inputs, Some(&mesh)),
            EagerDispatchQuery::new(&operation, &regions, &inputs[..1], Some(&mesh)),
            EagerDispatchQuery::new(&operation, &regions, &sharded_inputs, Some(&mesh)),
            EagerDispatchQuery::new(&operation, &regions, &other_dimension_inputs, Some(&mesh)),
            EagerDispatchQuery::new(&operation, &regions, &inputs, None),
        ] {
            assert!(borrowed_key != &miss as &dyn EagerDispatchKeyView);
            assert_eq!(miss.lookup(&cache), None);
        }
    }

    #[test]
    fn test_canonical_boundary_types() {
        let bounds = DimensionBounds::non_negative(Some(4)).unwrap();
        let wider_bounds = DimensionBounds::non_negative(Some(8)).unwrap();
        let batch = DimensionVariable::new("batch", bounds);
        let renamed = DimensionVariable::new("renamed", bounds);
        let first = DimensionVariable::new("first", bounds);
        let second = DimensionVariable::new("second", bounds);
        let wider = DimensionVariable::new("batch", wider_bounds);
        let vector = |variable: DimensionVariable| ArrayType::new(DataType::F32, Shape::new(vec![variable.into()]));
        let matrix = |rows: DimensionVariable, columns: DimensionVariable| {
            ArrayType::new(DataType::F32, Shape::new(vec![rows.into(), columns.into()]))
        };

        // Variable names are omitted, while variable sharing within inputs, across inputs and outputs, and bounds
        // all remain part of the canonical boundary encoding.
        assert_eq!(
            canonical_boundary_types(&[matrix(batch.clone(), batch.clone())], &[vector(batch)]),
            canonical_boundary_types(&[matrix(renamed.clone(), renamed.clone())], &[vector(renamed)]),
        );
        assert_ne!(
            canonical_boundary_types(&[matrix(first.clone(), first.clone())], &[vector(first.clone())]),
            canonical_boundary_types(&[matrix(first.clone(), second.clone())], &[vector(first.clone())]),
        );
        assert_ne!(
            canonical_boundary_types(&[vector(first.clone())], &[vector(first.clone())]),
            canonical_boundary_types(&[vector(first)], &[vector(second)]),
        );
        assert_ne!(
            canonical_boundary_types(&[vector(DimensionVariable::new("batch", bounds))], &[]),
            canonical_boundary_types(&[vector(wider)], &[]),
        );
    }

    #[test]
    fn test_normalize_dispatch_signature() {
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let sharding = Sharding::replicated(mesh.logical_mesh().clone(), 2);

        // Exact normalization applies sharding overrides, strips layouts only from inputs marked for automatic layout,
        // and shares the resulting type slice with `DispatchKeyKind::Exact`.
        let layout = Layout::Tiled(TiledLayout::new(vec![0, 1], Vec::new()));
        let matrix_with_layout = ArrayType::new_static(DataType::F32, [2, 3]).with_layout(layout.clone());
        let reference_with_layout = ReferenceType::new(matrix_with_layout.clone());
        let dimension_type = DimensionType::new("n", DimensionBounds::new(1, Some(5)).unwrap());
        let exact_options =
            CompilationOptions::new(mesh.clone()).with_automatic_input_layouts(vec![true, false, true, true]);
        let (exact_key, exact_types) = normalize_dispatch_signature(
            vec![
                (Type::Array(matrix_with_layout.clone()), ()),
                (Type::Array(matrix_with_layout.clone()), ()),
                (Type::Reference(reference_with_layout), ()),
                (Type::Dimension(dimension_type.clone()), ()),
            ],
            &exact_options,
            None,
        )
        .unwrap();
        assert_eq!(
            exact_types.as_ref(),
            &[
                Type::Array(ArrayType::new_static(DataType::F32, [2, 3])),
                Type::Array(matrix_with_layout),
                Type::Reference(ReferenceType::new(ArrayType::new_static(DataType::F32, [2, 3]))),
                Type::Dimension(dimension_type),
            ],
        );
        let DispatchKeyKind::Exact(shared_types) = &exact_key.kind else {
            panic!("exact normalization must produce an exact dispatch key");
        };
        assert!(Arc::ptr_eq(shared_types, &exact_types));

        let sharded_options = CompilationOptions::new(mesh.clone()).with_input_shardings(vec![sharding.clone()]);
        let (_, sharded_types) = normalize_dispatch_signature(
            vec![(Type::Array(ArrayType::new_static(DataType::F32, [2, 3])), ())],
            &sharded_options,
            None,
        )
        .unwrap();
        assert_eq!(
            sharded_types.as_ref(),
            &[Type::Array(
                ArrayType::new_static(DataType::F32, [2, 3]).with_sharding(sharding.without_auto_axes()).unwrap()
            )],
        );
        assert_eq!(
            normalize_dispatch_signature(Vec::<(Type, ())>::new(), &sharded_options, None),
            Err(Error::Compilation(CompilationError::ShardingCountMismatch {
                side: BoundarySide::Input,
                expected: 0,
                actual: 1,
            })),
        );

        // Bucketed normalization groups extents in the same bucket under one key, stages generated variable names,
        // and numbers dimension variables by first occurrence rather than by name.
        let options = CompilationOptions::new(mesh)
            .with_input_extent_bucketing(InputExtentBucketing::every_axis(ExtentBucketing::PowerOfTwo));
        let bounds = DimensionBounds::new(0, Some(5)).unwrap();
        let vector_type =
            |dimension: CoreDimension| Type::from(ArrayType::new(DataType::F32, Shape::new(vec![dimension])));
        let key = |input_types: Vec<Type>| {
            let inputs = input_types.into_iter().map(|r#type| (r#type, ())).collect();
            normalize_dispatch_signature(inputs, &options, options.input_extent_bucketing()).unwrap().0
        };

        let (three_key, three_types) = normalize_dispatch_signature(
            vec![(vector_type(CoreDimension::Static(3)), ())],
            &options,
            options.input_extent_bucketing(),
        )
        .unwrap();
        assert_eq!(three_key, key(vec![vector_type(CoreDimension::Static(4))]));
        assert_ne!(three_key, key(vec![vector_type(CoreDimension::Static(5))]));
        let [Type::Array(three_type)] = three_types.as_ref() else {
            panic!("bucketing must stage one array input type");
        };
        let [CoreDimension::Dynamic(variable)] = three_type.shape().dimensions() else {
            panic!("bucketing must stage a rank-1 bounded dynamic axis");
        };
        assert_eq!(variable.name(), "input_0_axis_0");
        assert_eq!(variable.bounds(), bounds);

        let first = DimensionVariable::new("first", bounds);
        let second = DimensionVariable::new("second", bounds);
        let renamed = DimensionVariable::new("renamed", bounds);
        assert_eq!(
            key(vec![vector_type(first.clone().into()), vector_type(first.clone().into())]),
            key(vec![vector_type(renamed.clone().into()), vector_type(renamed.into())]),
        );
        assert_ne!(
            key(vec![vector_type(first.clone().into()), vector_type(first.clone().into())]),
            key(vec![vector_type(first.clone().into()), vector_type(second.into())]),
        );

        // Everything that the carrier without a shape retains (e.g., element data type, layout, and memory) and the
        // rank still discriminate bucketed keys.
        let base = ArrayType::new(DataType::F32, Shape::new(vec![first.clone().into()]));
        assert_ne!(
            key(vec![base.clone().into()]),
            key(vec![ArrayType::new(DataType::F64, Shape::new(vec![first.clone().into()])).into()]),
        );
        assert_ne!(
            key(vec![base.clone().into()]),
            key(vec![base.clone().with_layout(Layout::Tiled(TiledLayout::new(vec![0], Vec::new()))).into()]),
        );
        assert_ne!(
            key(vec![base.into()]),
            key(vec![
                ArrayType::new(DataType::F32, Shape::new(vec![first.clone().into()]))
                    .with_memory(Memory::Host { pinned: false })
                    .into(),
            ]),
        );
        assert_ne!(
            key(vec![vector_type(first.clone().into())]),
            key(vec![ArrayType::new(DataType::F32, Shape::new(vec![first.clone().into(), first.into()])).into()]),
        );
    }

    #[test]
    fn test_normalize_dispatch_signature_buckets_selected_axes() {
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let bucketing = InputExtentBucketing::new()
            .with_axes([(0, 0), (1, 0)], ExtentBucketing::Boundaries([4, 16].into()))
            .with_axes([(1, 1)], ExtentBucketing::MultipleOf(NonZeroUsize::new(8).unwrap()));
        let options = CompilationOptions::new(mesh.clone()).with_input_extent_bucketing(bucketing);
        let matrix_type = |rows: usize, columns: usize| {
            let dimensions = vec![CoreDimension::Static(rows), CoreDimension::Static(columns)];
            Type::from(ArrayType::new(DataType::F32, Shape::new(dimensions)))
        };
        let signature = |first: Type, second: Type| {
            normalize_dispatch_signature(vec![(first, ()), (second, ())], &options, options.input_extent_bucketing())
        };

        // The two axes that are selected together share one variable with the bound of their bucket, the other
        // selected axis has a variable of its own, and the axis that is not selected keeps its extent.
        let (key, input_types) = signature(matrix_type(3, 7), matrix_type(3, 5)).unwrap();
        let [Type::Array(first_type), Type::Array(second_type)] = input_types.as_ref() else {
            panic!("bucketing must stage two array input types");
        };
        let [CoreDimension::Dynamic(rows), CoreDimension::Static(7)] = first_type.shape().dimensions() else {
            panic!("bucketing must stage only the first axis of the first input as dynamic");
        };
        let [CoreDimension::Dynamic(shared_rows), CoreDimension::Dynamic(columns)] = second_type.shape().dimensions()
        else {
            panic!("bucketing must stage both axes of the second input as dynamic");
        };
        assert_eq!(rows, shared_rows);
        assert_eq!(rows.name(), "input_0_axis_0");
        assert_eq!(rows.bounds(), DimensionBounds::new(0, Some(5)).unwrap());
        assert_eq!(columns.name(), "input_1_axis_1");
        assert_eq!(columns.bounds(), DimensionBounds::new(0, Some(9)).unwrap());

        // Calls whose selected axes land in the same buckets share one key, while a call in another bucket and a call
        // that differs in the axis that is not selected have keys of their own.
        assert_eq!(key, signature(matrix_type(4, 7), matrix_type(4, 8)).unwrap().0);
        assert_ne!(key, signature(matrix_type(5, 7), matrix_type(5, 5)).unwrap().0);
        assert_ne!(key, signature(matrix_type(3, 7), matrix_type(3, 9)).unwrap().0);
        assert_ne!(key, signature(matrix_type(3, 8), matrix_type(3, 5)).unwrap().0);

        // Axes selected together must agree on their runtime extent, and extents without a finite bucket bound fail.
        assert_eq!(
            signature(matrix_type(3, 7), matrix_type(2, 5)),
            Err(Error::from(ProgramError::InvalidArgument {
                message: "input 1 axis 0 has extent 2, but it is bucketed together with input 0 axis 0, which has \
                          extent 3"
                    .to_string(),
            })),
        );
        assert_eq!(
            signature(matrix_type(17, 7), matrix_type(17, 5)),
            Err(Error::from(ProgramError::InvalidArgument {
                message: "cannot select a finite input-extent bucket for input 0 axis 0 with extent 17".to_string(),
            })),
        );
        let max_boundary = CompilationOptions::new(mesh).with_input_extent_bucketing(InputExtentBucketing::every_axis(
            ExtentBucketing::Boundaries([usize::MAX].into()),
        ));
        assert_eq!(
            normalize_dispatch_signature(
                vec![(Type::from(ArrayType::new_static(DataType::F32, [1])), ())],
                &max_boundary,
                max_boundary.input_extent_bucketing(),
            ),
            Err(Error::from(ProgramError::InvalidArgument {
                message: "cannot select a finite input-extent bucket for input 0 axis 0 with extent 1".to_string(),
            })),
        );
    }

    #[test]
    fn test_normalize_dispatch_signature_buckets_selected_axes_with_static_shapes() {
        // Static shapes need no dynamic dimensions, so bucketing them also supports a mesh with several devices.
        let variable = DimensionVariable::new("n", DimensionBounds::new(0, Some(5)).unwrap());
        let options = CompilationOptions::new(domain_mesh(cpu_client(2), "x", 2)).with_input_extent_bucketing(
            InputExtentBucketing::new()
                .with_axes([(0, 0), (1, 0)], ExtentBucketing::Boundaries([4, 16].into()))
                .with_static_shapes(),
        );
        let signature = |rows: usize| {
            let first_type = ArrayType::new_static(DataType::F32, [rows, 7]);
            let second_type =
                ArrayType::new(DataType::F32, Shape::new(vec![CoreDimension::Static(rows), variable.clone().into()]));
            normalize_dispatch_signature(
                vec![(Type::from(first_type), ()), (Type::from(second_type), ())],
                &options,
                options.input_extent_bucketing(),
            )
            .unwrap()
        };

        // The selected axes have the extent at the bound of their bucket, while an axis that is not selected keeps its
        // extent and an axis that is already dynamic keeps its variable.
        let (key, input_types) = signature(3);
        let first_type = ArrayType::new_static(DataType::F32, [4, 7]);
        let second_type =
            ArrayType::new(DataType::F32, Shape::new(vec![CoreDimension::Static(4), variable.clone().into()]));
        assert_eq!(input_types.as_ref(), &[Type::from(first_type), Type::from(second_type)]);

        // The types at the bounds identify the bucket on their own, so a call at the bound shares the key.
        assert_eq!(key, DispatchKey::new(DispatchKeyKind::Exact(input_types)));
        assert_eq!(key, signature(4).0);
        assert_ne!(key, signature(5).0);
    }

    #[test]
    fn test_normalize_dispatch_signature_rejects_unsupported_signatures() {
        let single_device_mesh = domain_mesh(execution_client(), "x", 1);
        let bucketing = InputExtentBucketing::every_axis(ExtentBucketing::PowerOfTwo);
        let bucketing = Some(&bucketing);
        let bucketed_options = CompilationOptions::new(single_device_mesh.clone())
            .with_input_extent_bucketing(InputExtentBucketing::every_axis(ExtentBucketing::PowerOfTwo));
        let dimension_type = DimensionType::new("extent", DimensionBounds::new(1, Some(5)).unwrap());
        assert!(matches!(
            normalize_dispatch_signature(vec![(dimension_type.clone().into(), ())], &bucketed_options, bucketing),
            Err(Error::Compilation(CompilationError::InvalidOptions { reason }))
                if reason == format!(
                    "input-extent bucketing only supports array inputs, but input 0 has first-class dimension type \
                     `{dimension_type}`",
                ),
        ));

        // Exact dispatch admits structural reference types for the stateful call surface that callers opt into,
        // while bucketed dispatch rejects them because bucketing accepts only array inputs.
        let reference_type = ReferenceType::new(ArrayType::scalar(DataType::F32));
        let reference_input_types: Arc<[Type]> = vec![Type::Reference(reference_type.clone())].into();
        assert_eq!(
            normalize_dispatch_signature(
                vec![(Type::Reference(reference_type.clone()), ())],
                &CompilationOptions::new(single_device_mesh),
                None,
            ),
            Ok((DispatchKey::new(DispatchKeyKind::Exact(reference_input_types.clone())), reference_input_types)),
        );
        assert!(matches!(
            normalize_dispatch_signature(
                vec![(Type::Reference(reference_type.clone()), ())],
                &bucketed_options,
                bucketing,
            ),
            Err(Error::Compilation(CompilationError::UnsupportedReferenceAbi { reason }))
                if reason == "external reference input 0 does not support input-extent bucketing",
        ));

        let multi_device_options = CompilationOptions::new(domain_mesh(cpu_client(2), "x", 2))
            .with_input_extent_bucketing(InputExtentBucketing::every_axis(ExtentBucketing::PowerOfTwo));
        let vector_type = ArrayType::new(DataType::F32, Shape::new(vec![CoreDimension::Static(3)]));
        assert!(matches!(
            normalize_dispatch_signature(vec![(vector_type.into(), ())], &multi_device_options, bucketing),
            Err(Error::Compilation(CompilationError::InvalidOptions { reason }))
                if reason == "input-extent bucketing with dynamic shapes is unsupported on multi-device meshes \
                              because it requires disabling the Shardy partitioner; use \
                              `InputExtentBucketing::with_static_shapes`",
        ));

        // Multi-device bucketing is rejected before inspecting individual input kinds.
        assert!(matches!(
            normalize_dispatch_signature(vec![(Type::Reference(reference_type), ())], &multi_device_options, bucketing),
            Err(Error::Compilation(CompilationError::InvalidOptions { reason }))
                if reason == "input-extent bucketing with dynamic shapes is unsupported on multi-device meshes \
                              because it requires disabling the Shardy partitioner; use \
                              `InputExtentBucketing::with_static_shapes`",
        ));
    }

    #[test]
    fn test_normalize_dispatch_signature_rejects_invalid_axis_selections() {
        let mesh = domain_mesh(execution_client(), "x", 1);
        let vector_type =
            |dimension: CoreDimension| Type::from(ArrayType::new(DataType::F32, Shape::new(vec![dimension])));

        let options = CompilationOptions::new(mesh.clone())
            .with_input_extent_bucketing(InputExtentBucketing::new().with_axes([(1, 0)], ExtentBucketing::PowerOfTwo));
        assert!(matches!(
            normalize_dispatch_signature(
                vec![(vector_type(CoreDimension::Static(3)), ())],
                &options,
                options.input_extent_bucketing(),
            ),
            Err(Error::Compilation(CompilationError::InvalidOptions { reason }))
                if reason == "input-extent bucketing selects input 1, but the input count is 1",
        ));

        let options = CompilationOptions::new(mesh.clone())
            .with_input_extent_bucketing(InputExtentBucketing::new().with_axes([(0, 1)], ExtentBucketing::PowerOfTwo));
        assert!(matches!(
            normalize_dispatch_signature(
                vec![(vector_type(CoreDimension::Static(3)), ())],
                &options,
                options.input_extent_bucketing(),
            ),
            Err(Error::Compilation(CompilationError::InvalidOptions { reason }))
                if reason == "input-extent bucketing selects axis 1 of input 0, which has rank 1",
        ));

        // An axis belongs to one bucketed dimension, whether it is repeated in one selection or across two.
        let options = CompilationOptions::new(mesh.clone()).with_input_extent_bucketing(
            InputExtentBucketing::new().with_axes([(0, 0), (0, 0)], ExtentBucketing::PowerOfTwo),
        );
        assert!(matches!(
            normalize_dispatch_signature(
                vec![(vector_type(CoreDimension::Static(3)), ())],
                &options,
                options.input_extent_bucketing(),
            ),
            Err(Error::Compilation(CompilationError::InvalidOptions { reason }))
                if reason == "input-extent bucketing selects axis 0 of input 0 more than once",
        ));
        let options = CompilationOptions::new(mesh.clone()).with_input_extent_bucketing(
            InputExtentBucketing::new()
                .with_axes([(0, 0)], ExtentBucketing::PowerOfTwo)
                .with_axes([(0, 0)], ExtentBucketing::MultipleOf(NonZeroUsize::new(8).unwrap())),
        );
        assert!(matches!(
            normalize_dispatch_signature(
                vec![(vector_type(CoreDimension::Static(3)), ())],
                &options,
                options.input_extent_bucketing(),
            ),
            Err(Error::Compilation(CompilationError::InvalidOptions { reason }))
                if reason == "input-extent bucketing selects axis 0 of input 0 more than once",
        ));

        // A selected axis must be static at the call, while an axis that only the rule of every axis covers may
        // already be dynamic and is then left as it is.
        let variable = DimensionVariable::new("n", DimensionBounds::new(0, Some(5)).unwrap());
        let options = CompilationOptions::new(mesh.clone())
            .with_input_extent_bucketing(InputExtentBucketing::new().with_axes([(0, 0)], ExtentBucketing::PowerOfTwo));
        assert!(matches!(
            normalize_dispatch_signature(
                vec![(vector_type(variable.clone().into()), ())],
                &options,
                options.input_extent_bucketing(),
            ),
            Err(Error::Compilation(CompilationError::InvalidOptions { reason }))
                if reason == "input-extent bucketing selects axis 0 of input 0, which is already dynamic",
        ));
        let options = CompilationOptions::new(mesh)
            .with_input_extent_bucketing(InputExtentBucketing::every_axis(ExtentBucketing::PowerOfTwo));
        let (_, input_types) = normalize_dispatch_signature(
            vec![(vector_type(variable.clone().into()), ())],
            &options,
            options.input_extent_bucketing(),
        )
        .unwrap();
        assert_eq!(input_types.as_ref(), &[vector_type(variable.into())]);
    }
}
