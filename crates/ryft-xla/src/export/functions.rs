//! Exported functions and the functions of [`Session`] that export staged functions and load exported ones.
//! [`Session::export_staged_function`] lowers a [`StagedFunction`] for the platforms of [`ExportOptions`] and returns
//! an [`ExportedFunction`], and [`Session::load_exported_function`] validates an [`ExportedFunction`] against a mesh
//! of the session and compiles it into an [`ExecutableFunction`]. The [module documentation](crate::export) describes
//! the artifact, its calling convention, and what loading validates.

use std::borrow::Cow;
use std::collections::BTreeSet;
use std::sync::{Arc, OnceLock};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use ryft_core::{
    Array as CoreArray, ArrayType, CallOperation, Cast, CompositeCallContext, Context, ContextProjection,
    CustomRuleTracer, DataType, DeviceMesh, DifferentiableType, ExecutableFunction as CoreExecutableFunction,
    LogicalMesh, ParameterPathSegment, Parameterized, ParameterizedFamily, Placeholder, ProgramError, ProjectedContext,
    ProjectedValue, ReverseModeDifferentiate, Sharding, Typed, Value as CoreValue, ValueProjection, composite,
};
use ryft_mlir::dialects::func::FuncOperationRef;
use ryft_mlir::dialects::shardy;
use ryft_mlir::dialects::stable_hlo::CompatibilityRequirement;
use ryft_mlir::{
    ArrayAttributeRef, Attribute, AttributeRef, Block, Context as MlirContext, DialectHandle, DictionaryAttributeRef,
    Function, HasCallableArgumentAndResultAttributes, Module, OpRef, Operation as MlirOperation, Region, StringRef,
    SymbolTable, TensorTypeRef, Type as MlirType, TypeRef, UnrankedTensorTypeRef, Value as MlirValue, WalkOrder,
    WalkResult,
};
use ryft_pjrt::BufferType;

use crate::arrays::host::validate_mesh_devices;
use crate::arrays::retained::SessionConstant;
use crate::compilation::options::{ClientShardyExtension, PjrtCompilationOptionsExtension};
use crate::compilation::programs::OutputDeviceAssignment;
use crate::{
    Array, ArrayCompilationTracer, ArrayTypeLoweringExtension, BoundaryMapping, BoundarySide, CompilationError,
    CompilationOptions, Constant, EXPORTED_CALL_OPERATION_NAME, Error, ExecutableFunction, ExportedCallOperation,
    HostConstant, InvocationMetadata, LogicalMeshExtension, LoweredProgram, MlirProgram, OpenDimensions, Operation,
    RuntimeRequirement, SHARDY_MESH_SYMBOL_NAME, Session, ShardingExtension, StagedFunction, Type, Value,
};

use super::ExportError;

/// Options of the export of a staged function. Refer to [`Session::export_staged_function`] for more information.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ExportOptions {
    /// Case-sensitive PJRT names of the platforms that the function is exported for, or empty for the platform of the
    /// exporting session.
    platforms: Vec<String>,

    /// Order of the reverse mode derivatives that are exported with the function.
    vjp_order: usize,
}

impl ExportOptions {
    /// Creates options that export a function for the platform of the exporting session.
    #[inline]
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns these options with `platforms` as the platforms that the function is exported for. These are the
    /// case-sensitive PJRT names that [`ryft_pjrt::Client::platform_name`] returns (e.g., `"cpu"`, `"cuda"`, or
    /// `"rocm"`). A function exported for several platforms lowers to one module whose entry function takes the
    /// position of the executing platform in `platforms` as its last input, and it loads only on these platforms.
    /// An empty list selects the platform of the exporting session. Export rejects a list that names a platform
    /// more than once.
    #[inline]
    pub fn with_platforms<P: Into<String>>(mut self, platforms: impl IntoIterator<Item = P>) -> Self {
        self.platforms = platforms.into_iter().map(Into::into).collect();
        self
    }

    /// Returns these options with `vjp_order` as the order of the reverse mode derivatives that are exported with the
    /// function, which is 0 by default. For an order above 0, the function that computes the input cotangents of the
    /// function from its public inputs and its output cotangents (i.e., its Vector-Jacobian Product, or VJP) is
    /// exported with an order one lower and the same platforms, and the result holds it. Calls of the result
    /// (i.e., using [`ExportedFunction::call`]) then support reverse mode differentiation to that order.
    #[inline]
    pub fn with_vjp_order(mut self, vjp_order: usize) -> Self {
        self.vjp_order = vjp_order;
        self
    }

    /// Returns the platforms that the function is exported for, or an empty slice for the platform of the exporting
    /// session.
    #[inline]
    pub fn platforms(&self) -> &[String] {
        &self.platforms
    }

    /// Returns the order of the reverse mode derivatives that are exported with the function.
    #[inline]
    pub fn vjp_order(&self) -> usize {
        self.vjp_order
    }
}

/// Staged function exported as a portable StableHLO module together with the contract by which callers invoke it,
/// which [`Session::export_staged_function`] and [`ExportedFunction::deserialize`] return. It records no devices and no
/// machine-specific state, so [`Session::load_exported_function`] can compile it in any process whose platform is among
/// its platforms, for any mesh with its logical mesh. The [module documentation](crate::export) describes its
/// serialized form and calling convention.
///
/// The hidden inputs of an exported function are the values of the arrays that the staged function captures, followed
/// by those of the session constants that its lowering binds, which the module takes before the public inputs. The
/// exported function holds each of them on the host as a [`HostConstant`], with its recorded sharding. Loading uploads
/// them once onto the mesh that it loads the function for, and a call of the function inside a trace passes them as
/// host constants of the caller, which the caller receives as hidden inputs of its own.
///
/// Every exported function satisfies the invariants that deserialization validates, because export derives it from
/// a lowering and deserialization rejects any record that violates them.
#[derive(Clone, Debug)]
pub struct ExportedFunction {
    /// Logical types of the public inputs.
    input_types: Vec<ArrayType>,

    /// Logical types of the public outputs.
    output_types: Vec<ArrayType>,

    /// Node and leaf paths of the parameter structure of the public inputs.
    input_structure: StructurePaths,

    /// Node and leaf paths of the parameter structure of the public outputs.
    output_structure: StructurePaths,

    /// Host value and recorded sharding of each hidden input.
    hidden_inputs: Vec<HostConstant>,

    /// Mapping between the logical values and the slots of the entry function of the module.
    boundary_mapping: BoundaryMapping,

    /// Canonical runtime contracts that executions of the module need.
    runtime_requirements: Vec<RuntimeRequirement>,

    /// Platforms that the module was lowered for, in the order that the platform index selects them.
    platforms: Vec<String>,

    /// Logical mesh over which the shardings of the module are expressed.
    mesh: LogicalMesh,

    /// Number of devices that the module runs on.
    device_count: usize,

    /// Sharding with which the module receives each array input, in executable order.
    executable_input_shardings: Vec<Sharding>,

    /// Placement of each logical output over all mesh axes.
    output_shardings: Vec<Sharding>,

    /// Public inputs whose physical layout the compiler chooses, or empty when none is requested.
    automatic_input_layouts: Vec<bool>,

    /// Public outputs whose physical layout the compiler chooses, or empty when none is requested.
    automatic_output_layouts: Vec<bool>,

    /// Whether the compiler chooses the placement of each logical output over auto mesh axes.
    open_outputs: Vec<bool>,

    /// Whether executions commit each logical output to its devices whatever the commitment of their inputs.
    committed_outputs: Vec<bool>,

    /// How an invocation assigns the devices of its outputs.
    output_device_assignment: OutputDeviceAssignment,

    /// Whether Shardy partitions the module, rather than one replica of it running on every device.
    shardy_partitioner: bool,

    /// Default donation flag of each public input.
    donation_flags: Vec<bool>,

    /// Whether the donation of each public input cannot be used, or empty when no public input is donated.
    unusable_donations: Vec<bool>,

    /// StableHLO version that the portable artifact of the module targets.
    stable_hlo_version: String,

    /// StableHLO portable artifact of the module, with its Shardy operations kept as MLIR bytecode.
    module: Arc<[u8]>,

    /// Exported function that computes the vector-Jacobian product of this function, if it was exported with a
    /// positive VJP order (refer to [`ExportOptions::with_vjp_order`]).
    vjp: Option<Arc<ExportedFunction>>,

    /// Mesh axes that the shardings of the module name, which are collected the first time that they are needed
    /// (refer to [`Self::module_shardings`]) and shared by the clones of this function.
    module_shardings: Arc<OnceLock<ExportedModuleShardings>>,
}

impl ExportedFunction {
    /// Creates an exported function from its parts, which the caller must have validated.
    /// Refer to [`ExportedFunction::deserialize`] for information on its invariants.
    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub(super) fn new(
        input_types: Vec<ArrayType>,
        output_types: Vec<ArrayType>,
        input_structure: StructurePaths,
        output_structure: StructurePaths,
        hidden_inputs: Vec<HostConstant>,
        boundary_mapping: BoundaryMapping,
        runtime_requirements: Vec<RuntimeRequirement>,
        platforms: Vec<String>,
        mesh: LogicalMesh,
        device_count: usize,
        executable_input_shardings: Vec<Sharding>,
        output_shardings: Vec<Sharding>,
        automatic_input_layouts: Vec<bool>,
        automatic_output_layouts: Vec<bool>,
        open_outputs: Vec<bool>,
        committed_outputs: Vec<bool>,
        output_device_assignment: OutputDeviceAssignment,
        shardy_partitioner: bool,
        donation_flags: Vec<bool>,
        unusable_donations: Vec<bool>,
        stable_hlo_version: String,
        module: Arc<[u8]>,
        vjp: Option<Arc<ExportedFunction>>,
    ) -> Self {
        Self {
            input_types,
            output_types,
            input_structure,
            output_structure,
            hidden_inputs,
            boundary_mapping,
            runtime_requirements,
            platforms,
            mesh,
            device_count,
            executable_input_shardings,
            output_shardings,
            automatic_input_layouts,
            automatic_output_layouts,
            open_outputs,
            committed_outputs,
            output_device_assignment,
            shardy_partitioner,
            donation_flags,
            unusable_donations,
            stable_hlo_version,
            module,
            vjp,
            module_shardings: Arc::default(),
        }
    }

    /// Returns the logical types of the public inputs, which a loaded function takes in this order. The hidden inputs
    /// are not among them.
    #[inline]
    pub fn input_types(&self) -> &[ArrayType] {
        &self.input_types
    }

    /// Returns the logical types of the public outputs, which a loaded function returns in this order.
    #[inline]
    pub fn output_types(&self) -> &[ArrayType] {
        &self.output_types
    }

    /// Returns the node and leaf paths of the parameter structure of the public inputs.
    #[inline]
    pub(super) fn input_structure(&self) -> &StructurePaths {
        &self.input_structure
    }

    /// Returns the node and leaf paths of the parameter structure of the public outputs.
    #[inline]
    pub(super) fn output_structure(&self) -> &StructurePaths {
        &self.output_structure
    }

    /// Returns the flat input structure of this function, which is a [`Vec`] with one leaf per public input. Loading
    /// accepts it for every exported function, whatever the input structure of the staged function was.
    #[inline]
    pub fn flat_input_structure(&self) -> Vec<Placeholder> {
        vec![Placeholder; self.input_types().len()]
    }

    /// Returns the flat output structure of this function, which is a [`Vec`] with one leaf per public output. Loading
    /// accepts it for every exported function, whatever the output structure of the staged function was.
    #[inline]
    pub fn flat_output_structure(&self) -> Vec<Placeholder> {
        vec![Placeholder; self.output_types.len()]
    }

    /// Returns the number of hidden inputs, which are the arrays that the staged function captures followed by the
    /// session constants that its lowering binds.
    #[inline]
    pub fn hidden_input_count(&self) -> usize {
        self.hidden_inputs.len()
    }

    /// Returns the hidden inputs, in the order in which the module takes them. Each holds its dense row-major host
    /// value and the sharding over the logical mesh with which loading places it, which is the sharding with which
    /// the module receives it.
    #[inline]
    pub fn hidden_inputs(&self) -> &[HostConstant] {
        &self.hidden_inputs
    }

    /// Iterates the declared types of the hidden inputs followed by the types of the public inputs.
    #[inline]
    pub(crate) fn logical_input_types(&self) -> impl Iterator<Item = Cow<'_, ArrayType>> {
        self.hidden_inputs
            .iter()
            .map(HostConstant::r#type)
            .chain(self.input_types.iter().map(Cow::Borrowed))
    }

    /// Returns the mapping between the logical inputs and outputs of this function and the argument and result slots
    /// of the entry function of its module, whose logical inputs are the hidden inputs followed by the public inputs.
    /// It also records the inputs that the module never reads, the slots that carry the extents of bounded dynamic
    /// dimensions, the effects of the module, and whether the module takes a platform index. The
    /// [module documentation](crate::export) describes this calling convention.
    #[inline]
    pub fn boundary_mapping(&self) -> &BoundaryMapping {
        &self.boundary_mapping
    }

    /// Returns the canonical runtime contracts that executions of the module need, which loading resolves against the
    /// loading session.
    #[inline]
    pub fn runtime_requirements(&self) -> &[RuntimeRequirement] {
        &self.runtime_requirements
    }

    /// Returns the platforms that the module was lowered for, in the order in which the platform index selects them.
    #[inline]
    pub fn platforms(&self) -> &[String] {
        &self.platforms
    }

    /// Returns the logical mesh over which the shardings of the module are expressed, which the mesh that loads the
    /// function must have.
    #[inline]
    pub fn mesh(&self) -> &LogicalMesh {
        &self.mesh
    }

    /// Returns the number of devices that the module runs on, which the mesh that loads the function must have.
    #[inline]
    pub fn device_count(&self) -> usize {
        self.device_count
    }

    /// Returns the sharding with which the module receives each of its array inputs, in executable order, which is the
    /// order of the slots that [`Self::boundary_mapping`] maps the hidden inputs and the public inputs to. Refer to
    /// [`Self::input_shardings`] for the shardings of the public inputs in logical order.
    #[inline]
    pub fn executable_input_shardings(&self) -> &[Sharding] {
        &self.executable_input_shardings
    }

    /// Returns the sharding with which the module receives each public input, in logical order, or [`None`] for an
    /// input that the module never reads.
    #[inline]
    pub fn input_shardings(&self) -> Vec<Option<Sharding>> {
        self.boundary_mapping.input_mapping()[self.hidden_inputs.len()..]
            .iter()
            .map(|index| index.map(|index| self.executable_input_shardings[index].clone()))
            .collect()
    }

    /// Returns the placement of each public output over all mesh axes, including the auto mesh axes that output types
    /// never record. The compiler chooses the placement of an output without a sharding override over auto mesh axes
    /// when the function is loaded, so such an output has only the placement that its type records here.
    #[inline]
    pub fn output_shardings(&self) -> &[Sharding] {
        &self.output_shardings
    }

    /// Returns which public inputs request a compiler-chosen physical layout, in logical order, or an empty slice
    /// when none do. Loading resolves the layout of each such input that the executable reads.
    #[inline]
    pub fn automatic_input_layouts(&self) -> &[bool] {
        &self.automatic_input_layouts
    }

    /// Returns which public outputs request a compiler-chosen physical layout, in logical order, or an empty slice
    /// when none do. Loading resolves the layout of each such output with an executable buffer.
    #[inline]
    pub fn automatic_output_layouts(&self) -> &[bool] {
        &self.automatic_output_layouts
    }

    /// Returns whether the compiler chooses the placement of each public output over auto mesh axes when the function
    /// is loaded. The entry of [`Self::output_shardings`] for such an output is only the placement that its type
    /// records.
    #[inline]
    pub fn open_outputs(&self) -> &[bool] {
        &self.open_outputs
    }

    /// Returns whether the executions of a loaded function commit each public output to its devices whatever the
    /// commitment of their inputs.
    #[inline]
    pub fn committed_outputs(&self) -> &[bool] {
        &self.committed_outputs
    }

    /// Returns how an invocation assigns the devices of its outputs.
    #[inline]
    pub(super) fn output_device_assignment(&self) -> OutputDeviceAssignment {
        self.output_device_assignment
    }

    /// Returns whether Shardy partitions the module over the devices that it runs on. A module that Shardy does not
    /// partition runs as one replica, which export admits on one device only. A module that Shardy partitions loads
    /// only in sessions whose plugins can compile with Shardy.
    #[inline]
    pub fn uses_shardy_partitioner(&self) -> bool {
        self.shardy_partitioner
    }

    /// Returns the default donation flag of each public input.
    #[inline]
    pub fn donation_flags(&self) -> &[bool] {
        &self.donation_flags
    }

    /// Returns whether lowering ignored the requested donation of each public input, or an empty slice when no public
    /// input is donated. Refer to [`MlirProgram::unusable_donations`] for the donations that can be used.
    #[inline]
    pub fn unusable_donations(&self) -> &[bool] {
        &self.unusable_donations
    }

    /// Returns the StableHLO version (i.e., a string of the form `major.minor.patch`) that the portable artifact of the
    /// module targets.
    #[inline]
    pub fn stable_hlo_version(&self) -> &str {
        &self.stable_hlo_version
    }

    /// Returns the StableHLO portable artifact of the module, which targets [`Self::stable_hlo_version`]. Its Shardy
    /// meshes, shardings, and operations are plain MLIR bytecode next to the versioned StableHLO operations, so only
    /// an MLIR context with the Shardy dialect can read it. Use [`Self::to_stable_hlo`] for its textual form.
    #[inline]
    pub fn module(&self) -> &[u8] {
        &self.module
    }

    /// Returns the exported function that computes the vector-Jacobian product of this function (i.e., its input
    /// cotangents from its public inputs followed by its output cotangents), if this function was exported with a
    /// positive VJP order (refer to [`ExportOptions::with_vjp_order`]). Its own VJP order is one lower.
    #[inline]
    pub fn vjp(&self) -> Option<&ExportedFunction> {
        self.vjp.as_deref()
    }

    /// Returns the textual StableHLO and Shardy module of this function, as the StableHLO revision of this build reads
    /// its portable artifact.
    ///
    /// # Errors
    ///
    /// Returns [`ExportError::MalformedArtifact`] when the portable artifact cannot be deserialized.
    #[inline]
    pub fn to_stable_hlo(&self) -> Result<String, Error> {
        let mlir_context = Self::mlir_context()?;
        Ok(self.deserialize_module(&mlir_context)?.to_string())
    }

    /// Calls this function with the flat public `inputs` in the context recovered from them, which binds one
    /// [`ExportedCallOperation`] in the array IR context whose [`ArrayType`] projection `inputs` belong to, as
    /// [`StagedFunction::call`] does for staged functions. The call runs eagerly on the [`Array`]s of a [`Session`],
    /// is staged into a function that a session compiles, and composes with the transforms that the operation supports.
    /// A function with bounded dynamic shapes accepts inputs whose extents are static or bounded dynamic within the
    /// bounds of its input types. Use [`Self::call_in_context`] for a function without public inputs, because no input
    /// exists from which to recover the context.
    ///
    /// When this function holds its Vector-Jacobian Product (VJP), the operation is called through a [`composite`]
    /// whose reverse mode rule keeps the public inputs of the call as its residuals and calls the exported VJP with
    /// them and the output cotangents, as JAX wraps the call of an exported function in a `custom_vjp`. Reverse mode
    /// differentiation of the call is therefore supported to the order that this function was exported with, and a
    /// higher order reaches the forward mode rule of the innermost call, which rejects live tangents. Forward mode
    /// differentiation and batching are rejected whatever the order.
    ///
    /// # Errors
    ///
    /// Returns [`ProgramError::InvalidInputCount`] when `inputs` is empty, and the errors of [`Self::call_in_context`].
    pub fn call<L, C>(&self, inputs: Vec<L>) -> Result<Vec<L>, ProgramError>
    where
        L: CoreValue<Type = ArrayType, Domain = ProjectedContext<C, ArrayType>>,
        C: CompositeCallContext<Type = Type, Constant = Constant, Operation = Operation> + ContextProjection<ArrayType>,
        C::Value: CoreValue<Domain = C> + ValueProjection<ArrayType, Projected = L>,
    {
        let context = inputs
            .first()
            .ok_or(ProgramError::InvalidInputCount { expected: self.input_types().len(), actual: 0 })?
            .domain();
        self.call_in_context(context.parent(), inputs)
    }

    /// Calls this function like [`Self::call`] in the provided array IR `context`, whose [`ArrayType`] projection the
    /// inputs and outputs use. An explicit context also serves functions without public inputs.
    ///
    /// # Errors
    ///
    /// Returns the errors of creating the operation (refer to [`ExportedCallOperation::new`]) and of binding it in
    /// `context` (e.g., for inputs whose shapes do not instantiate the exported input types).
    pub fn call_in_context<C>(
        &self,
        context: &C,
        inputs: Vec<<C::Value as ValueProjection<ArrayType>>::Projected>,
    ) -> Result<Vec<<C::Value as ValueProjection<ArrayType>>::Projected>, ProgramError>
    where
        C: CompositeCallContext<Type = Type, Constant = Constant, Operation = Operation>,
        C::Value: CoreValue<Domain = C> + ValueProjection<ArrayType>,
    {
        let inputs = inputs.into_iter().map(C::Value::from_projected).collect::<Vec<_>>();
        Self::call_flat_in_context(&Arc::new(self.clone()), context, inputs)?
            .into_iter()
            .map(|output| output.into_projected().map_err(ProgramError::from))
            .collect()
    }

    /// Returns the mesh axes that the shardings of the module name, whether the module holds a manual computation
    /// (which together decide whether a call of this function can appear inside a manual region), and whether the
    /// module contains any dynamic or unranked tensor types. The module is deserialized and inspected only the first
    /// time, because the result does not depend on the caller.
    ///
    /// # Errors
    ///
    /// Returns the errors of deserializing and inspecting the module.
    pub(crate) fn module_shardings(&self) -> Result<&ExportedModuleShardings, Error> {
        if let Some(shardings) = self.module_shardings.get() {
            return Ok(shardings);
        }

        let mlir_context = Self::mlir_context()?;
        let shardings = ExportedModuleShardings::from_module(&self.deserialize_module(&mlir_context)?)?;
        Ok(self.module_shardings.get_or_init(|| shardings))
    }

    /// Deserializes the portable artifact of the module into `mlir_context`.
    pub(crate) fn deserialize_module<'c, 't>(
        &self,
        mlir_context: &'c MlirContext<'t>,
    ) -> Result<Module<'c, 't>, Error> {
        mlir_context.deserialize_stable_hlo_portable_artifact(&self.module).map_err(|error| {
            ExportError::MalformedArtifact { reason: format!("the module cannot be deserialized: {error}") }.into()
        })
    }

    /// Validates that `module` is a module whose public entry function `main` has the argument and result types, and
    /// the boundary shardings when Shardy partitions it, that the contract of this function describes, so that the
    /// buffers that executions pass and receive are those that the module takes and returns. The argument types are
    /// the physical types of the array inputs, then the `i32` extents of bounded dynamic input dimensions, then the
    /// ordered I/O token, and then the `i32` platform index, and the result types are the physical types of the array
    /// outputs, then their `i64` extents, and then the ordered I/O token. The array arguments and results of a module
    /// that Shardy partitions are annotated as their shardings with unconstrained dimensions replicated, with open
    /// dimensions for the outputs whose placement over auto mesh axes the compiler chooses, and the mesh of these
    /// annotations must be the logical mesh of this function. Other modules have no boundary shardings. The entry
    /// function requests an automatic layout only on array slots whose public values request one.
    pub(crate) fn validate_module(&self, module: &Module<'_, '_>) -> Result<(), Error> {
        if !module.verify()? {
            return Err(ExportError::MalformedArtifact { reason: "the module does not verify".to_string() }.into());
        }

        let mlir_context = module.context();
        let location = mlir_context.unknown_location();
        let body = module.body()?;
        let mut entry = None;
        let mut mesh = None;
        for operation in body.operations()? {
            let operation = operation?;

            let name = operation.name();
            let name = name.as_str().map_err(|_| ExportError::MalformedArtifact {
                reason: "an operation name is not valid UTF-8".to_string(),
            })?;

            let symbol = if operation.has_attribute("sym_name") {
                let symbol = operation.string_attribute("sym_name")?.string();
                let symbol = symbol.as_str().map_err(|_| ExportError::MalformedArtifact {
                    reason: "a symbol name is not valid UTF-8".to_string(),
                })?;
                Some(symbol.to_string())
            } else {
                None
            };

            match (name, symbol.as_deref()) {
                // The operation is a `func.func`, which is the operation that `FuncOperationRef` refers to.
                ("func.func", Some("main")) => entry = Some(unsafe { operation.cast::<FuncOperationRef>() }.unwrap()),
                ("sdy.mesh", Some(SHARDY_MESH_SYMBOL_NAME)) => mesh = Some(operation.to_string()),
                _ => {}
            }
        }

        let entry = entry.ok_or_else(|| ExportError::MalformedArtifact {
            reason: "the module has no entry function `main`".to_string(),
        })?;

        if entry.has_attribute("sym_visibility") {
            return Err(ExportError::MalformedArtifact {
                reason: "the entry function `main` of the module is not public".to_string(),
            }
            .into());
        }

        // The entry function takes and returns exactly the slots of the boundary mapping, with the physical types that
        // executions supply and expect.
        let boundary_mapping = &self.boundary_mapping;
        let logical_input_types = self.logical_input_types().map(Cow::into_owned).collect::<Vec<_>>();
        let mut expected_argument_types = boundary_mapping
            .executable_input_types(&logical_input_types)?
            .iter()
            .map(|array_type| Ok(array_type.lower(mlir_context, location)?.to_string()))
            .collect::<Result<Vec<_>, Error>>()?;
        let mut expected_result_types = boundary_mapping
            .executable_output_types(&self.output_types)?
            .iter()
            .map(|array_type| Ok(array_type.lower(mlir_context, location)?.to_string()))
            .collect::<Result<Vec<_>, Error>>()?;

        if boundary_mapping.has_ordered_io() {
            let token_type = mlir_context.stable_hlo_token_type()?.to_string();
            expected_argument_types.push(token_type.clone());
            expected_result_types.push(token_type);
        }

        if boundary_mapping.platform_index_input_index().is_some() {
            expected_argument_types.push(ArrayType::scalar(DataType::I32).lower(mlir_context, location)?.to_string());
        }

        let function_type = entry.function_type()?;
        let argument_types =
            function_type.inputs().map(|r#type| Ok(r#type?.to_string())).collect::<Result<Vec<_>, Error>>()?;
        let result_types =
            function_type.outputs().map(|r#type| Ok(r#type?.to_string())).collect::<Result<Vec<_>, Error>>()?;
        if argument_types != expected_argument_types || result_types != expected_result_types {
            let reason = format!(
                "the entry function `main` has the type `({}) -> ({})`, but the contract describes `({}) -> ({})`",
                argument_types.join(", "),
                result_types.join(", "),
                expected_argument_types.join(", "),
                expected_result_types.join(", "),
            );
            return Err(ExportError::MalformedArtifact { reason }.into());
        }

        let argument_attributes = entry.callable_argument_attributes()?;
        let result_attributes = entry.callable_result_attributes()?;
        let layout_mode = StringRef::from("mhlo.layout_mode");
        let automatic = mlir_context.string_attribute("auto").as_ref();
        for (side, attributes, mapping, flags) in [
            (
                "argument",
                &argument_attributes,
                &boundary_mapping.input_mapping()[self.hidden_input_count()..],
                self.automatic_input_layouts(),
            ),
            ("result", &result_attributes, boundary_mapping.output_mapping(), self.automatic_output_layouts()),
        ] {
            let expected = mapping.iter().zip(flags).filter_map(|(slot, &flag)| if flag { *slot } else { None });
            let actual = attributes
                .iter()
                .enumerate()
                .filter_map(|(index, attributes)| (attributes.get(&layout_mode) == Some(&automatic)).then_some(index));
            if !actual.eq(expected) {
                let reason =
                    format!("the automatic {side} layouts of the entry function `main` do not match the contract");
                return Err(ExportError::MalformedArtifact { reason }.into());
            }
        }

        // The boundary shardings of a module that Shardy partitions are those that its lowering emits for the
        // shardings of the contract, and other modules have none.
        let sharding = StringRef::from("sdy.sharding");
        let argument_shardings = argument_attributes
            .iter()
            .map(|attributes| attributes.get(&sharding).map(ToString::to_string))
            .collect::<Vec<_>>();
        let result_shardings = result_attributes
            .iter()
            .map(|attributes| attributes.get(&sharding).map(ToString::to_string))
            .collect::<Vec<_>>();
        let executable_output_shardings = boundary_mapping.select_output_entries(&self.output_shardings)?;
        let executable_open_outputs = boundary_mapping.select_output_entries(&self.open_outputs)?;
        for index in 0..boundary_mapping.input_array_count() {
            let expected = self
                .shardy_partitioner
                .then(|| {
                    self.executable_input_shardings[index]
                        .with_unconstrained_dimensions_replicated()
                        .lower(OpenDimensions::None, location)
                        .map(|attribute| attribute.to_string())
                })
                .transpose()?;
            if argument_shardings.get(index).cloned().flatten() != expected {
                let reason = format!(
                    "the sharding of argument {index} of the entry function `main` does not match the contract"
                );
                return Err(ExportError::MalformedArtifact { reason }.into());
            }
        }

        for index in 0..boundary_mapping.output_array_count() {
            let expected = match executable_output_shardings.get(index) {
                Some(sharding) if self.shardy_partitioner => {
                    let open_dimensions =
                        if executable_open_outputs[index] { OpenDimensions::All } else { OpenDimensions::None };
                    Some(
                        sharding
                            .with_unconstrained_dimensions_replicated()
                            .lower(open_dimensions, location)?
                            .to_string(),
                    )
                }
                _ => None,
            };

            if result_shardings.get(index).cloned().flatten() != expected {
                let reason =
                    format!("the sharding of result {index} of the entry function `main` does not match the contract");
                return Err(ExportError::MalformedArtifact { reason }.into());
            }
        }

        // The mesh that the boundary shardings and the sharding constraints of the module refer to must be the logical
        // mesh of the contract. A detached operation prints in its generic form, so the expected mesh is printed inside
        // a module, as the mesh of the module is.
        let annotated = argument_shardings.iter().chain(&result_shardings).any(Option::is_some);
        let expected_mesh = || -> Result<String, Error> {
            let module = mlir_context.module(location)?;
            Ok(module.body()?.append_operation(self.mesh.lower(location)?)?.to_string())
        };

        if (annotated || mesh.is_some()) && mesh != Some(expected_mesh()?) {
            let reason = format!(
                "the mesh `@{}` of the module is not the logical mesh `{}` of the contract",
                SHARDY_MESH_SYMBOL_NAME, self.mesh,
            );
            return Err(ExportError::MalformedArtifact { reason }.into());
        }

        Ok(())
    }

    /// Creates an MLIR context with the dialects that the modules of exported functions use. Deserialization loads the
    /// versioned StableHLO dialect itself, but the Shardy operations of a module are plain MLIR bytecode, which only a
    /// context with the Shardy dialect can parse.
    fn mlir_context() -> Result<MlirContext<'static>, Error> {
        let mlir_context = MlirContext::new();
        mlir_context.load_dialect(DialectHandle::func()?)?;
        mlir_context.load_dialect(DialectHandle::stable_hlo()?)?;
        mlir_context.load_dialect(DialectHandle::shardy()?)?;
        Ok(mlir_context)
    }

    /// Calls `function` with the flat public `inputs` in `context`, through a composite with a reverse mode rule that
    /// calls the VJP of `function` when `function` holds one. The hidden inputs of `function` are lifted as host
    /// constants in the context that binds the [`ExportedCallOperation`], which takes them before the public inputs.
    fn call_flat_in_context<C>(
        function: &Arc<Self>,
        context: &C,
        inputs: Vec<C::Value>,
    ) -> Result<Vec<C::Value>, ProgramError>
    where
        C: CompositeCallContext<Type = Type, Constant = Constant, Operation = Operation>,
        C::Value: CoreValue<Domain = C>,
    {
        type RuleTracer = CustomRuleTracer<Constant, Operation>;

        /// Binds `operation` in `context` with the hidden inputs of its function, lifted in `context`, followed by
        /// `inputs`.
        fn bind<C: Context<Type = Type, Constant = Constant>>(
            operation: ExportedCallOperation,
            context: &C,
            inputs: &[C::Value],
        ) -> Result<Vec<C::Value>, ProgramError>
        where
            C::Operation: From<ExportedCallOperation>,
        {
            let hidden_inputs = operation.function().hidden_inputs().iter();
            let inputs = hidden_inputs
                .map(|input| context.lift(Constant::Host(input.clone())))
                .chain(inputs.iter().cloned().map(Ok))
                .collect::<Result<Vec<_>, _>>()?;
            context.bind(operation, Vec::new(), inputs.as_slice())
        }

        /// Returns the context of the rule that `inputs` belong to.
        fn rule_context(inputs: &[RuleTracer]) -> Result<<RuleTracer as CoreValue>::Domain, ProgramError> {
            Ok(inputs.first().ok_or(ProgramError::InvalidInputCount { expected: 1, actual: 0 })?.domain())
        }

        let operation = ExportedCallOperation::new(function.clone())?;
        let Some(vjp) = function.vjp.clone() else {
            return bind(operation, context, inputs.as_slice());
        };

        // The forward rule calls the function through this composite again, rather than binding the operation, so
        // that reverse mode differentiation of the outputs of the forward rule (e.g., in a second order derivative)
        // also uses the exported VJP. The rules are traced only when they are differentiated, so this recursion ends.
        // The cotangents that the exported VJP returns have the types of the exported inputs, so they are cast to the
        // cotangent types of the inputs of the call, whose shardings can differ.
        let function = function.clone();
        composite(move |inputs: Vec<RuleTracer>| bind(operation.clone(), &rule_context(&inputs)?, &inputs))
            .with_name(EXPORTED_CALL_OPERATION_NAME)
            .with_vjp(
                move |inputs: Vec<RuleTracer>| {
                    let context =
                        inputs.first().ok_or(ProgramError::InvalidInputCount { expected: 1, actual: 0 })?.domain();
                    Ok((Self::call_flat_in_context(&function, &context, inputs.clone())?, inputs))
                },
                move |inputs: Vec<RuleTracer>, cotangents: Vec<RuleTracer>| {
                    let context =
                        inputs.first().ok_or(ProgramError::InvalidInputCount { expected: 1, actual: 0 })?.domain();
                    let input_cotangents =
                        Self::call_flat_in_context(&vjp, &context, [inputs.clone(), cotangents].concat())?;
                    input_cotangents
                        .into_iter()
                        .zip(&inputs)
                        .map(|(cotangent, input)| {
                            let cotangent_type = input.r#type().tangent()?;
                            match cotangent.r#type().as_ref() == &cotangent_type {
                                true => Ok(cotangent),
                                false => cotangent.cast_unchecked(cotangent_type, &[]),
                            }
                        })
                        .collect()
                },
            )
            .call(inputs)
    }

    /// Stages the function that computes the vector-Jacobian product of `staged`, which takes the public
    /// inputs of `staged` followed by the cotangents of its outputs and returns the cotangents of its inputs, as
    /// [`CompiledFunction::gradient`](crate::CompiledFunction::gradient) stages the gradient of a function. It calls
    /// `staged`, so the captures of `staged` become captures of the result. Its options are those of `staged`, with
    /// the input sharding overrides of `staged` followed by its output sharding overrides as the input sharding
    /// overrides, when `staged` has both, and with the input sharding overrides of `staged` as the output sharding
    /// overrides. Its derivative has its own executable boundary and uses the default physical layout requests.
    fn stage_vjp<Input, Output>(
        staged: &StagedFunction<Input, Output>,
    ) -> Result<StagedFunction<Vec<ArrayType>, Vec<ArrayType>>, Error>
    where
        Input: Parameterized<ArrayType>,
        Input::Family: ParameterizedFamily<ArrayType> + ParameterizedFamily<Type> + ParameterizedFamily<Constant>,
        Output: Parameterized<ArrayType>,
        Output::Family: ParameterizedFamily<ArrayType> + ParameterizedFamily<Type> + ParameterizedFamily<Constant>,
    {
        let program = staged.staged_program();

        let mut input_types = program
            .input_types()
            .iter()
            .map(|r#type| <&ArrayType>::try_from(r#type).cloned())
            .collect::<Result<Vec<_>, _>>()
            .map_err(ProgramError::from)?;
        let input_count = input_types.len();
        let output_types = program
            .output_types()
            .iter()
            .map(<&ArrayType>::try_from)
            .collect::<Result<Vec<_>, _>>()
            .map_err(ProgramError::from)?;
        for output_type in output_types {
            input_types.push(output_type.tangent().map_err(ProgramError::from)?);
        }

        let options = program.options();
        let vjp_options = CompilationOptions::new(options.mesh().clone())
            .with_keep_unused(options.keep_unused())
            .with_session_compilation_options(options.session_compilation_options().without_pjrt_compilation_options());
        let vjp_options = match (options.input_shardings(), options.output_shardings()) {
            (Some(input_shardings), Some(output_shardings)) => {
                vjp_options.with_input_shardings([input_shardings, output_shardings].concat())
            }
            _ => vjp_options,
        };
        let vjp_options = match options.input_shardings() {
            Some(input_shardings) => vjp_options.with_output_shardings(input_shardings.to_vec()),
            None => vjp_options,
        };

        StagedFunction::stage(
            move |_, _, inputs: Vec<ArrayCompilationTracer>| {
                let mut primals = inputs.into_iter().map(ProjectedValue::into_value).collect::<Vec<_>>();
                let cotangents = primals.split_off(input_count);
                let context = primals
                    .first()
                    .ok_or(ProgramError::InvalidInputCount { expected: 1, actual: 0 })?
                    .context()
                    .clone();
                let (_, pullback) = context.vjp(
                    move |inputs, ()| {
                        // The call imports the captures of the function into the trace, where they become captures
                        // of the function that computes its vector-Jacobian product.
                        let context = inputs
                            .first()
                            .ok_or(ProgramError::InvalidInputCount { expected: 1, actual: 0 })?
                            .context()
                            .clone();
                        program.call_in_context(&context, inputs)
                    },
                    primals,
                    (),
                )?;
                Ok(pullback
                    .apply_materialized(cotangents)?
                    .into_iter()
                    .map(|cotangent| {
                        ValueProjection::<ArrayType>::into_projected(cotangent).map_err(ProgramError::from)
                    })
                    .collect::<Result<Vec<_>, _>>()?)
            },
            Vec::new(),
            input_types,
            vjp_options,
        )
    }
}

/// Mesh axes that the shardings of the module of an exported function name, whether that module holds a manual
/// computation, and whether it contains any dynamic or unranked tensor types. The named axes and manual computation
/// flag decide whether a call of the function can appear inside a manual region, and the dynamic tensor flag reports
/// whether any operation result or block argument in the module has a dynamic or unranked tensor type.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct ExportedModuleShardings {
    /// Mesh axes that a sharding of the module names, in a dimension or as a replicated or an unreduced axis.
    axes: BTreeSet<String>,

    /// Whether the module holds an `sdy.manual_computation`.
    has_manual_computation: bool,

    /// Whether any operation result or block argument in the module has a dynamic or unranked tensor type.
    has_dynamic_tensors: bool,
}

impl ExportedModuleShardings {
    /// Collects the mesh axes that the shardings in the attributes of the operations of `module` name (e.g., the
    /// `sdy.sharding` attributes of function arguments and results, sharding constraints, and the boundary shardings of
    /// manual computations), whether `module` holds a manual computation, and whether any operation result or block
    /// argument in `module` has a dynamic or unranked tensor type.
    ///
    /// # Errors
    ///
    /// Returns [`ExportError::MalformedArtifact`] for an axis name that is not valid UTF-8 and the errors of reading
    /// the attributes, results, regions, blocks, and block arguments of the module.
    fn from_module(module: &Module<'_, '_>) -> Result<Self, Error> {
        /// Adds the mesh axes that the shardings inside `attribute` name to `axes`, looking through arrays and
        /// dictionaries of attributes.
        fn collect(attribute: AttributeRef<'_, '_>, axes: &mut BTreeSet<String>) -> Result<(), Error> {
            if let Some(sharding) = attribute.cast::<shardy::TensorShardingAttributeRef>() {
                let dimension_axes = sharding.dim_shardings().into_iter().flat_map(|dimension| dimension.axes());
                for axis in dimension_axes.chain(sharding.replicated_axes()).chain(sharding.unreduced_axes()) {
                    let name = axis.name();
                    let name = name.as_str().map_err(|_| ExportError::MalformedArtifact {
                        reason: "a mesh axis name is not valid UTF-8".to_string(),
                    })?;
                    axes.insert(name.to_string());
                }
            } else if let Some(shardings) = attribute.cast::<shardy::TensorShardingPerValueAttributeRef>() {
                for sharding in shardings.shardings() {
                    collect(sharding.as_ref(), axes)?;
                }
            } else if let Some(array) = attribute.cast::<ArrayAttributeRef>() {
                for element in array.elements() {
                    collect(element?, axes)?;
                }
            } else if let Some(dictionary) = attribute.cast::<DictionaryAttributeRef>() {
                for element in dictionary.elements() {
                    collect(element.attribute()?, axes)?;
                }
            }
            Ok(())
        }

        /// Returns `true` if `r#type` is a ranked tensor with at least one dynamic dimension or an unranked tensor.
        fn is_dynamic_tensor(r#type: TypeRef<'_, '_>) -> bool {
            r#type.cast::<TensorTypeRef>().is_some_and(|tensor| !tensor.has_static_shape())
                || r#type.cast::<UnrankedTensorTypeRef>().is_some()
        }

        let mut shardings = Self::default();
        let mut result = Ok(());
        module.as_operation()?.walk(WalkOrder::PreOrder, |operation| {
            shardings.has_manual_computation |= operation.name().as_str() == Ok("sdy.manual_computation");

            for attribute in operation.attributes() {
                result = attribute
                    .attribute()
                    .map_err(Error::from)
                    .and_then(|attribute| collect(attribute, &mut shardings.axes));
                if result.is_err() {
                    return WalkResult::Interrupt;
                }
            }

            // The callback returns a `WalkResult`, so the closure lets `?` capture an error in `result`.
            // The callback interrupts the walk on error, and the function propagates the error after the walk.
            result = (|| -> Result<(), Error> {
                for operation_result in operation.results() {
                    shardings.has_dynamic_tensors |= is_dynamic_tensor(operation_result?.r#type()?);
                }

                for region in operation.regions() {
                    for block in region?.blocks()? {
                        let block = block?;
                        for argument in block.arguments() {
                            shardings.has_dynamic_tensors |= is_dynamic_tensor(argument?.r#type()?);
                        }
                    }
                }

                Ok(())
            })();

            if result.is_err() {
                return WalkResult::Interrupt;
            }

            WalkResult::Advance
        });

        result?;

        Ok(shardings)
    }

    /// Returns the mesh axes that the shardings of the module name.
    #[inline]
    pub(crate) fn axes(&self) -> &BTreeSet<String> {
        &self.axes
    }

    /// Returns whether the module holds an `sdy.manual_computation`.
    #[inline]
    pub(crate) fn has_manual_computation(&self) -> bool {
        self.has_manual_computation
    }

    /// Returns whether any operation result or block argument in the module has a dynamic or unranked tensor type.
    #[inline]
    pub(crate) fn has_dynamic_tensors(&self) -> bool {
        self.has_dynamic_tensors
    }
}

impl Session {
    /// Exports `staged` for the platforms of `options`. The function is lowered with the options that it retained when
    /// it was staged, for the mesh of those options, and the result records the logical mesh and the device count of
    /// that mesh but none of its devices. The exported function keeps the declared types of the inputs and outputs and
    /// the paths of their parameter structures, and its module drops the inputs that the function never reads unless
    /// the options of the function keep them. The values of the arrays that `staged` captures and of the session
    /// constants that its lowering binds are read back to the host and become the hidden inputs of the result,
    /// so this process must hold each of them whole.
    ///
    /// Whether Shardy partitions the module is decided by the plugin of this session, as for the functions that this
    /// session compiles, and not by the platforms of `options`. A module that Shardy partitions loads only on the
    /// platforms whose plugins can compile with Shardy.
    ///
    /// For a positive Vector-Jacobian Product (VJP) order, the function that computes the
    /// vector-Jacobian product of `staged` is staged by differentiating a call of `staged` in reverse mode, as
    /// [`CompiledFunction::gradient`](crate::CompiledFunction::gradient) does, and exported recursively with an order
    /// one lower and the same platforms. It takes the input sharding overrides of `staged` followed by its output
    /// sharding overrides when `staged` has both, and the input sharding overrides of `staged` for its outputs.
    ///
    /// # Errors
    ///
    /// Returns [`ExportError::InvalidPlatforms`] when `options` names a platform more than once or names
    /// an empty platform, [`ExportError::UnsupportedCaptures`], [`ExportError::UnsupportedReferenceState`],
    /// [`ExportError::UnsupportedKernels`], and [`ExportError::UnsupportedDynamicShapes`] for the functions that
    /// cannot be exported in this version, the errors of reading the hidden inputs back to the host (e.g., for an
    /// array that this process does not hold whole), and the errors of lowering the function and of serializing its
    /// module.
    pub fn export_staged_function<Input, Output>(
        &self,
        staged: &StagedFunction<Input, Output>,
        options: &ExportOptions,
    ) -> Result<ExportedFunction, Error>
    where
        Input: Parameterized<ArrayType>,
        Input::Family: ParameterizedFamily<ArrayType> + ParameterizedFamily<Type> + ParameterizedFamily<Constant>,
        Output: Parameterized<ArrayType>,
        Output::Family: ParameterizedFamily<ArrayType> + ParameterizedFamily<Type> + ParameterizedFamily<Constant>,
    {
        let platforms = match options.platforms() {
            [] => vec![self.target()?.platform_name().to_string()],
            platforms => platforms.to_vec(),
        };

        for (index, platform) in platforms.iter().enumerate() {
            if platform.is_empty() {
                return Err(ExportError::InvalidPlatforms { reason: "a platform name is empty".to_string() }.into());
            }

            if platforms[..index].contains(platform) {
                return Err(ExportError::InvalidPlatforms {
                    reason: format!("platform `{platform}` is listed more than once"),
                }
                .into());
            }
        }

        let captures = staged.source_program().captures();
        if captures.iter().any(|capture| matches!(capture, Value::Reference(_))) {
            return Err(ExportError::UnsupportedReferenceState.into());
        }

        let hidden_arrays = captures
            .iter()
            .filter_map(|capture| match capture {
                Value::Array(array) => Some(array.clone()),
                Value::Dimension(_) | Value::Reference(_) => None,
            })
            .collect::<Vec<_>>();
        if hidden_arrays.len() != captures.len() {
            return Err(ExportError::UnsupportedCaptures { count: captures.len() - hidden_arrays.len() }.into());
        }

        let lowered = self.lower_staged_program(staged.staged_program(), Some(&platforms))?;

        let invocation = lowered.invocation();
        if !invocation.reference_states().is_empty() {
            return Err(ExportError::UnsupportedReferenceState.into());
        }

        if invocation.kernel_execution_facts().is_some() {
            return Err(ExportError::UnsupportedKernels.into());
        }

        let shardy_partitioner = invocation
            .pjrt_compilation_options()
            .executable_build_options
            .as_ref()
            .is_some_and(|options| options.use_shardy_partitioner);
        let device_count = invocation.mesh().device_count();

        // Lowering already rejects a mesh of several devices for a plugin that cannot compile with Shardy, so a module
        // that Shardy does not partition on several devices is one with bounded dynamic shapes.
        if !shardy_partitioner && device_count > 1 {
            return Err(ExportError::UnsupportedDynamicShapes { device_count }.into());
        }

        // The hidden inputs are the staged captures followed by the session constants of the lowering, as for the
        // functions that a session compiles (refer to `CompilationDomain::compile`). Each array is read back to the
        // host, whereas a host constant (e.g., a hidden input of an exported function that `staged` calls) already
        // holds its host value and its digest. Each is placed as the module receives it, or as its declared type places
        // it when the module never reads it.
        let read_back = |array: &Array| -> Result<(CoreArray, [u8; 32]), Error> {
            let value = array.copy_to_host()?;
            let digest = Sha256::digest(value.storage_bytes()).into();
            Ok((value, digest))
        };

        let mut hidden_values = hidden_arrays.iter().map(read_back).collect::<Result<Vec<_>, Error>>()?;
        for binding in lowered.session_constants() {
            hidden_values.push(match binding.source() {
                SessionConstant::Retained(_) => read_back(&binding.input().to_array(self)?)?,
                SessionConstant::Host(constant) => (constant.array().clone(), *constant.digest()),
            });
        }

        if hidden_values.len() != invocation.capture_count() {
            return Err(ProgramError::MalformedProgram(format!(
                "the lowering takes {} hidden input(s), but the function has {} capture(s) and session constant(s)",
                invocation.capture_count(),
                hidden_values.len(),
            ))
            .into());
        }

        let hidden_inputs = hidden_values
            .into_iter()
            .zip(invocation.logical_input_types())
            .zip(invocation.logical_input_shardings())
            .map(|(((value, digest), r#type), sharding)| {
                let sharding = sharding.unwrap_or_else(|| {
                    CallOperation::declared_input_sharding(r#type, invocation.mesh().logical_mesh())
                });
                HostConstant::new(value, r#type.clone(), sharding, digest)
            })
            .collect();

        // The function that computes the vector-Jacobian product is exported with an order one lower and the same
        // platforms.
        let vjp = match options.vjp_order() {
            0 => None,
            vjp_order => {
                let vjp = ExportedFunction::stage_vjp(staged)?;
                let options = ExportOptions::new().with_platforms(platforms.clone()).with_vjp_order(vjp_order - 1);
                Some(Arc::new(self.export_staged_function(&vjp, &options)?))
            }
        };

        let mlir_context = ExportedFunction::mlir_context()?;
        let module = mlir_context.parse_module(lowered.stable_hlo())?;
        let stable_hlo_version = CompatibilityRequirement::FourWeeks.version()?;
        let module = module.serialize_stable_hlo_portable_artifact(&stable_hlo_version, true)?;

        Ok(ExportedFunction::new(
            invocation.logical_input_types()[invocation.capture_count()..].to_vec(),
            invocation.output_types().to_vec(),
            StructurePaths::new(staged.input_structure()),
            StructurePaths::new(staged.output_structure()),
            hidden_inputs,
            invocation.boundary_mapping().clone(),
            invocation.runtime_requirements().to_vec(),
            platforms,
            invocation.mesh().logical_mesh().clone(),
            device_count,
            invocation.executable_input_shardings().to_vec(),
            invocation.logical_output_shardings().to_vec(),
            invocation.automatic_input_layouts().to_vec(),
            invocation.automatic_output_layouts().to_vec(),
            invocation.logical_open_outputs().unwrap().to_vec(),
            invocation.logical_committed_outputs().to_vec(),
            invocation.output_device_assignment(),
            shardy_partitioner,
            invocation.donation_flags().to_vec(),
            lowered.unusable_donations().to_vec(),
            stable_hlo_version,
            module.into(),
            vjp,
        ))
    }

    /// Loads `exported` for the devices of `mesh` and compiles it into a function whose inputs and outputs have the
    /// structures `input_structure` and `output_structure`. A Rust parameter structure also carries fields that are not
    /// parameters, the lengths of vectors, the variants of enums, and the keys of maps, which cannot be rebuilt from
    /// recorded data, so the caller supplies the structures and loading checks them against the node and leaf paths
    /// that `exported` records. A structure is accepted when it has exactly these paths, or when it is the flat view
    /// of one leaf per public input or output that [`ExportedFunction::flat_input_structure`] and
    /// [`ExportedFunction::flat_output_structure`] return, which every exported function accepts. Paths do not describe
    /// the fields that are not parameters, so a structure that differs from the exported one only in such fields is
    /// accepted.
    ///
    /// The mesh must have the device count and the logical mesh of `exported`, and the platform of this session must be
    /// among its platforms. The module is validated against the contract of `exported` before it is compiled with the
    /// compilation options of this session, for the devices of `mesh`, and every execution of the result passes the
    /// position of the platform of this session among the platforms of `exported` as the platform index. The hidden
    /// inputs of `exported` are then uploaded once onto `mesh` with their recorded shardings, and every execution
    /// of the result passes them before its public inputs. They are never donated. The compiler options and the
    /// feedback-directed profile of the exporting session are not recorded, so they do not apply.
    ///
    /// # Errors
    ///
    /// Returns [`ExportError::StructureMismatch`] when a structure is neither the exported one nor the flat view,
    /// [`ExportError::DeviceCountMismatch`], [`ExportError::MeshMismatch`], [`ExportError::UnsupportedPlatform`],
    /// and [`ExportError::UnsupportedShardy`] when this session or `mesh` cannot run `exported`,
    /// [`ExportError::MalformedArtifact`] when its module cannot be deserialized or does not match its contract,
    /// [`CompilationError::IncompatibleExecutable`] when the outputs of the compiled module do not match that
    /// contract, the errors of validating the devices of `mesh`, the errors of resolving its runtime requirements
    /// and compiling its module, and the errors of uploading its hidden inputs.
    pub fn load_exported_function<Input, Output>(
        &self,
        exported: &ExportedFunction,
        mesh: &DeviceMesh,
        input_structure: &Input::ParameterStructure,
        output_structure: Output::ParameterStructure,
    ) -> Result<ExecutableFunction<Input, Output>, Error>
    where
        Input: Parameterized<ArrayType>,
        Input::Family: ParameterizedFamily<Type> + ParameterizedFamily<Constant>,
        Output: Parameterized<ArrayType>,
        Output::Family: ParameterizedFamily<Type> + ParameterizedFamily<Constant>,
    {
        exported.input_structure().validate_structure(BoundarySide::Input, input_structure)?;
        exported.output_structure().validate_structure(BoundarySide::Output, &output_structure)?;

        if mesh.device_count() != exported.device_count() {
            return Err(ExportError::DeviceCountMismatch {
                expected: exported.device_count(),
                actual: mesh.device_count(),
            }
            .into());
        }

        if mesh.logical_mesh() != exported.mesh() {
            return Err(ExportError::MeshMismatch {
                expected: exported.mesh().clone(),
                actual: mesh.logical_mesh().clone(),
            }
            .into());
        }

        validate_mesh_devices(self, mesh)?;

        let target = self.target()?;
        let platform = target.platform_name();
        let platform_index =
            exported.platforms().iter().position(|candidate| candidate == platform).ok_or_else(|| {
                ExportError::UnsupportedPlatform {
                    platform: platform.to_string(),
                    exported_platforms: exported.platforms().to_vec(),
                }
            })?;

        if exported.uses_shardy_partitioner() && !self.client().supports_shardy()? {
            return Err(ExportError::UnsupportedShardy { platform: platform.to_string() }.into());
        }

        let mlir_context = ExportedFunction::mlir_context()?;
        let module = exported.deserialize_module(&mlir_context)?;

        exported.validate_module(&module)?;

        // The validated module declares the mesh of the contract, if it declares one.
        let module_mesh = module
            .as_operation()?
            .new_symbol_table()?
            .lookup(SHARDY_MESH_SYMBOL_NAME)?
            .map(|_| exported.mesh().clone());
        let stable_hlo = module.to_string();
        let location_free_digest = Sha256::digest(stable_hlo.as_bytes()).into();
        let runtime_requirements: Arc<[RuntimeRequirement]> = exported.runtime_requirements().into();

        let mut compilation_options = self.compilation_options().pjrt_compilation_options_with_overrides().for_program(
            mesh.devices(),
            exported.uses_shardy_partitioner(),
            None,
        );

        self.client().resolve_shardy_debug_options(&mut compilation_options);
        self.resolve_multi_process_gpu_options(&mesh, &mut compilation_options);

        let invocation = InvocationMetadata::new(
            compilation_options,
            mesh.clone(),
            exported.logical_input_types().map(Cow::into_owned).collect(),
            exported.output_types().into(),
            exported.output_shardings().into(),
            Some(exported.open_outputs().into()),
            exported.committed_outputs().into(),
            exported.hidden_input_count(),
            exported.output_types().len(),
            Arc::new([]),
            exported.boundary_mapping().clone(),
            Arc::clone(&runtime_requirements),
            exported.donation_flags().into(),
            exported.executable_input_shardings().into(),
            exported.output_device_assignment(),
            None,
        )
        .with_automatic_layouts(exported.automatic_input_layouts().into(), exported.automatic_output_layouts().into());

        let lowered_module = MlirProgram::new(
            stable_hlo,
            exported.boundary_mapping().clone(),
            runtime_requirements,
            module_mesh,
            exported.platforms().into(),
            exported.unusable_donations().into(),
            location_free_digest,
        );

        let lowered = LoweredProgram::new(lowered_module, invocation, Arc::new([])).with_target_identity(target)?;
        let compiled = self.compile_program(&lowered)?;

        // The output types of the entry function were validated above, which the outputs of the executable confirm.
        let boundary_mapping = exported.boundary_mapping();
        let output_element_types = compiled.executable().executable()?.output_element_types()?;
        if output_element_types.len() != boundary_mapping.executable_output_count()
            || boundary_mapping
                .ordered_io_output_index()
                .is_some_and(|index| output_element_types[index] != BufferType::Token)
        {
            return Err(CompilationError::IncompatibleExecutable {
                reason: "the outputs of the compiled module do not match the contract of the exported function"
                    .to_string(),
            }
            .into());
        }

        let compiled = match boundary_mapping.platform_index_input_index() {
            Some(_) => {
                // The index is a position among the platform names of the function, which are far fewer
                // than `i32::MAX`.
                compiled.with_platform_index(self, i32::try_from(platform_index).unwrap())?
            }
            None => compiled,
        };

        // The hidden inputs were validated against their types and the logical mesh when `exported` was deserialized.
        let captures = exported
            .hidden_inputs()
            .iter()
            .map(|input| {
                let array = Array::from_host_buffer(
                    self,
                    input.r#type().into_owned(),
                    mesh.clone(),
                    Some(input.sharding().clone()),
                    input.array().storage_bytes(),
                )?;
                Ok(Value::Array(array))
            })
            .collect::<Result<Vec<_>, Error>>()?;
        let input_types = exported.input_types().iter().cloned().map(Type::from).collect();

        Ok(ExecutableFunction::from(CoreExecutableFunction::new(
            Arc::new(compiled),
            captures,
            input_types,
            output_structure,
        )))
    }
}

// TODO(eaplatanios): Should we consider promoting this and `StructurePathSegment` to `ryft_core` in some form?
/// Node and leaf paths of the parameter structure of the public inputs or of the public outputs of an exported
/// function (refer to [`Parameterized::paths`] and [`Parameterized::parameter_paths`]). Loading checks the structures
/// that its caller supplies against them (refer to [`Session::load_exported_function`]).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(super) struct StructurePaths {
    /// Paths of all nodes of the structure, with the root path first.
    node_paths: Vec<Vec<StructurePathSegment>>,

    /// Paths of the leaves of the structure, in flat order.
    leaf_paths: Vec<Vec<StructurePathSegment>>,
}

impl StructurePaths {
    /// Records the node and leaf paths of `structure` returning a new [`StructurePaths`] instance.
    fn new<S: Parameterized<Placeholder>>(structure: &S) -> Self {
        Self {
            node_paths: structure
                .paths()
                .into_iter()
                .map(|path| path.segments().map(StructurePathSegment::from).collect::<Vec<_>>())
                .collect(),
            leaf_paths: structure
                .parameter_paths()
                .map(|path| path.segments().map(StructurePathSegment::from).collect::<Vec<_>>())
                .collect(),
        }
    }

    /// Validates that these paths, which a record of an exported function provides, are those of a structure with
    /// `leaf_count` leaves, so that they start with the root path and each leaf path is a node path.
    pub(super) fn validate(&self, side: BoundarySide, leaf_count: usize) -> Result<(), Error> {
        if self.leaf_paths.len() != leaf_count
            || self.node_paths.first().is_none_or(|path| !path.is_empty())
            || self.leaf_paths.iter().any(|path| !self.node_paths.contains(path))
        {
            return Err(ExportError::MalformedArtifact {
                reason: format!("the {side} structure paths do not describe the {leaf_count} {side}(s)"),
            }
            .into());
        }
        Ok(())
    }

    /// Validates that `structure` has these paths or is the flat view of a [`Vec`] with one leaf per leaf of these
    /// paths, which `side` names in the error.
    fn validate_structure<S: Parameterized<Placeholder>>(
        &self,
        side: BoundarySide,
        structure: &S,
    ) -> Result<(), Error> {
        let paths = Self::new(structure);
        if paths == *self || paths == Self::new(&vec![Placeholder; self.leaf_paths.len()]) {
            return Ok(());
        }

        let render = |path: &[StructurePathSegment]| {
            let mut rendered = "$".to_string();
            for segment in path {
                match segment {
                    StructurePathSegment::Field(name) | StructurePathSegment::Variant(name) => {
                        rendered.push_str(&format!(".{name}"));
                    }
                    StructurePathSegment::TupleIndex(index) => rendered.push_str(&format!(".{index}")),
                    StructurePathSegment::Index(index) => rendered.push_str(&format!("[{index}]")),
                    StructurePathSegment::Key(key) => rendered.push_str(&format!("[{key}]")),
                }
            }
            rendered
        };

        // The leaves are compared first, because they are what calls pass and receive, and the other nodes are the
        // containers without leaves (e.g., an empty `Vec`).
        let first_difference = |actual: &[Vec<StructurePathSegment>], expected: &[Vec<StructurePathSegment>]| {
            (0..actual.len().max(expected.len())).find(|index| actual.get(*index) != expected.get(*index))
        };

        let reason = if paths.leaf_paths.len() != self.leaf_paths.len() {
            format!(
                "it has {} leaves, but the exported structure has {}",
                paths.leaf_paths.len(),
                self.leaf_paths.len()
            )
        } else if let Some(index) = first_difference(&paths.leaf_paths, &self.leaf_paths) {
            format!(
                "leaf {} has the path `{}`, but the exported leaf has the path `{}`",
                index,
                render(&paths.leaf_paths[index]),
                render(&self.leaf_paths[index]),
            )
        } else {
            let index = first_difference(&paths.node_paths, &self.node_paths).unwrap();
            match (paths.node_paths.get(index), self.node_paths.get(index)) {
                (Some(actual), Some(expected)) => format!(
                    "node {} has the path `{}`, but the exported node has the path `{}`",
                    index,
                    render(actual),
                    render(expected),
                ),
                (Some(actual), None) => {
                    format!("it has the node `{}`, which the exported structure lacks", render(actual))
                }
                (None, expected) => {
                    format!("it lacks the node `{}` of the exported structure", render(expected.unwrap()))
                }
            }
        };

        Err(ExportError::StructureMismatch { side, reason }.into())
    }
}

/// Segment of a path of a parameter structure that an exported function records, which is a
/// [`ParameterPathSegment`] that owns its names, encoded in the record as a tagged value.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", content = "value", rename_all = "snake_case")]
pub(super) enum StructurePathSegment {
    /// Field of a struct.
    Field(String),

    /// Variant of an enum.
    Variant(String),

    /// Position in a tuple.
    TupleIndex(u64),

    /// Position in an indexable container (e.g., an array or a [`Vec`]).
    Index(u64),

    /// [`Debug`]-formatted key of a map entry.
    Key(String),
}

impl From<&ParameterPathSegment> for StructurePathSegment {
    fn from(segment: &ParameterPathSegment) -> Self {
        match segment {
            ParameterPathSegment::Field(name) => Self::Field(name.to_string()),
            ParameterPathSegment::Variant(name) => Self::Variant(name.to_string()),
            ParameterPathSegment::TupleIndex(index) => Self::TupleIndex(*index as u64),
            ParameterPathSegment::Index(index) => Self::Index(*index as u64),
            ParameterPathSegment::Key(key) => Self::Key(key.clone()),
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use indoc::indoc;
    use pretty_assertions::assert_eq;
    use serde_json::json;

    use ryft_core::{
        CompilationTracer, ConstrainSharding, Device, Dimension, DimensionBounds, DimensionFromScalar, DimensionValue,
        DimensionVariable, DynamicBroadcast, Max, MeshAxis, MeshAxisType, Parameter, Print, Reduce, ReductionKind,
        ReferenceRead, ReferenceType, Shape, ShardMapOptions, ShardingDimension, Sin,
        StagedFunction as CoreStagedFunction, shard_map,
    };
    use ryft_macros::Parameterized;

    use crate::export::tests::{add_capture_function, sine_function};
    use crate::sessions::tests::{domain_mesh, f32_vector, read_first_shard};
    use crate::tests::{cpu_client, execution_client, session_with_print_capture, values_to_bytes};
    use crate::{
        CompilationOptions, Dimension as SessionDimension, FromPjrt, ORDERED_IO_RUNTIME_IDENTIFIER,
        ensure_print_handler_is_registered, stage,
    };

    use super::*;

    #[test]
    fn test_export_options_new() {
        assert_eq!(ExportOptions::new().platforms(), &[] as &[String]);
        assert_eq!(ExportOptions::new().vjp_order(), 0);
    }

    #[test]
    fn test_export_options_with_platforms() {
        let options = ExportOptions::new().with_platforms(["cuda", "cpu"]);
        assert_eq!(options.platforms(), ["cuda".to_string(), "cpu".to_string()]);
        assert_eq!(options.with_platforms(Vec::<String>::new()).platforms(), &[] as &[String]);
    }

    #[test]
    fn test_export_options_with_vjp_order() {
        let options = ExportOptions::new().with_platforms(["cpu"]).with_vjp_order(2);
        assert_eq!(options.vjp_order(), 2);
        assert_eq!(options.platforms(), ["cpu".to_string()]);
        assert_eq!(options.with_vjp_order(0).vjp_order(), 0);
    }

    #[test]
    fn test_exported_function_to_stable_hlo() {
        let (session, staged) = sine_function();
        let exported = session.export_staged_function(&staged, &ExportOptions::new()).unwrap();
        assert_eq!(
            exported.to_stable_hlo().unwrap(),
            indoc! {"
                module {
                  sdy.mesh @mesh = <[\"x\"=1]>
                  func.func @main(%arg0: tensor<4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}]>}) -> \
                        (tensor<4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}]>}) {
                    %0 = stablehlo.sine %arg0 : tensor<4xf32>
                    %cst = stablehlo.constant dense<1.17549435E-38> : tensor<f32>
                    %1 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f32>) -> tensor<4xf32>
                    %2 = stablehlo.abs %arg0 : tensor<4xf32>
                    %3 = stablehlo.compare LT, %2, %1, FLOAT : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xi1>
                    %4 = stablehlo.select %3, %arg0, %0 : tensor<4xi1>, tensor<4xf32>
                    return %4 : tensor<4xf32>
                  }
                }
            "},
        );
    }

    #[test]
    fn test_exported_function_call() {
        let (session, staged) = sine_function();
        let client = session.client();
        let mesh = domain_mesh(client, "x", 1);
        let exported = session.export_staged_function(&staged, &ExportOptions::new()).unwrap();
        let input = f32_vector(&session, &mesh, &[0.0, 0.5, 1.0, 2.0]);
        let compiled = session.compile_staged_function(staged).unwrap();
        let expected = compiled.executable().execute(&session, input.clone()).unwrap();

        // A call on the arrays of a session runs eagerly in the context that the inputs belong to.
        let outputs = exported.call(vec![input.clone()]).unwrap();
        assert_eq!(outputs.len(), 1);
        assert_eq!(outputs[0].r#type(), expected.r#type());
        assert_eq!(read_first_shard::<f32>(client, &outputs[0]), read_first_shard::<f32>(client, &expected));

        // A call on the tracers of a function is staged into that function.
        let caller = stage::<ArrayType, ArrayType, _>(
            |input| exported.call(vec![input]).unwrap().remove(0),
            ArrayType::new_static(DataType::F32, [4]),
            CompilationOptions::new(mesh.clone()),
        )
        .unwrap();
        let output = session.compile_staged_function(caller).unwrap().executable().execute(&session, input).unwrap();
        assert_eq!(read_first_shard::<f32>(client, &output), read_first_shard::<f32>(client, &expected));

        // A call without inputs has no input to recover the context from.
        assert!(matches!(
            exported.call(Vec::<Array>::new()),
            Err(ProgramError::InvalidInputCount { expected: 1, actual: 0 }),
        ));
    }

    #[test]
    fn test_exported_function_call_in_context() {
        // A function without public inputs has no input to recover the context from, so its call names the context.
        let client = cpu_client(1);
        let session = Session::builder().client(client).build().unwrap();
        let mesh = domain_mesh(client, "x", 1);
        let staged = StagedFunction::<Vec<ArrayType>, ArrayType>::stage(
            |_, captures, _| Ok(captures[0].clone() + captures[0].clone()),
            vec![f32_vector(&session, &mesh, &[1.0, 2.0, 3.0, 4.0])],
            Vec::new(),
            CompilationOptions::new(mesh.clone()),
        )
        .unwrap();
        let exported = session.export_staged_function(&staged, &ExportOptions::new()).unwrap();
        assert_eq!(exported.input_types(), &[] as &[ArrayType]);
        assert!(matches!(
            exported.call(Vec::<Array>::new()),
            Err(ProgramError::InvalidInputCount { expected: 0, actual: 0 }),
        ));
        let outputs = exported.call_in_context(&session, Vec::new()).unwrap();
        assert_eq!(outputs.len(), 1);
        assert_eq!(read_first_shard::<f32>(client, &outputs[0]), vec![2.0, 4.0, 6.0, 8.0]);

        // An explicit context also serves a function with public inputs.
        let (session, mesh, staged) = add_capture_function();
        let exported = session.export_staged_function(&staged, &ExportOptions::new()).unwrap();
        let input = f32_vector(&session, &mesh, &[0.5, 0.5, -1.0, 2.0]);
        let outputs = exported.call_in_context(&session, vec![input]).unwrap();
        assert_eq!(read_first_shard::<f32>(session.client(), &outputs[0]), vec![1.5, 2.5, 2.0, 6.0]);
    }

    #[test]
    fn test_exported_function_module_shardings() {
        let client = cpu_client(4);
        let mesh = domain_mesh(client, "x", 4);
        let session = Session::builder().client(client).build().unwrap();
        let input_type = ArrayType::new(DataType::F32, Shape::new(vec![Dimension::Static(8)]));

        // The module of a replicated function names no mesh axis.
        let replicated = Sharding::replicated(mesh.logical_mesh().clone(), 1);
        let staged = stage::<ArrayType, ArrayType, _>(
            |input| input.clone() * input,
            input_type.clone(),
            CompilationOptions::new(mesh.clone())
                .with_input_shardings(vec![replicated.clone()])
                .with_output_shardings(vec![replicated.clone()]),
        )
        .unwrap();
        let exported = session.export_staged_function(&staged, &ExportOptions::new()).unwrap();
        assert_eq!(exported.module_shardings().unwrap(), &ExportedModuleShardings::default());

        // The module of a function that is split over `x` names that axis at its boundary. The shardings are also read
        // from the module of a function that was deserialized.
        let split = Sharding::new(mesh.logical_mesh().clone(), vec![ShardingDimension::sharded(["x"])]).unwrap();
        let staged = stage::<ArrayType, ArrayType, _>(
            |input| input.clone() * input,
            input_type.clone(),
            CompilationOptions::new(mesh.clone())
                .with_input_shardings(vec![split.clone()])
                .with_output_shardings(vec![split.clone()]),
        )
        .unwrap();
        let exported = session.export_staged_function(&staged, &ExportOptions::new()).unwrap();
        let shardings = ExportedModuleShardings {
            axes: BTreeSet::from(["x".to_string()]),
            has_manual_computation: false,
            has_dynamic_tensors: false,
        };
        assert_eq!(exported.module_shardings().unwrap(), &shardings);
        let exported = ExportedFunction::deserialize(&exported.serialize().unwrap()).unwrap();
        assert_eq!(exported.module_shardings().unwrap(), &shardings);

        // The clones of a function share the shardings that the first of them collects.
        assert!(std::ptr::eq(exported.module_shardings().unwrap(), exported.clone().module_shardings().unwrap()));

        // The module of a replicated function that constrains a value inside its body names the axes of the constraint.
        let staged = stage::<ArrayType, ArrayType, _>(
            |input| (input.clone() * input).constrain_sharding(&split).unwrap(),
            input_type.clone(),
            CompilationOptions::new(mesh.clone())
                .with_input_shardings(vec![replicated.clone()])
                .with_output_shardings(vec![replicated]),
        )
        .unwrap();
        let exported = session.export_staged_function(&staged, &ExportOptions::new()).unwrap();
        assert_eq!(exported.module_shardings().unwrap(), &shardings);

        // The module of a function that maps over the shards of a manual axis holds a manual computation.
        let manual_mesh = LogicalMesh::new(vec![MeshAxis::new("x", 4, MeshAxisType::Manual).unwrap()]).unwrap();
        let replicated = Sharding::replicated(manual_mesh.clone(), 1);
        let staged = stage::<ArrayType, ArrayType, _>(
            |input| {
                shard_map(
                    |local_input| Ok(local_input.sin()?),
                    input,
                    manual_mesh.clone(),
                    replicated.clone(),
                    replicated.clone(),
                    ShardMapOptions::new(),
                )
                .unwrap()
            },
            input_type,
            CompilationOptions::new(mesh),
        )
        .unwrap();
        let exported = session.export_staged_function(&staged, &ExportOptions::new()).unwrap();
        assert_eq!(
            exported.module_shardings().unwrap(),
            &ExportedModuleShardings {
                axes: BTreeSet::from(["x".to_string()]),
                has_manual_computation: true,
                has_dynamic_tensors: false,
            },
        );
    }

    #[test]
    fn test_exported_function_module_shardings_with_dynamic_tensors() {
        // A static exported function has no dynamic tensor types in its module.
        let (session, static_staged) = sine_function();
        let static_exported = session.export_staged_function(&static_staged, &ExportOptions::new()).unwrap();
        assert!(!static_exported.module_shardings().unwrap().has_dynamic_tensors());

        // A static-boundary exported function that creates a bounded dynamic tensor internally reports dynamic
        // tensors in its module, both before and after serialization.
        let mesh = domain_mesh(session.client(), "x", 1);
        let extent = DimensionVariable::new("extent", DimensionBounds::new(1, Some(8)).unwrap());
        let dynamic_staged = stage::<(ArrayType, ArrayType), ArrayType, _>(
            |(size, value)| {
                let dimension = size.into_value().to_dimension(extent.clone()).unwrap();
                let output =
                    value.into_value().dynamic_broadcast(&[dimension], &[]).unwrap().reduce_sum(&[0], None).unwrap();
                ValueProjection::<ArrayType>::into_projected(output).unwrap()
            },
            (ArrayType::scalar(DataType::I32), ArrayType::scalar(DataType::F32)),
            CompilationOptions::new(mesh),
        )
        .unwrap();
        let dynamic_exported = session.export_staged_function(&dynamic_staged, &ExportOptions::new()).unwrap();
        assert!(dynamic_exported.module_shardings().unwrap().has_dynamic_tensors());
        let dynamic_exported = ExportedFunction::deserialize(&dynamic_exported.serialize().unwrap()).unwrap();
        assert!(dynamic_exported.module_shardings().unwrap().has_dynamic_tensors());
    }

    #[test]
    fn test_exported_function_deserialize_module() {
        let (session, staged) = sine_function();
        let exported = session.export_staged_function(&staged, &ExportOptions::new()).unwrap();
        let mlir_context = ExportedFunction::mlir_context().unwrap();
        let module = exported.deserialize_module(&mlir_context).unwrap();
        assert_eq!(module.verify(), Ok(true));
        assert_eq!(module.to_string(), exported.to_stable_hlo().unwrap());

        // Bytes that are not a portable artifact are rejected with the reason that the StableHLO reader reports.
        let malformed = ExportedFunction { module: Arc::from(b"garbage".as_slice()), ..exported };
        assert!(matches!(
            malformed.deserialize_module(&mlir_context).map(|_| ()),
            Err(Error::Export(ExportError::MalformedArtifact { reason }))
                if reason.starts_with("the module cannot be deserialized: "),
        ));
    }

    #[test]
    fn test_exported_function_validate_module() {
        // The module of an exported function matches the contract of that function.
        let (session, staged) = sine_function();
        let exported = session.export_staged_function(&staged, &ExportOptions::new()).unwrap();
        let mlir_context = ExportedFunction::mlir_context().unwrap();
        assert_eq!(exported.validate_module(&exported.deserialize_module(&mlir_context).unwrap()), Ok(()));

        // So does a module whose entry function takes a hidden input before its public input and a platform index
        // after both.
        let (session, _, staged) = add_capture_function();
        let exported = session
            .export_staged_function(&staged, &ExportOptions::new().with_platforms(["cuda", "cpu"]))
            .unwrap();
        assert_eq!(exported.validate_module(&exported.deserialize_module(&mlir_context).unwrap()), Ok(()));
    }

    #[test]
    fn test_exported_function_validate_module_rejects_mismatched_modules() {
        let (session, staged) = sine_function();
        let exported = session.export_staged_function(&staged, &ExportOptions::new()).unwrap();
        let mlir_context = ExportedFunction::mlir_context().unwrap();
        let module = exported.deserialize_module(&mlir_context).unwrap();
        let reason = |function: &ExportedFunction, module: &Module<'_, '_>| match function.validate_module(module) {
            Err(Error::Export(ExportError::MalformedArtifact { reason })) => reason,
            result => panic!("unexpected validation result `{result:?}`"),
        };

        // The module has a public entry function `main`.
        let empty = mlir_context.parse_module("module {}").unwrap();
        assert_eq!(reason(&exported, &empty), "the module has no entry function `main`");
        let private = mlir_context
            .parse_module(indoc! {"
                module {
                  func.func private @main(%arg0: tensor<4xf32>) -> tensor<4xf32> {
                    return %arg0 : tensor<4xf32>
                  }
                }
            "})
            .unwrap();
        assert_eq!(reason(&exported, &private), "the entry function `main` of the module is not public");

        // The entry function has the argument and result types that the contract describes.
        let contract =
            ExportedFunction { input_types: vec![ArrayType::new_static(DataType::F32, [8])], ..exported.clone() };
        assert_eq!(
            reason(&contract, &module),
            "the entry function `main` has the type `(tensor<4xf32>) -> (tensor<4xf32>)`, but the contract describes \
             `(tensor<8xf32>) -> (tensor<4xf32>)`",
        );

        // It requests an automatic layout only on the slots whose public values request one.
        let contract = ExportedFunction { automatic_input_layouts: vec![true], ..exported.clone() };
        assert_eq!(
            reason(&contract, &module),
            "the automatic argument layouts of the entry function `main` do not match the contract",
        );
        let contract = ExportedFunction { automatic_output_layouts: vec![true], ..exported.clone() };
        assert_eq!(
            reason(&contract, &module),
            "the automatic result layouts of the entry function `main` do not match the contract",
        );

        // A module that Shardy does not partition has no boundary shardings, and the outputs whose placement the
        // compiler chooses have open boundary shardings.
        let contract = ExportedFunction { shardy_partitioner: false, ..exported.clone() };
        assert_eq!(
            reason(&contract, &module),
            "the sharding of argument 0 of the entry function `main` does not match the contract",
        );
        let open_outputs = exported.open_outputs().iter().map(|open| !open).collect();
        let contract = ExportedFunction { open_outputs, ..exported.clone() };
        assert_eq!(
            reason(&contract, &module),
            "the sharding of result 0 of the entry function `main` does not match the contract",
        );

        // The mesh of the module is the logical mesh of the contract.
        let mesh = LogicalMesh::new(vec![MeshAxis::new("y", 1, MeshAxisType::Auto).unwrap()]).unwrap();
        let contract = ExportedFunction { mesh: mesh.clone(), ..exported.clone() };
        assert_eq!(
            reason(&contract, &module),
            format!("the mesh `@mesh` of the module is not the logical mesh `{mesh}` of the contract"),
        );

        // The module of a function whose inputs and outputs are replicated has the types of the module of the same
        // function with sharded inputs and outputs, but not its boundary shardings.
        let client = cpu_client(4);
        let mesh = domain_mesh(client, "x", 4);
        let session = Session::builder().client(client).build().unwrap();
        let sharding = Sharding::new(mesh.logical_mesh().clone(), vec![ShardingDimension::sharded(["x"])]).unwrap();
        let input_type = ArrayType::new_static(DataType::F32, [8]);
        let export = |options: CompilationOptions| {
            let staged =
                stage::<ArrayType, ArrayType, _>(|input| input.sin().unwrap(), input_type.clone(), options).unwrap();
            session.export_staged_function(&staged, &ExportOptions::new()).unwrap()
        };
        let sharded = export(
            CompilationOptions::new(mesh.clone())
                .with_input_shardings(vec![sharding.clone()])
                .with_output_shardings(vec![sharding]),
        );
        let replicated = export(CompilationOptions::new(mesh));
        assert_eq!(
            reason(&sharded, &replicated.deserialize_module(&mlir_context).unwrap()),
            "the sharding of argument 0 of the entry function `main` does not match the contract",
        );
    }

    #[test]
    fn test_session_export_staged_function() {
        let (session, staged) = sine_function();
        let mesh = domain_mesh(session.client(), "x", 1);
        let exported = session.export_staged_function(&staged, &ExportOptions::new()).unwrap();

        // The exported function records the declared signature, the platform of the session, and the logical mesh and
        // device count of the mesh of the staged function, but none of its devices.
        let input_type = ArrayType::new(DataType::F32, Shape::new(vec![Dimension::Static(4)]));
        let replicated = Sharding::replicated(mesh.logical_mesh().clone(), 1);
        assert_eq!(exported.input_types(), [input_type.clone()]);
        assert_eq!(exported.output_types(), [input_type]);
        assert_eq!(exported.hidden_input_count(), 0);
        assert_eq!(exported.platforms(), ["cpu".to_string()]);
        assert_eq!(exported.mesh(), mesh.logical_mesh());
        assert_eq!(exported.device_count(), 1);
        assert_eq!(exported.input_shardings(), vec![Some(replicated.clone())]);
        assert_eq!(exported.output_shardings(), [replicated.clone()]);
        assert_eq!(exported.donation_flags(), [false]);
        assert_eq!(exported.runtime_requirements(), &[] as &[RuntimeRequirement]);
        assert_eq!(exported.stable_hlo_version(), CompatibilityRequirement::FourWeeks.version().unwrap());
        assert!(exported.vjp().is_none());

        // It also records the calling convention of its module, which is a portable artifact that Shardy partitions
        // and whose entry function takes the input and returns the output in its only array slots.
        assert_eq!(exported.boundary_mapping().input_mapping(), [Some(0)]);
        assert_eq!(exported.boundary_mapping().output_mapping(), [Some(0)]);
        assert!(!exported.boundary_mapping().has_effects());
        assert_eq!(exported.executable_input_shardings(), [replicated]);
        assert_eq!(exported.open_outputs(), [false]);
        assert!(exported.uses_shardy_partitioner());
        assert_eq!(exported.unusable_donations(), &[] as &[bool]);
        assert_eq!(&exported.module()[..4], b"ML\xefR");
    }

    #[test]
    fn test_session_export_staged_function_with_unread_inputs() {
        // The module drops an input that the function never reads, which the public signature keeps, unless the
        // options of the function keep it.
        let client = cpu_client(1);
        let session = Session::builder().client(client).build().unwrap();
        let mesh = domain_mesh(client, "x", 1);
        let vector_type = ArrayType::new_static(DataType::F32, [4]);
        let replicated = Sharding::replicated(mesh.logical_mesh().clone(), 1);
        let export = |options: CompilationOptions| {
            let staged = stage::<(ArrayType, ArrayType), ArrayType, _>(
                |(left, _)| left.clone() + left,
                (vector_type.clone(), vector_type.clone()),
                options,
            )
            .unwrap();
            session.export_staged_function(&staged, &ExportOptions::new()).unwrap()
        };
        let exported = export(CompilationOptions::new(mesh.clone()));
        assert_eq!(exported.input_types(), [vector_type.clone(), vector_type.clone()]);
        assert_eq!(exported.boundary_mapping().input_mapping(), [Some(0), None]);
        assert_eq!(exported.boundary_mapping().unread_inputs(), [false, true]);
        assert_eq!(exported.executable_input_shardings(), [replicated.clone()]);
        assert_eq!(exported.input_shardings(), vec![Some(replicated.clone()), None]);
        let kept = export(CompilationOptions::new(mesh.clone()).with_keep_unused(true));
        assert_eq!(kept.boundary_mapping().input_mapping(), [Some(0), Some(1)]);
        assert_eq!(kept.input_shardings(), vec![Some(replicated.clone()), Some(replicated)]);

        // The loaded function still takes every declared input and ignores the one that the module dropped.
        let exported = ExportedFunction::deserialize(&exported.serialize().unwrap()).unwrap();
        let loaded: ExecutableFunction<Vec<ArrayType>, Vec<ArrayType>> = session
            .load_exported_function(
                &exported,
                &mesh,
                &exported.flat_input_structure(),
                exported.flat_output_structure(),
            )
            .unwrap();
        let inputs = vec![
            f32_vector(&session, &mesh, &[1.0, 2.0, 3.0, 4.0]),
            f32_vector(&session, &mesh, &[5.0, 6.0, 7.0, 8.0]),
        ];
        let outputs = loaded.execute(&session, inputs).unwrap();
        assert_eq!(read_first_shard::<f32>(client, &outputs[0]), vec![2.0, 4.0, 6.0, 8.0]);
    }

    #[test]
    fn test_session_export_staged_function_on_four_devices() {
        let client = cpu_client(4);
        let mesh = domain_mesh(client, "x", 4);
        let session = Session::builder().client(client).build().unwrap();
        let sharding = Sharding::new(mesh.logical_mesh().clone(), vec![ShardingDimension::sharded(["x"])]).unwrap();
        let input_type = ArrayType::new(DataType::F32, Shape::new(vec![Dimension::Static(8)]));
        let staged = stage::<ArrayType, ArrayType, _>(
            |input| input.clone() * input,
            input_type.clone(),
            CompilationOptions::new(mesh.clone())
                .with_input_shardings(vec![sharding.clone()])
                .with_output_shardings(vec![sharding.clone()]),
        )
        .unwrap();
        let exported = session.export_staged_function(&staged, &ExportOptions::new()).unwrap();
        assert_eq!(exported.device_count(), 4);
        assert_eq!(exported.input_shardings(), vec![Some(sharding.clone())]);
        assert_eq!(exported.output_shardings(), [sharding.clone()]);
        assert_eq!(exported.committed_outputs(), [true]);
        let exported = ExportedFunction::deserialize(&exported.serialize().unwrap()).unwrap();

        // The function runs on the devices of the mesh that loads it, which here are those of the exporting mesh in
        // reverse order, and its shards are placed by their positions in that mesh.
        let devices = mesh.devices().iter().rev().cloned().collect::<Vec<Device>>();
        let reversed = DeviceMesh::new(mesh.logical_mesh().clone(), devices).unwrap();
        let loaded: ExecutableFunction<ArrayType, ArrayType> =
            session.load_exported_function(&exported, &reversed, &Placeholder, Placeholder).unwrap();
        let compiled = session.compile_staged_function(staged).unwrap();
        let values = (0..8).map(|value| value as f32).collect::<Vec<_>>();
        let upload = |mesh: &DeviceMesh| {
            Array::from_host_buffer(
                &session,
                input_type.clone(),
                mesh.clone(),
                Some(sharding.clone()),
                values_to_bytes(values.as_slice()).as_slice(),
            )
            .unwrap()
        };
        let expected = compiled.executable().execute(&session, upload(&mesh)).unwrap();
        let output = loaded.execute(&session, upload(&reversed)).unwrap();
        assert_eq!(output.sharding(), expected.sharding());
        assert_eq!(output.mesh(), &reversed);
        assert_eq!(
            output.copy_to_host().unwrap().elements::<f32>().unwrap(),
            expected.copy_to_host().unwrap().elements::<f32>().unwrap(),
        );
    }

    #[test]
    fn test_session_export_staged_function_for_several_platforms() {
        // A floating-point maximum lowers differently on CUDA and on the CPU, so the module has a body for each of the
        // two platforms and dispatches between them on the platform index, whose value a CPU session sets to 1.
        let client = cpu_client(1);
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let vector_type = ArrayType::new(DataType::F32, Shape::new(vec![Dimension::Static(4)]));
        let staged = stage::<(ArrayType, ArrayType), ArrayType, _>(
            |(left, right)| left.max(&right).unwrap(),
            (vector_type.clone(), vector_type),
            CompilationOptions::new(mesh.clone()),
        )
        .unwrap();
        let exported = session
            .export_staged_function(&staged, &ExportOptions::new().with_platforms(["cuda", "cpu"]))
            .unwrap();
        assert_eq!(exported.platforms(), ["cuda".to_string(), "cpu".to_string()]);
        assert_eq!(
            exported.to_stable_hlo().unwrap(),
            indoc! {"
                module {
                  sdy.mesh @mesh = <[\"x\"=1]>
                  func.func private @main.cuda(%arg0: tensor<4xf32>, %arg1: tensor<4xf32>) -> tensor<4xf32> {
                    %0 = stablehlo.maximum %arg0, %arg1 : tensor<4xf32>
                    %1 = stablehlo.compare NE, %arg0, %arg0, FLOAT : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xi1>
                    %2 = stablehlo.compare NE, %arg1, %arg1, FLOAT : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xi1>
                    %3 = stablehlo.select %2, %arg1, %0 : tensor<4xi1>, tensor<4xf32>
                    %4 = stablehlo.select %1, %arg0, %3 : tensor<4xi1>, tensor<4xf32>
                    return %4 : tensor<4xf32>
                  }
                  func.func private @main.cpu(%arg0: tensor<4xf32>, %arg1: tensor<4xf32>) -> tensor<4xf32> {
                    %0 = stablehlo.compare GT, %arg0, %arg1, FLOAT : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xi1>
                    %1 = stablehlo.select %0, %arg0, %arg1 : tensor<4xi1>, tensor<4xf32>
                    %2 = stablehlo.negate %arg0 : tensor<4xf32>
                    %3 = stablehlo.compare EQ, %arg0, %arg1, FLOAT : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xi1>
                    %4 = stablehlo.compare EQ, %arg0, %2, FLOAT : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xi1>
                    %5 = stablehlo.and %3, %4 : tensor<4xi1>
                    %6 = stablehlo.add %arg0, %arg1 : tensor<4xf32>
                    %7 = stablehlo.select %5, %6, %1 : tensor<4xi1>, tensor<4xf32>
                    %8 = stablehlo.compare NE, %arg0, %arg0, FLOAT : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xi1>
                    %9 = stablehlo.compare NE, %arg1, %arg1, FLOAT : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xi1>
                    %10 = stablehlo.select %9, %arg1, %7 : tensor<4xi1>, tensor<4xf32>
                    %11 = stablehlo.select %8, %arg0, %10 : tensor<4xi1>, tensor<4xf32>
                    return %11 : tensor<4xf32>
                  }
                  func.func @main(%arg0: tensor<4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}]>}, \
                        %arg1: tensor<4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}]>}, %arg2: tensor<i32>) -> \
                        (tensor<4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}]>}) {
                    %0 = \"stablehlo.case\"(%arg2) ({
                      %1 = func.call @main.cuda(%arg0, %arg1) : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>
                      stablehlo.return %1 : tensor<4xf32>
                    }, {
                      %1 = func.call @main.cpu(%arg0, %arg1) : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>
                      stablehlo.return %1 : tensor<4xf32>
                    }) : (tensor<i32>) -> tensor<4xf32>
                    return %0 : tensor<4xf32>
                  }
                }
            "},
        );

        let exported = ExportedFunction::deserialize(&exported.serialize().unwrap()).unwrap();
        let loaded: ExecutableFunction<Vec<ArrayType>, Vec<ArrayType>> = session
            .load_exported_function(
                &exported,
                &mesh,
                &exported.flat_input_structure(),
                exported.flat_output_structure(),
            )
            .unwrap();
        let inputs = vec![
            f32_vector(&session, &mesh, &[1.0, 5.0, -3.0, 0.0]),
            f32_vector(&session, &mesh, &[2.0, 4.0, -4.0, 0.5]),
        ];
        let outputs = loaded.execute(&session, inputs).unwrap();
        assert_eq!(read_first_shard::<f32>(client, &outputs[0]), vec![2.0, 5.0, -3.0, 0.5]);
    }

    #[test]
    fn test_session_export_staged_function_with_bounded_dynamic_extents() {
        let client = cpu_client(1);
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let extent = DimensionVariable::new("extent", DimensionBounds::new(1, Some(8)).unwrap());
        let dynamic_type =
            ArrayType::new(DataType::F32, Shape::new(vec![Dimension::Static(2), Dimension::Dynamic(extent)]));
        let staged = stage::<ArrayType, ArrayType, _>(
            |input| input.clone() + input,
            dynamic_type.clone(),
            CompilationOptions::new(mesh.clone()),
        )
        .unwrap();
        let exported = session.export_staged_function(&staged, &ExportOptions::new()).unwrap();
        assert_eq!(exported.input_types(), [dynamic_type]);
        let exported = ExportedFunction::deserialize(&exported.serialize().unwrap()).unwrap();
        let loaded: ExecutableFunction<Vec<ArrayType>, Vec<ArrayType>> = session
            .load_exported_function(
                &exported,
                &mesh,
                &exported.flat_input_structure(),
                exported.flat_output_structure(),
            )
            .unwrap();
        let compiled = session.compile_staged_function(staged).unwrap();

        // Each call passes the extent of its input as a hidden scalar, and its output has the extent of its input.
        for extent in [3, 5] {
            let values = (0..2 * extent).map(|value| value as f32).collect::<Vec<_>>();
            let input = Array::from_host_buffer(
                &session,
                ArrayType::new_static(DataType::F32, [2, extent]),
                mesh.clone(),
                None,
                values_to_bytes(values.as_slice()).as_slice(),
            )
            .unwrap();
            let expected = compiled.executable().execute(&session, input.clone()).unwrap();
            let outputs = loaded.execute(&session, vec![input]).unwrap();
            assert_eq!(outputs[0].shape().as_slice(), [2, extent]);
            assert_eq!(read_first_shard::<f32>(client, &outputs[0]), read_first_shard::<f32>(client, &expected));
        }
    }

    #[test]
    fn test_session_export_staged_function_with_ordered_effects() {
        let client = cpu_client(1);
        ensure_print_handler_is_registered(client).unwrap();
        let mesh = domain_mesh(client, "x", 1);
        let (session, prints) = session_with_print_capture(client).unwrap();
        let input_type = ArrayType::new(DataType::F64, Shape::new(vec![Dimension::Static(2)]));
        let staged = stage::<ArrayType, ArrayType, _>(
            |input| {
                let input = input.print("input").unwrap();
                (input.clone() + input).print("doubled").unwrap()
            },
            input_type.clone(),
            CompilationOptions::new(mesh.clone()),
        )
        .unwrap();
        let exported = session.export_staged_function(&staged, &ExportOptions::new()).unwrap();
        assert_eq!(
            exported.runtime_requirements(),
            [RuntimeRequirement::builtin(ORDERED_IO_RUNTIME_IDENTIFIER), RuntimeRequirement::builtin("ryft.print")],
        );
        assert!(exported.boundary_mapping().has_ordered_io());
        let exported = ExportedFunction::deserialize(&exported.serialize().unwrap()).unwrap();
        let loaded: ExecutableFunction<Vec<ArrayType>, Vec<ArrayType>> = session
            .load_exported_function(
                &exported,
                &mesh,
                &exported.flat_input_structure(),
                exported.flat_output_structure(),
            )
            .unwrap();

        // The prints of the loaded function fire in program order, threaded through the ordered I/O token.
        let input = Array::from_host_buffer(
            &session,
            input_type,
            mesh.clone(),
            None,
            values_to_bytes::<f64>(&[1.5, 2.5]).as_slice(),
        )
        .unwrap();
        let outputs = loaded.execute(&session, vec![input]).unwrap();
        session.synchronize().unwrap();
        let lines = prints.take_lines();
        assert_eq!(lines, vec!["input: [1.5, 2.5]".to_string(), "doubled: [3.0, 5.0]".to_string()]);
        assert_eq!(outputs[0].copy_to_host().unwrap().elements::<f64>().unwrap(), vec![3.0, 5.0]);
    }

    #[test]
    fn test_session_export_staged_function_with_captures() {
        // The captured array is a hidden input, whose value and sharding the exported function records, and which the
        // public signature leaves out. The loaded function uploads it and computes what the compiled function computes.
        let (session, mesh, staged) = add_capture_function();
        let client = session.client();
        let exported = session.export_staged_function(&staged, &ExportOptions::new()).unwrap();
        let input_type = ArrayType::new(DataType::F32, Shape::new(vec![Dimension::Static(4)]));
        assert_eq!(exported.input_types(), [input_type]);
        assert_eq!(exported.flat_input_structure(), vec![Placeholder]);
        assert_eq!(exported.input_shardings(), vec![Some(Sharding::replicated(mesh.logical_mesh().clone(), 1))]);
        assert_eq!(exported.hidden_input_count(), 1);
        assert_eq!(exported.hidden_inputs()[0].array().elements::<f32>().unwrap(), vec![1.0, 2.0, 3.0, 4.0]);
        assert_eq!(exported.hidden_inputs()[0].sharding(), &Sharding::replicated(mesh.logical_mesh().clone(), 1));

        let exported = ExportedFunction::deserialize(&exported.serialize().unwrap()).unwrap();
        assert_eq!(exported.hidden_inputs()[0].array().elements::<f32>().unwrap(), vec![1.0, 2.0, 3.0, 4.0]);
        let loaded: ExecutableFunction<ArrayType, ArrayType> =
            session.load_exported_function(&exported, &mesh, &Placeholder, Placeholder).unwrap();
        let compiled = session.compile_staged_function(staged).unwrap();
        let input = f32_vector(&session, &mesh, &[0.5, 0.5, -1.0, 2.0]);
        let expected = compiled.executable().execute(&session, input.clone()).unwrap();
        let output = loaded.execute(&session, input).unwrap();
        assert_eq!(read_first_shard::<f32>(client, &output), vec![1.5, 2.5, 2.0, 6.0]);
        assert_eq!(read_first_shard::<f32>(client, &output), read_first_shard::<f32>(client, &expected));
    }

    #[test]
    fn test_session_export_staged_function_with_sharded_captures() {
        // A capture that is split over the devices is stored whole and uploaded with its sharding onto the devices of
        // the mesh that loads the function, which here are those of the exporting mesh in reverse order.
        let client = cpu_client(4);
        let session = Session::builder().client(client).build().unwrap();
        let mesh = DeviceMesh::new(
            LogicalMesh::new(vec![MeshAxis::new("x", 4, MeshAxisType::Explicit).unwrap()]).unwrap(),
            domain_mesh(client, "x", 4).devices().to_vec(),
        )
        .unwrap();
        let sharding = Sharding::new(mesh.logical_mesh().clone(), vec![ShardingDimension::sharded(["x"])]).unwrap();
        let vector_type = ArrayType::new(DataType::F32, Shape::new(vec![Dimension::Static(8)]))
            .with_sharding(sharding.clone())
            .unwrap();
        let values = (0..8).map(|value| value as f32).collect::<Vec<_>>();
        let upload = |mesh: &DeviceMesh| {
            Array::from_host_buffer(
                &session,
                vector_type.clone(),
                mesh.clone(),
                None,
                values_to_bytes(values.as_slice()).as_slice(),
            )
            .unwrap()
        };
        let staged = StagedFunction::<ArrayType, ArrayType>::stage(
            |_, captures, input| Ok(captures[0].clone() * input),
            vec![upload(&mesh)],
            vector_type.clone(),
            CompilationOptions::new(mesh.clone()),
        )
        .unwrap();
        let exported = session.export_staged_function(&staged, &ExportOptions::new()).unwrap();
        assert_eq!(exported.hidden_inputs()[0].array().elements::<f32>().unwrap(), values);
        assert_eq!(exported.hidden_inputs()[0].sharding(), &sharding);

        let bytes = exported.serialize().unwrap();
        let exported = ExportedFunction::deserialize(&bytes).unwrap();
        assert_eq!(exported.input_types(), std::slice::from_ref(&vector_type));
        assert_eq!(
            exported.logical_input_types().collect::<Vec<_>>(),
            [Cow::Borrowed(&vector_type), Cow::Borrowed(&vector_type)],
        );
        assert_eq!(exported.serialize().unwrap(), bytes);
        let devices = mesh.devices().iter().rev().cloned().collect::<Vec<Device>>();
        let reversed = DeviceMesh::new(mesh.logical_mesh().clone(), devices).unwrap();
        let loaded: ExecutableFunction<ArrayType, ArrayType> =
            session.load_exported_function(&exported, &reversed, &Placeholder, Placeholder).unwrap();
        let compiled = session.compile_staged_function(staged).unwrap();
        let expected = compiled.executable().execute(&session, upload(&mesh)).unwrap();
        let output = loaded.execute(&session, upload(&reversed)).unwrap();
        assert_eq!(output.sharding(), expected.sharding());
        assert_eq!(output.mesh(), &reversed);
        assert_eq!(
            output.copy_to_host().unwrap().elements::<f32>().unwrap(),
            values.iter().map(|value| value * value).collect::<Vec<_>>(),
        );
        assert_eq!(
            output.copy_to_host().unwrap().elements::<f32>().unwrap(),
            expected.copy_to_host().unwrap().elements::<f32>().unwrap(),
        );
    }

    #[test]
    fn test_session_export_staged_function_with_captures_and_donated_inputs() {
        // The donation flags cover the public inputs only, so a donated input leaves the hidden input intact for the
        // next execution.
        let client = cpu_client(1);
        let session = Session::builder().client(client).build().unwrap();
        let mesh = domain_mesh(client, "x", 1);
        let staged = StagedFunction::<ArrayType, ArrayType>::stage(
            |_, captures, input| Ok(captures[0].clone() + input),
            vec![f32_vector(&session, &mesh, &[1.0, 2.0, 3.0, 4.0])],
            ArrayType::new(DataType::F32, Shape::new(vec![Dimension::Static(4)])),
            CompilationOptions::new(mesh.clone()).with_donation_flags(true),
        )
        .unwrap();
        let exported = session.export_staged_function(&staged, &ExportOptions::new()).unwrap();
        assert_eq!(exported.donation_flags(), [true]);
        assert_eq!(exported.hidden_input_count(), 1);

        let exported = ExportedFunction::deserialize(&exported.serialize().unwrap()).unwrap();
        let loaded: ExecutableFunction<ArrayType, ArrayType> =
            session.load_exported_function(&exported, &mesh, &Placeholder, Placeholder).unwrap();
        let output = loaded.execute(&session, f32_vector(&session, &mesh, &[1.0, 1.0, 1.0, 1.0])).unwrap();
        assert_eq!(read_first_shard::<f32>(client, &output), vec![2.0, 3.0, 4.0, 5.0]);
        let output = loaded.execute(&session, f32_vector(&session, &mesh, &[-1.0, -2.0, -3.0, -4.0])).unwrap();
        assert_eq!(read_first_shard::<f32>(client, &output), vec![0.0, 0.0, 0.0, 0.0]);
    }

    #[test]
    fn test_session_export_staged_function_with_captures_for_several_platforms() {
        // The module takes the hidden input before the public input and the platform index after both.
        let (session, mesh, staged) = add_capture_function();
        let exported = session
            .export_staged_function(&staged, &ExportOptions::new().with_platforms(["cuda", "cpu"]))
            .unwrap();
        assert_eq!(exported.hidden_input_count(), 1);
        let exported = ExportedFunction::deserialize(&exported.serialize().unwrap()).unwrap();
        let loaded: ExecutableFunction<ArrayType, ArrayType> =
            session.load_exported_function(&exported, &mesh, &Placeholder, Placeholder).unwrap();
        let output = loaded.execute(&session, f32_vector(&session, &mesh, &[0.5, 0.5, -1.0, 2.0])).unwrap();
        assert_eq!(read_first_shard::<f32>(session.client(), &output), vec![1.5, 2.5, 2.0, 6.0]);
    }

    #[test]
    fn test_session_export_staged_function_with_vjp_order() {
        // The function `x ↦ Σ sin(x) x` is exported together with its VJP, which takes `x` and the cotangent of the
        // output and returns the cotangent of `x`, and which holds its own VJP for an order of 2.
        let client = cpu_client(1);
        let session = Session::builder().client(client).build().unwrap();
        let mesh = domain_mesh(client, "x", 1);
        let vector_type = ArrayType::new(DataType::F32, Shape::new(vec![Dimension::Static(4)]));
        let staged = stage::<ArrayType, ArrayType, _>(
            |input| (input.sin().unwrap() * input).reduce(&[0], ReductionKind::Sum).unwrap(),
            vector_type.clone(),
            CompilationOptions::new(mesh.clone()),
        )
        .unwrap();
        let exported = session.export_staged_function(&staged, &ExportOptions::new().with_vjp_order(2)).unwrap();
        let vjp = exported.vjp().unwrap();
        assert_eq!(vjp.input_types(), [vector_type.clone(), ArrayType::scalar(DataType::F32)]);
        assert_eq!(vjp.output_types(), [vector_type.clone()]);
        assert_eq!(vjp.platforms(), exported.platforms());
        assert_eq!(vjp.vjp().unwrap().input_types().len(), 3);
        assert!(vjp.vjp().unwrap().vjp().is_none());
        assert!(session.export_staged_function(&staged, &ExportOptions::new()).unwrap().vjp().is_none());

        // The VJP survives a serialization round trip, and the loaded VJP computes the gradient of the function for
        // a unit output cotangent.
        let exported = ExportedFunction::deserialize(&exported.serialize().unwrap()).unwrap();
        let vjp = exported.vjp().unwrap();
        assert_eq!(vjp.input_types(), [vector_type, ArrayType::scalar(DataType::F32)]);
        assert!(vjp.vjp().unwrap().vjp().is_none());
        let loaded: ExecutableFunction<Vec<ArrayType>, Vec<ArrayType>> = session
            .load_exported_function(vjp, &mesh, &vjp.flat_input_structure(), vjp.flat_output_structure())
            .unwrap();
        let input = f32_vector(&session, &mesh, &[0.0, 0.5, 1.0, 2.0]);
        let cotangent = Array::from_host_buffer(
            &session,
            ArrayType::scalar(DataType::F32),
            mesh.clone(),
            None,
            1f32.to_ne_bytes().as_slice(),
        )
        .unwrap();
        let expected = session
            .compile_staged_function(staged)
            .unwrap()
            .gradient(&session)
            .unwrap()
            .executable()
            .execute(&session, input.clone())
            .unwrap();
        let outputs = loaded.execute(&session, vec![input, cotangent]).unwrap();
        assert_eq!(read_first_shard::<f32>(client, &outputs[0]), read_first_shard::<f32>(client, &expected));
    }

    #[test]
    fn test_session_export_staged_function_with_vjp_order_and_sharding_overrides() {
        // The VJP of a function with input and output sharding overrides takes its public inputs and its output
        // cotangents with those overrides, and it returns its input cotangents with the input sharding overrides.
        let client = cpu_client(4);
        let mesh = domain_mesh(client, "x", 4);
        let session = Session::builder().client(client).build().unwrap();
        let sharding = Sharding::new(mesh.logical_mesh().clone(), vec![ShardingDimension::sharded(["x"])]).unwrap();
        let input_type = ArrayType::new_static(DataType::F32, [8]);
        let staged = stage::<ArrayType, ArrayType, _>(
            |input| input.clone() * input,
            input_type.clone(),
            CompilationOptions::new(mesh.clone())
                .with_input_shardings(vec![sharding.clone()])
                .with_output_shardings(vec![sharding.clone()]),
        )
        .unwrap();
        let exported = session.export_staged_function(&staged, &ExportOptions::new().with_vjp_order(1)).unwrap();
        let vjp = exported.vjp().unwrap();
        assert_eq!(vjp.input_shardings(), vec![Some(sharding.clone()), Some(sharding.clone())]);
        assert_eq!(vjp.output_shardings(), [sharding.clone()]);

        // The loaded VJP computes the cotangent `2 x` of the input `x` of the square for a unit output cotangent.
        let loaded: ExecutableFunction<Vec<ArrayType>, Vec<ArrayType>> = session
            .load_exported_function(vjp, &mesh, &vjp.flat_input_structure(), vjp.flat_output_structure())
            .unwrap();
        let upload = |values: &[f32]| {
            Array::from_host_buffer(
                &session,
                input_type.clone(),
                mesh.clone(),
                Some(sharding.clone()),
                values_to_bytes(values).as_slice(),
            )
            .unwrap()
        };
        let input = upload(&[0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]);
        let outputs = loaded.execute(&session, vec![input, upload(&[1.0; 8])]).unwrap();
        assert_eq!(outputs[0].sharding(), &sharding);
        assert_eq!(
            outputs[0].copy_to_host().unwrap().elements::<f32>().unwrap(),
            vec![0.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 14.0],
        );
    }

    #[test]
    fn test_session_export_staged_function_rejects_invalid_platforms() {
        // A list of platforms names each platform once, and none of its names is empty.
        let (session, staged) = sine_function();
        assert!(matches!(
            session.export_staged_function(&staged, &ExportOptions::new().with_platforms(["cpu", "cuda", "cpu"])),
            Err(Error::Export(ExportError::InvalidPlatforms { reason }))
                if reason == "platform `cpu` is listed more than once",
        ));
        assert!(matches!(
            session.export_staged_function(&staged, &ExportOptions::new().with_platforms([""])),
            Err(Error::Export(ExportError::InvalidPlatforms { reason })) if reason == "a platform name is empty",
        ));
    }

    #[test]
    fn test_session_export_staged_function_rejects_unsupported_functions() {
        fn read(
            _: Vec<Constant>,
            _: Vec<CompilationTracer<Session>>,
            input: CompilationTracer<Session>,
        ) -> Result<CompilationTracer<Session>, Error> {
            Ok(input.read()?)
        }

        fn broadcast(
            _: Vec<Constant>,
            captures: Vec<CompilationTracer<Session>>,
            input: CompilationTracer<Session>,
        ) -> Result<CompilationTracer<Session>, Error> {
            Ok(input.dynamic_broadcast(&[captures[0].clone()], &[])?.reduce_sum(&[0], None)?)
        }

        let client = cpu_client(4);
        let session = Session::builder().client(client).build().unwrap();
        let mesh = domain_mesh(client, "x", 4);

        // An exported function stores only the captures that are arrays.
        let extent = SessionDimension::new(DimensionValue::constant(3).unwrap(), session.clone());
        let staged = StagedFunction::<ArrayType, ArrayType>::from(
            CoreStagedFunction::<Session, Type, Type>::stage(
                broadcast,
                vec![Value::Dimension(extent)],
                Type::from(ArrayType::scalar(DataType::F32)),
                CompilationOptions::new(mesh.clone()),
            )
            .unwrap(),
        );
        assert_eq!(
            session.export_staged_function(&staged, &ExportOptions::new()).map(|_| ()),
            Err(Error::Export(ExportError::UnsupportedCaptures { count: 1 })),
        );

        // A reference input of the function is external reference state.
        let reference_type = Type::Reference(ReferenceType::new(ArrayType::scalar(DataType::F32)));
        let staged = StagedFunction::<ArrayType, ArrayType>::from(
            CoreStagedFunction::<Session, Type, Type>::stage(
                read,
                Vec::new(),
                reference_type,
                CompilationOptions::new(mesh.clone()),
            )
            .unwrap(),
        );
        assert!(matches!(
            session.export_staged_function(&staged, &ExportOptions::new()),
            Err(Error::Export(ExportError::UnsupportedReferenceState)),
        ));

        // Shardy cannot partition bounded dynamic shapes, which therefore run as one replica on one device only.
        let extent = DimensionVariable::new("extent", DimensionBounds::new(1, Some(8)).unwrap());
        let dynamic_type = ArrayType::new(DataType::F32, Shape::new(vec![Dimension::Dynamic(extent)]))
            .with_sharding(Sharding::replicated(mesh.logical_mesh().clone(), 1))
            .unwrap();
        let staged = stage::<ArrayType, ArrayType, _>(
            |input| input.clone() + input,
            dynamic_type,
            CompilationOptions::new(mesh),
        )
        .unwrap();
        assert!(matches!(
            session.export_staged_function(&staged, &ExportOptions::new()),
            Err(Error::Export(ExportError::UnsupportedDynamicShapes { device_count: 4 })),
        ));
    }

    #[test]
    fn test_session_load_exported_function() {
        // A loaded function computes what the compiled staged function computes, after a serialization round trip,
        // with the structures of the staged function and with the flat ones.
        let (session, staged) = sine_function();
        let client = session.client();
        let mesh = domain_mesh(client, "x", 1);
        let exported = session.export_staged_function(&staged, &ExportOptions::new()).unwrap();
        let exported = ExportedFunction::deserialize(&exported.serialize().unwrap()).unwrap();
        let loaded: ExecutableFunction<ArrayType, ArrayType> =
            session.load_exported_function(&exported, &mesh, &Placeholder, Placeholder).unwrap();
        let flat: ExecutableFunction<Vec<ArrayType>, Vec<ArrayType>> = session
            .load_exported_function(
                &exported,
                &mesh,
                &exported.flat_input_structure(),
                exported.flat_output_structure(),
            )
            .unwrap();
        let compiled = session.compile_staged_function(staged).unwrap();
        let input = f32_vector(&session, &mesh, &[0.0, 0.5, 1.0, 2.0]);
        let expected = compiled.executable().execute(&session, input.clone()).unwrap();
        let output = loaded.execute(&session, input.clone()).unwrap();
        assert_eq!(output.r#type(), expected.r#type());
        assert_eq!(read_first_shard::<f32>(client, &output), read_first_shard::<f32>(client, &expected));
        assert_eq!(loaded.mesh(), &mesh);
        let outputs = flat.execute(&session, vec![input]).unwrap();
        assert_eq!(outputs.len(), 1);
        assert_eq!(read_first_shard::<f32>(client, &outputs[0]), read_first_shard::<f32>(client, &expected));
    }

    #[test]
    fn test_session_load_exported_function_on_the_execution_platform() {
        // The module is exported for the CPU and for CUDA, and the session of the platform that the tests execute on
        // loads it and selects its own body. The loaded function agrees with the function that the same session
        // compiles directly, on whichever platform that is.
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let vector_type = ArrayType::new(DataType::F32, Shape::new(vec![Dimension::Static(4)]));
        let staged = stage::<(ArrayType, ArrayType), ArrayType, _>(
            |(left, right)| left.max(&right).unwrap(),
            (vector_type.clone(), vector_type),
            CompilationOptions::new(mesh.clone()),
        )
        .unwrap();
        let exported = session
            .export_staged_function(&staged, &ExportOptions::new().with_platforms(["cpu", "cuda"]))
            .unwrap();
        assert_eq!(exported.platforms(), ["cpu".to_string(), "cuda".to_string()]);

        let exported = ExportedFunction::deserialize(&exported.serialize().unwrap()).unwrap();
        let loaded: ExecutableFunction<Vec<ArrayType>, Vec<ArrayType>> = session
            .load_exported_function(
                &exported,
                &mesh,
                &exported.flat_input_structure(),
                exported.flat_output_structure(),
            )
            .unwrap();
        let compiled = session.compile_staged_function(staged).unwrap();
        let left = f32_vector(&session, &mesh, &[1.0, 5.0, -3.0, 0.0]);
        let right = f32_vector(&session, &mesh, &[2.0, 4.0, -4.0, 0.5]);
        let expected = compiled.executable().execute(&session, (left.clone(), right.clone())).unwrap();
        let outputs = loaded.execute(&session, vec![left, right]).unwrap();
        assert_eq!(outputs.len(), 1);
        assert_eq!(outputs[0].r#type(), expected.r#type());
        assert_eq!(read_first_shard::<f32>(client, &outputs[0]), vec![2.0, 5.0, -3.0, 0.5]);
        assert_eq!(read_first_shard::<f32>(client, &outputs[0]), read_first_shard::<f32>(client, &expected));
    }

    #[test]
    fn test_session_load_exported_function_with_structured_signatures() {
        #[derive(Parameterized, Clone, Debug, PartialEq, Eq, Hash)]
        #[ryft(crate = "ryft_core")]
        struct Layer<P: Parameter> {
            weights: P,
            bias: P,
            scale: usize,
        }

        #[allow(dead_code)]
        #[derive(Parameterized, Clone, Debug, PartialEq, Eq, Hash)]
        #[ryft(crate = "ryft_core")]
        enum Activation<P: Parameter> {
            Linear(P),
            Clipped { value: P, bound: P },
        }

        let client = cpu_client(1);
        let session = Session::builder().client(client).build().unwrap();
        let mesh = domain_mesh(client, "x", 1);
        let vector_type = ArrayType::new(DataType::F32, Shape::new(vec![Dimension::Static(4)]));
        let input_types = Layer { weights: vector_type.clone(), bias: vector_type, scale: 2 };
        let staged = stage::<Layer<ArrayType>, (Activation<ArrayType>, Vec<ArrayType>), _>(
            |layer| {
                let sum = layer.weights.clone() + layer.bias.clone();
                (Activation::Clipped { value: sum.clone(), bound: layer.bias }, vec![layer.weights, sum])
            },
            input_types.clone(),
            CompilationOptions::new(mesh.clone()),
        )
        .unwrap();
        let exported = session.export_staged_function(&staged, &ExportOptions::new()).unwrap();
        let exported = ExportedFunction::deserialize(&exported.serialize().unwrap()).unwrap();

        // A derived struct with a field that is not a parameter, a derived enum, and a tuple with a `Vec` round-trip
        // through the record and structure the inputs and outputs of the loaded function.
        let output_structure = (Activation::Clipped { value: Placeholder, bound: Placeholder }, vec![Placeholder; 2]);
        let loaded: ExecutableFunction<Layer<ArrayType>, (Activation<ArrayType>, Vec<ArrayType>)> = session
            .load_exported_function(&exported, &mesh, &input_types.parameter_structure(), output_structure)
            .unwrap();
        let weights = f32_vector(&session, &mesh, &[1.0, 2.0, 3.0, 4.0]);
        let bias = f32_vector(&session, &mesh, &[0.5, 0.5, 0.5, 0.5]);
        let inputs = Layer { weights: weights.clone(), bias: bias.clone(), scale: 2 };
        let (activation, vector) = loaded.execute(&session, inputs).unwrap();
        let Activation::Clipped { value, bound } = activation else {
            panic!("unexpected activation `{activation:?}`");
        };
        assert_eq!(read_first_shard::<f32>(client, &value), vec![1.5, 2.5, 3.5, 4.5]);
        assert_eq!(read_first_shard::<f32>(client, &bound), vec![0.5, 0.5, 0.5, 0.5]);
        assert_eq!(vector.len(), 2);
        assert_eq!(read_first_shard::<f32>(client, &vector[0]), vec![1.0, 2.0, 3.0, 4.0]);
        assert_eq!(read_first_shard::<f32>(client, &vector[1]), vec![1.5, 2.5, 3.5, 4.5]);

        // The flat view of the structured export is accepted as well, with the leaves in flat order.
        let flat: ExecutableFunction<Vec<ArrayType>, Vec<ArrayType>> = session
            .load_exported_function(
                &exported,
                &mesh,
                &exported.flat_input_structure(),
                exported.flat_output_structure(),
            )
            .unwrap();
        let outputs = flat.execute(&session, vec![weights, bias]).unwrap();
        assert_eq!(
            outputs.iter().map(|output| read_first_shard::<f32>(client, output)).collect::<Vec<_>>(),
            vec![
                vec![1.5, 2.5, 3.5, 4.5],
                vec![0.5, 0.5, 0.5, 0.5],
                vec![1.0, 2.0, 3.0, 4.0],
                vec![1.5, 2.5, 3.5, 4.5],
            ],
        );
    }

    #[test]
    fn test_session_load_exported_function_with_ordered_effects_on_several_devices() {
        // Ordered effects that are not per device run on the first of the devices that the compiled function is
        // partitioned across, and a loaded function runs them there too, because loading compiles the same module.
        let client = cpu_client(4);
        ensure_print_handler_is_registered(client).unwrap();
        let mesh = domain_mesh(client, "x", 4);
        let (session, prints) = session_with_print_capture(client).unwrap();
        let input_type = ArrayType::new(DataType::F32, Shape::new(vec![Dimension::Static(8)]));
        let staged = stage::<ArrayType, ArrayType, _>(
            |input| input.print("input").unwrap(),
            input_type,
            CompilationOptions::new(mesh.clone()),
        )
        .unwrap();
        let exported = session.export_staged_function(&staged, &ExportOptions::new()).unwrap();
        let exported = ExportedFunction::deserialize(&exported.serialize().unwrap()).unwrap();
        let compiled = session.compile_staged_function(staged).unwrap();
        let loaded: ExecutableFunction<ArrayType, ArrayType> =
            session.load_exported_function(&exported, &mesh, &Placeholder, Placeholder).unwrap();
        let input = f32_vector(&session, &mesh, &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]);
        let outputs =
            [compiled.executable().execute(&session, input.clone()).unwrap(), loaded.execute(&session, input).unwrap()];
        session.synchronize().unwrap();
        let lines = prints.take_lines();
        assert_eq!(lines, vec!["input: [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]".to_string(); 2]);
        for output in outputs {
            assert_eq!(
                output.copy_to_host().unwrap().elements::<f32>().unwrap(),
                [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
            );
        }
    }

    #[test]
    fn test_session_load_exported_function_rejects_mismatched_structures() {
        #[derive(Parameterized, Clone, Debug, PartialEq, Eq, Hash)]
        #[ryft(crate = "ryft_core")]
        enum Choice<P: Parameter> {
            First(P),
            Second(P),
        }

        let client = cpu_client(1);
        let session = Session::builder().client(client).build().unwrap();
        let mesh = domain_mesh(client, "x", 1);
        let vector_type = ArrayType::new(DataType::F32, Shape::new(vec![Dimension::Static(4)]));
        let staged = stage::<(Vec<ArrayType>, Vec<ArrayType>), Choice<ArrayType>, _>(
            |(left, right)| Choice::First(left[0].clone() + left[1].clone() + right[0].clone()),
            (vec![vector_type.clone(); 2], vec![vector_type]),
            CompilationOptions::new(mesh.clone()),
        )
        .unwrap();
        let exported = session.export_staged_function(&staged, &ExportOptions::new()).unwrap();
        let load = |input_structure: (Vec<Placeholder>, Vec<Placeholder>), output_structure: Choice<Placeholder>| {
            session
                .load_exported_function::<(Vec<ArrayType>, Vec<ArrayType>), Choice<ArrayType>>(
                    &exported,
                    &mesh,
                    &input_structure,
                    output_structure,
                )
                .map(|_| ())
        };
        assert_eq!(load((vec![Placeholder; 2], vec![Placeholder]), Choice::First(Placeholder)), Ok(()));

        // Vectors of other lengths with as many leaves in total have other leaf paths.
        assert_eq!(
            load((vec![Placeholder], vec![Placeholder; 2]), Choice::First(Placeholder)),
            Err(Error::Export(ExportError::StructureMismatch {
                side: BoundarySide::Input,
                reason: "leaf 1 has the path `$.1[0]`, but the exported leaf has the path `$.0[1]`".to_string(),
            })),
        );

        // So does another variant of an enum.
        assert_eq!(
            load((vec![Placeholder; 2], vec![Placeholder]), Choice::Second(Placeholder)),
            Err(Error::Export(ExportError::StructureMismatch {
                side: BoundarySide::Output,
                reason: "leaf 0 has the path `$.Second.0`, but the exported leaf has the path `$.First.0`".to_string(),
            })),
        );

        // A flat structure must have one leaf per public input.
        assert_eq!(
            session
                .load_exported_function::<Vec<ArrayType>, Choice<ArrayType>>(
                    &exported,
                    &mesh,
                    &vec![Placeholder; 2],
                    Choice::First(Placeholder),
                )
                .map(|_| ()),
            Err(Error::Export(ExportError::StructureMismatch {
                side: BoundarySide::Input,
                reason: "it has 2 leaves, but the exported structure has 3".to_string(),
            })),
        );
    }

    #[test]
    fn test_session_load_exported_function_rejects_incompatible_targets() {
        let client = cpu_client(4);
        let session = Session::builder().client(client).build().unwrap();
        let mesh = domain_mesh(client, "x", 4);
        let vector_type = ArrayType::new(DataType::F32, Shape::new(vec![Dimension::Static(8)]));
        let staged = stage::<ArrayType, ArrayType, _>(
            |input| input.clone() + input,
            vector_type,
            CompilationOptions::new(mesh.clone()),
        )
        .unwrap();
        let exported = session.export_staged_function(&staged, &ExportOptions::new()).unwrap();
        let devices = client
            .addressable_devices()
            .unwrap()
            .iter()
            .map(|device| Device::from_pjrt(device).unwrap())
            .collect::<Vec<_>>();

        // The mesh that loads the function has the device count and the logical mesh of the exported function.
        let two_devices = DeviceMesh::new(
            LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Auto).unwrap()]).unwrap(),
            devices[..2].to_vec(),
        )
        .unwrap();
        assert!(matches!(
            session.load_exported_function::<ArrayType, ArrayType>(&exported, &two_devices, &Placeholder, Placeholder),
            Err(Error::Export(ExportError::DeviceCountMismatch { expected: 4, actual: 2 })),
        ));
        let other_axis = DeviceMesh::new(
            LogicalMesh::new(vec![MeshAxis::new("y", 4, MeshAxisType::Auto).unwrap()]).unwrap(),
            devices.clone(),
        )
        .unwrap();
        assert!(matches!(
            session.load_exported_function::<ArrayType, ArrayType>(&exported, &other_axis, &Placeholder, Placeholder),
            Err(Error::Export(ExportError::MeshMismatch { expected, actual }))
                if &expected == mesh.logical_mesh() && &actual == other_axis.logical_mesh(),
        ));

        // The platform of the loading session is among the exported platforms.
        let exported = session.export_staged_function(&staged, &ExportOptions::new().with_platforms(["cuda"])).unwrap();
        assert_eq!(
            session
                .load_exported_function::<ArrayType, ArrayType>(&exported, &mesh, &Placeholder, Placeholder)
                .map(|_| ()),
            Err(Error::Export(ExportError::UnsupportedPlatform {
                platform: "cpu".to_string(),
                exported_platforms: vec!["cuda".to_string()],
            })),
        );
    }

    #[test]
    fn test_structure_paths_new() {
        #[allow(dead_code)]
        #[derive(Parameterized, Clone, Debug, PartialEq, Eq, Hash)]
        #[ryft(crate = "ryft_core")]
        enum Choice<P: Parameter> {
            First(P),
            Second(P),
        }

        #[derive(Parameterized, Clone, Debug, PartialEq, Eq, Hash)]
        #[ryft(crate = "ryft_core")]
        struct Layer<P: Parameter> {
            weights: BTreeMap<String, Vec<Choice<P>>>,
        }

        // Every node of this structure is an ancestor of its only leaf, so its node paths are the prefixes of the
        // path of that leaf, which has a segment of each kind.
        let weights = BTreeMap::from([("a".to_string(), vec![Choice::Second(Placeholder)])]);
        let paths = StructurePaths::new(&Layer { weights });
        let leaf_path = vec![
            StructurePathSegment::Field("weights".to_string()),
            StructurePathSegment::Key("\"a\"".to_string()),
            StructurePathSegment::Index(0),
            StructurePathSegment::Variant("Second".to_string()),
            StructurePathSegment::TupleIndex(0),
        ];
        assert_eq!(paths.node_paths, (0..=5).map(|length| leaf_path[..length].to_vec()).collect::<Vec<_>>());
        assert_eq!(paths.leaf_paths, vec![leaf_path]);

        // The record of an exported function stores each segment as a tagged value.
        assert_eq!(
            serde_json::to_value(&paths.leaf_paths).unwrap(),
            json!([[
                { "kind": "field", "value": "weights" },
                { "kind": "key", "value": "\"a\"" },
                { "kind": "index", "value": 0 },
                { "kind": "variant", "value": "Second" },
                { "kind": "tuple_index", "value": 0 },
            ]]),
        );
        assert_eq!(serde_json::from_value::<StructurePaths>(serde_json::to_value(&paths).unwrap()).unwrap(), paths);
    }

    #[test]
    fn test_structure_paths_validate() {
        let paths = StructurePaths::new(&(vec![Placeholder; 2], Vec::<Placeholder>::new()));
        assert_eq!(paths.validate(BoundarySide::Input, 2), Ok(()));

        // The paths have one leaf for each input or output, they start with the root path, and each of their leaves
        // is one of their nodes.
        assert_eq!(
            paths.validate(BoundarySide::Input, 3),
            Err(Error::Export(ExportError::MalformedArtifact {
                reason: "the input structure paths do not describe the 3 input(s)".to_string(),
            })),
        );
        let malformed = Err(Error::Export(ExportError::MalformedArtifact {
            reason: "the output structure paths do not describe the 2 output(s)".to_string(),
        }));
        let without_root =
            StructurePaths { node_paths: paths.node_paths[1..].to_vec(), leaf_paths: paths.leaf_paths.clone() };
        assert_eq!(without_root.validate(BoundarySide::Output, 2), malformed);
        let without_leaf_nodes =
            StructurePaths { node_paths: paths.node_paths[..2].to_vec(), leaf_paths: paths.leaf_paths };
        assert_eq!(without_leaf_nodes.validate(BoundarySide::Output, 2), malformed);
    }

    #[test]
    fn test_structure_paths_validate_structure() {
        fn reason<S: Parameterized<Placeholder>>(paths: &StructurePaths, structure: &S) -> String {
            match paths.validate_structure(BoundarySide::Output, structure) {
                Err(Error::Export(ExportError::StructureMismatch { side: BoundarySide::Output, reason })) => reason,
                result => panic!("unexpected validation result `{result:?}`"),
            }
        }

        // A structure is accepted when it has the recorded paths, or when it is the flat view of their leaves.
        let paths = StructurePaths::new(&(vec![Placeholder; 2], vec![Placeholder]));
        assert_eq!(paths.validate_structure(BoundarySide::Input, &(vec![Placeholder; 2], vec![Placeholder])), Ok(()));
        assert_eq!(paths.validate_structure(BoundarySide::Input, &vec![Placeholder; 3]), Ok(()));

        // The leaves are compared first, by their number and then by their paths.
        assert_eq!(reason(&paths, &vec![Placeholder; 2]), "it has 2 leaves, but the exported structure has 3");
        assert_eq!(
            reason(&paths, &(vec![Placeholder], vec![Placeholder; 2])),
            "leaf 1 has the path `$.1[0]`, but the exported leaf has the path `$.0[1]`",
        );

        // Structures with the same leaves differ in their containers without leaves.
        let paths = StructurePaths::new(&vec![vec![vec![Placeholder]], vec![Vec::new()]]);
        assert_eq!(
            reason(&paths, &vec![vec![vec![Placeholder], Vec::new()], Vec::new()]),
            "node 4 has the path `$[0][1]`, but the exported node has the path `$[1]`",
        );
        assert_eq!(
            reason(&paths, &vec![vec![vec![Placeholder]], vec![Vec::new()], Vec::new()]),
            "it has the node `$[2]`, which the exported structure lacks",
        );
        assert_eq!(
            reason(&paths, &vec![vec![vec![Placeholder]], Vec::new()]),
            "it lacks the node `$[1][0]` of the exported structure",
        );
    }
}
