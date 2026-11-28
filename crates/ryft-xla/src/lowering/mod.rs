//! Lowering of staged XLA programs to StableHLO/Shardy MLIR modules.
//!
//! # Exporting Programs
//!
//! [`ProgramLoweringExtension`] lowers a staged program over any [`ProgramLoweringOperation`].
//! [`ProgramLoweringExtension::to_rendered_mlir`] renders the module according to its [`ProgramLoweringOptions`]. The
//! default options read the entry signature from the global input and output types of the program, pass the arrays that
//! the program imports as hidden inputs that precede its public inputs, and prune the program first. Other options
//! replace those types, attach `sdy.sharding` attributes to the arguments and results of the entry function, or lower
//! the program as it is. [`ProgramLoweringExtension::to_mlir`] returns the [`MlirProgram`], which pairs the module with
//! what executing it requires. Programs must have their references and mutable state discharged before lowering.
//! Failures that only lowering can detect are reported as [`LoweringError`]s wrapped in [`Error::Lowering`].
//!
//! # Lowering Custom Operations
//!
//! Each operation lowers itself through [`LowerableOperation::lower`], which receives a [`LoweringContext`] that
//! exposes the block receiving the emitted operations, the MLIR context and location, the regions of the instruction,
//! and the ordered effect token chains of the enclosing lowering scope. Operation families dispatch to the payloads of
//! their variants through the [`lower_operation_variants`](crate::lower_operation_variants) macro, so downstream crates
//! extend lowering by implementing [`LowerableOperation`] for their own operations and families. An operation whose
//! types are a member of the types of its family (e.g., an operation over array types in a family over [`Type`])
//! implements [`MemberLowerableOperation`] instead, which lowers it with the types of the family. The remaining
//! public functions of this module lower types, constants, and dynamic dimensions, for use in such implementations.
//!
//! # Private Functions
//!
//! A module holds the private functions that its lowering refers to, in the order in which they were requested. The
//! lowering of an operation requests one with [`LoweringContext::require_function`], under any key that can key a hash
//! map, and every request with an equal key shares one function (e.g., the decomposition of a `stablehlo.composite`).
//! A `call` whose callee occurs more than once lowers to a `func.call` of such a function as well, including a callee
//! with constants. The arrays that a shared callee imports are inputs of its function, so callees that differ only in
//! the arrays that they import share one function.
//!
//! # Options
//!
//! [`RaggedDotLoweringStrategy`] selects how a compilation lowers ragged dots.
//! [`ProgramLoweringOptions::with_lowering_rule`] replaces the lowering of the instructions of one operation with a
//! [`LoweringRule`], which sees each instruction through a [`LoweringRuleContext`] and therefore applies to every
//! operation family of the module. [`ProgramLoweringOptions::with_target_platforms`] lowers one module for several
//! platforms. Its entry function takes a platform index as its last input and calls the body of the platform that the
//! index selects, and [platforms](MlirProgram::platforms) on which the program lowers alike share one body.

use ryft_core::{DataType, LogicalMesh, ProgramError, Sharding, ShardingDimension};

use crate::{Error, Type};

pub mod contexts;
pub mod effects;
pub mod operations;
pub mod programs;
pub mod rules;
pub mod sharding;
pub mod types;
pub mod values;

pub use contexts::{LoweringContext, LoweringRuleContext, NamedCompositionKey};
pub use operations::{
    LowerableOperation, MemberLowerableOperation, ProgramLoweringOperation, lower_projected_operation,
};
pub use programs::{
    EntryShardingOverride, MlirProgram, MlirProgramBoundaryMapping, MlirProgramBoundaryMappingInputDimension,
    MlirProgramBoundaryMappingOutputDimension, ProgramLoweringExtension, ProgramLoweringOptions,
};
pub use rules::LoweringRule;
pub use sharding::{
    LogicalMeshExtension, OpenDimensions, SHARDY_MESH_SYMBOL_NAME, ShardingExtension, UnreducedKindExtension,
};
pub use types::{
    ArrayTypeLoweringExtension, DataTypeLoweringExtension, MemoryLoweringExtension, PhysicalStoragePadding,
    TypeLoweringExtension, dimension_extent_to_i32, dimension_extent_to_i64,
};
pub use values::{
    DimensionExtension, ValueRefExtension, lower_i64_vector, lower_index_constant, lower_u64_scalar_constant,
};

/// Represents errors produced while validating a program for XLA lowering, constructing its StableHLO
/// representation, or verifying the result.
///
/// Public lowering entry points return these errors through [`Error::Lowering`]. Core program and native MLIR errors
/// retain their original types in [`Error::Core`] and [`Error::Mlir`], respectively.
#[derive(Clone, Debug, PartialEq, Eq, Hash, thiserror::Error)]
pub enum LoweringError {
    #[error("unresolved reference construct `{construct}` must be discharged before XLA lowering")]
    UnresolvedReference { construct: String },

    #[error("unresolved state in `{construct}` must be discharged before XLA lowering")]
    UnresolvedState { construct: String },

    #[error("invalid function name `{function_name}`")]
    InvalidFunctionName { function_name: String },

    #[error("invalid XLA reference-state ABI: {message}")]
    InvalidReferenceStateAbi { message: String },

    #[error("missing captured constant #{index}")]
    MissingCapturedConstant { index: usize },

    #[error("session constant `{constant}` is not bound in this lowering scope")]
    UnboundSessionConstant { constant: String },

    #[error("mesh `{actual}` does not have the topology of the module mesh `{expected}`")]
    MeshTopologyMismatch { expected: LogicalMesh, actual: LogicalMesh },

    #[error("cannot lower `{operation}`: {reason}")]
    UnsupportedOperation { operation: String, reason: String },

    #[error("cannot lower data type `{data_type}` for {context}")]
    UnsupportedDataType { data_type: DataType, context: String },

    #[error("lowered MLIR module failed verification: {diagnostic}")]
    ModuleVerificationFailed { diagnostic: String },
}

/// XLA representation used when lowering ragged dots. Set it for a compilation with
/// [`Options::with_ragged_dot_lowering_strategy`](crate::Options::with_ragged_dot_lowering_strategy)
/// or for a direct lowering with [`ProgramLoweringOptions::with_ragged_dot_lowering_strategy`].
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum RaggedDotLoweringStrategy {
    /// Expand ragged dots into masking plus ordinary dense generalized dots. This is the default used by
    /// [`Options::new`](crate::Options::new).
    #[default]
    Decomposition,

    /// Emit dedicated CHLO `ragged_dot` instructions.
    Instruction,
}

// TODO(eaplatanios): Review from here onwards.

/// Returns the error with which `Operation::validate_data_derived_dimension_support` rejects the operation named
/// `operation_name`, which cannot consume a dimension that is derived from runtime data because of `reason`.
pub(crate) fn unsupported_data_derived_dimensions(operation_name: &str, reason: &str) -> Error {
    ProgramError::UnsupportedOperation {
        message: format!(
            "operation `{operation_name}` cannot consume data-derived dimensions during XLA lowering because {reason}",
        ),
    }
    .into()
}

/// Rejects array `output_types` of the operation named `operation_name` that shard a local dimension over one of the
/// `bound_manual_axes` of the enclosing manual regions. Manual dimension ownership belongs to region boundaries. Local
/// operations may change manual variation through collectives, but must not manufacture a global placement, which
/// lowered sharding constraints would otherwise silently strip (refer to
/// `ShardingExtension::lower_constraint`).
/// First-class dimensions and references carry no placement of their own.
pub(crate) fn validate_local_output_placement(
    operation_name: &str,
    output_types: &[Type],
    bound_manual_axes: &[String],
) -> Result<(), Error> {
    let assigns_bound_manual_axis = output_types.iter().any(|output_type| {
        let sharding = match output_type {
            Type::Array(output_type) => output_type.sharding(),
            Type::Dimension(_) | Type::Reference(_) => None,
        };
        sharding.into_iter().flat_map(Sharding::dimensions).any(|dimension| match dimension {
            ShardingDimension::Sharded(axes) => axes.iter().any(|axis| bound_manual_axes.contains(axis)),
            ShardingDimension::Replicated | ShardingDimension::Unconstrained => false,
        })
    });
    if assigns_bound_manual_axis {
        return Err(ProgramError::UnsupportedOperation {
            message: format!("`{operation_name}` cannot assign bound manual mesh axes to local output dimensions"),
        }
        .into());
    }
    Ok(())
}

#[cfg(test)]
pub(crate) mod tests {
    use std::cell::RefCell;
    use std::sync::Arc;

    use pretty_assertions::assert_eq;

    use ryft_core::{
        ArrayOperation, ArrayOperations, ArrayType, AtomId, CallOperation, CastOperation, DataType, Device, DeviceMesh,
        Dimension, DimensionBounds, DimensionVariable, DomainTracingContext, Error as CoreError, FlatProgram,
        LinearCallOperation, LogicalMesh, MeshAxis, MeshAxisType, MulOperation, NegOperation, Parameterized,
        ParameterizedFamily, Placeholder, Program, ProgramBuilder as CoreProgramBuilder, ProgramError,
        ProjectedContext, ReduceOperation, ReductionKind, Reshape, ScanOptions, Shape, ShardMap, ShardMapBoundary,
        ShardMapOperation, ShardMapOptions, Sharding, ShardingDimension, Typed, TypedProgram, UnreducedKind,
        ValueProjection, scan,
    };
    use ryft_pjrt::protos::{OptionOverride, OptionValue, ShapeChecks};
    use ryft_pjrt::{BufferType, ExecutionDeviceInputs, ExecutionInput, Program as PjrtProgram};

    use crate::operations::assertions::ensure_assertion_handler_registered;
    use crate::tests::{cpu_client, replicated_array, test_compilation_options, values_from_bytes, values_to_bytes};
    use crate::{
        ArrayConstant, ArrayTracer, CompileTracer, CompiledFunction, Constant, Error, FromPjrt, Operation, Options,
        ProgramLoweringExtension, Session, Type, compile, trace_with_context,
    };

    use super::*;

    /// Builds homogeneous array fixtures that [`unproject_plain_program`] lifts into the XLA program representation.
    pub(crate) type ProgramBuilder = CoreProgramBuilder<ArrayConstant, ArrayOperation<ArrayConstant>>;

    /// Homogeneous array program built by [`ProgramBuilder`].
    pub(crate) type PlainProgram =
        Program<ArrayConstant, ArrayOperation<ArrayConstant>, Vec<ArrayConstant>, Vec<ArrayConstant>>;

    /// Logical mesh with one manual axis named `axis_name` of size `axis_size`.
    pub(crate) fn test_manual_mesh(axis_name: &str, axis_size: usize) -> LogicalMesh {
        LogicalMesh::new(vec![MeshAxis::new(axis_name, axis_size, MeshAxisType::Manual).unwrap()]).unwrap()
    }

    /// Static `f32` vector type of `length` elements.
    pub(crate) fn test_vector_type(length: usize) -> ArrayType {
        ArrayType::new(DataType::F32, Shape::new(vec![Dimension::Static(length)]))
    }

    /// Static `f32` matrix type with `rows` rows and `columns` columns.
    pub(crate) fn test_matrix_type(rows: usize, columns: usize) -> ArrayType {
        ArrayType::new(DataType::F32, Shape::new(vec![Dimension::Static(rows), Dimension::Static(columns)]))
    }

    /// Global array type of `data_type` with the static `global_shape`, placed by `sharding`.
    pub(crate) fn static_sharded_array_type(
        data_type: DataType,
        global_shape: &[usize],
        sharding: Sharding,
    ) -> ArrayType {
        ArrayType::new(data_type, Shape::new(global_shape.iter().copied().map(Dimension::Static).collect()))
            .with_sharding(sharding)
            .unwrap()
    }

    /// Sharding over `mesh` with the provided dimension shardings and unreduced axes.
    pub(crate) fn test_sharding(
        mesh: &LogicalMesh,
        dimensions: Vec<ShardingDimension>,
        unreduced_axes: Vec<String>,
    ) -> Sharding {
        Sharding::new(mesh.clone(), dimensions).unwrap().with_unreduced_axes(unreduced_axes).unwrap()
    }

    /// Traces `function` as the body of one top-level `shard_map` (refer to [`ShardMap`]) over global inputs of
    /// `global_input_types` placed by `input_shardings` without their auto axes (i.e., as the boundary places them), and
    /// lowers the traced program to a module whose `main` function signature carries the shardings of its global input and
    /// output types, which are the boundary shardings.
    pub(crate) fn shard_map_module<F, Input, Output>(
        function: F,
        global_input_types: Input,
        mesh: LogicalMesh,
        input_shardings: Input::To<Sharding>,
        output_shardings: Output::To<Sharding>,
        options: ShardMapOptions,
    ) -> Result<String, Error>
    where
        Input: Parameterized<ArrayType>,
        Input::Family: ParameterizedFamily<Constant>
            + ParameterizedFamily<Type>
            + ParameterizedFamily<ArrayTracer>
            + ParameterizedFamily<Sharding>,
        Output: Parameterized<ArrayType>,
        Output::Family: ParameterizedFamily<Constant>
            + ParameterizedFamily<Type>
            + ParameterizedFamily<ArrayTracer>
            + ParameterizedFamily<Sharding>,
        F: FnOnce(
            &ProjectedContext<DomainTracingContext<Session>, ArrayType>,
            Input::To<ArrayTracer>,
        ) -> Result<Output::To<ArrayTracer>, ProgramError>,
    {
        let input_structure = global_input_types.parameter_structure();
        let output_structure = output_shardings.parameter_structure();
        let input_shardings = input_shardings.into_parameters().collect::<Vec<_>>();
        let output_shardings = output_shardings.into_parameters().collect::<Vec<_>>();
        let global_input_types = Input::from_parameters(
            input_structure.clone(),
            global_input_types
                .into_parameters()
                .zip(&input_shardings)
                .map(|(r#type, sharding)| r#type.with_sharding(sharding.without_auto_axes()))
                .collect::<Result<Vec<_>, _>>()?,
        )?;
        let traced = trace_with_context::<_, Input, Output::To<ArrayTracer>>(
            |context, inputs| {
                let outputs = context.shard_map(
                    |body_context, local_inputs: Vec<ArrayTracer>| {
                        let local_inputs = Input::To::<ArrayTracer>::from_parameters(input_structure, local_inputs)?;
                        Ok(function(body_context, local_inputs)?.into_parameters().collect::<Vec<_>>())
                    },
                    inputs.into_parameters().collect::<Vec<_>>(),
                    mesh,
                    input_shardings,
                    output_shardings,
                    options,
                )?;
                Ok(Output::To::<ArrayTracer>::from_parameters(output_structure, outputs)?)
            },
            global_input_types,
        )?;
        traced.to_rendered_mlir("main", &ProgramLoweringOptions::new())
    }

    /// Dynamic dimension of a fresh non-negative variable named `name`, bounded above by `exclusive_upper_bound` when it
    /// is provided and unbounded otherwise.
    pub(crate) fn dynamic_dimension(name: &str, exclusive_upper_bound: Option<usize>) -> Dimension {
        DimensionVariable::new(name, DimensionBounds::non_negative(exclusive_upper_bound).unwrap()).into()
    }

    /// One buffer of the mixed-type executable ABI used by the reshape execution tests. It is either `f64` or `i32`
    /// array storage, with its physical dimensions on input and the row-major elements inside its logical dimensions on
    /// output, or one `i64` dimension, which on output also carries the hidden runtime extents that follow the logical
    /// outputs.
    #[derive(Clone, Debug, PartialEq)]
    pub(crate) enum MixedValue {
        /// `f64` storage of one array together with its dimensions.
        Array(Vec<f64>, Vec<u64>),

        /// `i32` storage of one array together with its dimensions (e.g., explicit group sizes or transfer lengths).
        Integers(Vec<i32>, Vec<u64>),

        /// One `i64` first-class dimension or hidden runtime extent.
        Dimension(i64),
    }

    /// Compiles one array IR program for the mixed executable ABI and executes it once on `client`. Each logical input
    /// receives the matching entry of `inputs` (i.e., array storage sized to the allocation bound, or one dimension), and
    /// every bounded dynamic input axis then receives its runtime extent from `extents` in boundary order.
    pub(crate) fn execute_mixed_program(
        client: &'static ryft_pjrt::Client<'static>,
        program: &FlatProgram<Session>,
        inputs: &[MixedValue],
        extents: &[i32],
    ) -> Result<Vec<MixedValue>, Error> {
        // First-class dimensions cross the executable boundary as `i64` scalars.
        let boundary_type = |r#type: &Type| match r#type {
            Type::Array(r#type) => r#type.clone(),
            Type::Dimension(_) => ArrayType::scalar(DataType::I64),
            Type::Reference(_) => panic!("reshape execution fixtures have no reference values"),
        };
        let input_types = program.input_types().iter().map(boundary_type).collect::<Vec<_>>();
        let output_types = program.output_types().iter().map(boundary_type).collect::<Vec<_>>();
        let module = program
            .to_rendered_mlir(
                "main",
                &ProgramLoweringOptions::new()
                    .without_pruning()
                    .with_input_types(&input_types)
                    .with_output_types(&output_types)
                    .without_boundary_shardings(),
            )
            .unwrap();
        // Lowering may synthesize runtime checks (e.g., entry guards of mixed region entries), so register their handler.
        ensure_assertion_handler_registered(client)?;
        let mut options = test_compilation_options(client, None);
        if client.platform_name()?.eq_ignore_ascii_case("cuda") {
            // CUDA's DynamicPadder can reject mismatched inputs before the Ryft assertions these fixtures exercise.
            options.environment_option_overrides.insert(
                "xla_gpu_shape_checks".to_string(),
                OptionOverride { value: Some(OptionValue::IntField(ShapeChecks::Ignore as i64)) },
            );
        }
        let executable = client.compile(&PjrtProgram::Mlir { bytecode: module.into_bytes() }, &options)?;
        let device = executable.addressable_devices()?.remove(0);
        let mut buffers = Vec::with_capacity(inputs.len() + extents.len());
        for input in inputs {
            buffers.push(match input {
                MixedValue::Array(values, dimensions) => client.buffer(
                    values_to_bytes(values).as_slice(),
                    BufferType::F64,
                    dimensions.as_slice(),
                    None,
                    device.clone(),
                    None,
                )?,
                MixedValue::Integers(values, dimensions) => client.buffer(
                    values_to_bytes(values).as_slice(),
                    BufferType::I32,
                    dimensions.as_slice(),
                    None,
                    device.clone(),
                    None,
                )?,
                MixedValue::Dimension(value) => client.buffer(
                    values_to_bytes(&[*value]).as_slice(),
                    BufferType::I64,
                    [],
                    None,
                    device.clone(),
                    None,
                )?,
            });
        }
        for extent in extents {
            buffers.push(client.buffer(
                values_to_bytes(&[*extent]).as_slice(),
                BufferType::I32,
                [],
                None,
                device.clone(),
                None,
            )?);
        }
        let inputs = buffers
            .into_iter()
            .map(|buffer| ExecutionInput { buffer: Arc::new(buffer), donatable: false })
            .collect::<Vec<_>>();
        let outputs = executable
            .execute(
                vec![ExecutionDeviceInputs { inputs: &inputs, ..Default::default() }],
                Vec::new(),
                0,
                None,
                Some(file!()),
                None,
                None,
                &[],
            )?
            .block_until_ready()?
            .remove(0)
            .outputs;
        outputs
            .iter()
            .enumerate()
            .map(|(index, output)| {
                let bytes = output
                    .copy_to_host(Some(ryft_pjrt::Layout::dense_major_to_minor(output.dimensions()?.len())))?
                    .r#await()?;
                let data_type = output_types.get(index).map(|output_type| output_type.data_type());
                if data_type.is_none_or(|data_type| data_type != DataType::F64 && data_type != DataType::I32) {
                    // Dimension outputs and the trailing hidden runtime extents are `i64` scalars.
                    return Ok(MixedValue::Dimension(values_from_bytes::<i64>(bytes.as_slice())[0]));
                }
                // A populated dynamic output is copied back as its compact logical elements, while an empty logical
                // output may still carry its backing allocation and trailing size metadata, which are ignored.
                let logical = output.unpadded_dimensions()?.to_vec();
                let element_count = logical.iter().product::<u64>() as usize;
                if data_type == Some(DataType::I32) {
                    let elements = values_from_bytes::<i32>(&bytes[..element_count * size_of::<i32>()]);
                    return Ok(MixedValue::Integers(elements, logical));
                }
                let elements = values_from_bytes::<f64>(&bytes[..element_count * size_of::<f64>()]);
                Ok(MixedValue::Array(elements, logical))
            })
            .collect()
    }

    /// Plain program that returns its single input of `input_type` unchanged.
    pub(crate) fn identity_branch(input_type: ArrayType) -> PlainProgram {
        let mut builder = ProgramBuilder::new();
        let input = builder.add_input(input_type);
        builder.build(vec![input], vec![Placeholder], vec![Placeholder]).unwrap()
    }

    /// Plain program that returns the negation of its single input of `input_type`.
    pub(crate) fn neg_branch(input_type: ArrayType) -> PlainProgram {
        let mut builder = ProgramBuilder::new();
        let input = builder.add_input(input_type);
        let output = builder.add_instruction(NegOperation::new(), Vec::new(), vec![input], None).unwrap()[0];
        builder.build(vec![output], vec![Placeholder], vec![Placeholder]).unwrap()
    }

    /// Lifts an array-only test fixture into the production array IR XLA program representation.
    pub(crate) fn unproject_plain_program(program: PlainProgram) -> FlatProgram<Session> {
        program.into_unprojected::<Constant, Operation>().unwrap()
    }

    /// Stages one `call` to `callee`, which is interned as a shared callee root region, over `inputs` in `builder`.
    pub(crate) fn add_call(
        builder: &mut CoreProgramBuilder<Constant, Operation>,
        callee: &Arc<FlatProgram<Session>>,
        inputs: Vec<AtomId>,
    ) -> AtomId {
        let callee_region = builder.intern_callee(callee, None).unwrap();
        builder
            .add_instruction(Operation::Call(CallOperation::new(0)), vec![callee_region], inputs, None)
            .unwrap()[0]
    }

    /// Wraps one flat vector program in a replicated manual `shard_map` and lowers the enclosing program.
    pub(crate) fn lower_replicated_shard_map_body(
        body_program: FlatProgram<Session>,
        device_count: usize,
    ) -> Result<String, Error> {
        let vector_type = test_vector_type(4);
        let mesh = test_manual_mesh("x", device_count);
        let sharding = Sharding::replicated(mesh.clone(), 1);
        let operation = ShardMapOperation::from_program(
            &body_program,
            vec![vector_type.clone().into()],
            ShardMapBoundary::new(mesh, vec![sharding.clone()], vec![sharding], vec!["x".to_string()]).unwrap(),
        )
        .unwrap();
        let mut builder = CoreProgramBuilder::<Constant, Operation>::new();
        let input = builder.add_input(vector_type.clone().into());
        let body = builder.import_program(body_program);
        let output =
            builder.add_instruction(Operation::ShardMap(Box::new(operation)), vec![body], vec![input], None)?[0];
        let program =
            builder.build::<Vec<Constant>, Vec<Constant>>(vec![output], vec![Placeholder], vec![Placeholder])?;
        let input_types = vec![vector_type.clone()];
        let output_types = vec![vector_type];
        program.to_rendered_mlir(
            "main",
            &ProgramLoweringOptions::new()
                .without_pruning()
                .with_input_types(&input_types)
                .with_output_types(&output_types)
                .without_boundary_shardings(),
        )
    }

    /// Builds a one-instruction program applying the given single-input operation to an input of the given data
    /// type and dimensions, and returns the result of lowering it to a rendered StableHLO module.
    pub(crate) fn lowered_unary_module(
        operation: ArrayOperation<ArrayConstant>,
        data_type: DataType,
        dimensions: Vec<usize>,
    ) -> Result<String, Error> {
        let input_type = ArrayType::new(data_type, Shape::new(dimensions.into_iter().map(Dimension::Static).collect()));
        let mut builder = ProgramBuilder::new();
        let input = builder.add_input(input_type);
        let output = builder.add_instruction(operation, Vec::new(), vec![input], None).unwrap()[0];
        let program = builder
            .build::<Vec<ArrayConstant>, Vec<ArrayConstant>>(vec![output], vec![Placeholder], vec![Placeholder])
            .unwrap();
        unproject_plain_program(program).to_rendered_mlir("main", &ProgramLoweringOptions::new().without_pruning())
    }

    /// Builds a one-instruction program reducing an input of the given data type and dimensions, and returns the
    /// result of lowering it to a rendered StableHLO module.
    pub(crate) fn lowered_reduce_module(
        data_type: DataType,
        kind: ReductionKind,
        axes: Vec<usize>,
        dimensions: Vec<usize>,
    ) -> Result<String, Error> {
        lowered_unary_module(ArrayOperation::Reduce(ReduceOperation::new(axes, kind)), data_type, dimensions)
    }

    /// Operation that [`lower_unreduced_application`] applies both to values with reduction state, which it stages and
    /// executes on two devices, and to the values without reduction state of each device contribution.
    pub(crate) trait UnreducedApplication {
        /// Applies this operation to `inputs`.
        fn apply<V: ArrayOperations>(&self, inputs: &[V]) -> Result<V, ProgramError>;
    }

    /// Input of [`lower_unreduced_application`], with its type over a mesh with the axis `x` of size two and the bytes
    /// of the contribution of each of the two devices along that axis.
    pub(crate) struct UnreducedInput {
        pub(crate) r#type: ArrayType,
        pub(crate) contributions: [Vec<u8>; 2],
    }

    impl UnreducedInput {
        /// Creates an input of `data_type` and `dimensions` over the explicit mesh axis `x` of size two, whose sharding
        /// is replicated and unreduced over `x` with `kind` when `kind` is present, and whose devices contribute the
        /// `values` of `contributions`.
        pub(crate) fn new<T: Copy>(
            data_type: DataType,
            dimensions: &[usize],
            kind: Option<UnreducedKind>,
            contributions: [&[T]; 2],
        ) -> Self {
            let mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Explicit).unwrap()]).unwrap();
            let mut sharding = Sharding::replicated(mesh, dimensions.len());
            if let Some(kind) = kind {
                sharding = sharding.with_unreduced_axes(["x"]).unwrap().with_unreduced_kind(kind).unwrap();
            }
            let r#type = ArrayType::new_static(data_type, dimensions.to_vec()).with_sharding(sharding).unwrap();
            Self { r#type, contributions: contributions.map(values_to_bytes) }
        }

        /// Returns this input with its sharding reduced over `x`, which every device must then contribute equally.
        pub(crate) fn reduced(mut self) -> Self {
            let sharding = self.r#type.sharding().unwrap().clone().with_reduced_axes(["x"]).unwrap();
            self.r#type = self.r#type.with_sharding(sharding).unwrap();
            self
        }
    }

    /// Lowering and executions of [`lower_unreduced_application`].
    pub(crate) struct UnreducedLowering {
        /// Lowered module of the operation at the top level of a compiled function.
        pub(crate) module: String,

        /// Output type and shard bytes of each execution, one line per context.
        pub(crate) outcomes: String,

        /// Expected [`Self::outcomes`], with the type that staging infers and, for each device, the bytes of the
        /// operation applied to the device contributions without reduction state.
        pub(crate) expected_outcomes: String,
    }

    /// Stages `application` of `inputs` on a two-device CPU mesh at the top level of a compiled function, in the body of
    /// a `scan`, and in a called compiled function, executes each of them, and applies `application` to the values
    /// without reduction state of the contributions of each device on one device, so that callers compare each device
    /// shard with the same operation on plain values. Returns the error message of staging, lowering, compilation, or
    /// execution when one fails (e.g., when the core type rule of the operation rejects the inputs).
    pub(crate) fn lower_unreduced_application<A: UnreducedApplication>(
        application: &A,
        inputs: &[UnreducedInput],
    ) -> Result<UnreducedLowering, String> {
        let client = cpu_client(2);
        let session = Session::builder().client(client).build().unwrap();
        let pjrt_devices = client.addressable_devices().unwrap();
        let devices = pjrt_devices.iter().map(|device| Device::from_pjrt(device).unwrap()).collect::<Vec<_>>();
        let logical_mesh = inputs[0].r#type.sharding().unwrap().mesh().clone();
        let mesh = DeviceMesh::new(logical_mesh, devices.clone()).unwrap();
        let single_device_mesh = DeviceMesh::new(
            LogicalMesh::new(vec![MeshAxis::new("x", 1, MeshAxisType::Explicit).unwrap()]).unwrap(),
            vec![devices[0]],
        )
        .unwrap();
        let types = inputs.iter().map(|input| input.r#type.clone()).collect::<Vec<_>>();
        let error = RefCell::new(None::<String>);
        let apply = |inputs: Vec<CompileTracer>| match application.apply(&inputs) {
            Ok(output) => output,
            Err(staging_error) => {
                error.borrow_mut().get_or_insert(staging_error.to_string());
                inputs[0].clone()
            }
        };
        let staged = crate::stage::<_, Vec<ArrayType>, ArrayType>(apply, types.clone(), Options::new(mesh.clone()));
        if let Some(error) = error.borrow_mut().take() {
            return Err(error);
        }
        let lowered = staged.map_err(|error| error.to_string())?.into_inner().lower(&session);
        let module = lowered.map_err(|error| error.to_string())?.lowered_program().stable_hlo().to_string();
        let top_level: CompiledFunction<Vec<ArrayType>, ArrayType> =
            compile(apply, types.clone(), &session, Options::new(mesh.clone())).map_err(|error| error.to_string())?;
        let output_type = <&ArrayType>::try_from(&top_level.output_types()[0]).unwrap().clone();
        let scanned: CompiledFunction<Vec<ArrayType>, ArrayType> = compile(
            |inputs: Vec<CompileTracer>| {
                let carry = inputs.into_iter().map(CompileTracer::into_value).collect::<Vec<_>>();
                let (_, outputs) = scan(
                    |_, carry: Vec<_>, ()| {
                        let inputs = carry
                            .iter()
                            .map(|input| ValueProjection::<ArrayType>::into_projected(input.clone()))
                            .collect::<Result<Vec<_>, _>>()?;
                        let output = application.apply(&inputs)?;
                        Ok((carry, output.into_value()))
                    },
                    carry,
                    (),
                    ScanOptions::new().with_iteration_count(1usize),
                )
                .unwrap();
                let outputs = ValueProjection::<ArrayType>::into_projected(outputs).unwrap();
                outputs.reshape(output_type.shape().clone()).unwrap()
            },
            types.clone(),
            &session,
            Options::new(mesh.clone()),
        )
        .map_err(|error| error.to_string())?;
        let called: CompiledFunction<Vec<ArrayType>, ArrayType> =
            compile(|inputs| top_level.call(inputs).unwrap(), types, &session, Options::new(mesh.clone()))
                .map_err(|error| error.to_string())?;
        let arrays = inputs
            .iter()
            .map(|input| {
                let shards =
                    devices.iter().zip(&input.contributions).map(|(device, bytes)| (device.id(), bytes.as_slice()));
                crate::Array::from_host_shards(&session, input.r#type.clone(), mesh.clone(), None, shards)
                    .map_err(|error| error.to_string())
            })
            .collect::<Result<Vec<_>, _>>()?;
        let expected_shards = (0..2)
            .map(|device| {
                let plain = inputs
                    .iter()
                    .map(|input| {
                        let dimensions = input.r#type.static_shape().unwrap().dimensions().to_vec();
                        let bytes = input.contributions[device].as_slice();
                        replicated_array(&session, &single_device_mesh, input.r#type.data_type(), &dimensions, bytes)
                    })
                    .collect::<Vec<_>>();
                application.apply(&plain).unwrap().copy_to_host_bytes().unwrap()
            })
            .collect::<Vec<_>>();
        let mut outcomes = Vec::new();
        let mut expected_outcomes = Vec::new();
        for (context, function) in [("top level", &top_level), ("scan body", &scanned), ("called function", &called)] {
            let output = function.executable().execute(&session, arrays.clone()).map_err(|error| error.to_string())?;
            let shards = output.shards().iter().map(|shard| shard.copy_to_host_bytes().unwrap()).collect::<Vec<_>>();
            outcomes.push(format!("{context}: {} {shards:?}", output.r#type()));
            expected_outcomes.push(format!("{context}: {output_type} {expected_shards:?}"));
        }
        Ok(UnreducedLowering { module, outcomes: outcomes.join("\n"), expected_outcomes: expected_outcomes.join("\n") })
    }

    /// Builds a region over two inputs of `scalar_type` (i.e., a residual and a linear input) whose output is the
    /// product of its inputs, and that also runs the instructions that `extend` adds to it when `extended` is set.
    pub(crate) fn scalar_linear_region(
        scalar_type: &ArrayType,
        extended: bool,
        extend: impl Fn(&mut CoreProgramBuilder<Constant, Operation>, AtomId, AtomId) -> AtomId,
    ) -> FlatProgram<Session> {
        let scalar_type = Type::Array(scalar_type.clone());
        let mut builder = CoreProgramBuilder::<Constant, Operation>::new();
        let residual = builder.add_input(scalar_type.clone());
        let linear = builder.add_input(scalar_type);
        let mut output =
            builder.add_instruction(MulOperation::new(), Vec::new(), vec![residual, linear], None).unwrap()[0];
        if extended {
            output = extend(&mut builder, residual, output);
        }
        builder
            .build::<Vec<Constant>, Vec<Constant>>(vec![output], vec![Placeholder; 2], vec![Placeholder])
            .unwrap()
    }

    /// Builds a program over the two inputs of the `forward` region that calls a `linear_call` of the `forward` and
    /// `transpose` regions, the second of which is a dormant rule region that lowering never emits.
    pub(crate) fn linear_call_program(
        forward: &FlatProgram<Session>,
        transpose: &FlatProgram<Session>,
    ) -> FlatProgram<Session> {
        let scalar_type = forward.input_types()[0].clone();
        let mut builder = CoreProgramBuilder::<Constant, Operation>::new();
        let forward = builder.import_region(forward.entry_region_ref());
        let transpose = builder.import_region(transpose.entry_region_ref());
        let residual = builder.add_input(scalar_type.clone());
        let linear = builder.add_input(scalar_type);
        let output = builder
            .add_instruction(
                Operation::LinearCall(LinearCallOperation::new(1)),
                vec![forward, transpose],
                vec![residual, linear],
                None,
            )
            .unwrap()[0];
        builder.build(vec![output], vec![Placeholder; 2], vec![Placeholder]).unwrap()
    }

    #[test]
    fn test_lowering_error_display() {
        let mesh = |names: [&str; 2]| {
            let axes = names.map(|name| MeshAxis::new(name, 2, MeshAxisType::Explicit).unwrap());
            LogicalMesh::new(axes.to_vec()).unwrap()
        };
        assert_eq!(
            LoweringError::MeshTopologyMismatch { expected: mesh(["y", "x"]), actual: mesh(["x", "y"]) }.to_string(),
            "mesh `['x'=2:explicit, 'y'=2:explicit]` does not have the topology of the module mesh \
             `['y'=2:explicit, 'x'=2:explicit]`",
        );
        assert_eq!(
            LoweringError::UnsupportedOperation {
                operation: "sdy.manual_computation".to_string(),
                reason: "the target plugin cannot compile with Shardy".to_string(),
            }
            .to_string(),
            "cannot lower `sdy.manual_computation`: the target plugin cannot compile with Shardy",
        );
        assert_eq!(
            LoweringError::UnsupportedDataType {
                data_type: DataType::Zero,
                context: "sum reduction identity".to_string(),
            }
            .to_string(),
            "cannot lower data type `zero` for sum reduction identity",
        );
    }

    #[test]
    fn test_validate_local_output_placement() {
        // An array IR `Operation::Cast` (i.e., a `CastOperation<Type>` rather than a projected
        // `ArrayOperation::Cast`) lowers without passing through `ArrayOperation::lower`, so only the validation of the
        // family in `Operation::lower` sees its output placement. Its first output requests a mesh that redefines the bound
        // manual axis `x` as explicit and shards a local dimension over it, which only the region boundary may do.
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
        assert!(matches!(
            lower_replicated_shard_map_body(body, 2),
            Err(Error::Core(core_error)) if matches!(
                core_error.as_ref(),
                CoreError::Program(ProgramError::UnsupportedOperation { message })
                    if *message == "`cast` cannot assign bound manual mesh axes to local output dimensions",
            ),
        ));
    }
}
