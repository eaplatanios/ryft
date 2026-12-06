//! Emits Ryft observations for the pinned JAX differential-testing harness.
//!
//! This binary is deliberately a test tool rather than library API. It executes a fixed case registry and writes one
//! versioned JSON record per case. `python/scripts/compare_behavior_with_jax.py` builds matching JAX records and
//! compares values, staging capabilities, and declared semantic contracts in each emitted StableHLO module.

use std::collections::{BTreeMap, HashMap};
use std::env;
use std::error::Error;

use serde::Serialize;

use ryft_core::{
    Add, Array as CoreArray, ArrayIrBatch, ArrayIrBatchingPolicy, ArrayIrOperation, ArrayIrValue, ArrayOperation,
    ArrayType, AttentionConfiguration, AttentionImplementation, AttentionInputs, BatchAxis, BatchingContext,
    BatchingTracer, BlockQuantizedValue, BlockScaleFormat, BlockScaledDotConfiguration, CollectiveOptions, Compare,
    ComparisonDirection, Condition, Context, ConvertElementTypeOperation, DataType, Device, DeviceMesh, Differentiate,
    DifferentiationError, Dimension, DimensionBounds, DimensionFromScalarOperation, DimensionValue, DimensionVariable,
    DotDimensionNumbers, DynamicSlice, DynamicSliceOperation, DynamicUpdateSlice, EagerContext, LogicalMesh, Memory,
    MeshAxis, MeshAxisType, ParallelAllGather, ParallelAllGatherOutputVariance, ParallelAllToAll, ParallelPermute,
    ParallelReduce, ParallelSumScatter, Place, Placeholder, Placement, Program as CoreProgram, ProgramBuilder,
    ProgramError, ProjectedContext, Reduce, ReduceOperation, ReductionKind, ScaledDot, ScaledDotOperation, Shape,
    ShardMapOptions, Sharding, ShardingDimension, StopGradient, TypeError, Typed, TypedProgram, Value, ValueProjection,
    ZeroLike, block_scaled_dot, differentiate_at, dot_product_attention, shard_map,
};
use ryft_pjrt::protos::{CompilationOptions as PjrtCompilationOptions, ExecutableCompilationOptions, Precision};
use ryft_pjrt::{BufferType, Client, ClientOptions, CpuClientOptions, Program, load_cpu_plugin};
use ryft_xla::{
    Array, ArrayTracer, ExecutionArguments, FromPjrt, LoweringError, ProgramLoweringExtension, ProgramLoweringOptions,
    Session, TracedProgram, Type, trace,
};

// TODO(eaplatanios): Review this module.

#[path = "differential_testing/collectives.rs"]
mod collectives;

#[path = "differential_testing/ragged.rs"]
mod ragged;

#[path = "differential_testing/distributed_collectives.rs"]
mod distributed_collectives;

#[path = "differential_testing/rematerialization.rs"]
mod rematerialization;

/// Schema version emitted by this binary and accepted by the Python comparison harness.
const SCHEMA: &str = "ryft-jax-differential-v1";

/// One framework's staging result for a differential case.
#[derive(Clone, Debug, Serialize, PartialEq, Eq)]
#[serde(tag = "status", rename_all = "snake_case")]
enum StagingObservation {
    /// The program staged successfully with the rendered type of its first output.
    Supported {
        /// Rendered type of the first output of the staged program.
        output_type: String,
    },
}

/// One Ryft-side case record consumed by the Python comparison harness.
#[derive(Clone, Debug, Serialize, PartialEq)]
struct DifferentialObservation {
    /// Versioned schema identifier.
    schema: &'static str,

    /// Stable case identifier shared with the JAX registry.
    case_id: String,

    /// Named numeric observations, with case-defined rows such as one flattened output vector per device.
    observations: BTreeMap<&'static str, Vec<Vec<f32>>>,

    /// Staging result when the case compares staging capabilities.
    #[serde(skip_serializing_if = "Option::is_none")]
    staging: Option<StagingObservation>,

    /// Raw StableHLO module interpreted through the semantic contract declared by the shared case registry.
    #[serde(skip_serializing_if = "Option::is_none")]
    stablehlo: Option<String>,
}

/// Correctness suite of a fixed Ryft observation case, which selects the cases that `--suite` runs.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum Suite {
    /// Cases that run only when no suite is selected.
    General,

    /// Legacy collective cases, which run with the collective manifest under suite `collectives`.
    Collectives,

    /// Rematerialization (i.e., gradient checkpointing) cases, which run under suite `rematerialization`.
    Rematerialization,
}

impl Suite {
    /// Returns the name that `--suite` uses to select this suite, if any.
    fn name(self) -> Option<&'static str> {
        match self {
            Self::General => None,
            Self::Collectives => Some("collectives"),
            Self::Rematerialization => Some("rematerialization"),
        }
    }
}

/// Descriptor for one fixed Ryft observation case.
#[derive(Copy, Clone)]
struct DifferentialCase {
    /// Stable case identifier shared with the JAX registry.
    case_id: &'static str,

    /// Callback that executes and records the case.
    emit: fn() -> Result<DifferentialObservation, Box<dyn Error>>,

    /// Suite that the case belongs to.
    suite: Suite,
}

impl DifferentialCase {
    /// Returns the fixed case registry and verifies that case IDs are unique.
    fn registry() -> Vec<Self> {
        let mut cases = vec![
            DifferentialCase {
                case_id: "grouped_shape_changing_collectives",
                emit: emit_grouped_collectives,
                suite: Suite::Collectives,
            },
            DifferentialCase { case_id: "pshuffle", emit: emit_parallel_shuffle, suite: Suite::Collectives },
            DifferentialCase { case_id: "pswapaxes", emit: emit_parallel_swap_axes, suite: Suite::Collectives },
            DifferentialCase {
                case_id: "data_dependent_prefix_take",
                emit: emit_data_dependent_prefix_take,
                suite: Suite::General,
            },
            DifferentialCase {
                case_id: "scaled_dot_and_matmul",
                emit: emit_scaled_dot_and_matmul,
                suite: Suite::General,
            },
            DifferentialCase { case_id: "block_scaled_dot", emit: emit_block_scaled_dot, suite: Suite::General },
            DifferentialCase {
                case_id: "dot_product_attention",
                emit: emit_dot_product_attention,
                suite: Suite::General,
            },
            DifferentialCase {
                case_id: "negative_dynamic_slice",
                emit: emit_negative_dynamic_slice,
                suite: Suite::General,
            },
            DifferentialCase {
                case_id: "condition_varying_predicate_gradient",
                emit: emit_condition_varying_predicate_gradient,
                suite: Suite::General,
            },
            DifferentialCase {
                case_id: "placement_forward_derivatives",
                emit: emit_placement_forward_derivatives,
                suite: Suite::General,
            },
        ];
        cases.extend(rematerialization::CASES.map(|(case_id, emit)| DifferentialCase {
            case_id,
            emit,
            suite: Suite::Rematerialization,
        }));
        for (index, case) in cases.iter().enumerate() {
            assert!(
                cases[..index].iter().all(|previous| previous.case_id != case.case_id),
                "duplicate differential-testing case ID `{}`",
                case.case_id,
            );
        }
        cases
    }
}

/// Converts a slice of plain old data values to native-endian bytes for PJRT host transfers.
fn values_to_bytes<V: Copy>(values: &[V]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(size_of_val(values));
    for value in values {
        // SAFETY: `value` points at one live, properly aligned `V` owned by `values`. This private helper is only
        // used with `f32`, whose object representation is plain old data with no padding, so all `size_of::<V>()`
        // bytes are initialized. The byte slice is copied by `extend_from_slice` and never retained.
        let value_bytes = unsafe { std::slice::from_raw_parts(value as *const V as *const u8, size_of::<V>()) };
        bytes.extend_from_slice(value_bytes);
    }
    bytes
}

/// Decodes native-endian `f32` values copied from a PJRT buffer.
fn f32_values_from_bytes(bytes: &[u8]) -> Vec<f32> {
    bytes.as_chunks::<{ size_of::<f32>() }>().0.iter().map(|bytes| f32::from_ne_bytes(*bytes)).collect()
}

/// Returns the four-device manual mesh shared by the collective cases.
fn collective_mesh() -> LogicalMesh {
    LogicalMesh::new(vec![MeshAxis::new("x", 4, MeshAxisType::Manual).unwrap()]).unwrap()
}

/// Returns XLA SPMD compilation options for the requested participant count.
fn collective_compilation_options(partition_count: usize) -> PjrtCompilationOptions {
    PjrtCompilationOptions {
        argument_layouts: Vec::new(),
        parameter_is_tupled_arguments: false,
        executable_build_options: Some(ExecutableCompilationOptions {
            device_ordinal: -1,
            replica_count: 1,
            partition_count: partition_count as i64,
            use_spmd_partitioning: true,
            use_shardy_partitioner: true,
            ..Default::default()
        }),
        compile_portable_executable: false,
        profile_version: 0,
        individually_defined_output_indices: Vec::new(),
        serialized_multi_slice_configuration: Vec::new(),
        environment_option_overrides: HashMap::new(),
        target_config: None,
        allow_in_place_mlir_modification: false,
        matrix_unit_operand_precision: Precision::Default as i32,
        ..Default::default()
    }
}

/// Executes one collective module that is already lowered and returns flattened outputs in device order.
///
/// # Parameters
///
///   - `client`: CPU PJRT client with one device per participant.
///   - `device_mesh`: Physical devices arranged according to [`collective_mesh`].
///   - `sharding`: Global input sharding over the manual mesh axis.
///   - `module`: StableHLO and Shardy module to compile.
///   - `global_shape`: Global logical input shape.
///   - `local_shape`: Per-device input buffer shape.
///   - `values`: One flattened local input vector per device.
///   - `expected_output_shapes`: Physical output shapes checked against returned PJRT buffers before decoding.
fn execute_collective_module(
    client: &'static Client<'static>,
    device_mesh: DeviceMesh,
    sharding: Sharding,
    module: &str,
    global_shape: &[usize],
    local_shape: &[u64],
    values: &[Vec<f32>],
    expected_output_shapes: &[Vec<usize>],
) -> Result<Vec<Vec<Vec<f32>>>, Box<dyn Error>> {
    execute_collective_inputs(
        client,
        device_mesh,
        module,
        &[(sharding, global_shape, local_shape, values)],
        expected_output_shapes,
    )
}

/// Executes a lowered collective module with one independently shaped buffer family per logical input.
fn execute_collective_inputs(
    client: &'static Client<'static>,
    device_mesh: DeviceMesh,
    module: &str,
    inputs: &[(Sharding, &[usize], &[u64], &[Vec<f32>])],
    expected_output_shapes: &[Vec<usize>],
) -> Result<Vec<Vec<Vec<f32>>>, Box<dyn Error>> {
    let client_devices = client.addressable_devices()?;
    let mut arrays = Vec::new();
    for (sharding, global_shape, local_shape, values) in inputs {
        if values.len() != client_devices.len() {
            return Err(format!("expected {} per-device inputs but got {}", client_devices.len(), values.len()).into());
        }
        let buffers = client_devices
            .iter()
            .zip(*values)
            .map(|(device, values)| {
                client.buffer(
                    values_to_bytes(values).as_slice(),
                    BufferType::F32,
                    *local_shape,
                    None,
                    device.clone(),
                    None,
                )
            })
            .collect::<Result<Vec<_>, _>>()?;
        let input_type = ArrayType::new_static(DataType::F32, global_shape.to_vec()).with_sharding(sharding.clone())?;
        arrays.push(Array::from_addressable_buffers(
            &Session::builder().client(client).build()?,
            input_type,
            device_mesh.clone(),
            None,
            buffers,
        )?);
    }
    let executable = client.compile(
        &Program::Mlir { bytecode: module.as_bytes().to_vec() },
        &collective_compilation_options(client_devices.len()),
    )?;
    let execution_device_ids =
        executable.addressable_devices()?.iter().map(|device| device.id()).collect::<Result<Vec<_>, _>>()?;
    let arguments = ExecutionArguments::from_arrays(arrays, execution_device_ids.as_slice())?;
    let outputs = executable
        .execute(arguments.as_execution_device_inputs(), Vec::new(), 0, None, Some(file!()), None, None, &[])?
        .block_until_ready()?;
    let mut observations = Vec::new();
    for (participant, output) in outputs.into_iter().enumerate() {
        if output.outputs.len() != expected_output_shapes.len() {
            return Err(format!(
                "participant {participant} returned {} outputs, expected {}",
                output.outputs.len(),
                expected_output_shapes.len()
            )
            .into());
        }
        let mut values = Vec::new();
        for (index, buffer) in output.outputs.into_iter().enumerate() {
            if buffer.element_type()? != BufferType::F32 {
                return Err(format!(
                    "participant {participant} output {index} has element type {:?}, expected `F32`",
                    buffer.element_type()?
                )
                .into());
            }
            let actual = buffer.dimensions()?.iter().map(|extent| *extent as usize).collect::<Vec<_>>();
            if actual != expected_output_shapes[index] {
                return Err(format!(
                    "participant {participant} output {index} has shape {actual:?}, expected {:?}",
                    expected_output_shapes[index]
                )
                .into());
            }
            values.push(f32_values_from_bytes(&buffer.copy_to_host(None)?.r#await()?));
        }
        observations.push(values);
    }
    Ok(observations)
}

/// Creates the CPU client, the mesh that maps logical to physical devices, and the sharding shared by collective
/// emitters.
fn collective_runtime() -> Result<(&'static Client<'static>, DeviceMesh, Sharding), Box<dyn Error>> {
    let plugin = load_cpu_plugin()?;
    let client = plugin.client(ClientOptions::CPU(CpuClientOptions { device_count: Some(4), ..Default::default() }))?;
    let client: &'static Client<'static> = Box::leak(Box::new(client));
    let client_devices = client.addressable_devices()?;
    let devices = client_devices.iter().map(Device::from_pjrt).collect::<Result<Vec<_>, _>>()?;
    let mesh = collective_mesh();
    let device_mesh = DeviceMesh::new(mesh.clone(), devices)?;
    let sharding = Sharding::new(mesh, vec![ShardingDimension::sharded(["x"])])?;
    Ok((client, device_mesh, sharding))
}

/// Emits grouped all-gather, sum-scatter, and all-to-all behavior plus their StableHLO module.
fn emit_grouped_collectives() -> Result<DifferentialObservation, Box<dyn Error>> {
    let (client, device_mesh, sharding) = collective_runtime()?;
    let mesh = device_mesh.logical_mesh().clone();
    let traced: TracedProgram<ArrayType, (ArrayType, ArrayType, ArrayType)> = trace(
        {
            let sharding = sharding.clone();
            move |input: ArrayTracer| {
                shard_map(
                    |local_input: ArrayTracer| {
                        let options = CollectiveOptions::tiled().with_axis_index_groups(vec![vec![0, 2], vec![3, 1]]);
                        Ok((
                            local_input.parallel_all_gather_with_options(
                                "x",
                                0,
                                options.clone(),
                                ParallelAllGatherOutputVariance::Varying,
                            )?,
                            local_input.clone().parallel_sum_scatter_with_options("x", 0, options.clone())?,
                            local_input.parallel_all_to_all_with_options("x", 0, 0, options)?,
                        ))
                    },
                    input,
                    mesh.clone(),
                    sharding.clone(),
                    (sharding.clone(), sharding.clone(), sharding.clone()),
                    ShardMapOptions::new(),
                )
                .unwrap()
            }
        },
        ArrayType::new(DataType::F32, Shape::new(vec![Dimension::Static(16)])),
    )?;
    let stablehlo = traced.to_rendered_mlir("main", &ProgramLoweringOptions::new())?;
    let input_values = (0..4)
        .map(|device| (0..4).map(|offset| (device * 4 + offset) as f32).collect::<Vec<_>>())
        .collect::<Vec<_>>();
    let outputs = execute_collective_module(
        client,
        device_mesh,
        sharding,
        stablehlo.as_str(),
        &[16],
        &[4],
        input_values.as_slice(),
        &[vec![8], vec![2], vec![4]],
    )?;
    let observations = BTreeMap::from([
        ("all_gather", outputs.iter().map(|device| device[0].clone()).collect()),
        ("psum_scatter", outputs.iter().map(|device| device[1].clone()).collect()),
        ("all_to_all", outputs.iter().map(|device| device[2].clone()).collect()),
    ]);
    Ok(DifferentialObservation {
        schema: SCHEMA,
        case_id: "grouped_shape_changing_collectives".into(),
        observations,
        staging: None,
        stablehlo: Some(stablehlo),
    })
}

/// Emits `parallel_shuffle` behavior plus its canonical `collective_permute` StableHLO module.
fn emit_parallel_shuffle() -> Result<DifferentialObservation, Box<dyn Error>> {
    let (client, device_mesh, sharding) = collective_runtime()?;
    let mesh = device_mesh.logical_mesh().clone();
    let traced: TracedProgram<ArrayType, ArrayType> = trace(
        {
            let sharding = sharding.clone();
            move |input: ArrayTracer| {
                shard_map(
                    |local_input: ArrayTracer| local_input.parallel_shuffle("x", &[2, 0, 3, 1]),
                    input,
                    mesh.clone(),
                    sharding.clone(),
                    sharding.clone(),
                    ShardMapOptions::new(),
                )
                .unwrap()
            }
        },
        ArrayType::new(DataType::F32, Shape::new(vec![Dimension::Static(8)])),
    )?;
    let stablehlo = traced.to_rendered_mlir("main", &ProgramLoweringOptions::new())?;
    let input_values = (0..4)
        .map(|device| (0..2).map(|offset| (device * 2 + offset) as f32).collect::<Vec<_>>())
        .collect::<Vec<_>>();
    let outputs = execute_collective_module(
        client,
        device_mesh,
        sharding,
        stablehlo.as_str(),
        &[8],
        &[2],
        input_values.as_slice(),
        &[vec![2]],
    )?;
    type Parent = EagerContext<ArrayIrValue<CoreArray>, ArrayIrOperation<CoreArray>>;
    let context = BatchingContext::<_, ArrayIrBatchingPolicy>::new(
        Parent::new(),
        ArrayIrValue::Dimension(DimensionValue::constant(4)?),
    )
    .with_axis_name("x".to_string());
    let input = ArrayIrBatch::new(
        ArrayIrValue::Array(CoreArray::matrix(4, 2, (0..8).map(|value| value as f32).collect())?),
        BatchAxis::new(0),
    )?;
    let output = BatchingTracer::new(context, input).parallel_shuffle("x", &[2, 0, 3, 1])?.into_batch();
    let ArrayIrValue::Array(output) = output.into_value() else {
        unreachable!("parallel_shuffle preserves the array member kind")
    };
    let surface_output = output
        .to_f64s()
        .as_chunks::<2>()
        .0
        .iter()
        .map(|values| values.iter().map(|value| *value as f32).collect::<Vec<_>>())
        .collect::<Vec<_>>();
    let lowered_output = outputs.iter().map(|device| device[0].clone()).collect::<Vec<_>>();
    if surface_output != lowered_output {
        return Err("`parallel_shuffle` composition disagrees with its canonical `parallel_permute` lowering".into());
    }
    Ok(DifferentialObservation {
        schema: SCHEMA,
        case_id: "pshuffle".into(),
        observations: BTreeMap::from([("output", surface_output)]),
        staging: None,
        stablehlo: Some(stablehlo),
    })
}

/// Emits `parallel_swap_axes` behavior plus its canonical `parallel_all_to_all` StableHLO module.
fn emit_parallel_swap_axes() -> Result<DifferentialObservation, Box<dyn Error>> {
    let (client, device_mesh, _) = collective_runtime()?;
    let mesh = device_mesh.logical_mesh().clone();
    let sharding =
        Sharding::new(mesh.clone(), vec![ShardingDimension::sharded(["x"]), ShardingDimension::replicated()])?;
    let traced: TracedProgram<ArrayType, ArrayType> = trace(
        {
            let sharding = sharding.clone();
            move |input: ArrayTracer| {
                shard_map(
                    |local_input: ArrayTracer| local_input.parallel_swap_axes("x", 0),
                    input,
                    mesh.clone(),
                    sharding.clone(),
                    sharding.clone(),
                    ShardMapOptions::new(),
                )
                .unwrap()
            }
        },
        ArrayType::new(DataType::F32, Shape::new(vec![Dimension::Static(16), Dimension::Static(2)])),
    )?;
    let stablehlo = traced.to_rendered_mlir("main", &ProgramLoweringOptions::new())?;
    let input_values = (0..4)
        .map(|device| (0..8).map(|offset| (device * 8 + offset) as f32).collect::<Vec<_>>())
        .collect::<Vec<_>>();
    let outputs = execute_collective_module(
        client,
        device_mesh,
        sharding,
        stablehlo.as_str(),
        &[16, 2],
        &[4, 2],
        input_values.as_slice(),
        &[vec![4, 2]],
    )?;
    Ok(DifferentialObservation {
        schema: SCHEMA,
        case_id: "pswapaxes".into(),
        observations: BTreeMap::from([("output", outputs.into_iter().map(|device| device[0].clone()).collect())]),
        staging: None,
        stablehlo: Some(stablehlo),
    })
}

/// Builds the bounded data-dependent prefix program shared by its eager and staged observations.
fn data_dependent_prefix_program() -> Result<
    CoreProgram<
        ArrayIrValue<CoreArray>,
        ArrayIrOperation<CoreArray>,
        Vec<ArrayIrValue<CoreArray>>,
        Vec<ArrayIrValue<CoreArray>>,
    >,
    ProgramError,
> {
    let mut builder = ProgramBuilder::<ArrayIrValue<CoreArray>, ArrayIrOperation<CoreArray>>::new();
    let mask = builder.add_input(ArrayType::new(DataType::Boolean, Shape::new(vec![Dimension::Static(4)])).into());
    let values = builder.add_input(ArrayType::new(DataType::F32, Shape::new(vec![Dimension::Static(4)])).into());
    let mask = builder.add_instruction(
        ArrayIrOperation::Array(ArrayOperation::from(ConvertElementTypeOperation::<ArrayType>::new(
            DataType::I64,
            false,
        ))),
        Vec::new(),
        vec![mask],
        None,
    )?[0];
    let count = builder.add_instruction(
        ArrayIrOperation::Array(ArrayOperation::from(ReduceOperation::new(vec![0], ReductionKind::Sum))),
        Vec::new(),
        vec![mask],
        None,
    )?[0];
    let count_variable = DimensionVariable::new("count", DimensionBounds::new(0, Some(5))?);
    let count = builder.add_instruction(
        DimensionFromScalarOperation::new(count_variable.into()),
        Vec::new(),
        vec![count],
        None,
    )?[0];
    let start = builder.add_constant(ArrayIrValue::Dimension(DimensionValue::constant(0)?));
    let output = builder.add_instruction(
        DynamicSliceOperation::<Type>::from_rank(1),
        Vec::new(),
        vec![values, start, count],
        None,
    )?[0];
    builder.build::<Vec<ArrayIrValue<CoreArray>>, Vec<ArrayIrValue<CoreArray>>>(
        vec![output],
        vec![Placeholder, Placeholder],
        vec![Placeholder],
    )
}

/// Emits Ryft's eager and staged behavior for `n = count(mask); take(values, n)`.
fn emit_data_dependent_prefix_take() -> Result<DifferentialObservation, Box<dyn Error>> {
    let program = data_dependent_prefix_program()?;
    let execute = |mask| -> Result<Vec<Vec<f32>>, Box<dyn Error>> {
        let [ArrayIrValue::Array(output)]: [ArrayIrValue<CoreArray>; 1] = program
            .interpret(vec![
                ArrayIrValue::Array(CoreArray::vector(mask)?),
                ArrayIrValue::Array(CoreArray::vector(vec![10.0f32, 20.0, 30.0, 40.0])?),
            ])?
            .try_into()
            .unwrap()
        else {
            unreachable!("the prefix program has one array output")
        };
        Ok(vec![output.to_f64s().into_iter().map(|value| value as f32).collect()])
    };
    Ok(DifferentialObservation {
        schema: SCHEMA,
        case_id: "data_dependent_prefix_take".into(),
        observations: BTreeMap::from([
            ("two_matches", execute(vec![true, false, true, false])?),
            ("zero_matches", execute(vec![false, false, false, false])?),
        ]),
        staging: Some(StagingObservation::Supported { output_type: program.output_types()[0].to_string() }),
        stablehlo: None,
    })
}

/// Emits generalized scaled dot and rank-3 scaled matmul values plus the StableHLO contract of the named composite.
fn emit_scaled_dot_and_matmul() -> Result<DifferentialObservation, Box<dyn Error>> {
    /// Binds the primitive directly so the differential fixture covers its optional block-scale inputs.
    fn bind_scaled_dot<V: Value<Type = ArrayType>>(
        left: &V,
        right: &V,
        left_scale: Option<&V>,
        right_scale: Option<&V>,
        dimensions: &DotDimensionNumbers,
        accumulation_type: DataType,
    ) -> Result<V, ProgramError>
    where
        V::Domain: Context<Operation: From<ScaledDotOperation>>,
    {
        let operation =
            ScaledDotOperation::new(dimensions.clone(), accumulation_type, left_scale.is_some(), right_scale.is_some());
        let inputs = std::iter::once(left)
            .chain(std::iter::once(right))
            .chain(left_scale)
            .chain(right_scale)
            .cloned()
            .collect::<Vec<_>>();
        Ok(left.domain().bind(operation, Vec::new(), &inputs)?.remove(0))
    }

    let left = CoreArray::from_elements::<f32>(
        ArrayType::new_static(DataType::F32, [2, 4]),
        &(1..=8).map(|value| value as f32).collect::<Vec<_>>(),
    )?;
    let right = CoreArray::from_elements::<f32>(
        ArrayType::new_static(DataType::F32, [4, 3]),
        &(1..=12).map(|value| value as f32).collect::<Vec<_>>(),
    )?;
    let left_scale =
        CoreArray::from_elements::<f32>(ArrayType::new_static(DataType::F32, [2, 2]), &[1.0, 2.0, 0.5, 1.0])?;
    let right_scale =
        CoreArray::from_elements::<f32>(ArrayType::new_static(DataType::F32, [2, 3]), &[1.0, 1.0, 1.0, 2.0, 2.0, 2.0])?;
    let dimensions = DotDimensionNumbers::new(vec![1], vec![0], Vec::new(), Vec::new());
    let values = |value: CoreArray| value.to_f64s().into_iter().map(|value| value as f32).collect::<Vec<_>>();

    let matmul_left = CoreArray::from_elements::<f32>(ArrayType::new_static(DataType::F32, [1, 1, 4]), &[1.0; 4])?;
    let matmul_right = CoreArray::from_elements::<f32>(ArrayType::new_static(DataType::F32, [1, 2, 4]), &[1.0; 8])?;
    let matmul_left_scale =
        CoreArray::from_elements::<f32>(ArrayType::new_static(DataType::F32, [1, 1, 2]), &[1.0; 2])?;
    let matmul_right_scale =
        CoreArray::from_elements::<f32>(ArrayType::new_static(DataType::F32, [1, 2, 2]), &[1.0; 4])?;
    let observations = BTreeMap::from([
        (
            "both_scales",
            vec![values(bind_scaled_dot(
                &left,
                &right,
                Some(&left_scale),
                Some(&right_scale),
                &dimensions,
                DataType::F32,
            )?)],
        ),
        (
            "lhs_scale",
            vec![values(bind_scaled_dot(&left, &right, Some(&left_scale), None, &dimensions, DataType::F32)?)],
        ),
        (
            "rhs_scale",
            vec![values(bind_scaled_dot(&left, &right, None, Some(&right_scale), &dimensions, DataType::F32)?)],
        ),
        ("unscaled", vec![values(bind_scaled_dot(&left, &right, None, None, &dimensions, DataType::F32)?)]),
        (
            "scaled_matmul",
            vec![values(
                BlockQuantizedValue::new(matmul_left, matmul_left_scale)
                    .scaled_matmul(&BlockQuantizedValue::new(matmul_right, matmul_right_scale), None)?,
            )],
        ),
    ]);
    let traced: TracedProgram<(ArrayType, ArrayType, ArrayType, ArrayType), ArrayType> = trace(
        {
            let dimensions = dimensions.clone();
            move |(left, right, left_scale, right_scale): (ArrayTracer, ArrayTracer, ArrayTracer, ArrayTracer)| {
                bind_scaled_dot(&left, &right, Some(&left_scale), Some(&right_scale), &dimensions, DataType::F32)
                    .unwrap()
            }
        },
        (
            ArrayType::new_static(DataType::F32, [2, 4]),
            ArrayType::new_static(DataType::F32, [4, 3]),
            ArrayType::new_static(DataType::F32, [2, 2]),
            ArrayType::new_static(DataType::F32, [2, 3]),
        ),
    )?;
    Ok(DifferentialObservation {
        schema: SCHEMA,
        case_id: "scaled_dot_and_matmul".into(),
        observations,
        staging: None,
        stablehlo: Some(traced.to_rendered_mlir("main", &ProgramLoweringOptions::new())?),
    })
}

/// Returns the shared `block_scaled_dot` inputs of the JAX registry, whose quantized arithmetic is exact in both
/// frameworks. The NVFP4 left-hand side input clips at its global scale `2^-9`, and every MXFP8 block contains `4`,
/// whose power of two scale is the same under the OCP and JAX scale rounding.
fn block_scaled_dot_inputs() -> Result<[CoreArray; 6], ProgramError> {
    let values = |shape: &[usize], value: &dyn Fn(usize) -> f64| {
        let count = shape.iter().product::<usize>();
        let values = (0..count).map(|index| value(index) as f32).collect::<Vec<_>>();
        CoreArray::from_elements::<f32>(ArrayType::new_static(DataType::F32, shape.to_vec()), &values)
    };
    let modulo = |value: usize, modulus: usize| (value % modulus) as f64;
    let mxfp8_matrix = |seed: &dyn Fn(usize, usize) -> f64, stride: usize| {
        values(&[32, 32], &|index| {
            let (row, column) = (index / 32, index % 32);
            if column == (stride * row) % 32 { 4.0 } else { seed(row, column) }
        })
    };
    Ok([
        values(&[2, 4, 32], &|index| modulo(index * 7, 13) - 6.0)?,
        values(&[2, 32, 8], &|index| (modulo(index * 5, 11) - 5.0) / 2.0)?,
        values(&[2, 4, 8], &|index| (modulo(index * 3, 5) - 2.0) / 2.0)?,
        mxfp8_matrix(&|row, column| (modulo(row * 7 + column * 3, 7) - 3.0) / 2.0, 3)?,
        mxfp8_matrix(&|row, column| (modulo(row * 5 + column, 5) - 2.0) / 2.0, 5)?,
        mxfp8_matrix(&|row, column| (modulo(row + 2 * column, 9) - 4.0) / 4.0, 7)?,
    ])
}

/// Emits `block_scaled_dot` values and gradients for the default NVFP4 and MXFP8 configurations, which match
/// `jax.nn.scaled_dot_general`, plus the StableHLO of the staged NVFP4 training step.
fn emit_block_scaled_dot() -> Result<DifferentialObservation, Box<dyn Error>> {
    let [nvfp4_left, nvfp4_right, nvfp4_seed, mxfp8_left, mxfp8_right, mxfp8_seed] = block_scaled_dot_inputs()?;
    let nvfp4_dimensions = DotDimensionNumbers::new(vec![2], vec![1], vec![0], vec![0]);
    let nvfp4 = BlockScaledDotConfiguration::new(nvfp4_dimensions, BlockScaleFormat::nvfp4());
    let mxfp8 = BlockScaledDotConfiguration::new(DotDimensionNumbers::matmul(), BlockScaleFormat::mxfp8());
    let left_global_scale = CoreArray::scalar(2.0f32.powi(-9))?;
    let values = |value: CoreArray| vec![value.to_f64s().into_iter().map(|value| value as f32).collect::<Vec<_>>()];
    let mut observations = BTreeMap::new();
    for (names, configuration, left, right, seed, global_scale) in [
        (
            ["nvfp4_output", "nvfp4_lhs_gradient", "nvfp4_rhs_gradient"],
            nvfp4.clone(),
            nvfp4_left,
            nvfp4_right,
            nvfp4_seed,
            Some(left_global_scale),
        ),
        (
            ["mxfp8_output", "mxfp8_lhs_gradient", "mxfp8_rhs_gradient"],
            mxfp8,
            mxfp8_left,
            mxfp8_right,
            mxfp8_seed,
            None,
        ),
    ] {
        let function = block_scaled_dot::<EagerContext<CoreArray, ArrayOperation<CoreArray>>>(configuration)?;
        let (output, (left_gradient, right_gradient)) = match global_scale {
            Some(global_scale) => {
                let (output, pullback) = differentiate_at((left, right))
                    .with_captures(global_scale)
                    .vjp(|(left, right), scale| function.call(left, right, Some(scale), None, None, None))?;
                (output, pullback.apply_materialized(seed)?)
            }
            None => {
                let (output, pullback) = differentiate_at((left, right))
                    .vjp(|(left, right)| function.call(left, right, None, None, None, None))?;
                (output, pullback.apply_materialized(seed)?)
            }
        };
        for (name, value) in names.into_iter().zip([output, left_gradient, right_gradient]) {
            observations.insert(name, values(value));
        }
    }
    let function = block_scaled_dot::<ProjectedContext<Session, ArrayType>>(nvfp4)?;
    let traced: TracedProgram<(ArrayType, ArrayType, ArrayType), (ArrayType, ArrayType, ArrayType)> = trace(
        move |(left, right, seed): (ArrayTracer, ArrayTracer, ArrayTracer)| {
            let (output, pullback) = differentiate_at((left, right))
                .vjp(|(left, right)| function.call(left, right, None, None, None, None))
                .unwrap();
            let (left_gradient, right_gradient) = pullback.apply_materialized(seed).unwrap();
            (output, left_gradient, right_gradient)
        },
        (
            ArrayType::new_static(DataType::F32, [2, 4, 32]),
            ArrayType::new_static(DataType::F32, [2, 32, 8]),
            ArrayType::new_static(DataType::F32, [2, 4, 8]),
        ),
    )?;
    Ok(DifferentialObservation {
        schema: SCHEMA,
        case_id: "block_scaled_dot".into(),
        observations,
        staging: None,
        stablehlo: Some(traced.to_rendered_mlir("main", &ProgramLoweringOptions::new())?),
    })
}

/// Emits the portable rank-3 MQA attention surface plus its semantic StableHLO composition.
fn emit_dot_product_attention() -> Result<DifferentialObservation, Box<dyn Error>> {
    let query_type = ArrayType::new_static(DataType::F32, [2, 2, 1]);
    let key_value_type = ArrayType::new_static(DataType::F32, [2, 1, 1]);
    let bias_type = ArrayType::scalar(DataType::F32);
    let mask_type = ArrayType::new_static(DataType::Boolean, [2, 2]);
    let lengths_type = ArrayType::new_static(DataType::I32, [1]);
    let configuration = AttentionConfiguration::new().with_scale(1.0).with_causal(true).with_local_window((1, 0));
    let inputs = AttentionInputs {
        query: CoreArray::from_elements::<f32>(query_type.clone(), &[0.0; 4])?,
        key: CoreArray::from_elements::<f32>(key_value_type.clone(), &[0.0; 2])?,
        value: CoreArray::from_elements::<f32>(key_value_type.clone(), &[3.0, 9.0])?,
        bias: Some(CoreArray::from_elements::<f32>(bias_type.clone(), &[0.0])?),
        mask: Some(CoreArray::from_elements(mask_type.clone(), &[true, false, false, true])?),
        query_sequence_lengths: Some(CoreArray::from_elements(lengths_type.clone(), &[2i32])?),
        key_value_sequence_lengths: Some(CoreArray::from_elements(lengths_type.clone(), &[2i32])?),
        dropout_state: None,
    };
    let (output, residual) = dot_product_attention::<EagerContext<CoreArray, ArrayOperation<CoreArray>>>(configuration)
        .call_with_residual(inputs)?;
    let values = |value: CoreArray| vec![value.to_f64s().into_iter().map(|value| value as f32).collect::<Vec<_>>()];
    let gqa_query_type = ArrayType::new_static(DataType::F32, [1, 2, 4, 1]);
    let gqa_key_value_type = ArrayType::new_static(DataType::F32, [1, 3, 2, 1]);
    let gqa_output = dot_product_attention::<EagerContext<CoreArray, ArrayOperation<CoreArray>>>(
        AttentionConfiguration::new()
            .with_local_window((1, 1))
            .with_implementation(AttentionImplementation::Portable),
    )
    .call(AttentionInputs {
        query: CoreArray::from_elements::<f32>(gqa_query_type, &[0.0; 8])?,
        key: CoreArray::from_elements::<f32>(gqa_key_value_type.clone(), &[0.0; 6])?,
        value: CoreArray::from_elements::<f32>(gqa_key_value_type, &[1.0, 10.0, 2.0, 20.0, 4.0, 40.0])?,
        bias: None,
        mask: None,
        query_sequence_lengths: None,
        key_value_sequence_lengths: Some(CoreArray::from_elements(lengths_type.clone(), &[2i32])?),
        dropout_state: None,
    })?;
    let observations = BTreeMap::from([
        ("output", values(output)),
        ("residual", values(residual)),
        ("rank_four_gqa", values(gqa_output)),
    ]);
    let attention = dot_product_attention::<ProjectedContext<Session, ArrayType>>(configuration);
    let traced: TracedProgram<
        (ArrayType, ArrayType, ArrayType, ArrayType, ArrayType, ArrayType, ArrayType),
        (ArrayType, ArrayType),
    > = trace(
        move |(query, key, value, bias, mask, query_sequence_lengths, key_value_sequence_lengths): (
            ArrayTracer,
            ArrayTracer,
            ArrayTracer,
            ArrayTracer,
            ArrayTracer,
            ArrayTracer,
            ArrayTracer,
        )| {
            attention
                .call_with_residual(AttentionInputs {
                    query,
                    key,
                    value,
                    bias: Some(bias),
                    mask: Some(mask),
                    query_sequence_lengths: Some(query_sequence_lengths),
                    key_value_sequence_lengths: Some(key_value_sequence_lengths),
                    dropout_state: None,
                })
                .unwrap()
        },
        (query_type, key_value_type.clone(), key_value_type, bias_type, mask_type, lengths_type.clone(), lengths_type),
    )?;
    Ok(DifferentialObservation {
        schema: SCHEMA,
        case_id: "dot_product_attention".into(),
        observations,
        staging: None,
        stablehlo: Some(traced.to_rendered_mlir("main", &ProgramLoweringOptions::new())?),
    })
}

/// Emits dynamic slicing values at negative and out-of-range starts under both negative-index policies, plus the
/// StableHLO of a traced dynamic slice whose signed start wraps before the native clamp.
fn emit_negative_dynamic_slice() -> Result<DifferentialObservation, Box<dyn Error>> {
    let vector = CoreArray::vector(vec![10.0f32, 20.0, 30.0, 40.0])?;
    let update = CoreArray::vector(vec![1.0f32, 2.0])?;
    let start = |value: i32| -> Result<CoreArray, ProgramError> { CoreArray::scalar(value) };
    let values = |value: CoreArray| vec![value.to_f64s().into_iter().map(|value| value as f32).collect::<Vec<_>>()];
    let observations = BTreeMap::from([
        ("slice_minus_one", values(vector.dynamic_slice(&[start(-1)?], &[2])?)),
        ("slice_minus_nine", values(vector.dynamic_slice(&[start(-9)?], &[2])?)),
        ("slice_past_end", values(vector.dynamic_slice(&[start(3)?], &[2])?)),
        ("slice_minus_one_clamp_only", values(vector.dynamic_slice_with_negative_indices(&[start(-1)?], &[2], false)?)),
        ("update_minus_one", values(vector.dynamic_update_slice(&update, &[start(-1)?])?)),
        ("update_minus_nine", values(vector.dynamic_update_slice(&update, &[start(-9)?])?)),
        (
            "update_minus_one_clamp_only",
            values(vector.dynamic_update_slice_with_negative_indices(&update, &[start(-1)?], false)?),
        ),
    ]);
    let traced: TracedProgram<(ArrayType, ArrayType), ArrayType> = trace(
        |(input, start): (ArrayTracer, ArrayTracer)| input.dynamic_slice(&[start], &[2]).unwrap(),
        (ArrayType::new_static(DataType::F32, [4]), ArrayType::scalar(DataType::I32)),
    )?;
    Ok(DifferentialObservation {
        schema: SCHEMA,
        case_id: "negative_dynamic_slice".into(),
        observations,
        staging: None,
        stablehlo: Some(traced.to_rendered_mlir("main", &ProgramLoweringOptions::new())?),
    })
}

/// Emits the value and gradients of a `condition` whose predicate varies across the devices of a manual region.
///
/// Each device of a four-device `x` mesh holds one element of `values = [1, -2, 3, -4]` and the replicated
/// `weight = [2]`. Each device takes the `true` branch, `weight * values`, when its element is positive and the
/// `false` branch, `values`, otherwise, and the result is summed over the mesh. [`Condition::condition`] varies the
/// invariant weight before the branches, so the gradient of the weight is summed across devices after the transposed
/// condition rather than inside the branch that only some devices take. The value is `2 - 2 + 6 - 4 = 2`, the weight
/// gradient is the sum of the positive elements, `4`, and the values gradient is `[2, 1, 2, 1]`.
fn emit_condition_varying_predicate_gradient() -> Result<DifferentialObservation, Box<dyn Error>> {
    let (client, device_mesh, sharded) = collective_runtime()?;
    let mesh = device_mesh.logical_mesh().clone();
    let replicated = Sharding::replicated(mesh.clone(), 1);
    let traced: TracedProgram<Vec<ArrayType>, Vec<ArrayType>> = trace(
        {
            let replicated = replicated.clone();
            let sharded = sharded.clone();
            move |inputs: Vec<ArrayTracer>| {
                let (value, gradients) = inputs[0]
                    .clone()
                    .into_value()
                    .domain()
                    .differentiate_at((inputs[0].clone().into_value(), inputs[1].clone().into_value()))
                    .value_and_gradient(|(weight, values)| {
                        let weight = ValueProjection::<ArrayType>::into_projected(weight)?;
                        let values = ValueProjection::<ArrayType>::into_projected(values)?;
                        Ok(shard_map(
                            |(weight, values): (ArrayTracer, ArrayTracer)| {
                                let sum = values.reduce(&[0], ReductionKind::Sum)?;
                                let predicate = sum.compare(&sum.zero_like()?, ComparisonDirection::GreaterThan)?;
                                let mut outputs = predicate.into_value().condition(
                                    |inputs| {
                                        let weight = ValueProjection::<ArrayType>::into_projected(inputs[0].clone())?;
                                        let values = ValueProjection::<ArrayType>::into_projected(inputs[1].clone())?;
                                        Ok(vec![(weight * values).into_value()])
                                    },
                                    |inputs| Ok(vec![inputs[1].clone()]),
                                    vec![weight.into_value(), values.into_value()],
                                )?;
                                ValueProjection::<ArrayType>::into_projected(outputs.remove(0))?
                                    .reduce(&[0], ReductionKind::Sum)?
                                    .parallel_reduce(ReductionKind::Sum, "x")
                            },
                            (weight, values),
                            mesh.clone(),
                            (replicated.clone(), sharded.clone()),
                            Sharding::replicated(mesh.clone(), 0),
                            ShardMapOptions::new(),
                        )
                        .unwrap()
                        .into_value())
                    })
                    .unwrap();
                vec![
                    ValueProjection::<ArrayType>::into_projected(value).unwrap(),
                    ValueProjection::<ArrayType>::into_projected(gradients.0).unwrap(),
                    ValueProjection::<ArrayType>::into_projected(gradients.1).unwrap(),
                ]
            }
        },
        vec![ArrayType::new_static(DataType::F32, [1]), ArrayType::new_static(DataType::F32, [4])],
    )?;
    let stablehlo = traced.to_rendered_mlir("main", &ProgramLoweringOptions::new())?;
    let outputs = execute_collective_inputs(
        client,
        device_mesh,
        stablehlo.as_str(),
        &[
            (replicated, &[1], &[1], &vec![vec![2.0f32]; 4]),
            (sharded, &[4], &[1], &[vec![1.0f32], vec![-2.0], vec![3.0], vec![-4.0]]),
        ],
        &[vec![], vec![1], vec![1]],
    )?;
    // The value and the weight gradient are replicated, so every participant must hold the same one.
    for (participant, output) in outputs.iter().enumerate() {
        if output[0] != outputs[0][0] || output[1] != outputs[0][1] {
            return Err(format!("participant {participant} disagrees on a replicated output: {output:?}").into());
        }
    }
    Ok(DifferentialObservation {
        schema: SCHEMA,
        case_id: "condition_varying_predicate_gradient".into(),
        observations: BTreeMap::from([
            ("value", vec![outputs[0][0].clone()]),
            ("weight_gradient", vec![outputs[0][1].clone()]),
            ("values_gradient", vec![outputs.iter().flat_map(|output| output[2].clone()).collect()]),
        ]),
        staging: Some(StagingObservation::Supported { output_type: "f32[1]".to_string() }),
        stablehlo: Some(stablehlo),
    })
}

/// Emits the values and placements of fused and saved derivatives on several CPU devices.
fn emit_placement_forward_derivatives() -> Result<DifferentialObservation, Box<dyn Error>> {
    let (client, devices, _) = collective_runtime()?;
    let devices = devices.devices();
    let session = Session::builder().client(client).build()?;
    let shape = ArrayType::new_static(DataType::F32, [2]);
    let upload = |values: &[f32]| Array::from_host_buffer(&session, shape.clone(), None, None, values_to_bytes(values));
    let mesh = LogicalMesh::new(vec![MeshAxis::new("source", 1, MeshAxisType::Explicit)?])?;
    let source = Placement::new(DeviceMesh::new(mesh.clone(), vec![devices[1]])?, Sharding::replicated(mesh, 1))?;
    let plain_input = upload(&[1., 2.])?;
    let input = plain_input.place(&source, None)?;
    let movable = upload(&[3., 4.])?;
    let committed = movable.place(&devices[0], None)?;
    let sharded = "f32[2][sharding={mesh<['source'=1:explicit]>, [{}]}]";
    let sharded_host = format!("{sharded}@Host[Pinned]");
    let host = "f32[2]@Host[Pinned]";
    let tangent_error = |actual: &str, required: &str| {
        ProgramError::Type(TypeError::invalid(format!(
            "tangent type {actual} does not match type {required} required by primal type {required}",
        )))
    };

    let split = |result: Result<(Array, Array), DifferentiationError>| match result {
        Ok((primal, tangent)) => (Ok(primal), Ok(tangent)),
        Err(error) => {
            let error = ProgramError::from(error);
            (Err(error.clone()), Err(error))
        }
    };
    let add_committed_rejected =
        match differentiate_at(input.clone()).jvp(committed.clone(), |x| x.add(&x)).map_err(ProgramError::from) {
            Ok(_) => false,
            Err(error) if error == tangent_error("f32[2]", sharded) => true,
            Err(error) => return Err(error.into()),
        };
    let (add_fused_primal, add_fused_tangent) =
        split(differentiate_at(input.clone()).jvp(movable.clone(), |x| x.add(&x)));
    let (add_saved_primal, add_saved) = differentiate_at(input.clone()).linearize(|x| x.add(&x))?;
    let add_saved_movable_tangent = add_saved.apply(movable.clone());
    let add_saved_committed_tangent = add_saved.apply(committed);

    let fixed_tangent = movable.place(&devices[1], None)?;
    let (movable_fused_primal, movable_fused_tangent) =
        split(differentiate_at(plain_input.clone()).jvp(fixed_tangent.clone(), |value| value.add(&value)));
    let (movable_saved_primal, movable_saved) =
        differentiate_at(plain_input.clone()).linearize(|value| value.add(&value))?;
    let movable_saved_tangent = movable_saved.apply(fixed_tangent);

    let anchored = (plain_input.place(&devices[1], None)?, plain_input);
    let tangents = (movable.place(&devices[2], None)?, movable.clone());
    let (anchor_fused_primal, anchor_fused_tangent) = split(
        differentiate_at(anchored.clone()).jvp(tangents.clone(), |(fixed, value)| fixed.stop_gradient()?.add(&value)),
    );
    let (anchor_saved_primal, anchor_saved) =
        differentiate_at(anchored).linearize(|(fixed, value)| fixed.stop_gradient()?.add(&value))?;
    let anchor_saved_tangent = anchor_saved.apply(tangents);

    let pinned = Memory::Host { pinned: true };
    let (memory_put_fused_primal, memory_put_fused_tangent) =
        split(differentiate_at(input.clone()).jvp(movable.clone(), |x| x.place(&pinned, None)));
    let (memory_put_saved_primal, memory_put_saved) =
        differentiate_at(input.clone()).linearize(|x| x.place(&pinned, None))?;
    let memory_put_saved_tangent = memory_put_saved.apply(movable.clone());

    // Build pinned inputs independently so a rejection in the memory-only derivative leaves the device-put cases live.
    let host_primal = input.place(&pinned, None)?;
    let host_tangent = movable.place(&pinned, None)?;
    let destination = devices[2];
    let (device_put_fused_primal, device_put_fused_tangent) =
        split(differentiate_at(host_primal.clone()).jvp(host_tangent.clone(), |x| {
            let placed = x.place(&destination, None)?;
            placed.add(&placed)
        }));
    let (device_put_saved_primal, device_put_saved) = differentiate_at(host_primal).linearize(|x| {
        let placed = x.place(&destination, None)?;
        placed.add(&placed)
    })?;
    let device_put_saved_tangent = device_put_saved.apply(host_tangent);

    let arrays = [
        ("add_fused_primal", add_fused_primal),
        ("add_fused_tangent", add_fused_tangent),
        ("add_saved_primal", Ok(add_saved_primal)),
        ("add_saved_movable_tangent", add_saved_movable_tangent),
        ("add_saved_committed_tangent", add_saved_committed_tangent),
        ("movable_primal_fused_primal", movable_fused_primal),
        ("movable_primal_fused_tangent", movable_fused_tangent),
        ("movable_primal_saved_primal", Ok(movable_saved_primal)),
        ("movable_primal_saved_tangent", movable_saved_tangent),
        ("stop_gradient_fused_primal", anchor_fused_primal),
        ("stop_gradient_fused_tangent", anchor_fused_tangent),
        ("stop_gradient_saved_primal", Ok(anchor_saved_primal)),
        ("stop_gradient_saved_tangent", anchor_saved_tangent),
        ("memory_put_fused_primal", memory_put_fused_primal),
        ("memory_put_fused_tangent", memory_put_fused_tangent),
        ("memory_put_saved_primal", Ok(memory_put_saved_primal)),
        ("memory_put_saved_tangent", memory_put_saved_tangent),
        ("device_put_fused_primal", device_put_fused_primal),
        ("device_put_fused_tangent", device_put_fused_tangent),
        ("device_put_saved_primal", Ok(device_put_saved_primal)),
        ("device_put_saved_tangent", device_put_saved_tangent),
    ];
    let mut observations =
        BTreeMap::from([("add_fused_committed_rejected", vec![vec![f32::from(u8::from(add_committed_rejected))]])]);
    for (name, result) in arrays {
        let array = match result {
            Ok(array) => array,
            Err(error) => {
                let pushforward_error = |actual, required| {
                    ProgramError::MalformedProgram(format!(
                        "pushforward tangent 0 has type {actual} but its primal boundary requires tangent type {required}",
                    ))
                };
                let expected = match name {
                    "add_fused_primal" | "add_fused_tangent" => {
                        ProgramError::custom(LoweringError::MeshTopologyMismatch {
                            expected: LogicalMesh::single_device(),
                            actual: source.mesh().logical_mesh().clone(),
                        })
                    }
                    "add_saved_committed_tangent" => pushforward_error("f32[2]", sharded),
                    "memory_put_fused_primal"
                    | "memory_put_fused_tangent"
                    | "device_put_fused_primal"
                    | "device_put_fused_tangent" => tangent_error(host, &sharded_host),
                    "memory_put_saved_tangent" => ProgramError::Type(TypeError::invalid(format!(
                        "encountered output type {host} which is incompatible with the region's declared type {sharded_host}",
                    ))),
                    "device_put_saved_tangent" => pushforward_error(host, &sharded_host),
                    _ => return Err(error.into()),
                };
                if error != expected {
                    return Err(error.into());
                }
                // Zero observation rows encode a checked rejection. Successful arrays always have a placement row.
                observations.insert(name, Vec::new());
                continue;
            }
        };
        let [device] = array.mesh().devices() else {
            return Err(format!("expected one device for `{name}`").into());
        };
        let memory = match array.r#type().memory() {
            Memory::Device => 0.,
            Memory::Host { pinned: true } => 1.,
            Memory::Host { pinned: false } => 2.,
        };
        let values = array.copy_to_host()?.elements::<f32>()?;
        // Keep placement in a second row of the existing numeric observation format.
        let placement = vec![device.id() as f32, f32::from(u8::from(array.is_committed())), memory];
        observations.insert(name, vec![values, placement]);
    }
    Ok(DifferentialObservation {
        schema: SCHEMA,
        case_id: "placement_forward_derivatives".into(),
        observations,
        staging: None,
        stablehlo: None,
    })
}

/// Parses selected case IDs, emits deterministic JSON records, and returns an error for an unknown case.
fn run(arguments: &[String]) -> Result<(), Box<dyn Error>> {
    let cases = DifferentialCase::registry();
    let mut requested = Vec::new();
    let mut list = false;
    let mut suite = None;
    let mut worker_rank = None;
    let mut coordinator = None;
    let mut index = 0;
    while index < arguments.len() {
        match arguments[index].as_str() {
            "--list" => {
                list = true;
                index += 1;
            }
            "--suite"
                if index + 1 < arguments.len()
                    && matches!(
                        arguments[index + 1].as_str(),
                        "collectives" | "rematerialization" | "cuda-collectives" | "cuda-distributed-collectives"
                    ) =>
            {
                suite = Some(arguments[index + 1].as_str());
                index += 2;
            }
            "--distributed-worker" if index + 1 < arguments.len() => {
                worker_rank = Some(arguments[index + 1].parse::<usize>()?);
                index += 2;
            }
            "--coordinator" if index + 1 < arguments.len() => {
                coordinator = Some(arguments[index + 1].as_str());
                index += 2;
            }
            "--case" if index + 1 < arguments.len() => {
                requested.push(arguments[index + 1].as_str());
                index += 2;
            }
            argument => {
                return Err(format!(
                    "expected `--list`, `--case CASE_ID`, or `--suite SUITE`, `--distributed-worker RANK`, or \
                    `--coordinator ADDRESS` but got `{argument}`"
                )
                .into());
            }
        }
    }
    if list {
        if !requested.is_empty() || worker_rank.is_some() || coordinator.is_some() {
            return Err("`--list` cannot be combined with `--case` or distributed worker options".into());
        }
        for case in cases.iter().filter(|case| suite.is_none() || suite == case.suite.name()) {
            println!("{}", case.case_id);
        }
        if suite.is_none() || suite == Some("collectives") {
            for case in collectives::CollectiveCase::registry()? {
                println!("{}", case.id());
            }
        }
        if suite == Some("cuda-collectives") {
            for case in ragged::RaggedCase::registry()? {
                println!("{}", case.id());
            }
        }
        if suite == Some("cuda-distributed-collectives") {
            for case in distributed_collectives::DistributedCollectiveCase::registry()? {
                println!("{}", case.id());
            }
        }
        return Ok(());
    }
    if let Some(rank) = worker_rank {
        if suite.is_some_and(|suite| suite != "cuda-distributed-collectives") {
            return Err("distributed workers require suite `cuda-distributed-collectives`".into());
        }
        let coordinator = coordinator.ok_or("distributed workers require `--coordinator ADDRESS`")?;
        let mut records = distributed_collectives::run_worker(rank, coordinator, &requested)?;
        records.sort_by(|left, right| left.case_id.cmp(&right.case_id));
        println!("{}", serde_json::to_string_pretty(&records)?);
        return Ok(());
    }
    if coordinator.is_some() {
        return Err("`--coordinator` requires `--distributed-worker RANK`".into());
    }
    let distributed_cases = distributed_collectives::DistributedCollectiveCase::registry()?;
    if suite == Some("cuda-distributed-collectives")
        || requested.iter().any(|id| distributed_cases.iter().any(|case| case.id() == *id))
    {
        return Err("suite `cuda-distributed-collectives` requires the two-process launcher or \
            `--distributed-worker RANK --coordinator ADDRESS`"
            .into());
    }
    let collective_cases = collectives::CollectiveCase::registry()?;
    let ragged_cases = ragged::RaggedCase::registry()?;
    let requested = if requested.is_empty() {
        cases
            .iter()
            .filter(|case| suite.is_none() || suite == case.suite.name())
            .map(|case| case.case_id)
            .chain(
                collective_cases
                    .iter()
                    .filter(|_| suite.is_none() || suite == Some("collectives"))
                    .map(|case| case.id()),
            )
            .chain(ragged_cases.iter().filter(|_| suite == Some("cuda-collectives")).map(|case| case.id()))
            .collect()
    } else {
        requested
    };
    let mut records = Vec::new();
    for case_id in requested {
        if let Some(case) = cases.iter().find(|case| case.case_id == case_id) {
            if let Some(suite) = suite.filter(|suite| Some(*suite) != case.suite.name()) {
                return Err(format!("case `{case_id}` is not in suite `{suite}`").into());
            }
            records.push((case.emit)()?);
        } else if let Some(case) = collective_cases.iter().find(|case| case.id() == case_id) {
            if let Some(suite) = suite.filter(|suite| *suite != "collectives") {
                return Err(format!("case `{case_id}` is not in suite `{suite}`").into());
            }
            records.push(case.emit().map_err(|error| format!("collective case `{case_id}` failed: {error}"))?);
        } else if let Some(case) = ragged_cases.iter().find(|case| case.id() == case_id) {
            if let Some(suite) = suite.filter(|suite| *suite != "cuda-collectives") {
                return Err(format!("case `{case_id}` is not in suite `{suite}`").into());
            }
            records.push(case.emit().map_err(|error| format!("CUDA collective case `{case_id}` failed: {error}"))?);
        } else {
            return Err(format!("unknown differential-testing case `{case_id}`").into());
        }
    }
    records.sort_by(|left, right| left.case_id.cmp(&right.case_id));
    println!("{}", serde_json::to_string_pretty(&records)?);
    Ok(())
}

/// Runs the cases selected by the command line arguments and exits with status 1 after printing the error when running
/// them fails.
fn main() {
    if let Err(error) = run(&env::args().skip(1).collect::<Vec<_>>()) {
        eprintln!("{error}");
        std::process::exit(1);
    }
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;

    use super::*;

    #[test]
    fn test_differential_case_registry() {
        assert_eq!(
            DifferentialCase::registry().into_iter().map(|case| case.case_id).collect::<Vec<_>>(),
            vec![
                "grouped_shape_changing_collectives",
                "pshuffle",
                "pswapaxes",
                "data_dependent_prefix_take",
                "scaled_dot_and_matmul",
                "block_scaled_dot",
                "dot_product_attention",
                "negative_dynamic_slice",
                "condition_varying_predicate_gradient",
                "placement_forward_derivatives",
                "rematerialization_nothing_saveable",
                "rematerialization_everything_saveable",
                "rematerialization_dots_saveable",
                "rematerialization_dots_with_no_batch_dims_saveable",
                "rematerialization_save_only_these_names",
                "rematerialization_save_any_names_but_these",
                "rematerialization_save_from_both_policies",
                "rematerialization_save_and_offload_only_these_names",
                "rematerialization_dots_saveable_call",
                "rematerialization_dots_saveable_composite",
                "rematerialization_dots_saveable_condition",
                "rematerialization_dots_saveable_scan",
                "rematerialization_dots_saveable_nested_scan",
                "rematerialization_dots_saveable_condition_in_scan",
                "rematerialization_dots_saveable_known_condition",
                "rematerialization_dots_saveable_known_scan",
                "rematerialization_dots_saveable_known_composite",
                "rematerialization_offloaded_known_scan",
                "rematerialization_offloaded_carried_scan",
                "rematerialization_nested_policies",
            ],
        );
        assert_eq!(
            DifferentialCase::registry().into_iter().map(|case| case.suite.name()).collect::<Vec<_>>(),
            [[Some("collectives"); 3].as_slice(), &[None; 7], &[Some("rematerialization"); 20]].concat(),
        );
    }

    #[test]
    fn test_emit_data_dependent_prefix_take() {
        assert_eq!(
            emit_data_dependent_prefix_take().unwrap(),
            DifferentialObservation {
                schema: SCHEMA,
                case_id: "data_dependent_prefix_take".into(),
                observations: BTreeMap::from(
                    [("two_matches", vec![vec![10.0, 20.0]]), ("zero_matches", vec![vec![]]),]
                ),
                staging: Some(StagingObservation::Supported { output_type: "f32[count]".to_string() }),
                stablehlo: None,
            },
        );
    }

    #[test]
    fn test_run_rejects_unknown_argument() {
        assert_eq!(
            run(&["--verbose".into()]).unwrap_err().to_string(),
            "expected `--list`, `--case CASE_ID`, or `--suite SUITE`, `--distributed-worker RANK`, or \
             `--coordinator ADDRESS` but got `--verbose`",
        );
    }

    #[test]
    fn test_run_rejects_list_with_case() {
        assert_eq!(
            run(&["--list".into(), "--case".into(), "pshuffle".into()]).unwrap_err().to_string(),
            "`--list` cannot be combined with `--case` or distributed worker options",
        );
    }

    #[test]
    fn test_run_rejects_unknown_case() {
        assert_eq!(
            run(&["--case".into(), "missing".into()]).unwrap_err().to_string(),
            "unknown differential-testing case `missing`",
        );
    }

    #[test]
    fn test_run_rejects_case_outside_rematerialization_suite() {
        assert_eq!(
            run(&["--suite".into(), "rematerialization".into(), "--case".into(), "pshuffle".into()])
                .unwrap_err()
                .to_string(),
            "case `pshuffle` is not in suite `rematerialization`",
        );
        assert_eq!(
            run(&["--suite".into(), "rematerialization".into(), "--case".into(), "collective_gather_1_untiled".into()])
                .unwrap_err()
                .to_string(),
            "case `collective_gather_1_untiled` is not in suite `rematerialization`",
        );
    }

    #[test]
    fn test_run_rejects_case_outside_suite() {
        assert_eq!(
            run(&["--suite".into(), "collectives".into(), "--case".into(), "dot_product_attention".into()])
                .unwrap_err()
                .to_string(),
            "case `dot_product_attention` is not in suite `collectives`",
        );
    }

    #[test]
    fn test_run_rejects_cuda_case_in_cpu_suite() {
        assert_eq!(
            run(&["--suite".into(), "collectives".into(), "--case".into(), "cuda_ragged_seed_holes_i32".into()])
                .unwrap_err()
                .to_string(),
            "case `cuda_ragged_seed_holes_i32` is not in suite `collectives`",
        );
    }

    #[test]
    fn test_run_rejects_cpu_case_in_cuda_suite() {
        assert_eq!(
            run(&["--suite".into(), "cuda-collectives".into(), "--case".into(), "collective_gather_1_untiled".into()])
                .unwrap_err()
                .to_string(),
            "case `collective_gather_1_untiled` is not in suite `cuda-collectives`",
        );
    }

    #[cfg(not(feature = "cuda-13"))]
    #[test]
    fn test_run_requires_cuda_feature() {
        assert_eq!(
            run(&["--suite".into(), "cuda-collectives".into()]).unwrap_err().to_string(),
            "CUDA collective case `cuda_ragged_seed_holes_i32` failed: suite `cuda-collectives` requires the `cuda-13` \
             Cargo feature",
        );
    }

    #[test]
    fn test_run_requires_distributed_worker() {
        assert_eq!(
            run(&["--suite".into(), "cuda-distributed-collectives".into()]).unwrap_err().to_string(),
            "suite `cuda-distributed-collectives` requires the two-process launcher or `--distributed-worker RANK \
             --coordinator ADDRESS`",
        );
    }

    #[test]
    fn test_run_requires_distributed_coordinator() {
        assert_eq!(
            run(&["--distributed-worker".into(), "0".into()]).unwrap_err().to_string(),
            "distributed workers require `--coordinator ADDRESS`",
        );
    }

    #[test]
    fn test_run_rejects_distributed_options_with_cpu_suite() {
        assert_eq!(
            run(&["--suite".into(), "collectives".into(), "--distributed-worker".into(), "0".into()])
                .unwrap_err()
                .to_string(),
            "distributed workers require suite `cuda-distributed-collectives`",
        );
    }
}
