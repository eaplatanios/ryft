use std::borrow::Cow;
use std::cell::RefCell;
use std::collections::{BTreeSet, HashMap, HashSet};
use std::rc::Rc;
use std::sync::Arc;

use sha2::{Digest, Sha256};

use ryft_core::macros::check_count;
use ryft_core::{
    ArrayType, AtomId, BroadcastOperation, CallOperation, DataType, DeviceMesh, Dimension, DotInputPrecision,
    EagerContext, EffectClass, EffectClasses, ErasedOperation, ExternalReferenceBinding, FlatProgram, GuardOperation,
    Instruction, Layout, LogicalMesh, Memory, MeshAxisType, Parameterized, PlaceOperation, PlacementRequest, Program,
    ProgramError, Region as CoreRegion, RegionId, RegionPlacementRequests, RegionRef, RegionRole, RequestedPlacement,
    SCAN_OPERATION_NAME, ScanOperation, Shape, Sharding, ShardingDimension, StopGradientOperation, TagOperation,
    TransferToMemoryOperation, Type as CoreType, Typed, TypedProgram, UnreducedKind, Value,
};
use ryft_mlir::dialects::{func, shardy, stable_hlo};
use ryft_mlir::{
    Attribute, Block, BlockRef, Context as MlirContext, DetachedBlock, Error as MlirError, Location, LocationRef,
    OpRef, Operation as MlirOperation, OperationPrintingFlags, OperationRef, OperationResultRef, Region,
    StringAttributeRef, SymbolVisibility, TensorTypeRef, Type as MlirType, TypeAndAttributes, Value as MlirValue,
    ValueAndAttributes, ValueRef, WalkOrder, WalkResult,
};

use crate::arrays::host::ReductionChange;
use crate::arrays::retained::SessionConstant;
use crate::devices::MemoryExtension;
use crate::lowering::contexts::{
    InstructionLoweringRuleContext, LoweringContext, PrivateFunction, PrivateFunctionBody, PrivateFunctionProgram,
    ProgramLoweringContext,
};
use crate::lowering::effects::EffectTokens;
use crate::lowering::operations::ProgramLoweringOperation;
use crate::lowering::rules::{LoweringRule, LoweringRules};
use crate::lowering::sharding::{
    LogicalMeshExtension, OpenDimensions, SHARDY_MESH_SYMBOL_NAME, ShardingExtension,
    lower_host_callbacks_on_first_device, validate_declared_pending_reduction, validate_partial_completion,
    validate_pending_reduction_change,
};
use crate::lowering::types::{ArrayTypeLoweringExtension, TypeLoweringExtension};
use crate::lowering::values::ValueRefExtension;
use crate::lowering::{LoweringError, RaggedDotLoweringStrategy};
use crate::operations::calls::{NamedFunctionKey, register_shared_call_functions};
use crate::{
    BoundarySide, CompilationError, Constant, Error, ORDERED_IO_RUNTIME_IDENTIFIER, RuntimeRequirement, ToPjrt, Type,
    normalize_runtime_requirements,
};

/// StableHLO/Shardy MLIR module that a staged [`Program`] lowers to, paired with what executing it requires.
#[derive(Clone, Debug)]
pub struct MlirProgram {
    /// Textual StableHLO/Shardy module of this [`MlirProgram`].
    stable_hlo: String,

    /// Mapping from the logical inputs and outputs of the entry function to executable slots.
    boundary_mapping: BoundaryMapping,

    /// Canonical runtime contracts required by emitted calls and synthesized checks.
    runtime_requirements: Arc<[RuntimeRequirement]>,

    /// Module mesh that every sharding and `shard_map` boundary of the module refers to, or `None` when the module
    /// declares no mesh. Compilation checks it against the topology of the device mesh that it targets.
    mesh: Option<LogicalMesh>,

    /// Target platforms that the module was lowered for, in the order of the platform index, or none when it was
    /// lowered without a target platform.
    platforms: Arc<[String]>,

    /// Whether the donation of each public input cannot be used, or empty when no public input is donated.
    /// Refer to [`Self::unusable_donations`] for more information.
    unusable_donations: Arc<[bool]>,

    /// SHA-256 digest of the textual module without debug information. Refer to [`Self::digest`] for more information.
    digest: [u8; 32],
}

impl MlirProgram {
    /// Pairs the rendered `stable_hlo` module with the entry function's `boundary_mapping`, its canonical
    /// `runtime_requirements`, its module `mesh`, the target `platforms` that it was lowered for, the flags of the
    /// public inputs whose donations it cannot use, and the `digest` of its rendering without debug information.
    #[inline]
    pub(crate) fn new(
        stable_hlo: String,
        boundary_mapping: BoundaryMapping,
        runtime_requirements: Arc<[RuntimeRequirement]>,
        mesh: Option<LogicalMesh>,
        platforms: Arc<[String]>,
        unusable_donations: Arc<[bool]>,
        digest: [u8; 32],
    ) -> Self {
        Self { stable_hlo, boundary_mapping, runtime_requirements, mesh, platforms, unusable_donations, digest }
    }

    /// Returns the rendered StableHLO module of this [`MlirProgram`].
    #[inline]
    pub fn stable_hlo(&self) -> &str {
        &self.stable_hlo
    }

    /// Returns the mapping from the logical inputs and outputs of the entry function to executable slots.
    #[inline]
    pub fn boundary_mapping(&self) -> &BoundaryMapping {
        &self.boundary_mapping
    }

    /// Returns the canonical runtime contracts required by emitted calls and synthesized checks.
    #[inline]
    pub fn runtime_requirements(&self) -> &[RuntimeRequirement] {
        &self.runtime_requirements
    }

    /// Returns the module mesh that every sharding and `shard_map` boundary of the module refers to, or `None` when
    /// the module declares no mesh. Compilation checks it against the topology of the device mesh that it targets.
    #[inline]
    pub fn mesh(&self) -> Option<&LogicalMesh> {
        self.mesh.as_ref()
    }

    /// Returns the target platforms that the module was lowered for, or none when it was lowered without a target
    /// platform. The entry function of a module for several platforms takes a platform index as its last input (refer
    /// to [`BoundaryMapping::platform_index_input_index`]), whose value is the position of the platform
    /// that executes the module in these platforms.
    #[inline]
    pub fn platforms(&self) -> &[String] {
        &self.platforms
    }

    /// Returns, for each public input, whether lowering ignored its requested donation, or an empty slice when no
    /// public input was donated. Only static device arrays with an executable input slot can be donated. External
    /// reference states and inputs with no compatible output are excluded. When sharding is open across several
    /// devices or just one side of a compatible pair requests automatic layout, lowering offers the input to XLA,
    /// which decides whether to reuse its buffer after choosing the sharding and layout.
    #[inline]
    pub fn unusable_donations(&self) -> &[bool] {
        &self.unusable_donations
    }

    /// Returns the SHA-256 digest of the rendering of the module without debug information, which is the digest of
    /// [`Self::stable_hlo`] itself unless that text prints the locations of a program with provenance. Locations
    /// only feed the metadata of the compiled executable, not its code, so persistent compilation cache keys use
    /// this digest, which lowerings that differ only in provenance share.
    #[inline]
    pub fn digest(&self) -> &[u8; 32] {
        &self.digest
    }

    /// Returns the rendered StableHLO module of this lowering, consuming it.
    #[inline]
    pub fn into_stable_hlo(self) -> String {
        self.stable_hlo
    }

    /// Consumes this [`MlirProgram`] and returns its textual module, its entry boundary mapping, and its runtime
    /// requirements. The mapping records whether execution requires the host runtime assertion handler.
    #[inline]
    pub fn into_parts(self) -> (String, BoundaryMapping, Arc<[RuntimeRequirement]>) {
        (self.stable_hlo, self.boundary_mapping, self.runtime_requirements)
    }
}

/// Mapping from logical inputs and outputs to the corresponding slots of an XLA executable. Ryft retains every program
/// input and output in its staged and compiled function metadata. Statically shaped [`DataType::Zero`] leaves carry no
/// runtime payload and are omitted from the StableHLO/PJRT signature, and each mapping stores an executable index for
/// each materialized leaf and `None` for each erased leaf. Dynamically shaped [`DataType::Zero`] leaves deliberately
/// retain private `i1` carriers because the current executable ABI has no independent shape transport. Current XLA
/// compilation may impose stricter limits on dynamic tensors than this projection layer.
///
/// The constructor uses the logical types to compute slot indices and hidden extents. Callers supply the types and
/// sharding annotations separately when projecting them into executable order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BoundaryMapping {
    /// Executable slot index for each flattened logical input, or `None` for an erased input.
    input_mapping: Arc<[Option<usize>]>,

    /// Executable slot index for each flattened logical output, or `None` for an erased output.
    output_mapping: Arc<[Option<usize>]>,

    /// Whether each logical flattened input is erased because the executable never reads it, or empty when every input
    /// is read.
    unread_inputs: Arc<[bool]>,

    /// Hidden scalar inputs that carry the runtime extents of tensors padded to their bounds.
    input_dimensions: Arc<[BoundaryInputDimension]>,

    /// Hidden scalar outputs that report bounded dynamic logical output extents.
    output_dimensions: Arc<[BoundaryOutputDimension]>,

    /// Whether the executable carries the ordered I/O boundary token (i.e., whether the program contains
    /// [`OrderedIo`](EffectClass::OrderedIo) or [`DeviceOrderedIo`](EffectClass::DeviceOrderedIo) effects).
    ordered_io: bool,

    /// Whether every ordered I/O occurrence is [`DeviceOrderedIo`](EffectClass::DeviceOrderedIo), so the boundary token
    /// only needs per-device ordering and the executable may run on several devices.
    device_ordered_io: bool,

    /// Whether the executable contains unordered I/O.
    unordered_io: bool,

    /// Whether lowering emitted a runtime assertion, including synthesized checks.
    requires_assertion_handler: bool,

    /// Whether the executable takes the platform index as its last input, which a module that is lowered for several
    /// target platforms does.
    platform_index: bool,
}

impl BoundaryMapping {
    /// Derives the executable boundary mapping for the provided logical input and output types.
    pub(crate) fn new(input_types: &[ArrayType], output_types: &[ArrayType]) -> Self {
        /// Maps each flattened logical type to its executable array slot. Statically shaped [`DataType::Zero`]
        /// entries receive [`None`]. All other entries get consecutive slots starting at zero, in signature order.
        /// This includes dynamically shaped zeros, whose slots carry their runtime shape.
        fn array_slot_mapping(types: &[ArrayType]) -> Arc<[Option<usize>]> {
            let mut executable_index = 0;
            types
                .iter()
                .map(|r#type| {
                    if r#type.data_type().is_zero() && r#type.static_shape().is_some() {
                        None
                    } else {
                        let index = executable_index;
                        executable_index += 1;
                        Some(index)
                    }
                })
                .collect()
        }

        let input_mapping = array_slot_mapping(input_types);
        let mut executable_input_index = input_mapping.iter().flatten().count();
        let mut input_dimensions = Vec::new();
        for (logical_input_index, input_type) in input_types.iter().enumerate() {
            for (axis, dimension) in input_type.shape().dimensions().iter().enumerate() {
                if dimension.value().is_none() && dimension.upper_bound().is_some() {
                    input_dimensions.push(BoundaryInputDimension { axis, logical_input_index, executable_input_index });
                    executable_input_index += 1;
                }
            }
        }

        let output_mapping = array_slot_mapping(output_types);
        let mut executable_output_index = output_mapping.iter().flatten().count();
        let mut output_dimensions = Vec::new();
        for (logical_output_index, output_type) in output_types.iter().enumerate() {
            for (axis, dimension) in output_type.shape().dimensions().iter().enumerate() {
                if dimension.value().is_none() && dimension.upper_bound().is_some() {
                    output_dimensions.push(BoundaryOutputDimension {
                        axis,
                        logical_output_index,
                        executable_output_index,
                    });
                    executable_output_index += 1;
                }
            }
        }

        Self {
            input_mapping,
            output_mapping,
            unread_inputs: Arc::from([]),
            input_dimensions: input_dimensions.into(),
            output_dimensions: output_dimensions.into(),
            ordered_io: false,
            device_ordered_io: false,
            unordered_io: false,
            requires_assertion_handler: false,
            platform_index: false,
        }
    }

    /// Returns this mapping for an executable that takes the platform index as its last input.
    #[inline]
    pub(crate) fn with_platform_index(mut self) -> Self {
        self.platform_index = true;
        self
    }

    /// Erases the logical inputs that `unread_inputs` flags (i.e., one flag per logical input), which the executable
    /// never reads, and records them, so that executions and persisted copies of the executable read which inputs are
    /// unread rather than infer it from the mapping, which cannot tell an unread input from a read one that has no
    /// buffer (e.g., of the zero data type). Every flagged input must have a static shape. Flags that state no unread
    /// input leave the mapping unchanged.
    pub(crate) fn with_unread_inputs(mut self, unread_inputs: &[bool]) -> Self {
        if !unread_inputs.contains(&true) {
            return self;
        }

        debug_assert_eq!(unread_inputs.len(), self.input_mapping.len());

        let mut executable_index = 0;
        self.input_mapping = self
            .input_mapping
            .iter()
            .zip(unread_inputs)
            .map(|(mapping, is_unread)| {
                if mapping.is_none() || *is_unread {
                    return None;
                }
                executable_index += 1;
                Some(executable_index - 1)
            })
            .collect();

        let input_dimensions = self.input_dimensions.iter().enumerate().map(|(offset, dimension)| {
            BoundaryInputDimension { executable_input_index: executable_index + offset, ..*dimension }
        });

        self.input_dimensions = input_dimensions.collect();
        self.unread_inputs = unread_inputs.into();
        self
    }

    /// Records that lowering emitted a runtime assertion, so that executions need the runtime assertion handler.
    #[inline]
    pub(crate) fn require_assertion_handler(&mut self) {
        self.requires_assertion_handler = true;
    }

    /// Attaches the effect metadata known at compilation time, also used when restoring persistent executable metadata.
    /// `device_ordered_io` is only meaningful together with `ordered_io` and is cleared otherwise.
    #[inline]
    pub(crate) fn with_effects(
        mut self,
        ordered_io: bool,
        unordered_io: bool,
        requires_assertion_handler: bool,
        device_ordered_io: bool,
    ) -> Self {
        self.ordered_io = ordered_io;
        self.device_ordered_io = ordered_io && device_ordered_io;
        self.unordered_io = unordered_io;
        self.requires_assertion_handler = requires_assertion_handler;
        self
    }

    /// Returns the executable slot index of each logical input, or [`None`] for an erased input.
    #[inline]
    pub fn input_mapping(&self) -> &[Option<usize>] {
        &self.input_mapping
    }

    /// Returns the executable slot index of each logical output, or [`None`] for an erased output.
    #[inline]
    pub fn output_mapping(&self) -> &[Option<usize>] {
        &self.output_mapping
    }

    /// Returns whether each logical input is erased because the executable never reads it, or an empty slice when every
    /// input is read.
    #[inline]
    pub fn unread_inputs(&self) -> &[bool] {
        &self.unread_inputs
    }

    /// Returns whether the logical input at `index` is erased because the executable never reads it.
    #[inline]
    pub fn is_unread_input(&self, index: usize) -> bool {
        self.unread_inputs.get(index).copied().unwrap_or(false)
    }

    /// Returns the hidden scalar inputs carrying bounded dynamic input extents, in executable order.
    #[inline]
    pub fn input_dimensions(&self) -> &[BoundaryInputDimension] {
        &self.input_dimensions
    }

    /// Returns the hidden scalar outputs carrying bounded dynamic output extents, in executable order.
    #[inline]
    pub fn output_dimensions(&self) -> &[BoundaryOutputDimension] {
        &self.output_dimensions
    }

    /// Returns whether this executable carries an ordered I/O boundary token.
    #[inline]
    pub fn has_ordered_io(&self) -> bool {
        self.ordered_io
    }

    /// Returns whether every ordered I/O occurrence is `DeviceOrderedIo`, permitting execution on several devices with
    /// per-device ordering.
    #[inline]
    pub fn has_device_ordered_io(&self) -> bool {
        self.device_ordered_io
    }

    /// Returns whether this executable contains unordered I/O.
    #[inline]
    pub fn has_unordered_io(&self) -> bool {
        self.unordered_io
    }

    /// Returns whether lowering emitted a runtime assertion, including synthesized checks.
    #[inline]
    pub fn requires_assertion_handler(&self) -> bool {
        self.requires_assertion_handler
    }

    /// Returns whether execution participates in the effect barrier, which is the case for executables with ordered or
    /// unordered I/O and for executables that require the runtime assertion handler.
    #[inline]
    pub fn has_effects(&self) -> bool {
        self.ordered_io || self.unordered_io || self.requires_assertion_handler
    }

    /// Returns the ordinal of the hidden ordered I/O token input, which follows every array and extent input.
    #[inline]
    pub fn ordered_io_input_index(&self) -> Option<usize> {
        self.ordered_io.then(|| self.input_mapping.iter().flatten().count() + self.input_dimensions.len())
    }

    /// Returns the ordinal of the hidden ordered I/O token output, which follows every array and extent output.
    #[inline]
    pub fn ordered_io_output_index(&self) -> Option<usize> {
        self.ordered_io.then(|| self.output_mapping.iter().flatten().count() + self.output_dimensions.len())
    }

    /// Returns the ordinal of the platform index input, which follows every other input, or [`None`] when the
    /// executable takes none. The platform index is a scalar `i32` that selects the target platform that the
    /// executable runs on, among the platforms that its module was lowered for (refer to
    /// [`MlirProgram::platforms`]).
    #[inline]
    pub fn platform_index_input_index(&self) -> Option<usize> {
        self.platform_index.then(|| self.input_array_count() + usize::from(self.ordered_io))
    }

    /// Returns the number of array inputs, including hidden extent scalars but excluding tokens.
    #[inline]
    pub fn input_array_count(&self) -> usize {
        self.input_mapping.iter().flatten().count() + self.input_dimensions.len()
    }

    /// Returns the number of array outputs, including hidden extent scalars but excluding tokens.
    #[inline]
    pub fn output_array_count(&self) -> usize {
        self.output_mapping.iter().flatten().count() + self.output_dimensions.len()
    }

    /// Returns the total number of executable inputs, including hidden extent scalars, the ordered I/O token, and
    /// the platform index when present.
    #[inline]
    pub fn executable_input_count(&self) -> usize {
        self.input_array_count() + usize::from(self.ordered_io) + usize::from(self.platform_index)
    }

    /// Returns the total number of executable outputs, including hidden extent scalars and the ordered I/O token
    /// when present.
    #[inline]
    pub fn executable_output_count(&self) -> usize {
        self.output_array_count() + usize::from(self.ordered_io)
    }

    /// Returns the executable's array input types for the types of the logical `inputs`, one per flattened logical
    /// input. Bounded dynamic dimensions use their maximum extents, and hidden extent scalars follow the data inputs.
    /// When present, the ordered I/O token occupies a separate slot.
    ///
    /// # Errors
    ///
    /// Returns [`ProgramError::InvalidInputCount`] when `inputs` does not have one entry per logical input.
    pub fn executable_input_types(&self, inputs: &[ArrayType]) -> Result<Vec<ArrayType>, Error> {
        check_count!("input", inputs, self.input_mapping.len(), ProgramError);
        let mut types = Self::select_mapped_entries(&self.input_mapping, inputs);
        let mut converted = vec![false; types.len()];
        for input_dimension in self.input_dimensions.iter() {
            // The conversion rewrites every axis of the owning tensor at once, so an input with several dynamic axes
            // is converted only for its first hidden extent entry.
            let executable_index = self.input_mapping[input_dimension.logical_input_index].unwrap();
            if std::mem::replace(&mut converted[executable_index], true) {
                continue;
            }
            let dimensions = types[executable_index]
                .shape()
                .dimensions()
                .iter()
                .map(|dimension| {
                    // Dimension bounds validate an exclusive upper bound above a non-negative lower bound, so a bounded
                    // dynamic axis always yields a static bound here. Only an unbounded axis stays dynamic, and the
                    // materialization of bounded inputs rejects it as having no static upper shape.
                    dimension
                        .upper_bound()
                        .and_then(|upper| upper.checked_sub(1))
                        .map_or_else(|| dimension.clone(), Dimension::Static)
                })
                .collect::<Vec<_>>();
            types[executable_index] = types[executable_index].clone().with_shape(Shape::new(dimensions));
        }
        types.extend(self.input_dimensions.iter().map(|_| ArrayType::scalar(DataType::I32)));
        Ok(types)
    }

    /// Returns the executable's array output types for the types of the logical `outputs`, one per flattened logical
    /// output, with hidden extent scalars after the data outputs. When present, the ordered I/O token occupies a
    /// separate slot.
    ///
    /// # Errors
    ///
    /// Returns [`ProgramError::InvalidOutputCount`] when `outputs` does not have one entry per logical output.
    pub fn executable_output_types(&self, outputs: &[ArrayType]) -> Result<Vec<ArrayType>, Error> {
        check_count!("output", outputs, self.output_mapping.len(), ProgramError);
        let mut types = Self::select_mapped_entries(&self.output_mapping, outputs);
        types.extend(self.output_dimensions.iter().map(|_| ArrayType::scalar(DataType::I64)));
        Ok(types)
    }

    /// Returns the input `shardings`, one per flattened logical input, in executable order, with a replicated scalar
    /// sharding for each hidden extent on the mesh of the input that owns it.
    ///
    /// # Errors
    ///
    /// Returns [`ProgramError::InvalidInputCount`] when `shardings` does not have one entry per logical input.
    pub fn executable_input_shardings(&self, shardings: &[Sharding]) -> Result<Vec<Sharding>, Error> {
        check_count!("input", shardings, self.input_mapping.len(), ProgramError);
        let mut executable_shardings = Self::select_mapped_entries(&self.input_mapping, shardings);
        executable_shardings.extend(
            self.input_dimensions
                .iter()
                .map(|dimension| Sharding::replicated(shardings[dimension.logical_input_index].mesh().clone(), 0)),
        );
        Ok(executable_shardings)
    }

    /// Returns input shardings like [`Self::executable_input_shardings`], leaving a hidden extent input unannotated
    /// when the input that owns it is unannotated.
    ///
    /// # Errors
    ///
    /// Returns [`ProgramError::InvalidInputCount`] when `shardings` does not have one entry per logical input.
    fn executable_optional_input_shardings(
        &self,
        shardings: &[Option<Sharding>],
    ) -> Result<Vec<Option<Sharding>>, Error> {
        check_count!("input", shardings, self.input_mapping.len(), ProgramError);
        let mut executable_shardings = Self::select_mapped_entries(&self.input_mapping, shardings);
        executable_shardings.extend(self.input_dimensions.iter().map(|dimension| {
            shardings[dimension.logical_input_index]
                .as_ref()
                .map(|sharding| Sharding::replicated(sharding.mesh().clone(), 0))
        }));
        Ok(executable_shardings)
    }

    /// Returns the output `shardings`, one per flattened logical output, in executable order, including the sharding
    /// of each hidden extent output, which is replicated on the mesh of the output that owns the extent, or absent
    /// when that output is unannotated.
    ///
    /// # Errors
    ///
    /// Returns [`ProgramError::InvalidOutputCount`] when `shardings` does not have one entry per logical output.
    pub fn executable_optional_output_shardings(
        &self,
        shardings: &[Option<Sharding>],
    ) -> Result<Vec<Option<Sharding>>, Error> {
        check_count!("output", shardings, self.output_mapping.len(), ProgramError);
        let mut executable_shardings = Self::select_mapped_entries(&self.output_mapping, shardings);
        executable_shardings.extend(self.output_dimensions.iter().map(|dimension| {
            shardings[dimension.logical_output_index]
                .as_ref()
                .map(|sharding| Sharding::replicated(sharding.mesh().clone(), 0))
        }));
        Ok(executable_shardings)
    }

    /// Clones the entries in `inputs` for logical inputs that have an executable array slot. Supply one entry per
    /// flattened logical input, including captures. For example, the input mapping `[Some(0), None, Some(1)]` maps
    /// `[a, b, c]` to `[a, c]`. Hidden extent scalars and effect tokens have separate slots.
    ///
    /// # Errors
    ///
    /// Returns [`ProgramError::InvalidInputCount`] when `inputs` does not have one entry per logical input.
    #[inline]
    pub fn select_input_entries<T: Clone>(&self, inputs: &[T]) -> Result<Vec<T>, Error> {
        check_count!("input", inputs, self.input_mapping.len(), ProgramError);
        Ok(Self::select_mapped_entries(&self.input_mapping, inputs))
    }

    /// Clones the entries in `outputs` for logical outputs that have an executable array slot. Supply one entry per
    /// flattened logical output. For example, the output mapping `[None, Some(0)]` maps `[a, b]` to `[b]`. Hidden
    /// extent scalars and effect tokens have separate slots.
    ///
    /// # Errors
    ///
    /// Returns [`ProgramError::InvalidOutputCount`] when `outputs` does not have one entry per logical output.
    #[inline]
    pub fn select_output_entries<T: Clone>(&self, outputs: &[T]) -> Result<Vec<T>, Error> {
        check_count!("output", outputs, self.output_mapping.len(), ProgramError);
        Ok(Self::select_mapped_entries(&self.output_mapping, outputs))
    }

    /// Clones entries from `values` whose corresponding entries in `mapping` are `Some(_)`. Executable indices are
    /// consecutive in logical order, so keeping these entries in sequence gives executable order. `mapping` and
    /// `values` must have the same length, which every caller validates before it selects.
    fn select_mapped_entries<T: Clone>(mapping: &[Option<usize>], values: &[T]) -> Vec<T> {
        debug_assert_eq!(mapping.len(), values.len());
        mapping
            .iter()
            .zip(values)
            .filter_map(|(executable_index, value)| executable_index.map(|_| value.clone()))
            .collect()
    }
}

/// A bounded dynamic input axis whose extent is carried by a hidden scalar executable input.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct BoundaryInputDimension {
    /// Axis within the logical input.
    axis: usize,

    /// Logical flattened input containing the dynamic axis.
    logical_input_index: usize,

    /// Executable input slot that carries the runtime extent.
    executable_input_index: usize,
}

impl BoundaryInputDimension {
    /// Returns the dynamic axis within the logical input.
    #[inline]
    pub fn axis(&self) -> usize {
        self.axis
    }

    /// Returns the logical flattened input containing this dynamic axis.
    #[inline]
    pub fn logical_input_index(&self) -> usize {
        self.logical_input_index
    }

    /// Returns the index of the executable input slot that carries the runtime extent.
    #[inline]
    pub fn executable_input_index(&self) -> usize {
        self.executable_input_index
    }
}

/// A bounded dynamic output axis whose extent is carried by a hidden scalar executable output.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct BoundaryOutputDimension {
    /// Axis within the logical output.
    axis: usize,

    /// Logical flattened output containing the dynamic axis.
    logical_output_index: usize,

    /// Executable output slot that carries the runtime extent.
    executable_output_index: usize,
}

impl BoundaryOutputDimension {
    /// Returns the dynamic axis within the logical output.
    #[inline]
    pub fn axis(&self) -> usize {
        self.axis
    }

    /// Returns the logical flattened output containing this dynamic axis.
    #[inline]
    pub fn logical_output_index(&self) -> usize {
        self.logical_output_index
    }

    /// Returns the index of the executable output slot that carries the runtime extent.
    #[inline]
    pub fn executable_output_index(&self) -> usize {
        self.executable_output_index
    }
}

/// Lowering of staged [`Program`]s of the XLA backend, over any [`ProgramLoweringOperation`], to StableHLO/Shardy MLIR
/// modules. References and mutable state must have been discharged from a program before it is lowered.
pub trait ProgramLoweringExtension {
    /// Lowers this program according to `options` and returns its [`MlirProgram`], which pairs the textual module
    /// with what executing it requires.
    ///
    /// # Parameters
    ///
    ///   - `function_name`: Symbol name to use for the outer `func.func` operation.
    ///   - `options`: Options that determine the entry signature and how the program is prepared.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Core`] when an input or output of the program whose type the options do not provide is not an
    /// array, when pruning or simplifying the program fails, or when the program imports an array whose type names a
    /// mesh of another topology than the meshes of the signature, because a plain trace keeps the type of an array that
    /// it imports (a function compiled through a [`Session`](crate::Session), whose captures follow its call, receives
    /// it where it runs instead). Lowering failures use the corresponding [`Error`] variants (e.g.,
    /// [`LoweringError::UnresolvedReference`] or [`LoweringError::UnresolvedState`] for undischarged references or
    /// state, [`LoweringError::InvalidFunctionName`] for an invalid function name, mismatched signature shardings,
    /// or operations that the backend cannot lower). Returns [`CompilationError::InvalidOptions`] when the options
    /// name several target platforms and the program places its outputs differently on two of them, because the
    /// entry function annotates its outputs once.
    fn to_mlir<S: AsRef<str>>(&self, function_name: S, options: &LoweringOptions) -> Result<MlirProgram, Error>;

    /// Renders a full StableHLO/Shardy MLIR module for this program according to `options`.
    ///
    /// # Parameters
    ///
    ///   - `function_name`: Symbol name to use for the outer `func.func` operation.
    ///   - `options`: Options that determine the entry signature and how the program is prepared.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`Self::to_mlir`].
    #[inline]
    fn to_rendered_mlir<S: AsRef<str>>(&self, function_name: S, options: &LoweringOptions) -> Result<String, Error> {
        Ok(self.to_mlir(function_name, options)?.into_stable_hlo())
    }
}

impl<O, Input, Output> ProgramLoweringExtension for Program<Constant, O, Input, Output>
where
    O: ProgramLoweringOperation,
    Input: Parameterized<Constant>,
    Output: Parameterized<Constant>,
{
    fn to_mlir<S: AsRef<str>>(&self, function_name: S, options: &LoweringOptions) -> Result<MlirProgram, Error> {
        // A module is lowered for each of its target platforms as a whole, because the platform already decides what
        // lowering emits (i.e., how the program is pruned, which regions are emitted, and which inputs are read).
        // Without a target platform the module is lowered once, with no target information.
        let platforms = match options.target_platforms() {
            [] => vec![None],
            platforms => platforms.iter().map(|platform| Some(platform.as_str())).collect::<Vec<_>>(),
        };

        let pruned = match options.prune {
            true => platforms
                .iter()
                .map(|platform| self.pruned_for_lowering(*platform, &options.lowering_rules))
                .collect::<Result<Vec<_>, _>>()?,
            false => Vec::new(),
        };

        let variants = platforms
            .iter()
            .enumerate()
            .map(|(index, platform)| (*platform, pruned.get(index).unwrap_or(self)))
            .collect::<Vec<_>>();

        // Only arrays cross the boundary of an executable, so the types that the program provides must be arrays.
        let as_array_types = |types: Vec<Type>| {
            types
                .iter()
                .map(|r#type| <&ArrayType>::try_from(r#type).cloned().map_err(ProgramError::from))
                .collect::<Result<Vec<_>, _>>()
        };
        let input_types = match &options.input_types {
            Some(input_types) => input_types.clone(),
            None => as_array_types(self.entry_region_ref().input_types())?,
        };
        let output_types = match &options.output_types {
            Some(output_types) => output_types.clone(),
            None => as_array_types(self.entry_region_ref().output_types())?,
        };

        // Arrays that session constants refer to enter the module as hidden inputs that precede the public inputs,
        // which are annotated as their runtime arrays are placed, as compilation for a `Session` passes them. The
        // module receives the arrays that the program reads on any of its platforms.
        let session_constants = ProgramSessionConstants::union(variants.iter().map(|(platform, program)| {
            let analysis = options.read_analysis(*platform);
            let regions = analysis.emitted_regions(program.entry_region_ref(), CallTraversal::Enter);
            ProgramSessionConstants::from_regions(regions, analysis)
        }));
        let capture_types = options.capture_types.clone().unwrap_or_else(|| {
            session_constants.inputs.iter().map(|constant| constant.r#type().into_owned()).collect()
        });
        let exact_input_shardings = match &options.exact_input_shardings {
            Some(EntryShardingOverride::Values(shardings)) => Some(shardings.clone()),
            Some(EntryShardingOverride::Unannotated) => Some(vec![None; capture_types.len() + input_types.len()]),
            None => None,
        };
        let input_shardings: Vec<Option<Sharding>> = match (&exact_input_shardings, &options.input_shardings) {
            (Some(shardings), _) => shardings.iter().skip(capture_types.len()).cloned().collect(),
            (None, Some(shardings)) => shardings.iter().cloned().map(Some).collect(),
            (None, None) => input_types.iter().map(|r#type| r#type.sharding().cloned()).collect(),
        };

        // A plain trace preserves the types of the arrays that enter it (i.e., `CapturePlacement::Preserve`), so an
        // array that it imports keeps its own type, which names the mesh of the array, and a signature over a mesh of
        // another topology cannot hold it. This is reported with its cause and the way forward, rather than as the
        // disagreement of the meshes that lowering would find.
        if options.capture_types.is_none() {
            let mesh = input_shardings
                .iter()
                .flatten()
                .chain(options.output_shardings.iter().flatten())
                .chain(output_types.iter().filter_map(ArrayType::sharding))
                .map(Sharding::mesh)
                .next();
            if let Some(mesh) = mesh {
                for constant in &session_constants.inputs {
                    let declared_type = constant.r#type();
                    if let Some(sharding) = declared_type.sharding()
                        && !sharding.mesh().has_same_topology(mesh)
                    {
                        return Err(ProgramError::InvalidArgument {
                            message: format!(
                                "the traced program imports an array of type `{declared_type}`, whose mesh does not \
                                 have the topology of the mesh `{mesh}` of the signature of the module, because a \
                                 plain `trace` keeps the type of an array that it imports; stage or compile the \
                                 function for a device mesh over `{mesh}` through a `Session` instead (e.g., with \
                                 `stage` or `compile`), which receives the array on that mesh",
                            ),
                        }
                        .into());
                    }
                }
            }
        }

        let logical_input_shardings = match exact_input_shardings {
            Some(shardings) => shardings,
            None => {
                let capture_shardings: Vec<Option<Sharding>> = if options.capture_types.is_some() {
                    capture_types.iter().map(|r#type| r#type.sharding().cloned()).collect()
                } else {
                    session_constants.inputs.iter().map(|constant| Some(constant.sharding().clone())).collect()
                };
                capture_shardings
                    .iter()
                    .chain(&input_shardings)
                    .map(|sharding| sharding.as_ref().map(Sharding::with_unconstrained_dimensions_replicated))
                    .collect::<Vec<_>>()
            }
        };

        let (output_shardings, open_outputs) = match &options.exact_output_shardings {
            Some(EntryShardingOverride::Values(shardings)) => {
                (shardings.clone(), options.open_outputs.clone().unwrap_or_default())
            }
            Some(EntryShardingOverride::Unannotated) => {
                (vec![None; output_types.len()], options.open_outputs.clone().unwrap_or_default())
            }
            None => {
                // The entry function annotates its outputs once, so the program must place them alike on every
                // platform that the module is lowered for.
                let explicit = options.output_shardings.as_deref();
                let mut resolved: Option<(Vec<Option<Sharding>>, Vec<bool>)> = None;
                for (platform, program) in &variants {
                    let sources =
                        program.output_sharding_sources(output_types.len(), |constant| constant.sharding().clone());
                    let shardings = entry_output_shardings(&output_types, explicit, &sources, &input_shardings)?;
                    let open_outputs = match &options.open_outputs {
                        Some(open_outputs) => open_outputs.clone(),
                        None => {
                            entry_outputs_with_compiler_chosen_placement(&output_types, explicit, &sources, &shardings)
                        }
                    };
                    match &resolved {
                        None => resolved = Some((shardings, open_outputs)),
                        Some((first_shardings, first_open_outputs))
                            if *first_shardings == shardings && *first_open_outputs == open_outputs => {}
                        Some(_) => {
                            return Err(Error::Compilation(CompilationError::InvalidOptions {
                                reason: format!(
                                    "the program places its outputs differently on the target platform `{}` than on \
                                     the target platform `{}`, so one module cannot be lowered for both",
                                    platform.unwrap_or_default(),
                                    platforms[0].unwrap_or_default(),
                                ),
                            }));
                        }
                    }
                }
                resolved.unwrap_or_default()
            }
        };

        let function_name = function_name.as_ref();
        let (capture_types, input_types, output_types) =
            (capture_types.as_slice(), input_types.as_slice(), output_types.as_slice());
        let (logical_input_shardings, output_shardings, open_outputs) =
            (logical_input_shardings.as_slice(), output_shardings.as_slice(), open_outputs.as_slice());
        let mut boundary = Self::entry_boundary(
            &variants,
            function_name,
            session_constants,
            capture_types,
            input_types,
            output_types,
            logical_input_shardings,
            output_shardings,
            open_outputs,
            options,
        )?;
        let lower = |boundary: &EntryBoundary, variants: &[(Option<&str>, &Self)], dispatch: &[usize]| {
            lower_module(
                boundary,
                variants,
                dispatch,
                capture_types.len(),
                logical_input_shardings,
                output_shardings,
                open_outputs,
                options,
            )
        };

        if variants.len() == 1 {
            return lower(&boundary, &variants, &[0]);
        }

        // The entry function of a module for several platforms takes the platform index as its last input. Platforms
        // on which the program lowers to the same module share one body, which is found by lowering the module for
        // each platform alone. With one distinct body, that module is the module for all of them.
        boundary.boundary_mapping = boundary.boundary_mapping.with_platform_index();
        let mut distinct: Vec<(MlirProgram, usize)> = Vec::new();
        let mut dispatch = Vec::with_capacity(variants.len());
        for (index, variant) in variants.iter().enumerate() {
            let lowered = lower(&boundary, std::slice::from_ref(variant), &[0])?;
            match distinct.iter().position(|(module, _)| module.stable_hlo == lowered.stable_hlo) {
                Some(position) => dispatch.push(position),
                None => {
                    dispatch.push(distinct.len());
                    distinct.push((lowered, index));
                }
            }
        }
        if distinct.len() == 1 {
            return Ok(distinct.remove(0).0);
        }
        let representatives = distinct.iter().map(|(_, index)| variants[*index]).collect::<Vec<_>>();
        lower(&boundary, &representatives, &dispatch)
    }
}

/// Lowers the module of a program whose entry function has the provided `boundary`, for the provided `variants` of
/// the program, each of which is the program as it is lowered for one target platform (i.e., pruned for it) together
/// with that platform. The shardings and open output flags follow logical boundary order, with the `capture_count`
/// captures first on the input side.
///
/// With one variant, the entry function holds the body of that variant. With several, each variant is a private
/// function named after the entry function and its platform, which takes the executable inputs and returns the
/// executable outputs, and the entry function calls the variant that `dispatch` gives for its last input, the
/// platform index. `dispatch` holds the position in `variants` of the variant of each target platform of `options`.
///
/// The variants share the module (i.e., its mesh, channels, runtime requirements, and assertion handler), and each
/// one lowers the private functions that it requests for its own platform.
#[allow(clippy::too_many_arguments)]
fn lower_module<O, Input, Output>(
    boundary: &EntryBoundary,
    variants: &[(Option<&str>, &Program<Constant, O, Input, Output>)],
    dispatch: &[usize],
    capture_count: usize,
    logical_input_shardings: &[Option<Sharding>],
    output_shardings: &[Option<Sharding>],
    open_outputs: &[bool],
    options: &LoweringOptions,
) -> Result<MlirProgram, Error>
where
    O: ProgramLoweringOperation,
    Input: Parameterized<Constant>,
    Output: Parameterized<Constant>,
{
    /// Lowers the body of `variant` into `body_block`, whose arguments are the executable inputs of `boundary`,
    /// and inserts the private functions that the variant plans and requests into `module_block`,
    /// at `private_function_count`, which counts the private functions that the module holds.
    /// `registered_function_count` counts the functions of the registry of `module_context` that the module holds,
    /// which are fewer when the module also holds the bodies of other variants as private functions.
    ///
    /// The planned functions are lowered before the body and the functions that lowering requests are lowered after
    /// it, and lowering a function can request further functions, which is why they are read by position. The
    /// functions refer to each other by symbol, so the order of emission does not matter.
    #[allow(clippy::too_many_arguments)]
    fn lower_variant<'b, 'm, 'c: 'b + 'm, 't: 'c, O, Input, Output>(
        boundary: &EntryBoundary,
        variant: &(Option<&str>, &Program<Constant, O, Input, Output>),
        capture_count: usize,
        logical_input_shardings: &[Option<Sharding>],
        supports_shardy: bool,
        body_block: &'b DetachedBlock<'c, 't>,
        module_block: &mut BlockRef<'m, 'c, 't>,
        private_function_count: &mut usize,
        registered_function_count: &mut usize,
        module_context: &ProgramLoweringContext,
        mlir_context: &'c MlirContext<'t>,
        location: LocationRef<'c, 't>,
    ) -> Result<(), Error>
    where
        O: ProgramLoweringOperation,
        Input: Parameterized<Constant>,
        Output: Parameterized<Constant>,
    {
        let (target_platform, program) = *variant;
        let lowering_context = module_context.clone().with_target_platform(target_platform);

        // Deduplicate `call` callees that occur more than once into shared private `func.func`s, so repeated nested
        // programs (e.g., identical transformer blocks or the per-block primal and pullback programs of `grad`) lower
        // to one function plus N `func.call`s instead of N inlined copies. Nothing is registered for programs without
        // repeated calls, in which case every `call` inlines.
        register_shared_call_functions(program, &lowering_context)?;

        let lower_function = |function: PrivateFunction| {
            let symbol = function.symbol();
            match function.body() {
                PrivateFunctionBody::Region { region, capture_count } => {
                    let program = program.region_ref(*region)?.to_program();
                    lower_private_function(symbol, &program, *capture_count, &lowering_context, mlir_context, location)
                }
                PrivateFunctionBody::Program(program) => {
                    program.lower_private_function(symbol, &lowering_context, mlir_context, location)
                }
            }
        };

        while let Some(function) = lowering_context.function(*registered_function_count) {
            module_block.insert_operation(lower_function(function)?, *private_function_count)?;
            *private_function_count += 1;
            *registered_function_count += 1;
        }

        boundary.lower_body(
            program,
            capture_count,
            logical_input_shardings,
            supports_shardy,
            body_block,
            &lowering_context,
            mlir_context,
            location,
        )?;

        // The functions that lowering the body requested (e.g., the decompositions of the named compositions
        // that it emitted) are recorded as it requests them.
        while let Some(function) = lowering_context.function(*registered_function_count) {
            module_block.insert_operation(lower_function(function)?, *private_function_count)?;
            *private_function_count += 1;
            *registered_function_count += 1;
        }

        Ok(())
    }

    let supports_shardy = options.supports_shardy();
    let context = MlirContext::new();
    let location = context.unknown_location();
    let location_ref = location.as_ref();
    let mut module = context.module(location)?;

    // Module-scoped lowering context, shared between the bodies of the variants and the private functions so that
    // channel ids stay unique and representation policy, lowering rules, private functions, and provenance state reach
    // nested bodies. The entry function binds bufferless placeholders after its hidden inputs for the session constants
    // that only occur as unread instruction inputs.
    let module_context = ProgramLoweringContext::new()
        .with_default_f32_dot_precision(options.default_f32_dot_precision())
        .with_ragged_dot_lowering_strategy(options.ragged_dot_lowering_strategy())
        .with_lowering_rules(options.lowering_rules.clone());

    // The module declares the mesh that the lowered shardings refer to, which is recorded as they are lowered
    // (refer to `ProgramLoweringContext::require_mesh`). The signature shardings are recorded first, so that the
    // module mesh keeps their axis types.
    let mut is_partitioned = false;
    for sharding in logical_input_shardings.iter().chain(output_shardings).flatten() {
        module_context.require_mesh(sharding.mesh())?;
        is_partitioned |= supports_shardy && sharding.mesh().device_count() > 1;
    }

    // The module holds its private functions ahead of the entry function, in the order in which they were registered
    // (refer to `ProgramLoweringContext::require_function`).
    let mut module_block = module.body()?;
    let (mut private_function_count, mut registered_function_count) = (0, 0);
    let (function_arguments, function_results) = boundary.lower_attributes(
        logical_input_shardings,
        output_shardings,
        open_outputs,
        supports_shardy,
        &context,
        location_ref,
    )?;
    let argument_types = function_arguments.iter().map(|argument| (argument.r#type, location)).collect::<Vec<_>>();
    let function_block = context.block(argument_types.as_slice());
    if let [variant] = variants {
        lower_variant(
            boundary,
            variant,
            capture_count,
            logical_input_shardings,
            supports_shardy,
            &function_block,
            &mut module_block,
            &mut private_function_count,
            &mut registered_function_count,
            &module_context,
            &context,
            location_ref,
        )?;
    } else {
        // Each variant is a private function over the executable boundary, without the platform index and without
        // attributes, which the entry function states for all of them.
        let platform_index = boundary.boundary_mapping.platform_index_input_index().ok_or_else(|| {
            ProgramError::MalformedProgram("a module for several platforms takes a platform index".to_string())
        })?;
        let mut symbols = Vec::with_capacity(variants.len());
        for variant in variants {
            let body_block = context.block(&argument_types[..platform_index]);
            lower_variant(
                boundary,
                variant,
                capture_count,
                logical_input_shardings,
                supports_shardy,
                &body_block,
                &mut module_block,
                &mut private_function_count,
                &mut registered_function_count,
                &module_context,
                &context,
                location_ref,
            )?;
            let symbol = format!("{}.{}", boundary.function_name, variant.0.unwrap_or_default());
            let mut body_region = context.region();
            body_region.append_block(body_block)?;
            let function = func::func(
                symbol.as_str(),
                func::FuncAttributes {
                    arguments: function_arguments[..platform_index]
                        .iter()
                        .map(|argument| TypeAndAttributes { r#type: argument.r#type, attributes: None })
                        .collect(),
                    results: function_results
                        .iter()
                        .map(|result| TypeAndAttributes { r#type: result.r#type, attributes: None })
                        .collect(),
                    visibility: SymbolVisibility::Private,
                    ..Default::default()
                },
                body_region,
                location,
            )?;
            module_block.insert_operation(function, private_function_count)?;
            private_function_count += 1;
            symbols.push(symbol);
        }

        // The entry function calls the variant of the platform that its platform index selects, with every other
        // input, and returns what that variant returns.
        let mut function_block_ref = function_block.as_ref();
        let arguments = (0..platform_index)
            .map(|index| function_block.argument(index).unwrap().as_ref())
            .collect::<Vec<ValueRef<'_, '_, '_>>>();
        let branches = dispatch
            .iter()
            .map(|position| {
                let mut branch_block = context.block_with_no_arguments();
                let call = branch_block.append_operation(func::call(
                    symbols[*position].as_str(),
                    func::CallProperties {
                        arguments: arguments
                            .iter()
                            .map(|value| ValueAndAttributes { value: *value, attributes: None })
                            .collect(),
                        results: function_results
                            .iter()
                            .map(|result| TypeAndAttributes { r#type: result.r#type, attributes: None })
                            .collect(),
                        no_inline: false,
                    },
                    location,
                )?)?;
                let results = (0..function_results.len())
                    .map(|index| call.result(index).unwrap().as_ref())
                    .collect::<Vec<ValueRef<'_, '_, '_>>>();
                branch_block.append_operation(stable_hlo::r#return(results.as_slice(), location)?)?;
                let mut branch_region = context.region();
                branch_region.append_block(branch_block)?;
                Ok(branch_region)
            })
            .collect::<Result<Vec<_>, Error>>()?;
        let index = function_block.argument(platform_index).unwrap().as_ref();
        let case = function_block_ref.append_operation(stable_hlo::case(index, branches, location)?)?;
        let results = (0..function_results.len())
            .map(|index| case.result(index).unwrap().as_ref())
            .collect::<Vec<ValueRef<'_, '_, '_>>>();
        function_block_ref.append_operation(func::r#return(results.as_slice(), location)?)?;
    }

    module_block.append_operation({
        let mut function_region = context.region();
        function_region.append_block(function_block)?;
        func::func(
            boundary.function_name.as_str(),
            func::FuncAttributes { arguments: function_arguments, results: function_results, ..Default::default() },
            function_region,
            location,
        )?
    })?;

    let mut boundary_mapping = boundary.boundary_mapping.clone();

    // Everything that lowering emitted over a mesh refers to the recorded one, which is declared ahead of the
    // functions that refer to it.
    let mesh = module_context.mesh();
    if let Some(mesh) = &mesh {
        module_block.insert_operation(mesh.lower(location)?, 0)?;

        // A module whose boundary is placed on several devices is partitioned, and the partitioner must know where
        // each host callback runs. A module without boundary shardings runs whole on each device instead.
        if is_partitioned {
            lower_host_callbacks_on_first_device(module_block, mesh, &[])?;
        }
    }

    // On a single device each sharding holds the whole value, so a target without Shardy can drop its mesh and
    // sharding constraints. If another Shardy operation prevents removal, name it in the lowering diagnostic.
    if !supports_shardy && let Err(error) = module.remove_shardy_operations() {
        let mut unsupported = None;
        module.as_operation()?.walk(WalkOrder::PreOrder, |operation| match operation.name().as_str() {
            Ok(name) if name.starts_with("sdy.") && name != "sdy.sharding_constraint" && name != "sdy.mesh" => {
                unsupported = Some(name.to_string());
                WalkResult::Interrupt
            }
            _ => WalkResult::Advance,
        });
        return Err(match unsupported {
            Some(operation) => Error::Lowering(LoweringError::UnsupportedOperation {
                operation,
                reason: "the target plugin cannot compile with Shardy".to_string(),
            }),
            None => error.into(),
        });
    }

    module.remove_unused_stable_hlo_constants()?;

    // The verifier reports why a module is invalid through the diagnostics of the context, so they are collected
    // while it runs and carried by the error. Handling them here also keeps them from being printed.
    let diagnostics = Rc::new(RefCell::new(Vec::new()));
    let handler = context.attach_diagnostics_handler({
        let diagnostics = Rc::clone(&diagnostics);
        move |diagnostic| {
            diagnostics.borrow_mut().push(diagnostic.to_string());
            true
        }
    });

    let verified = module.verify();
    context.detach_diagnostics_handler(handler);
    if !verified? {
        return Err(Error::Lowering(LoweringError::ModuleVerificationFailed {
            diagnostic: diagnostics.borrow().join("; "),
        }));
    }

    if module_context.requires_assertion_handler() {
        boundary_mapping.require_assertion_handler();
    }

    let mut runtime_requirements = module_context.runtime_requirements();
    if boundary_mapping.requires_assertion_handler() {
        runtime_requirements.push(RuntimeRequirement::builtin("ryft.assert"));
    }

    if boundary_mapping.has_ordered_io() {
        runtime_requirements.push(RuntimeRequirement::builtin(ORDERED_IO_RUNTIME_IDENTIFIER));
    }

    let runtime_requirements = normalize_runtime_requirements(runtime_requirements)?.into();

    // The StableHLO text is part of the exact compilation cache key. Use plain text for modules without provenance.
    // Otherwise, include parsable locations and complete constants so the cached artifact retains both, and also
    // digest the plain text, which the persistent cache key uses. Programs that differ only in provenance therefore
    // have distinct in-memory cache entries but share their persistent ones.
    let (stable_hlo, digest) = if module_context.has_provenance() {
        let stable_hlo = module
            .as_operation()?
            .to_string_with_flags(OperationPrintingFlags {
                elements_attribute_size_threshold: None,
                resource_string_size_threshold: None,
                enable_debug_information: true,
                pretty_print_debug_information: false,
                ..OperationPrintingFlags::default()
            })
            .map_err(|error| MlirError::internal(format!("serialized module is not valid UTF-8: {error}")))?;
        (stable_hlo, Sha256::digest(module.to_string()).into())
    } else {
        let stable_hlo = module.to_string();
        let digest = Sha256::digest(&stable_hlo).into();
        (stable_hlo, digest)
    };

    let platforms = options.target_platforms().into();
    let unusable_donations = boundary.unusable_donations.as_slice().into();
    Ok(MlirProgram::new(
        stable_hlo,
        boundary_mapping,
        runtime_requirements,
        mesh,
        platforms,
        unusable_donations,
        digest,
    ))
}

/// Options for lowering a staged [`Program`] with [`ProgramLoweringExtension`]. By default, the entry signature is
/// read from the program. The global types of its inputs and outputs are those of the program, and the arrays that the
/// program imports (i.e., its session constants) enter the entry function as hidden inputs that precede the public
/// inputs. The inputs carry the sharding of each of their global types that has one, with the hidden inputs placed
/// as their arrays are. The outputs carry the placement that the program gives them (i.e., the target of a
/// [`place`](PlaceOperation) that produces them, including over auto mesh axes, or the sharding of the input that they
/// return, also through the callee of a `call`) or otherwise the sharding of their global types. Inputs and outputs
/// replicate the unconstrained dimensions of their shardings, which their runtime placements read as replicated, and
/// outputs whose placement over auto mesh axes nothing fixes are left open over those axes, so that the compiler
/// chooses it. A value without a sharding is left unannotated, so that Shardy propagates its placement from the
/// program.
///
/// The program is pruned before it is lowered, which drops the dead outputs of instructions that carry regions together
/// with the body computation that only they use (e.g., the dead primal outputs of a forward mode `shard_map` whose
/// residuals feed a gradient), and is then simplified. A `shard_map` whose ordinary outputs are all dead but whose body
/// has observable effects (e.g., prints with the [`DeviceOrderedIo`](EffectClass::DeviceOrderedIo) effect) is kept with
/// no ordinary outputs and lowers to a manual computation that only threads its effect token.
#[derive(Clone, Debug)]
pub struct LoweringOptions {
    /// Types of the hidden capture inputs, or [`None`] for the types of the session constants of the program.
    capture_types: Option<Vec<ArrayType>>,

    /// Global types of the inputs, or [`None`] for those of the program.
    input_types: Option<Vec<ArrayType>>,

    /// Global types of the outputs, or [`None`] for those of the program.
    output_types: Option<Vec<ArrayType>>,

    /// Shardings of the inputs that replace those of their global types.
    input_shardings: Option<Vec<Sharding>>,

    /// Shardings of the outputs that replace those that the program and their global types give them.
    output_shardings: Option<Vec<Sharding>>,

    /// Whether the compiler chooses the layout of each flat public input, or empty for no requests.
    automatic_input_layouts: Vec<bool>,

    /// Whether the compiler chooses the layout of each flat public output, or empty for no requests.
    automatic_output_layouts: Vec<bool>,

    /// Shardings supplied directly for the program's entry inputs, including captures, in place of derived ones.
    exact_input_shardings: Option<EntryShardingOverride>,

    /// Shardings supplied directly for the program's entry outputs, in place of derived ones.
    exact_output_shardings: Option<EntryShardingOverride>,

    /// Whether the program is pruned and simplified before it is lowered.
    prune: bool,

    /// Platforms that the program is lowered for.
    target_platforms: Vec<String>,

    /// Whether the target supports the Shardy dialect.
    supports_shardy: bool,

    /// External reference state recipes whose aliases the entry boundary records.
    reference_bindings: Vec<ExternalReferenceBinding>,

    /// Public inputs whose buffers the caller gives up to every execution.
    donated_inputs: Vec<bool>,

    /// Public inputs that the program never reads.
    unread_inputs: Vec<bool>,

    /// Whether the entry function exports the runtime ordered I/O token chain as an extra input and output.
    export_effects: bool,

    /// Operand precision of ordinary `F32` dots that leave both operands at the default.
    default_f32_dot_precision: DotInputPrecision,

    /// Representation of ragged dots.
    ragged_dot_lowering_strategy: RaggedDotLoweringStrategy,

    /// Rules that lower the instructions of some operations in place of the lowering of their operation family.
    lowering_rules: LoweringRules,

    /// Outputs that are lowered open over auto mesh axes, or [`None`] to use the output sharding defaults.
    open_outputs: Option<Vec<bool>>,
}

impl LoweringOptions {
    /// Creates the default [`LoweringOptions`], which the documentation of this type describes.
    #[inline]
    pub fn new() -> Self {
        Self {
            capture_types: None,
            input_types: None,
            output_types: None,
            input_shardings: None,
            output_shardings: None,
            automatic_input_layouts: Vec::new(),
            automatic_output_layouts: Vec::new(),
            exact_input_shardings: None,
            exact_output_shardings: None,
            prune: true,
            target_platforms: Vec::new(),
            supports_shardy: true,
            reference_bindings: Vec::new(),
            donated_inputs: Vec::new(),
            unread_inputs: Vec::new(),
            export_effects: false,
            default_f32_dot_precision: DotInputPrecision::Default,
            ragged_dot_lowering_strategy: RaggedDotLoweringStrategy::default(),
            lowering_rules: LoweringRules::default(),
            open_outputs: None,
        }
    }

    /// Returns these options with `capture_types` as the types of the hidden capture inputs that precede the public
    /// inputs, in the order of the capture table, in place of the types of the session constants of the program. The
    /// types must end with the types of those session constants.
    #[inline]
    pub fn with_capture_types(mut self, capture_types: Vec<ArrayType>) -> Self {
        self.capture_types = Some(capture_types);
        self
    }

    /// Returns these options with `input_types` as the global types of the inputs, in place of those of the program.
    #[inline]
    pub fn with_input_types<Input: Parameterized<ArrayType>>(mut self, input_types: &Input) -> Self {
        self.input_types = Some(input_types.parameters().cloned().collect());
        self
    }

    /// Returns these options with `output_types` as the global types of the outputs, in place of those of the program.
    #[inline]
    pub fn with_output_types<Output: Parameterized<ArrayType>>(mut self, output_types: &Output) -> Self {
        self.output_types = Some(output_types.parameters().cloned().collect());
        self
    }

    /// Returns these options with `input_shardings` as the shardings of the inputs, one per input, in place of those
    /// of their global types. This is what the XLA Single Program Multiple Data (SPMD) partitioner reads to drive
    /// boundary slicing of the buffers of each device, including for shapes whose dimensions are not divisible by
    /// the partition count (e.g., shape `[5]` on 2 partitions producing `[3]` + `[2]`).
    #[inline]
    pub fn with_input_shardings(mut self, input_shardings: Vec<Sharding>) -> Self {
        self.input_shardings = Some(input_shardings);
        self
    }

    /// Returns these options with `output_shardings` as the shardings of the outputs, one per output, in place of
    /// those that the program and their global types give them.
    #[inline]
    pub fn with_output_shardings(mut self, output_shardings: Vec<Sharding>) -> Self {
        self.output_shardings = Some(output_shardings);
        self
    }

    /// Requests compiler-chosen layouts for the flat public inputs marked `true`. Supply one flag per public input
    /// or an empty vector to clear every request. A marked input must have no explicit layout on its array type.
    /// Inputs holding a mutated reference must retain the layout of their state.
    #[inline]
    pub fn with_automatic_input_layouts(mut self, automatic_input_layouts: Vec<bool>) -> Self {
        self.automatic_input_layouts = automatic_input_layouts;
        self
    }

    /// Requests compiler-chosen layouts for the flat public outputs marked `true`. Supply one flag per public output
    /// or an empty vector to clear every request. A marked output must have no explicit layout on its array type.
    /// Bounded-dynamic outputs support automatic layout only at rank one.
    #[inline]
    pub fn with_automatic_output_layouts(mut self, automatic_output_layouts: Vec<bool>) -> Self {
        self.automatic_output_layouts = automatic_output_layouts;
        self
    }

    /// Returns these options with `input_shardings` attached directly to the program's entry inputs, in place of the
    /// shardings that the default options derive. Supply one optional sharding per input, with the hidden capture
    /// inputs first. An input without a sharding is left unannotated.
    #[inline]
    pub fn with_exact_input_shardings(mut self, input_shardings: Vec<Option<Sharding>>) -> Self {
        self.exact_input_shardings = Some(EntryShardingOverride::Values(input_shardings));
        self
    }

    /// Returns these options with `output_shardings` attached directly to the program's entry outputs, in place of the
    /// shardings that the default options derive. Supply one optional sharding per output. An output without a sharding
    /// is left unannotated. Outputs are closed over auto mesh axes by default. Use [`Self::with_open_outputs`] to
    /// choose which annotated outputs to leave open.
    #[inline]
    pub fn with_exact_output_shardings(mut self, output_shardings: Vec<Option<Sharding>>) -> Self {
        self.exact_output_shardings = Some(EntryShardingOverride::Values(output_shardings));
        self
    }

    /// Returns these options with no sharding attached to any input or output of the entry function, so that Shardy
    /// propagates every placement from the program.
    #[inline]
    pub fn without_boundary_shardings(mut self) -> Self {
        self.exact_input_shardings = Some(EntryShardingOverride::Unannotated);
        self.exact_output_shardings = Some(EntryShardingOverride::Unannotated);
        self
    }

    /// Returns these options with the program lowered as it is, without pruning or simplifying it first.
    #[inline]
    pub fn without_pruning(mut self) -> Self {
        self.prune = false;
        self
    }

    /// Returns these options with the module lowered for `target_platform`.
    ///
    /// Use the case-sensitive PJRT name returned by [`ryft_pjrt::Client::platform_name`] (e.g., `"cpu"`, `"cuda"`, or
    /// `"rocm"`). [`None`] uses the default lowering rules without selecting a platform. The name selects
    /// platform-specific lowering rules. For lowering that also takes a client's detected capabilities into account,
    /// use a [`Session`](crate::Session).
    #[inline]
    pub fn with_target_platform(mut self, target_platform: Option<&str>) -> Self {
        self.target_platforms = target_platform.map(str::to_string).into_iter().collect();
        self
    }

    /// Returns these options with one module lowered for all of `target_platforms`, which are case-sensitive PJRT
    /// platform names like the one that [`Self::with_target_platform`] takes. Repeated names are kept once. The entry
    /// function of a module for more than one platform takes a platform index as its last input, a scalar `i32` that
    /// selects the platform that executes the module by its position in `target_platforms`. The program is lowered for
    /// each platform as a whole, and platforms on which it lowers to the same module share one body. The inputs and the
    /// effects of the module are those of every platform together, so an input is unread only when no platform reads
    /// it. This corresponds to exporting a JAX function for several platforms.
    #[inline]
    pub fn with_target_platforms<P: Into<String>>(mut self, target_platforms: impl IntoIterator<Item = P>) -> Self {
        self.target_platforms.clear();
        for platform in target_platforms {
            let platform = platform.into();
            if !self.target_platforms.contains(&platform) {
                self.target_platforms.push(platform);
            }
        }
        self
    }

    /// Returns these options with `supports_shardy` as whether the target supports the Shardy dialect.
    /// Lowering for a target without it removes the Shardy operations from the module.
    #[inline]
    pub(crate) fn with_shardy_support(mut self, supports_shardy: bool) -> Self {
        self.supports_shardy = supports_shardy;
        self
    }

    /// Returns these options with the external reference state aliases of a discharged program recorded on its
    /// entry boundary, and with the entry function exporting its ordered I/O token chain.
    ///
    /// `reference_bindings` are the external state recipes of the discharge artifact, and each must name a distinct
    /// logical state input. Each state input must survive the executable boundary. A mutated state must be a static
    /// device array and name a hidden output of the identical type and sharding. Mutated pairs are recorded as
    /// `tf.aliasing_output` aliases between inputs and outputs, which are non-semantic hints that the buffers may alias
    /// and that merely permit backend buffer reuse. The runtime never donates reference state inputs, so an alias never
    /// authorizes in-place mutation of the state buffer of the caller. Read-only state may be finite and bounded
    /// dynamic because it has no hidden alias. Lowering validates the executable buffer alias contract, and the XLA
    /// session checks the supported memory, sharding, and dynamic shape classes beforehand.
    ///
    /// `donated_inputs` flags the public inputs whose buffers the caller gives up to every execution (i.e., one flag
    /// per public input, or none at all). Lowering first pairs static device arrays of identical type and sharding,
    /// then pairs arrays whose shards have the same type on each device (e.g., a donated input with a pending sum and
    /// an output that completes it). Both passes require a known output placement and matching layout requests. When
    /// only a compatible open output on a multi-device mesh or a pair with an automatic layout on just one side
    /// remains, the input receives `jax.buffer_donor` so XLA can choose reuse after placing the arrays. Reuse also lets
    /// backends that cache launch state per buffer address (e.g., XLA GPU command buffers) retain that state across
    /// executions of a program that updates its inputs in a loop.
    ///
    /// `unread_inputs` flags the public inputs that the executable does not take (i.e., one flag per public
    /// input, or none at all). Compilation flags the public inputs that the program never reads (refer to
    /// [`RegionLoweringExtension::used_inputs`]), unless its options keep them, and the inputs that only the caller
    /// knows to be unread (e.g., an input of the program of an eager call that the call passes as a capture which its
    /// callee never reads). Such an input with a static shape has no executable input slot, like a capture that no
    /// emitted region reads. Without these flags, every public input keeps its slot.
    #[inline]
    pub(crate) fn with_reference_bindings(
        mut self,
        reference_bindings: Vec<ExternalReferenceBinding>,
        donated_inputs: Vec<bool>,
        unread_inputs: Vec<bool>,
    ) -> Self {
        self.reference_bindings = reference_bindings;
        self.donated_inputs = donated_inputs;
        self.unread_inputs = unread_inputs;
        self.export_effects = true;
        self
    }

    /// Requests `precision` for ordinary dots with two `F32` inputs and default precision. This has the same semantics
    /// as the [session setting](crate::SessionCompilationOptions::with_default_f32_dot_precision).
    #[inline]
    pub fn with_default_f32_dot_precision(mut self, precision: DotInputPrecision) -> Self {
        self.default_f32_dot_precision = precision;
        self
    }

    /// Returns these options with `strategy` as the representation of ragged dots.
    #[inline]
    pub fn with_ragged_dot_lowering_strategy(mut self, strategy: RaggedDotLoweringStrategy) -> Self {
        self.ragged_dot_lowering_strategy = strategy;
        self
    }

    /// Returns these options with `rule` lowering the instructions of the operation named `operation_name` (i.e.,
    /// the name that [`Operation::name`](ryft_core::Operation::name) returns for it), in place of the lowering of
    /// their operation family and of any rule that these options held for that operation. The rule applies to every
    /// such instruction that the module lowers, in every region and private function, and it can still emit the
    /// lowering of the family.
    #[inline]
    pub fn with_lowering_rule<R: LoweringRule + 'static>(mut self, operation_name: impl Into<String>, rule: R) -> Self {
        self.lowering_rules = self.lowering_rules.with_rule(operation_name.into(), Arc::new(rule));
        self
    }

    /// Returns these options with `rule` replacing the calls of the named composite whose definition is named `name`
    /// (i.e., [`CompositeKey::name`](ryft_core::CompositeKey::name)), in place of any rule that these options held
    /// for that named composite, including a built-in one. The rule replaces a call unless its
    /// [`LoweringRule::replacement`] returns [`CompositeReplacement::None`](crate::CompositeReplacement::None)
    /// for the key, the boundary, and the target platform of the call, and every such call lowers its body. The body of
    /// a replaced call is not lowered or analyzed, and a call for which the rule returns an error reports that error.
    #[inline]
    pub fn with_named_composite_lowering_rule<R: LoweringRule + 'static>(
        mut self,
        name: impl Into<String>,
        rule: R,
    ) -> Self {
        self.lowering_rules = self.lowering_rules.with_named_composite_rule(name.into(), Arc::new(rule));
        self
    }

    /// Returns these options with `lowering_rules` as all of their [`LoweringRule`]s.
    #[inline]
    pub(crate) fn with_lowering_rules(mut self, lowering_rules: LoweringRules) -> Self {
        self.lowering_rules = lowering_rules;
        self
    }

    /// Returns these options with the annotated outputs flagged in `open_outputs` lowered open over auto mesh axes,
    /// so that the compiler chooses their placement over those axes. Supply one flag per logical output in output
    /// order, or an empty vector to close every annotated output. Lowering returns
    /// [`CompilationError::InvalidOptions`] for any other length.
    #[inline]
    pub fn with_open_outputs(mut self, open_outputs: Vec<bool>) -> Self {
        self.open_outputs = Some(open_outputs);
        self
    }

    /// Returns the hidden capture input type overrides, or [`None`] to use the types of the session constants.
    #[inline]
    pub fn capture_types(&self) -> Option<&[ArrayType]> {
        self.capture_types.as_deref()
    }

    /// Returns the global input type overrides, or [`None`] to use the program's input types.
    #[inline]
    pub fn input_types(&self) -> Option<&[ArrayType]> {
        self.input_types.as_deref()
    }

    /// Returns the global output type overrides, or [`None`] to use the program's output types.
    #[inline]
    pub fn output_types(&self) -> Option<&[ArrayType]> {
        self.output_types.as_deref()
    }

    /// Returns the public input sharding overrides used to derive entry input annotations, if supplied.
    #[inline]
    pub fn input_shardings(&self) -> Option<&[Sharding]> {
        self.input_shardings.as_deref()
    }

    /// Returns the output sharding overrides used to derive entry output annotations, if supplied.
    #[inline]
    pub fn output_shardings(&self) -> Option<&[Sharding]> {
        self.output_shardings.as_deref()
    }

    /// Returns the automatic layout requests in flat public input order, or an empty slice for no requests.
    #[inline]
    pub fn automatic_input_layouts(&self) -> &[bool] {
        &self.automatic_input_layouts
    }

    /// Returns the automatic layout requests in flat public output order, or an empty slice for no requests.
    #[inline]
    pub fn automatic_output_layouts(&self) -> &[bool] {
        &self.automatic_output_layouts
    }

    /// Returns the exact entry input sharding override, if supplied, including any hidden captures first.
    #[inline]
    pub fn exact_input_shardings(&self) -> Option<&EntryShardingOverride> {
        self.exact_input_shardings.as_ref()
    }

    /// Returns the exact entry output sharding override, if supplied.
    #[inline]
    pub fn exact_output_shardings(&self) -> Option<&EntryShardingOverride> {
        self.exact_output_shardings.as_ref()
    }

    /// Returns whether lowering prunes and simplifies the program first.
    #[inline]
    pub fn prunes(&self) -> bool {
        self.prune
    }

    /// Returns the case-sensitive PJRT platform names used for lowering, in the order of the platform index, or
    /// none when the program is lowered without a target platform.
    #[inline]
    pub fn target_platforms(&self) -> &[String] {
        &self.target_platforms
    }

    /// Returns whether the target supports the Shardy dialect.
    #[inline]
    pub(crate) fn supports_shardy(&self) -> bool {
        self.supports_shardy
    }

    /// Returns the external reference state recipes whose aliases the entry boundary records.
    #[inline]
    pub(crate) fn reference_bindings(&self) -> &[ExternalReferenceBinding] {
        &self.reference_bindings
    }

    /// Returns the flags of the public inputs whose buffers the caller gives up to every execution.
    #[inline]
    pub(crate) fn donated_inputs(&self) -> &[bool] {
        &self.donated_inputs
    }

    /// Returns the flags of the public inputs that the program never reads.
    #[inline]
    pub(crate) fn unread_inputs(&self) -> &[bool] {
        &self.unread_inputs
    }

    /// Returns whether the entry function exports the runtime ordered I/O token chain as an extra input and output.
    #[inline]
    pub(crate) fn exports_effects(&self) -> bool {
        self.export_effects
    }

    /// Returns the default input precision of ordinary `F32` dots.
    #[inline]
    pub fn default_f32_dot_precision(&self) -> DotInputPrecision {
        self.default_f32_dot_precision
    }

    /// Returns the representation of ragged dots.
    #[inline]
    pub fn ragged_dot_lowering_strategy(&self) -> RaggedDotLoweringStrategy {
        self.ragged_dot_lowering_strategy
    }

    /// Returns whether these options hold a rule that lowers the instructions of the operation named `operation_name`.
    #[inline]
    pub fn has_lowering_rule(&self, operation_name: &str) -> bool {
        self.lowering_rules.get(operation_name).is_some()
    }

    /// Returns the output flags for openness over auto mesh axes, or [`None`] to use the output sharding defaults.
    /// An empty slice closes every annotated output.
    #[inline]
    pub fn open_outputs(&self) -> Option<&[bool]> {
        self.open_outputs.as_deref()
    }

    /// Starts the input read analysis for a module lowered with these options.
    fn read_analysis<'a>(&'a self, target_platform: Option<&'a str>) -> RegionReadAnalysis<'a> {
        RegionReadAnalysis::new(target_platform, &self.lowering_rules)
    }
}

impl Default for LoweringOptions {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl<O: ProgramLoweringOperation> PrivateFunctionProgram for Program<Constant, O, Vec<Constant>, Vec<Constant>> {
    #[inline]
    fn lower_private_function<'c, 't: 'c>(
        &self,
        symbol: &str,
        lowering_context: &ProgramLoweringContext,
        mlir_context: &'c MlirContext<'t>,
        location: LocationRef<'c, 't>,
    ) -> Result<func::DetachedFuncOperation<'c, 't>, Error> {
        lower_private_function(symbol, self, 0, lowering_context, mlir_context, location)
    }
}

/// Exact entry boundary sharding overrides reported by [`LoweringOptions`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum EntryShardingOverride {
    /// Leave every value unannotated so that Shardy propagates placements from the program.
    Unannotated,

    /// Attach the supplied shardings in signature order and leave values with [`None`] unannotated.
    Values(Vec<Option<Sharding>>),
}

/// Boundary of the entry function of a lowered module, which [`ProgramLoweringAnalysisExtension::entry_boundary`]
/// derives from a program before anything is emitted.
pub(crate) struct EntryBoundary {
    /// Name of the entry function.
    function_name: String,

    /// Mapping from the program's logical inputs and outputs to executable slots.
    boundary_mapping: BoundaryMapping,

    /// Session constants bound by the entry function.
    session_constants: ProgramSessionConstants,

    /// Types of the logical inputs (i.e., of the captures followed by the public inputs).
    logical_input_types: Vec<ArrayType>,

    /// Types of the executable's array arguments, including hidden extent scalars.
    executable_input_types: Vec<ArrayType>,

    /// Types of the executable's array results, including hidden extent scalars.
    executable_output_types: Vec<ArrayType>,

    /// Executable array input slots whose layouts the compiler chooses.
    automatic_input_layouts: HashSet<usize>,

    /// Executable array output slots whose layouts the compiler chooses.
    automatic_output_layouts: HashSet<usize>,

    /// Buffer reuse hints keyed by executable input index.
    aliases: HashMap<usize, InputAlias>,

    /// Whether lowering ignored each public input's requested donation, or empty when no public input is donated.
    unusable_donations: Vec<bool>,
}

impl EntryBoundary {
    /// Maps the public layout requests for one boundary side to executable array slots. Conflicting requests are
    /// rejected even on an unread or erased value, whose executable slot is absent.
    fn automatic_layout_slots(
        side: BoundarySide,
        requests: &[bool],
        types: &[ArrayType],
        mapping: &[Option<usize>],
    ) -> Result<HashSet<usize>, Error> {
        if requests.is_empty() {
            return Ok(HashSet::new());
        }

        if requests.len() != types.len() {
            return Err(Error::Compilation(CompilationError::InvalidOptions {
                reason: format!(
                    "expected {} automatic {} layout flags or an empty list, but got {}",
                    types.len(),
                    side,
                    requests.len(),
                ),
            }));
        }

        let mut slots = HashSet::new();
        for (index, (&requested, r#type)) in requests.iter().zip(types).enumerate() {
            if !requested {
                continue;
            }
            if let Some(layout) = r#type.layout() {
                return Err(Error::Compilation(CompilationError::InvalidOptions {
                    reason: format!("public {side} {index} requests both an automatic layout and `{layout}`"),
                }));
            }
            slots.extend(mapping[index]);
        }

        Ok(slots)
    }

    /// Returns the buffer reuse hint for each eligible executable input. Reference states get their prescribed outputs
    /// first. Donated inputs prefer a compatible output with known sharding and matching layout requests. If the
    /// output sharding is open or only one side requests automatic layout, XLA decides whether to reuse the buffer.
    /// The types and shardings are in logical boundary order, with `capture_count` captures before the public inputs.
    /// The automatic layout sets name executable data slots.
    ///
    /// # Errors
    ///
    /// Returns [`LoweringError::InvalidReferenceStateAbi`] for a reference state whose input and output cannot alias,
    /// and [`CompilationError::DonationFlagCountMismatch`] when `donated_inputs` does not have one flag for each public
    /// input. A mutated reference state that requests an automatic input layout returns
    /// [`CompilationError::InvalidOptions`].
    #[allow(clippy::too_many_arguments)]
    fn aliases(
        reference_states: &[ExternalReferenceBinding],
        donated_inputs: &[bool],
        open_outputs: &[bool],
        automatic_input_layouts: &HashSet<usize>,
        automatic_output_layouts: &HashSet<usize>,
        capture_count: usize,
        boundary_mapping: &BoundaryMapping,
        input_types: &[ArrayType],
        output_types: &[ArrayType],
        input_shardings: &[Option<Sharding>],
        output_shardings: &[Option<Sharding>],
    ) -> Result<HashMap<usize, InputAlias>, Error> {
        /// Priority order for matching a donated input with an available output.
        enum DonationMatch {
            SameSharding,
            SameShardShape,
            CompilerChosen,
        }

        let mut aliases = HashMap::with_capacity(reference_states.len());
        let mut state_inputs = HashSet::with_capacity(reference_states.len());
        let mut aliased_outputs = HashSet::with_capacity(reference_states.len());
        for state in reference_states {
            let logical_input_index = state.source().flat_input_index(capture_count)?;
            if !state_inputs.insert(logical_input_index) {
                return Err(Error::Lowering(LoweringError::InvalidReferenceStateAbi {
                    message: format!("logical state input {logical_input_index} appears more than once"),
                }));
            }

            let input_type = input_types.get(logical_input_index).ok_or_else(|| {
                Error::Lowering(LoweringError::InvalidReferenceStateAbi {
                    message: format!("logical input index {logical_input_index} is out of range"),
                })
            })?;

            let executable_input_index = boundary_mapping.input_mapping()[logical_input_index].ok_or_else(|| {
                Error::Lowering(LoweringError::InvalidReferenceStateAbi {
                    message: format!(
                        "logical state input {logical_input_index} is erased from the executable boundary"
                    ),
                })
            })?;

            if state.is_mutated() && automatic_input_layouts.contains(&executable_input_index) {
                return Err(Error::Compilation(CompilationError::InvalidOptions {
                    reason: format!(
                        "mutated reference-state input {logical_input_index} cannot request an automatic layout"
                    ),
                }));
            }

            if let Some(logical_output_index) = state.output_index() {
                let output_type = output_types.get(logical_output_index).ok_or_else(|| {
                    Error::Lowering(LoweringError::InvalidReferenceStateAbi {
                        message: format!("logical output index {logical_output_index} is out of range"),
                    })
                })?;

                let executable_output_index =
                    boundary_mapping.output_mapping()[logical_output_index].ok_or_else(|| {
                        Error::Lowering(LoweringError::InvalidReferenceStateAbi {
                            message: format!(
                                "logical state output {logical_output_index} is erased from the executable boundary",
                            ),
                        })
                    })?;

                if input_type.static_shape().is_none() || output_type.static_shape().is_none() {
                    return Err(Error::Lowering(LoweringError::InvalidReferenceStateAbi {
                        message: format!(
                            "state input {logical_input_index} and output {logical_output_index} must be static \
                             because bounded dynamic mutation alias compatibility is unsupported",
                        ),
                    }));
                }

                if input_type.memory() != Memory::Device || output_type.memory() != Memory::Device {
                    return Err(Error::Lowering(LoweringError::InvalidReferenceStateAbi {
                        message: format!(
                            "state input {logical_input_index} and output {logical_output_index} must use device \
                             memory",
                        ),
                    }));
                }

                if input_type != output_type {
                    return Err(Error::Lowering(LoweringError::InvalidReferenceStateAbi {
                        message: format!(
                            "state input {logical_input_index} type `{input_type}` is incompatible with output \
                             {logical_output_index} type `{output_type}`",
                        ),
                    }));
                }

                match (&input_shardings[logical_input_index], &output_shardings[logical_output_index]) {
                    (Some(input_sharding), Some(output_sharding)) if input_sharding != output_sharding => {
                        return Err(Error::Lowering(LoweringError::InvalidReferenceStateAbi {
                            message: format!(
                                "state input {logical_input_index} and output {logical_output_index} \
                                 must use the same sharding",
                            ),
                        }));
                    }
                    (Some(_), None) | (None, Some(_)) => {
                        return Err(Error::Lowering(LoweringError::InvalidReferenceStateAbi {
                            message:
                                "reference-state aliases require both input and output sharding metadata or neither"
                                    .to_string(),
                        }));
                    }
                    _ => {}
                }

                if !aliased_outputs.insert(executable_output_index) {
                    return Err(Error::Lowering(LoweringError::InvalidReferenceStateAbi {
                        message: "reference-state aliases must be injective".to_string(),
                    }));
                }

                // Distinct logical inputs, which `state_inputs` enforces above, map to distinct executable slots,
                // so this insertion can never displace an earlier alias.
                aliases.insert(executable_input_index, InputAlias::Output(executable_output_index));
            }
        }

        if !donated_inputs.is_empty() && donated_inputs.len() != input_types.len() - capture_count {
            return Err(Error::Compilation(CompilationError::DonationFlagCountMismatch {
                expected: input_types.len() - capture_count,
                actual: donated_inputs.len(),
            }));
        }

        // All boundary shardings share one mesh topology, including when individual slots have no annotation.
        let has_open_outputs = open_outputs.contains(&true)
            && input_shardings
                .iter()
                .chain(output_shardings)
                .flatten()
                .next()
                .is_some_and(|sharding| sharding.mesh().device_count() > 1);

        // Finish each pass for all inputs so that a weaker match cannot claim another input's preferred output.
        let has_compiler_choices =
            has_open_outputs || !automatic_input_layouts.is_empty() || !automatic_output_layouts.is_empty();
        let passes = [DonationMatch::SameSharding, DonationMatch::SameShardShape]
            .into_iter()
            .chain(has_compiler_choices.then_some(DonationMatch::CompilerChosen));
        for pass in passes {
            for (input_index, _) in donated_inputs.iter().enumerate().filter(|(_, donated)| **donated) {
                let logical_input_index = capture_count + input_index;
                let input_type = &input_types[logical_input_index];
                let Some(executable_input_index) = boundary_mapping.input_mapping()[logical_input_index] else {
                    continue;
                };

                if state_inputs.contains(&logical_input_index)
                    || aliases.contains_key(&executable_input_index)
                    || input_type.static_shape().is_none()
                    || input_type.memory() != Memory::Device
                {
                    continue;
                }

                let input_sharding = &input_shardings[logical_input_index];
                let executable_output_index =
                    output_types.iter().enumerate().find_map(|(logical_output_index, output_type)| {
                        let executable_output_index = boundary_mapping.output_mapping()[logical_output_index]?;
                        let output_sharding = &output_shardings[logical_output_index];
                        let open_output = has_open_outputs && open_outputs[logical_output_index];
                        let automatic_layout_mismatch = automatic_input_layouts.contains(&executable_input_index)
                            != automatic_output_layouts.contains(&executable_output_index);
                        if (open_output || automatic_layout_mismatch) != matches!(pass, DonationMatch::CompilerChosen)
                            || aliased_outputs.contains(&executable_output_index)
                        {
                            return None;
                        }

                        if input_type.data_type() != output_type.data_type()
                            || input_type.shape() != output_type.shape()
                            || input_type.memory() != output_type.memory()
                            || (!automatic_layout_mismatch && input_type.layout() != output_type.layout())
                        {
                            return None;
                        }

                        // Different shardings can still let every device reuse its input buffer when they split
                        // each dimension into local shards of the same static extent.
                        let same_shard_shape = || {
                            let input_sharding = input_sharding.as_ref()?;
                            let output_sharding = output_sharding.as_ref()?;
                            let shape = input_type.static_shape()?;

                            // The extent of the shards of each dimension, or `None` when a dimension is
                            // unconstrained, names an axis that the mesh does not have, or is not split evenly.
                            let shard_extents = |sharding: &Sharding| {
                                if sharding.rank() != shape.rank() {
                                    return None;
                                }

                                shape
                                    .dimensions()
                                    .iter()
                                    .zip(sharding.dimensions())
                                    .map(|(&extent, dimension)| match dimension {
                                        ShardingDimension::Replicated => Some(extent),
                                        ShardingDimension::Sharded(axes) => {
                                            let count = axes
                                                .iter()
                                                .map(|axis| sharding.mesh().axis_size(axis))
                                                .product::<Option<usize>>()?;
                                            (count != 0 && extent % count == 0).then(|| extent / count)
                                        }
                                        ShardingDimension::Unconstrained => None,
                                    })
                                    .collect::<Option<Vec<_>>>()
                            };

                            Some(
                                input_sharding.mesh() == output_sharding.mesh()
                                    && shard_extents(input_sharding)
                                        .is_some_and(|extents| Some(extents) == shard_extents(output_sharding)),
                            )
                        };
                        let shares_buffers = match pass {
                            DonationMatch::SameSharding => {
                                output_type == input_type && output_sharding == input_sharding
                            }
                            DonationMatch::SameShardShape => same_shard_shape()?,
                            DonationMatch::CompilerChosen => {
                                // XLA resolves an open output's shard shape or a layout chosen on just one side.
                                open_output || input_sharding == output_sharding || same_shard_shape()?
                            }
                        };

                        shares_buffers.then_some(executable_output_index)
                    });

                if let Some(executable_output_index) = executable_output_index {
                    let alias = if matches!(pass, DonationMatch::CompilerChosen) {
                        InputAlias::BufferDonor
                    } else {
                        aliased_outputs.insert(executable_output_index);
                        InputAlias::Output(executable_output_index)
                    };

                    aliases.insert(executable_input_index, alias);
                }
            }
        }

        Ok(aliases)
    }

    /// Returns the MLIR types and attributes of the entry function arguments and results in executable order.
    /// `input_shardings` and `output_shardings` follow logical boundary order, with captures first on the input side.
    /// The attributes declare sharding, memory kind, layout, and buffer reuse hints.
    ///
    /// # Errors
    ///
    /// Returns errors from lowering the boundary types, shardings, or layouts.
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    fn lower_attributes<'c, 't>(
        &self,
        input_shardings: &[Option<Sharding>],
        output_shardings: &[Option<Sharding>],
        open_outputs: &[bool],
        supports_shardy: bool,
        mlir_context: &'c MlirContext<'t>,
        location: LocationRef<'c, 't>,
    ) -> Result<(Vec<TypeAndAttributes<'c, 't, 'static>>, Vec<TypeAndAttributes<'c, 't, 'static>>), Error> {
        let Self { boundary_mapping, executable_input_types, executable_output_types, aliases, .. } = self;
        let mut argument_types = executable_input_types
            .iter()
            .map(|array_type| array_type.lower(mlir_context, location).map(|r#type| r#type.as_ref()))
            .collect::<Result<Vec<_>, _>>()?;

        if boundary_mapping.has_ordered_io() {
            argument_types.push(mlir_context.stable_hlo_token_type()?.as_ref());
        }

        if boundary_mapping.platform_index_input_index().is_some() {
            argument_types.push(ArrayType::scalar(DataType::I32).lower(mlir_context, location)?.as_ref());
        }

        let mut result_types = executable_output_types
            .iter()
            .map(|array_type| array_type.lower(mlir_context, location).map(|r#type| r#type.as_ref()))
            .collect::<Result<Vec<_>, _>>()?;

        if boundary_mapping.has_ordered_io() {
            result_types.push(mlir_context.stable_hlo_token_type()?.as_ref());
        }

        let mut argument_sharding_attributes = boundary_mapping
            .executable_optional_input_shardings(input_shardings)?
            .iter()
            .map(|sharding| {
                sharding.as_ref().map(|sharding| sharding.lower(OpenDimensions::None, location)).transpose()
            })
            .collect::<Result<Vec<_>, _>>()?;

        // Results whose placement over auto mesh axes the compiler chooses are open over those axes.
        let executable_open_outputs =
            if open_outputs.is_empty() { Vec::new() } else { boundary_mapping.select_output_entries(open_outputs)? };
        let mut result_sharding_attributes = boundary_mapping
            .executable_optional_output_shardings(output_shardings)?
            .iter()
            .enumerate()
            .map(|(index, sharding)| {
                let open = executable_open_outputs.get(index).copied().unwrap_or(false);
                let open_dimensions = if open { OpenDimensions::All } else { OpenDimensions::None };
                sharding.as_ref().map(|sharding| sharding.lower(open_dimensions, location)).transpose()
            })
            .collect::<Result<Vec<_>, _>>()?;

        // The effect token of a signature side is annotated when any value of that side is, as each device threads its
        // own token.
        if boundary_mapping.has_ordered_io() {
            let token_sharding = mlir_context.shardy_tensor_sharding(
                mlir_context.flat_symbol_ref_attribute(SHARDY_MESH_SYMBOL_NAME),
                &[],
                &[],
                &[],
                shardy::ReductionOperation::Sum,
            )?;

            for shardings in [&mut argument_sharding_attributes, &mut result_sharding_attributes] {
                if shardings.iter().any(Option::is_some) {
                    shardings.push(Some(token_sharding));
                }
            }
        }

        // Internal layout constraints do not constrain the executable ABI. Declare layouts at the executable boundary,
        // whose types already omit static zeros and include hidden extent scalars, while tokens have no array type.
        // Declare placements for array slots, including captures. The appended effect token carries only ordering.
        // Default device placement needs no attribute, but host identities still need attributes even without
        // transfers.
        let function_arguments = argument_types
            .iter()
            .enumerate()
            .map(|(index, tensor_type)| {
                let mut attributes = HashMap::new();
                if supports_shardy
                    && let Some(sharding) = argument_sharding_attributes.get(index).and_then(Option::as_ref)
                {
                    attributes.insert("sdy.sharding".into(), sharding.as_ref());
                }

                if let Some(r#type) =
                    executable_input_types.get(index).filter(|r#type| r#type.memory() != Memory::Device)
                {
                    attributes.insert(
                        "mhlo.memory_kind".into(),
                        mlir_context.string_attribute(r#type.memory().placement_kind()).as_ref(),
                    );
                }

                if let Some(alias) = aliases.get(&index) {
                    let (name, attribute) = match alias {
                        InputAlias::Output(index) => (
                            "tf.aliasing_output",
                            mlir_context
                                .integer_attribute(mlir_context.signless_integer_type(64), *index as i64)
                                .as_ref(),
                        ),
                        InputAlias::BufferDonor => ("jax.buffer_donor", mlir_context.boolean_attribute(true).as_ref()),
                    };
                    attributes.insert(name.into(), attribute);
                }

                if let Some(array_type) = executable_input_types.get(index)
                    && let Some(layout) = Self::lower_layout_attribute(
                        array_type,
                        BoundarySide::Input,
                        self.automatic_input_layouts.contains(&index),
                        mlir_context,
                    )?
                {
                    attributes.insert("mhlo.layout_mode".into(), layout.as_ref());
                }

                let attributes = (!attributes.is_empty()).then_some(attributes);
                Ok::<_, Error>(TypeAndAttributes { r#type: tensor_type.as_ref(), attributes })
            })
            .collect::<Result<Vec<_>, _>>()?;

        let function_results = result_types
            .iter()
            .enumerate()
            .map(|(index, tensor_type)| {
                let mut attributes = HashMap::new();
                if supports_shardy
                    && let Some(sharding) = result_sharding_attributes.get(index).and_then(Option::as_ref)
                {
                    attributes.insert("sdy.sharding".into(), sharding.as_ref());
                }

                if let Some(r#type) =
                    executable_output_types.get(index).filter(|r#type| r#type.memory() != Memory::Device)
                {
                    attributes.insert(
                        "mhlo.memory_kind".into(),
                        mlir_context.string_attribute(r#type.memory().placement_kind()).as_ref(),
                    );
                }

                if let Some(array_type) = executable_output_types.get(index)
                    && let Some(layout) = Self::lower_layout_attribute(
                        array_type,
                        BoundarySide::Output,
                        self.automatic_output_layouts.contains(&index),
                        mlir_context,
                    )?
                {
                    attributes.insert("mhlo.layout_mode".into(), layout.as_ref());
                }

                let attributes = (!attributes.is_empty()).then_some(attributes);
                Ok::<_, Error>(TypeAndAttributes { r#type: tensor_type.as_ref(), attributes })
            })
            .collect::<Result<Vec<_>, _>>()?;

        Ok((function_arguments, function_results))
    }

    /// Encodes the layout of an executable input or output as the PJRT `mhlo.layout_mode` attribute. An automatic
    /// request lets the compiler choose the layout. Otherwise the array's explicit layout, if any, determines the
    /// attribute. Internal layout constraints apply to intermediate values.
    ///
    /// # Errors
    ///
    /// Returns [`LoweringError::UnsupportedOperation`] for a strided layout or a bounded dynamic output whose
    /// layout is not row-major or whose automatic layout could select a non-row-major order.
    fn lower_layout_attribute<'c, 't>(
        array_type: &ArrayType,
        side: BoundarySide,
        automatic: bool,
        mlir_context: &'c MlirContext<'t>,
    ) -> Result<Option<StringAttributeRef<'c, 't>>, Error> {
        // The pinned XLA SliceToDynamic emitter requires row-major source/result layouts. A rank-one array has
        // only one dimension order, so allowing the compiler to choose it is safe.
        if automatic {
            if side == BoundarySide::Output && array_type.rank() > 1 && array_type.static_shape().is_none() {
                return Err(Error::Lowering(LoweringError::UnsupportedOperation {
                    operation: "executable boundary layout".to_string(),
                    reason: "automatic bounded dynamic output layout requires rank one".to_string(),
                }));
            }
            return Ok(Some(mlir_context.string_attribute("auto")));
        }

        let Some(layout) = array_type.layout() else {
            return Ok(None);
        };
        let Layout::Tiled(tiled) = layout else {
            return Err(Error::Lowering(LoweringError::UnsupportedOperation {
                operation: "executable boundary layout".to_string(),
                reason: format!("strided {side} layout `{layout}`"),
            }));
        };

        if side == BoundarySide::Output
            && array_type.static_shape().is_none()
            && !tiled.minor_to_major().iter().copied().eq((0..array_type.rank()).rev())
        {
            return Err(Error::Lowering(LoweringError::UnsupportedOperation {
                operation: "executable boundary layout".to_string(),
                reason: format!("non-row-major bounded dynamic output layout `{layout}`"),
            }));
        }

        Ok(Some(mlir_context.string_attribute(tiled.to_pjrt().map_err(ProgramError::custom)?.to_string().as_str())))
    }

    /// Lowers the entry function body into `function_block`. It reconstructs the logical inputs from the executable
    /// arguments, completes pending input reductions, lowers `program`, and emits `func.return` with the executable
    /// results. `input_shardings` follows logical input order, with the `capture_count` captures first.
    #[allow(clippy::too_many_arguments)]
    fn lower_body<'b, 'c: 'b, 't: 'c, ProgramInput, ProgramOutput, O: ProgramLoweringOperation>(
        &self,
        program: &Program<Constant, O, ProgramInput, ProgramOutput>,
        capture_count: usize,
        input_shardings: &[Option<Sharding>],
        supports_shardy: bool,
        function_block: &'b DetachedBlock<'c, 't>,
        lowering_context: &ProgramLoweringContext,
        mlir_context: &'c MlirContext<'t>,
        location: LocationRef<'c, 't>,
    ) -> Result<(), Error>
    where
        ProgramInput: Parameterized<Constant>,
        ProgramOutput: Parameterized<Constant>,
    {
        let Self { boundary_mapping, session_constants, logical_input_types, executable_input_types, .. } = self;

        // The entry function is the outermost scope of its body. It binds the session constants of the boundary,
        // whose values are the last of its captured values.
        let session_count = session_constants.inputs.len();
        let entry_context = LoweringContext::<O>::new(lowering_context.clone(), function_block.as_ref(), location)
            .with_session_constants(session_constants.inputs.iter().chain(&session_constants.forwarded));
        let mut function_block_ref = function_block.as_ref();
        let mut logical_input_values = Vec::with_capacity(logical_input_types.len());
        for (logical_index, array_type) in logical_input_types.iter().enumerate() {
            let value = match boundary_mapping.input_mapping()[logical_index] {
                Some(executable_index) => {
                    let mut value = function_block.argument(executable_index).unwrap().as_ref();
                    let mut refined_type = executable_input_types[executable_index].clone();
                    for input_dimension in boundary_mapping
                        .input_dimensions()
                        .iter()
                        .filter(|dimension| dimension.logical_input_index() == logical_index)
                    {
                        let mut dimensions = refined_type.shape().dimensions().to_vec();
                        dimensions[input_dimension.axis()] =
                            array_type.shape().dimensions()[input_dimension.axis()].clone();
                        refined_type = refined_type.with_shape(Shape::new(dimensions));
                        let size = function_block.argument(input_dimension.executable_input_index()).unwrap().as_ref();
                        let operation = function_block_ref.append_operation(stable_hlo::set_dimension_size(
                            value,
                            size,
                            refined_type.lower(mlir_context, location)?,
                            input_dimension.axis(),
                            location,
                        )?)?;
                        value = operation.result(0).unwrap().as_ref();
                    }
                    value
                }
                None => {
                    let value = array_type.lower_i64_splat(0, &mut function_block_ref, location.as_ref())?;

                    // An unread input (refer to `unread_logical_inputs` above) is a placeholder that no emitted region
                    // reads and that XLA removes, so its sharding is not applied either.
                    if boundary_mapping.is_unread_input(logical_index) {
                        logical_input_values.push(value);
                        continue;
                    }
                    value
                }
            };

            debug_assert_eq!(value.r#type()?, array_type.lower(mlir_context, location)?.as_ref());

            // An input that arrives with a pending reduction that its type does not record (i.e., over auto mesh axes,
            // which an input sharding override states and types never record) is reduced where it enters, because no
            // value of the program can carry that reduction. The sharding constraint is the transition that Shardy
            // accepts, and it completes the reduction (e.g., in the reshard that `Array::to_placement` compiles from
            // such a source onto a sharding without it). An input whose type records a pending reduction and that
            // arrives split along auto mesh axes, which its type cannot record, is constrained to its sharding where
            // it enters as well, so that the constraints that carry its pending reduction through the program keep
            // that split.
            let value = match &input_shardings[logical_index] {
                Some(sharding)
                    if supports_shardy
                        && (sharding
                            .unreduced_axes()
                            .iter()
                            .any(|axis| !array_type.unreduced_axes().contains(axis))
                            || !array_type.unreduced_axes().is_empty()
                                && array_type.sharding().is_some_and(|stated| {
                                    stated.dimensions_with_unconstrained_replicated()
                                        != sharding.dimensions_with_unconstrained_replicated()
                                })) =>
                {
                    // The constraint completes the pending reduction along the axes that the type does not record, with
                    // a collective that must make that completion for the data type of the input. The whole transition
                    // is checked as well, because the axes that the type records stay pending.
                    let unrecorded = |axis: &&String| !array_type.unreduced_axes().contains(*axis);
                    let (completed, kept): (Vec<&String>, Vec<&String>) =
                        sharding.unreduced_axes().iter().partition(unrecorded);
                    let kind = sharding.unreduced_kind();
                    let change = ReductionChange::Complete(kind);
                    let data_type = array_type.data_type();
                    let axes = completed.iter().copied();

                    validate_pending_reduction_change(data_type, change, sharding, axes, "input_shardings")?;
                    validate_partial_completion(data_type, kind, sharding, completed, kept, "input_shardings")?;

                    let reduced = sharding.clone().with_unreduced_axes(array_type.unreduced_axes().iter().cloned())?;
                    let block = &mut function_block_ref;

                    entry_context.lower_pending_reduction_constraint(&reduced, value, block, location.as_ref())?
                }
                _ => value,
            };

            logical_input_values.push(value);
        }

        let (capture_values, public_input_values) = logical_input_values.split_at(capture_count);

        // Ordinary module callers lower an unlifted program whose entry inputs are only the public inputs. The
        // compilation domain instead supplies the program with lifted captures, so that core reference discharge and
        // lowering observe the same arena. In that form the complete logical input list is also the entry input list,
        // while the leading prefix still serves attached `CaptureReference` constants. No third boundary form exists,
        // so the entry input count must match one of those two shapes exactly. Session constants are not program
        // inputs, so the lifted form omits the trailing session constants of the capture prefix from the entry inputs,
        // while `capture_values` keeps them as its suffix for `LoweringContext::lower_session_constant`.
        debug_assert!(
            program.input_count() + session_count == logical_input_values.len()
                || program.input_count() == public_input_values.len(),
        );

        let lifted_input_values: Vec<_>;
        let input_values = if program.input_count() + session_count == logical_input_values.len() {
            lifted_input_values = capture_values[..capture_values.len() - session_count]
                .iter()
                .chain(public_input_values)
                .copied()
                .collect();
            lifted_input_values.as_slice()
        } else {
            public_input_values
        };

        // Bind placeholders after the hidden inputs for arrays passed only to unread instruction inputs.
        let mut captured_values = Cow::Borrowed(capture_values);
        for constant in &session_constants.forwarded {
            let value = constant.r#type().lower_i64_splat(0, &mut function_block_ref, location.as_ref())?;
            captured_values.to_mut().push(value);
        }

        let mut effect_tokens = EffectTokens::default();
        if let Some(index) = boundary_mapping.ordered_io_input_index() {
            effect_tokens.set(EffectClass::OrderedIo, function_block.argument(index).unwrap().as_ref());
        }

        let mut entry_context = entry_context.with_captured_values(&captured_values).with_effect_tokens(effect_tokens);
        let logical_outputs = program.lower_inline(&mut entry_context, input_values)?;
        let effect_tokens = *entry_context.effect_tokens();

        let mut executable_outputs = boundary_mapping.select_output_entries(logical_outputs.as_slice())?;

        // XLA writes the runtime-size trailer of a bounded dynamic result only in the `SliceToDynamic` that
        // `DynamicPadder` inserts before each output leaf. When several such leaves carry values that XLA proves
        // equal (e.g., the same SSA value or equal computations merged by CSE), one `SliceToDynamic` survives and copy
        // insertion fills the other result with a plain copy of the bounded payload, which leaves its trailer unset
        // (i.e., the buffer reports zero-sized dynamic dimensions). Routing these results through one optimization
        // barrier makes every leaf a distinct barrier result. XLA expands barriers only after copy insertion, so each
        // leaf keeps its own `SliceToDynamic`. A single dynamic result cannot alias a static one, so the barrier is
        // only needed with two or more of them.
        let mut dynamic_output_slots = boundary_mapping
            .output_dimensions()
            .iter()
            .map(|output_dimension| boundary_mapping.output_mapping()[output_dimension.logical_output_index()].unwrap())
            .collect::<Vec<_>>();
        dynamic_output_slots.dedup();
        if dynamic_output_slots.len() > 1 {
            let barrier_inputs =
                dynamic_output_slots.iter().map(|index| executable_outputs[*index]).collect::<Vec<_>>();
            let barrier = function_block_ref
                .append_operation(stable_hlo::optimization_barrier(barrier_inputs.as_slice(), location)?)?;
            for (result_index, executable_index) in dynamic_output_slots.into_iter().enumerate() {
                executable_outputs[executable_index] = barrier.result(result_index).unwrap().as_ref();
            }
        }

        for output_dimension in boundary_mapping.output_dimensions() {
            executable_outputs.push(logical_outputs[output_dimension.logical_output_index()].widen_dimension_to_i64(
                output_dimension.axis(),
                &mut function_block_ref,
                location.as_ref(),
            )?);
        }

        if boundary_mapping.has_ordered_io() {
            executable_outputs.push(effect_tokens.get(EffectClass::OrderedIo).unwrap());
        }

        function_block_ref.append_operation(func::r#return(executable_outputs.as_slice(), location)?)?;

        Ok(())
    }
}

/// Buffer reuse hint attached to an executable input.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum InputAlias {
    /// The input may share its buffer with the executable output at this index.
    Output(usize),

    /// XLA may select an output after it has determined shard placement.
    BufferDonor,
}

/// Distinct session constants bound by a lowered program's entry function. Each group preserves the order in which
/// the constants first appear among the emitted region atoms, so every process assigns the same input slots.
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct ProgramSessionConstants {
    /// Constants supplied as hidden entry inputs after the lifted captures.
    inputs: Vec<SessionConstant>,

    /// Statically shaped constants passed only to unread instruction inputs. Lowering supplies a bufferless value.
    forwarded: Vec<SessionConstant>,
}

impl ProgramSessionConstants {
    /// Classifies the session constants of the supplied regions using the module's read analysis. Callers enter
    /// callees for the whole program and skip them for eager placement within a single capture scope. A live read
    /// anywhere makes a constant an input. Dynamically shaped arrays also need an input to supply their extents.
    /// Constants with no uses remain inputs when the caller lowers an unpruned program.
    pub(crate) fn from_regions<'r, O: 'r + ProgramLoweringOperation>(
        regions: impl IntoIterator<Item = RegionRef<'r, Constant, O>>,
        mut analysis: RegionReadAnalysis<'_>,
    ) -> Self {
        /// Strongest use observed across all occurrences of a session constant.
        enum Usage {
            Unused,
            Forwarded,
            Read,
        }

        let mut indices = HashMap::new();
        let mut constants = Vec::new();
        for region in regions {
            let mut has_session_constants = false;
            for constant in region.atoms().iter().filter_map(|atom| atom.as_constant()?.session_constant()) {
                has_session_constants = true;
                indices.entry(constant.clone()).or_insert_with(|| {
                    let index = constants.len();
                    constants.push((constant, Usage::Unused));
                    index
                });
            }

            if has_session_constants {
                // Region IDs are local to their arena. The caller can supply regions from different programs.
                analysis.unread_call_inputs.clear();
                region.visit_atom_reads(&mut analysis, |id, is_live| {
                    if let Some(constant) =
                        region.atoms().get(id.index()).and_then(|atom| atom.as_constant()?.session_constant())
                    {
                        let usage = &mut constants[indices[&constant]].1;
                        if is_live {
                            *usage = Usage::Read;
                        } else if matches!(usage, Usage::Unused) {
                            *usage = Usage::Forwarded;
                        }
                    }
                });
            }
        }

        let mut inputs = Vec::new();
        let mut forwarded = Vec::new();
        for (constant, usage) in constants {
            match usage {
                Usage::Forwarded if constant.r#type().static_shape().is_some() => forwarded.push(constant),
                _ => inputs.push(constant),
            }
        }

        Self { inputs, forwarded }
    }

    /// Returns the session constants of a module that binds all of `constants` (e.g., those of a program on each of
    /// the platforms that the module is lowered for). A constant that is a hidden input anywhere is a hidden input, and
    /// the constants that are only passed on everywhere stay so. Each group keeps the order of first occurrence.
    pub(crate) fn union(constants: impl IntoIterator<Item = Self>) -> Self {
        let constants = constants.into_iter().collect::<Vec<_>>();
        let mut seen = HashSet::new();
        let inputs = constants
            .iter()
            .flat_map(|constants| &constants.inputs)
            .filter(|constant| seen.insert(*constant))
            .cloned()
            .collect();
        let forwarded = constants
            .iter()
            .flat_map(|constants| &constants.forwarded)
            .filter(|constant| seen.insert(*constant))
            .cloned()
            .collect();
        Self { inputs, forwarded }
    }

    /// Returns the constants to supply as hidden inputs, in first-occurrence order.
    #[inline]
    pub(crate) fn inputs(&self) -> &[SessionConstant] {
        &self.inputs
    }

    /// Returns the statically shaped constants passed only to unread instruction inputs, in first-occurrence order.
    #[inline]
    pub(crate) fn forwarded(&self) -> &[SessionConstant] {
        &self.forwarded
    }

    /// Returns the constants to supply as hidden inputs, in first-occurrence order.
    #[inline]
    pub(crate) fn into_inputs(self) -> Vec<SessionConstant> {
        self.inputs
    }
}

/// Prepares XLA programs for lowering and analyzes their input use, effects, references, and placements.
pub(crate) trait ProgramLoweringAnalysisExtension: Sized {
    /// Operation family of the program.
    type Operation: ProgramLoweringOperation;

    /// Returns this program as lowering emits it, without the unused outputs of its instructions that carry regions,
    /// together with the computations that only those outputs use (i.e., like [`Program::into_pruned`]), and without
    /// every other instruction that neither an output nor an observable effect needs (i.e., like
    /// [`Program::into_simplified`]). Every entry point that lowers a program (i.e., the compilation of a
    /// [`Session`](crate::Session) and the StableHLO export of traced programs) lowers this program, and
    /// [`RegionPlacementRequests::requests`] analyzes it, so that the validation of placements, the lowering itself,
    /// commitment, and the devices that a program names all see the same instructions. Whether a call still names
    /// devices is read for `target_platform`, so a callee that names devices only inside a body that lowering for
    /// that platform replaces names none. A `call` whose callee names no devices anymore (e.g., because pruning dropped
    /// the only request that named them) loses the mesh that it recorded for them.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`Program::into_pruned`] and [`Program::into_simplified`], and
    /// [`ProgramError::MalformedProgram`] when the family cannot hold a `call` that it holds without its mesh.
    fn pruned_for_lowering(&self, target_platform: Option<&str>, rules: &LoweringRules) -> Result<Self, ProgramError>;

    /// Returns whether an instruction in a region that lowering emits for `target_platform` under `rules` declares
    /// ordered state. XLA cannot represent state in any such region, including state omitted from the effect summary
    /// of the enclosing operation. This checks the regions returned by [`RegionLoweringExtension::emitted_regions`],
    /// skipping dormant rules, replaced composite bodies, and bodies of scans that admit no iteration.
    fn contains_unresolved_state(&self, target_platform: Option<&str>, rules: &LoweringRules) -> bool;

    /// Returns whether a region that lowering emits for `target_platform` under `rules` contains a reference-typed
    /// atom or an instruction that declares a [`ReferenceEffect`](ryft_core::ReferenceEffect). This checks the same
    /// regions as [`Self::contains_unresolved_state`]. Passing through a reference or forwarding a reference capture
    /// can leave reference values in those regions even when no instruction declares ordered state.
    fn contains_unresolved_references(&self, target_platform: Option<&str>, rules: &LoweringRules) -> bool;

    /// Returns whether this program requests the placement of a value explicitly in any of the regions that lowering
    /// emits, through a `place` with a target, a `constrain_sharding`, or a `call` whose callee names devices (i.e.,
    /// carries a sharding override of its boundary or requests a placement itself), whether or not that value reaches
    /// an output. Only a request of the program that lowering emits (i.e., [`Self::pruned_for_lowering`]) counts, so a
    /// wrapper that drops the only output of a callee that places a value requests nothing. Such calls count because
    /// their callees cannot show their overrides (e.g., a replicated override over auto mesh axes stages nothing).
    /// The callees of calls are among the regions that lowering emits, so a request inside a callee counts too.
    /// A `place` without a target leaves its input where it is, so it requests nothing. A `place` with a device
    /// target (i.e., a [`PlacementRequest::Device`]) is counted, as an explicit device commits an array eagerly.
    /// A `place` with an in-place target (i.e., a [`PlacementRequest::InPlace`]) is counted too. A `reshard` is
    /// not counted.
    ///
    /// With `includes_memory_requests` unset, an in-place target is not counted, because it names no devices. This is
    /// how a compiled function decides whether it names the devices of its mesh, and commits its outputs there.
    ///
    /// The program is analyzed for `target_platform`, so a request inside a body that lowering for that platform
    /// replaces is not counted, and with [`None`] no region is replaced.
    fn has_placement_requests(
        &self,
        target_platform: Option<&str>,
        rules: &LoweringRules,
        includes_memory_requests: bool,
    ) -> bool
    where
        Self::Operation: 'static;

    /// Returns where the sharding of each of the first `output_count` outputs of this program comes from (refer to
    /// [`OutputShardingSource`]), or [`None`] for an output whose sharding the program does not determine. An output
    /// that a `place` in the entry region produces has the placement of its target, which states the placement along
    /// every mesh axis, including the auto mesh axes that the output type drops. The program determines no sharding
    /// for an output of `condition`, `scan`, or `while`, whose regions are not followed, so [`entry_output_shardings`]
    /// gives it its declared sharding or an entry output override. For a bufferless output that is also its final
    /// placement, because the compiler has no output buffer from which to report a placement along auto axes. An output
    /// that is an entry input is placed where that input enters the program. An output that returns a session constant
    /// is placed as the hidden input that supplies it, whose sharding `constant_sharding` returns.
    ///
    /// Operations that return the value of an input together with its placement are followed back to that input, so
    /// that an output keeps the placement of a `place` or of an entry input that precedes them. These are a `place`
    /// without a target, which leaves its input where it is, a `place` with a device target, which keeps the sharding
    /// of its input on the only device of the program mesh, `transfer_to_memory`, which only changes the memory of its
    /// input as a `place` with an in-place target does, `stop_gradient` and `tag`, which only mark values for program
    /// transforms, and identity `broadcast` operations that forget a compatible global sharding on an explicit mesh.
    /// A device target that completes a pending reduction over mesh axes of size one gives its output another sharding
    /// than its input, so such an output is placed as its type states instead. A `call` always runs its callee,
    /// whose outputs are the outputs of the call, so an output of a call has the placement that the callee gives the
    /// corresponding callee output, and a callee output that returns a callee input is followed back to the
    /// corresponding input of the call. The boundary of the callee takes precedence, because the callee body cannot
    /// always show it, so an output of the call that a sharding override of a callee output covers is placed as that
    /// override, and one that returns a callee input with an effective boundary sharding (i.e., its override or
    /// otherwise where the executable of the callee places it, refer to [`CallOperation::boundary_input_sharding`])
    /// is placed as that sharding. Lowering constrains that output or input of the call to that sharding as well,
    /// so that the call places it alike whether a program returns it or consumes it (refer to the lowering of
    /// [`CallOperation`]). Other operations that return a value equal to an input are not followed, because they
    /// change its placement (e.g., `reshard` and `constrain_sharding`) or because the compiler is free to place their
    /// outputs differently (e.g., the `optimization_barrier` of rematerialization).
    fn output_sharding_sources<F: Fn(&SessionConstant) -> Sharding>(
        &self,
        output_count: usize,
        constant_sharding: F,
    ) -> Vec<Option<OutputShardingSource>>;

    /// Returns one flag per logical input, set when the executable can omit that input because it is unread. The first
    /// `capture_count` inputs are captures, ending with `session_constant_count` session constants. For the preceding
    /// captures, [`RegionLoweringExtension::used_captures`] determines which the emitted regions read. This mask treats
    /// session constants as read. The caller supplies `unread_public_inputs` for the public inputs that follow the
    /// captures. Only statically shaped inputs outside `reference_state_inputs` can be omitted this way. Compilation
    /// uses these flags for input admission and placement, and the executable records them in
    /// [`BoundaryMapping::unread_inputs`].
    fn unread_logical_inputs(
        &self,
        logical_input_types: &[ArrayType],
        capture_count: usize,
        session_constant_count: usize,
        unread_public_inputs: &[bool],
        reference_state_inputs: &[usize],
        analysis: RegionReadAnalysis<'_>,
    ) -> Vec<bool>;

    /// Validates the entry boundary of this program and returns its [`EntryBoundary`], without emitting anything.
    ///
    /// # Parameters
    ///
    ///   - `variants`: This program as it is lowered for each target platform of the module, with that platform. The
    ///     boundary is the boundary of all of them, so an input is unread only when no variant reads it, and the
    ///     effects are those of every variant.
    ///   - `function_name`: Symbol name of the entry function.
    ///   - `session_constants`: Constants of the emitted regions, in the order used to infer hidden inputs.
    ///   - `capture_types`: Types of the hidden capture inputs that precede the public inputs, which end with the
    ///     types of the session constants of this program.
    ///   - `input_types`: Global types of the inputs.
    ///   - `output_types`: Global types of the outputs.
    ///   - `logical_input_shardings`: Optional sharding of each logical input (i.e., captures first).
    ///   - `output_shardings`: Optional sharding of each output.
    ///   - `open_outputs`: Whether each output is lowered open over auto mesh axes, so that the compiler chooses its
    ///     placement over those axes (i.e., one flag per output, or none at all).
    ///   - `options`: Options that provide the reference states, the donated and unread inputs, and whether the entry
    ///     function exports its ordered I/O token chain.
    ///
    /// # Errors
    ///
    /// Returns [`LoweringError::UnresolvedReference`] or [`LoweringError::UnresolvedState`] for a program whose
    /// references or state have not been discharged, [`LoweringError::InvalidFunctionName`] for an invalid function
    /// name, [`ProgramError::MalformedProgram`] when the trailing capture types are not the types of the session
    /// constants, and a compilation error when the shardings or open output flags do not match the boundary or when
    /// they describe a boundary that the executable cannot have.
    #[allow(clippy::too_many_arguments)]
    fn entry_boundary(
        variants: &[(Option<&str>, &Self)],
        function_name: &str,
        session_constants: ProgramSessionConstants,
        capture_types: &[ArrayType],
        input_types: &[ArrayType],
        output_types: &[ArrayType],
        logical_input_shardings: &[Option<Sharding>],
        output_shardings: &[Option<Sharding>],
        open_outputs: &[bool],
        options: &LoweringOptions,
    ) -> Result<EntryBoundary, Error>;
}

impl<O, Input, Output> ProgramLoweringAnalysisExtension for Program<Constant, O, Input, Output>
where
    O: ProgramLoweringOperation,
    Input: Parameterized<Constant>,
    Output: Parameterized<Constant>,
{
    type Operation = O;

    fn pruned_for_lowering(&self, target_platform: Option<&str>, rules: &LoweringRules) -> Result<Self, ProgramError> {
        // Dead code elimination keeps an unused call whose regions access references, even when the call owns all of
        // them (e.g., a kernel call that a forward rule made for a primal value that the gradient does not use). Such
        // a call is dropped here so that it is neither compiled nor executed.
        let program = self.clone().into_pruned()?.into_simplified()?.without_unobserved_nested_references()?;

        // A call records the devices that its callee names when the callee is staged, from its whole program, so a call
        // whose outputs pruning dropped together with the only request that named them names no devices anymore, and it
        // is lowered as a call that names none. Whether a callee names devices is derived once for each region of the
        // pruned program (refer to `RegionPlacementRequests::names_devices_predicate`), so nested calls cost one pass
        // over the program. Most programs have no call that records a mesh and pay one scan of their calls. The regions
        // that lowering omits are those of `RegionPlacementRequestsExtension::for_lowering`.
        let arena = program.entry_region_ref().arena();
        let omitted: &dyn Fn(RegionRef<'_, Constant, O>, &Instruction<O>) -> bool = &|region, instruction| {
            target_platform.is_some()
                && instruction
                    .operation()
                    .omits_regions(target_platform, rules, || region.instruction_boundary_types(instruction))
        };

        let mut names_devices = RegionPlacementRequests::names_devices_predicate(program.entry_region_ref(), omitted);
        let mut stale = HashSet::new();
        for (index, region) in program.regions().iter().enumerate() {
            let region_ref = RegionRef::new(arena, RegionId::new(index))?;
            for (position, instruction) in region.instructions().iter().enumerate() {
                let Some(call) = instruction.operation().projected_payload::<CallOperation<Type>>() else { continue };
                if call.mesh().is_some()
                    && let Ok(callee) = region_ref.with_id(instruction.regions()[0])
                    && call.names_devices(|| names_devices(callee)).is_none()
                {
                    stale.insert((index, position));
                }
            }
        }

        if stale.is_empty() {
            return Ok(program);
        }

        let regions = program
            .regions()
            .iter()
            .enumerate()
            .map(|(index, region)| {
                let instructions = region
                    .instructions()
                    .iter()
                    .enumerate()
                    .map(|(position, instruction)| {
                        let call = instruction.operation().projected_payload::<CallOperation<Type>>();
                        let Some(call) = call.filter(|_| stale.contains(&(index, position))) else {
                            return Ok(instruction.clone());
                        };

                        // The family holds this call, so it can hold the same call without its mesh.
                        let operation =
                            O::from_payload(ErasedOperation::new(call.without_mesh())).map_err(|payload| {
                                ProgramError::MalformedProgram(format!(
                                    "the operation family of the program cannot hold the `{}` that it holds a call of",
                                    payload.type_name(),
                                ))
                            })?;
                        let (_, inputs, outputs, regions, provenance) = instruction.clone().into_parts();
                        Ok(Instruction::new(operation, inputs, outputs, regions).with_provenance(provenance))
                    })
                    .collect::<Result<Vec<_>, ProgramError>>()?;
                Ok(CoreRegion::new(
                    region.atoms().to_vec(),
                    region.input_ids().to_vec(),
                    region.output_ids().to_vec(),
                    instructions,
                ))
            })
            .collect::<Result<Vec<_>, ProgramError>>()?;

        Program::new(program.input_structure().clone(), program.output_structure().clone(), regions, program.entry())
    }

    #[inline]
    fn contains_unresolved_state(&self, target_platform: Option<&str>, rules: &LoweringRules) -> bool {
        self.entry_region_ref().emitted_regions(target_platform, rules, CallTraversal::Enter).any(|region| {
            region
                .instructions()
                .iter()
                .any(|instruction| instruction.operation().effects().classes().contains(EffectClass::OrderedState))
        })
    }

    #[inline]
    fn contains_unresolved_references(&self, target_platform: Option<&str>, rules: &LoweringRules) -> bool {
        // Checking declarations as well as atom types catches an incomplete discharge that retyped every atom but
        // left a reference operation behind.
        self.entry_region_ref().emitted_regions(target_platform, rules, CallTraversal::Enter).any(|region| {
            region.atoms().iter().any(|atom| atom.r#type().is_reference())
                || region
                    .instructions()
                    .iter()
                    .any(|instruction| instruction.operation().effects().has_reference_effects())
        })
    }

    #[inline]
    fn has_placement_requests(
        &self,
        target_platform: Option<&str>,
        rules: &LoweringRules,
        includes_memory_requests: bool,
    ) -> bool
    where
        Self::Operation: 'static,
    {
        RegionPlacementRequests::for_lowering(self.entry_region_ref(), target_platform, rules)
            .has_requests(includes_memory_requests)
    }

    #[inline]
    fn output_sharding_sources<F: Fn(&SessionConstant) -> Sharding>(
        &self,
        output_count: usize,
        constant_sharding: F,
    ) -> Vec<Option<OutputShardingSource>> {
        /// Returns the source of the sharding of each output of `region`, which
        /// [`ProgramLoweringAnalysisExtension::output_sharding_sources`] describes, with
        /// [`OutputShardingSource::Input`] naming an input of `region`. An output that returns a session constant has
        /// the placement of its array, which enters the executable as a hidden input with that placement, and which
        /// has no buffer whose placement the compiler could report when it has the zero data type. The placements of
        /// the callee regions of `call`s are computed once per callee and memoized in `callee_sources`, because
        /// repeated calls share their callee region. The inputs of `region` and the producer of each of its values,
        /// together with the position of that value among the outputs of its producer, are indexed once, so that
        /// following an output back to an input costs one lookup per step rather than a scan of the inputs or of the
        /// outputs of an instruction.
        fn region_output_sharding_sources<O: ProgramLoweringOperation, F: Fn(&SessionConstant) -> Sharding>(
            region: RegionRef<'_, Constant, O>,
            constant_sharding: &F,
            callee_sources: &mut HashMap<RegionId, Rc<[Option<OutputShardingSource>]>>,
        ) -> Rc<[Option<OutputShardingSource>]> {
            let mut producers = vec![None; region.atoms().len()];
            for (instruction_index, instruction) in region.instructions().iter().enumerate() {
                for (output_index, output) in instruction.outputs().iter().enumerate() {
                    producers[output.index()] = Some((instruction_index, output_index));
                }
            }

            // A value that is several inputs is placed as the first of them, so later positions are visited first.
            let mut input_positions = vec![None; region.atoms().len()];
            for (position, input) in region.input_ids().iter().enumerate().rev() {
                input_positions[input.index()] = Some(position);
            }

            let mut output_source = |output_id: AtomId| {
                let mut value_id = output_id;
                loop {
                    let Some((instruction_index, output_index)) = producers[value_id.index()] else {
                        if let Some(constant) =
                            region.atoms()[value_id.index()].as_constant().and_then(Constant::session_constant)
                        {
                            return Some(OutputShardingSource::Determined(constant_sharding(&constant)));
                        }

                        return input_positions[value_id.index()].map(OutputShardingSource::Input);
                    };

                    let instruction = &region.instructions()[instruction_index];
                    let operation = instruction.operation();
                    let input_index = if let Some(operation) = operation.projected_payload::<PlaceOperation>() {
                        match operation.target() {
                            Some(PlacementRequest::Resolved(target)) => {
                                return Some(OutputShardingSource::Determined(target.sharding().clone()));
                            }
                            Some(PlacementRequest::Device { .. }) => {
                                // A device target completes a pending reduction over mesh axes of size one, so its
                                // output can have another sharding than its input, which is then the placement of the
                                // output.
                                let sharding = |atom: AtomId| match region.atoms()[atom.index()].r#type().as_ref() {
                                    Type::Array(array_type) => array_type.sharding().cloned(),
                                    _ => None,
                                };

                                let output_sharding = sharding(instruction.outputs()[output_index]);
                                if output_sharding != sharding(*instruction.inputs().first()?) {
                                    return output_sharding.map(OutputShardingSource::Determined);
                                }

                                0
                            }
                            Some(PlacementRequest::InPlace { .. }) | None => {
                                // An in-place target leaves its input on the devices where it lives with its sharding,
                                // so the output is placed as its input is.
                                0
                            }
                        }
                    } else if operation.projected_payload::<StopGradientOperation<ArrayType>>().is_some()
                        || operation.projected_payload::<TagOperation<ArrayType>>().is_some()
                        || operation.projected_payload::<TransferToMemoryOperation>().is_some()
                    {
                        // These operations return each of their inputs as the output at the same position, and a memory
                        // transfer keeps the devices and the sharding of its input like an in-place `place` target
                        // does.
                        output_index
                    } else if let Some(broadcast) = operation.projected_payload::<BroadcastOperation>() {
                        let source = region.atoms()[instruction.inputs().first()?.index()].r#type();
                        let Type::Array(source) = source.as_ref() else { return None };
                        let target = broadcast.output_type();

                        // A transpose can forget tracked sharding to match an untracked cotangent type. Keep the split
                        // chosen by an explicit placement. An auto mesh still leaves this choice to the partitioner.
                        let explicit_mesh = source.sharding().is_some_and(|sharding| {
                            sharding.mesh().axes().iter().all(|axis| axis.r#type() == MeshAxisType::Explicit)
                        });
                        if !explicit_mesh
                            || target.sharding().is_some()
                            || source.shape() != target.shape()
                            || !broadcast.output_axes().iter().copied().eq(0..source.rank())
                            || !target.is_refined_by(source)
                        {
                            return None;
                        }

                        0
                    } else {
                        let call = operation.projected_payload::<CallOperation<Type>>()?;

                        // The inputs of the callee receive the inputs of the call positionally, and the outputs of the
                        // call are the outputs of the callee. A sharding override of the boundary of the callee places
                        // the output or the forwarded input that it covers, as an execution of the callee does, which
                        // its body cannot always show (e.g., a replicated override over auto mesh axes stages nothing).
                        if let Some(sharding) = call.output_sharding(output_index) {
                            return Some(OutputShardingSource::Determined(sharding.clone()));
                        }

                        let callee = *instruction.regions().first()?;
                        let sources = match callee_sources.get(&callee) {
                            Some(sources) => Rc::clone(sources),
                            None => {
                                let sources = region_output_sharding_sources(
                                    region.with_id(callee).ok()?,
                                    constant_sharding,
                                    callee_sources,
                                );
                                callee_sources.insert(callee, Rc::clone(&sources));
                                sources
                            }
                        };

                        match sources.get(output_index)?.as_ref()? {
                            OutputShardingSource::Determined(sharding) => {
                                return Some(OutputShardingSource::Determined(sharding.clone()));
                            }
                            OutputShardingSource::Input(index) => {
                                let actual = region.atoms()[instruction.inputs().get(*index)?.index()].r#type();
                                let callee = region.with_id(callee).ok()?;
                                let declared = callee.input_types();
                                match (actual.as_ref(), declared.get(*index)?) {
                                    (Type::Array(actual), declared) => {
                                        match call.boundary_input_sharding(*index, actual, declared) {
                                            Some(sharding) => {
                                                return Some(OutputShardingSource::Determined(sharding.into_owned()));
                                            }
                                            None => *index,
                                        }
                                    }
                                    _ => *index,
                                }
                            }
                        }
                    };

                    value_id = *instruction.inputs().get(input_index)?;
                }
            };

            region.output_ids().iter().map(|&output_id| output_source(output_id)).collect()
        }

        let mut callee_sources = HashMap::new();
        region_output_sharding_sources(self.entry_region_ref(), &constant_sharding, &mut callee_sources)[..output_count]
            .to_vec()
    }

    fn unread_logical_inputs(
        &self,
        logical_input_types: &[ArrayType],
        capture_count: usize,
        session_constant_count: usize,
        unread_public_inputs: &[bool],
        reference_state_inputs: &[usize],
        mut analysis: RegionReadAnalysis<'_>,
    ) -> Vec<bool> {
        let lifted = self.input_count() + session_constant_count == logical_input_types.len();
        let source_capture_count = capture_count.saturating_sub(session_constant_count);
        let used_captures = self.entry_region_ref().used_captures(source_capture_count, lifted, &mut analysis);
        logical_input_types
            .iter()
            .enumerate()
            .map(|(index, r#type)| {
                let is_read = match index.checked_sub(capture_count) {
                    Some(public_index) => !unread_public_inputs.get(public_index).copied().unwrap_or(false),
                    None => used_captures.get(index).copied().unwrap_or(true),
                };
                !is_read && r#type.static_shape().is_some() && !reference_state_inputs.contains(&index)
            })
            .collect()
    }

    fn entry_boundary(
        variants: &[(Option<&str>, &Self)],
        function_name: &str,
        session_constants: ProgramSessionConstants,
        capture_types: &[ArrayType],
        input_types: &[ArrayType],
        output_types: &[ArrayType],
        logical_input_shardings: &[Option<Sharding>],
        output_shardings: &[Option<Sharding>],
        open_outputs: &[bool],
        options: &LoweringOptions,
    ) -> Result<EntryBoundary, Error> {
        let reference_states = options.reference_bindings();
        let (donated_inputs, unread_inputs) = (options.donated_inputs(), options.unread_inputs());
        let export_effects = options.exports_effects();

        // XLA has no references or ordered state, so both must have been discharged from the program. References are
        // checked first, because a program with both gets the more precise diagnostic that way.
        if variants
            .iter()
            .any(|(platform, program)| program.contains_unresolved_references(*platform, &options.lowering_rules))
        {
            return Err(Error::Lowering(LoweringError::UnresolvedReference { construct: "program".to_string() }));
        }

        if variants
            .iter()
            .any(|(platform, program)| program.contains_unresolved_state(*platform, &options.lowering_rules))
        {
            return Err(Error::Lowering(LoweringError::UnresolvedState { construct: "program".to_string() }));
        }

        // Accept surrounding whitespace and one optional MLIR symbol prefix.
        let function_name = function_name.trim();
        let function_name = function_name.strip_prefix('@').unwrap_or(function_name);
        if function_name.is_empty() || function_name.chars().any(char::is_whitespace) {
            return Err(Error::Lowering(LoweringError::InvalidFunctionName {
                function_name: function_name.to_string(),
            }));
        }

        // Session constants are carried by hidden inputs that form the suffix of the capture inputs. The caller
        // declares them through the trailing `capture_types`, in order of first occurrence in the emitted regions.
        let session_count = session_constants.inputs.len();
        if capture_types.len() < session_count
            || !capture_types[capture_types.len() - session_count..]
                .iter()
                .zip(&session_constants.inputs)
                .all(|(capture_type, constant)| capture_type == constant.r#type().as_ref())
        {
            return Err(ProgramError::MalformedProgram(format!(
                "the trailing capture types of the entry function must be the types of its {session_count} session \
                 constant(s)",
            ))
            .into());
        }

        // The logical inputs are the captures followed by the public inputs. The boundary mapping assigns them and the
        // logical outputs to executable slots.
        let logical_input_types = capture_types.iter().cloned().chain(input_types.iter().cloned()).collect::<Vec<_>>();
        let effects = variants
            .iter()
            .fold(EffectClasses::NONE, |effects, (_, program)| effects.union(program.effects().classes()));
        let ordered_io = effects.contains(EffectClass::OrderedIo) || effects.contains(EffectClass::DeviceOrderedIo);

        // An input that the executable never reads has no executable slot, so that executions neither admit, require,
        // nor wait for its buffers, and the boundary mapping records it as unread.
        let reference_state_inputs = reference_states
            .iter()
            .filter_map(|state| state.source().flat_input_index(capture_types.len()).ok())
            .collect::<Vec<_>>();
        let mut unread_logical_inputs: Option<Vec<bool>> = None;
        for (target_platform, program) in variants {
            let unread = program.unread_logical_inputs(
                &logical_input_types,
                capture_types.len(),
                session_count,
                unread_inputs,
                &reference_state_inputs,
                options.read_analysis(*target_platform),
            );
            unread_logical_inputs = Some(match unread_logical_inputs {
                Some(all) => all.iter().zip(&unread).map(|(all, unread)| *all && *unread).collect(),
                None => unread,
            });
        }
        let unread_logical_inputs = unread_logical_inputs.unwrap_or_default();

        // The ordered I/O token chain crosses the boundary only when the options export it. Its ordering is per device
        // unless some effect of the program is ordered across all devices.
        let boundary_mapping = BoundaryMapping::new(logical_input_types.as_slice(), output_types)
            .with_unread_inputs(&unread_logical_inputs)
            .with_effects(
                export_effects && ordered_io,
                effects.contains(EffectClass::UnorderedIo),
                effects.contains(EffectClass::OrderedAssertion),
                !effects.contains(EffectClass::OrderedIo),
            );

        // The shardings and open output flags must describe exactly this boundary. Each is given per logical input
        // or output, and the open output flags may also be left out entirely.
        if logical_input_shardings.len() != logical_input_types.len() {
            return Err(Error::Compilation(CompilationError::ShardingCountMismatch {
                side: BoundarySide::Input,
                expected: logical_input_types.len(),
                actual: logical_input_shardings.len(),
            }));
        }
        if output_shardings.len() != output_types.len() {
            return Err(Error::Compilation(CompilationError::ShardingCountMismatch {
                side: BoundarySide::Output,
                expected: output_types.len(),
                actual: output_shardings.len(),
            }));
        }
        if !open_outputs.is_empty() && open_outputs.len() != output_types.len() {
            return Err(Error::Compilation(CompilationError::InvalidOptions {
                reason: format!(
                    "expected {} open output flags or an empty list, but got {}",
                    output_types.len(),
                    open_outputs.len(),
                ),
            }));
        }

        // A pending reduction that an output sharding declares must be one that lowering can establish for the type of
        // that output.
        for (sharding, output_type) in output_shardings.iter().zip(output_types) {
            if let Some(sharding) = sharding {
                let data_type = output_type.data_type();
                validate_declared_pending_reduction(
                    sharding,
                    output_type.sharding(),
                    data_type,
                    &[],
                    "output_shardings",
                )?;
            }
        }

        let automatic_input_layouts = EntryBoundary::automatic_layout_slots(
            BoundarySide::Input,
            options.automatic_input_layouts(),
            input_types,
            &boundary_mapping.input_mapping()[capture_types.len()..],
        )?;

        // Reference discharge appends one hidden output for each mutated external state.
        let public_output_count = output_types
            .len()
            .saturating_sub(reference_states.iter().filter(|state| state.is_mutated()).count());
        let automatic_output_layouts = EntryBoundary::automatic_layout_slots(
            BoundarySide::Output,
            options.automatic_output_layouts(),
            &output_types[..public_output_count],
            &boundary_mapping.output_mapping()[..public_output_count],
        )?;

        // Reference states and donated inputs let the executable reuse the buffers of an input for an output. The
        // pairs are resolved here, before anything is emitted, so that an invalid pairing fails without a module.
        let aliases = EntryBoundary::aliases(
            reference_states,
            donated_inputs,
            open_outputs,
            &automatic_input_layouts,
            &automatic_output_layouts,
            capture_types.len(),
            &boundary_mapping,
            &logical_input_types,
            output_types,
            logical_input_shardings,
            output_shardings,
        )?;

        // Both a known alias and an offer to XLA count as usable. Reference states are never donated, even when
        // they alias their final states.
        let unusable_donations = if donated_inputs.contains(&true) {
            donated_inputs
                .iter()
                .enumerate()
                .map(|(index, is_donated)| {
                    let logical_input_index = capture_types.len() + index;
                    *is_donated
                        && (reference_state_inputs.contains(&logical_input_index)
                            || boundary_mapping.input_mapping()[logical_input_index]
                                .is_none_or(|executable_index| !aliases.contains_key(&executable_index)))
                })
                .collect()
        } else {
            Vec::new()
        };

        let executable_input_types = boundary_mapping.executable_input_types(logical_input_types.as_slice())?;
        let executable_output_types = boundary_mapping.executable_output_types(output_types)?;

        Ok(EntryBoundary {
            function_name: function_name.to_string(),
            boundary_mapping,
            session_constants,
            logical_input_types,
            executable_input_types,
            executable_output_types,
            automatic_input_layouts,
            automatic_output_layouts,
            aliases,
            unusable_donations,
        })
    }
}

/// Lowering of a program body into an existing MLIR block.
pub(crate) trait ProgramInlineLoweringExtension {
    /// Operation family of the program.
    type Operation: ProgramLoweringOperation;

    /// Appends the program body to the block of `context` and returns its flat outputs. Captured constants resolve
    /// against the captured values of `context`, and the program's input atoms bind to `input_values`. Each instruction
    /// inherits its location from `context` and its provenance. `context` holds each instruction's regions during
    /// lowering, and the original location and regions are restored after lowering the body. Calls may use the private
    /// functions that the module plans for their callees. Refer to [`LoweringContext::shared_function`] for more
    /// information.
    ///
    /// Ordered effects consume and update the effect tokens of `context` in program order. The caller continues from
    /// the final token of each chain after the body returns. An instruction that uses the assertion token marks the
    /// module as requiring the runtime assertion handler.
    ///
    /// Shardy needs explicit constraints to preserve pending reductions across most operations. Intermediate values
    /// inherit pending reductions through the emitted operations, since marking a replicated intermediate unreduced
    /// would count it once per device. Outputs take the tracked sharding of their types and retain known splits
    /// along auto mesh axes. [`ryft_mlir::Module::remove_shardy_operations`] removes these constraints when the
    /// target lacks the Shardy dialect.
    ///
    /// # Errors
    ///
    /// Returns [`ProgramError::InvalidInputCount`] before emitting any operations when the input count differs from
    /// the program's input count. Propagates errors from lowering constants and instructions.
    fn lower_inline<'b, 'c: 'b, 't: 'c>(
        &self,
        context: &mut LoweringContext<'b, 'c, 't, Self::Operation>,
        input_values: &[ValueRef<'b, 'c, 't>],
    ) -> Result<Vec<ValueRef<'b, 'c, 't>>, Error>;
}

impl<O, Input, Output> ProgramInlineLoweringExtension for Program<Constant, O, Input, Output>
where
    O: ProgramLoweringOperation,
    Input: Parameterized<Constant>,
    Output: Parameterized<Constant>,
{
    type Operation = O;

    fn lower_inline<'b, 'c: 'b, 't: 'c>(
        &self,
        context: &mut LoweringContext<'b, 'c, 't, O>,
        input_values: &[ValueRef<'b, 'c, 't>],
    ) -> Result<Vec<ValueRef<'b, 'c, 't>>, Error> {
        /// How the emitted operation relates its operand and result shardings.
        #[derive(Copy, Clone, PartialEq, Eq)]
        enum Propagation {
            ShardingConstraint,
            DeclaredElsewhere,
            While,
            OptimizationBarrier,
            Elementwise,
            Other,
        }

        let region = self.entry_region_ref();
        let (block, mlir_context) = (context.block(), context.mlir_context());
        let program_context = context.program().clone();
        let target_platform = program_context.target_platform();
        let mut constant_block = block;

        // Each instruction is lowered with its own location and regions, and the ones that the context holds for the
        // instruction that this body belongs to, if any, are put back afterwards. The interpreter lowers constants and
        // instructions through separate callbacks, one at a time, so they share the context through a cell.
        let scope_location = context.location();
        let scope_regions = context.replace_regions(Vec::new());
        let scope = RefCell::new(&mut *context);
        let outputs = region.interpret_with(
            input_values.to_vec(),
            |_, value| value.lower(&**scope.borrow(), &mut constant_block, scope_location),
            |instruction, input_values| {
                let mut scope = scope.borrow_mut();
                let context = &mut **scope;
                let (input_types, output_types) = region.instruction_boundary_types(instruction);

                // All operations emitted for this instruction inherit its provenance on top of the ambient location.
                let location = program_context.lower_provenance(mlir_context, instruction.provenance(), scope_location);
                let operation = instruction.operation();

                // A rule of the module lowers the instruction in place of its operation family, either
                // because it is registered for the operation or because it replaces this call of a named
                // composite (refer to `LoweringOptions::with_lowering_rule` and to
                // `LoweringOptions::with_named_composite_lowering_rule`). A call of a named composite that
                // requires an implementation that is unavailable for it reports that error instead of being lowered.
                let composite_rule = match operation.composite_key() {
                    Some(key) => program_context
                        .lowering_rules()
                        .replacing_named_composite_rule(key, &input_types, &output_types, target_platform)?
                        .cloned(),
                    None => None,
                };
                let replaces_composite = composite_rule.is_some();
                let rule = program_context.lowering_rule(operation.name()).cloned().or(composite_rule);

                // A named composite that a rule replaces or that has a shared function needs no copy of its body.
                let regions = if replaces_composite
                    || operation.composite_key().is_some_and(|key| {
                        context
                            .shared_function(&NamedFunctionKey::new(
                                key.clone(),
                                input_types.clone(),
                                output_types.clone(),
                            ))
                            .is_some()
                    }) {
                    Vec::new()
                } else {
                    instruction
                        .regions()
                        .iter()
                        .map(|attached| RegionRef::new(region.arena(), *attached).map(RegionRef::to_program))
                        .collect::<Result<Vec<_>, _>>()?
                };

                context.replace_location(location);
                context.replace_regions(regions);

                let mut block = block;

                // Every placed value in the program uses the same mesh. An unreduced input names that mesh and means
                // the operations emitted for this instruction can carry a pending reduction outside manual regions.
                let bound_manual_axes = context.bound_manual_axes();
                let pending_reduction_mesh = input_types.iter().find_map(|input_type| {
                    let Type::Array(input_type) = input_type else { return None };
                    input_type
                        .sharding()
                        .filter(|sharding| {
                            sharding.unreduced_axes().iter().any(|axis| !bound_manual_axes.contains(axis))
                        })
                        .map(Sharding::mesh)
                });

                // Lowering appends operations to the block. A temporary, unused token marks where this instruction's
                // operations begin so we can scan only those operations before removing the token.
                let intermediate_anchor = if let Some(mesh) = pending_reduction_mesh {
                    let anchor =
                        block.append_operation(stable_hlo::after_all::<ValueRef<'b, 'c, 't>, _>(&[], location)?)?;
                    Some((mesh, anchor))
                } else {
                    None
                };

                let mut outputs = match &rule {
                    Some(rule) => rule.lower(&mut InstructionLoweringRuleContext::new(
                        context,
                        operation,
                        input_values,
                        &input_types,
                        &output_types,
                    ))?,
                    None => operation.lower(context, input_values, &input_types, &output_types)?,
                };

                let bound_manual_axes = context.bound_manual_axes();
                let output_dimensions = if let Some((mesh, anchor)) = intermediate_anchor {
                    let mut pending_reductions = input_values
                        .iter()
                        .zip(&input_types)
                        .filter_map(|(value, r#type)| {
                            Some((*value, PendingReduction::of_type(r#type, bound_manual_axes)?))
                        })
                        .collect::<Vec<_>>();

                    // Collect only the operations emitted into this block, before inserting constraints. Values inside
                    // nested operations are handled by their own lowering or have no independent sharding, like a
                    // reduction's scalar arguments. Calls, branches, and Shardy operations already declare their own
                    // placements.
                    let operations = block
                        .operations_after(&anchor)?
                        .map(|operation| {
                            let operation = operation?;
                            let name = operation.name();
                            let propagation = match name
                                .as_str()
                                .map_err(|error| ProgramError::InvalidArgument { message: error.to_string() })?
                            {
                                "sdy.sharding_constraint" => Propagation::ShardingConstraint,
                                "stablehlo.while" => Propagation::While,
                                "stablehlo.optimization_barrier" => Propagation::OptimizationBarrier,
                                "func.call" | "stablehlo.case" | "stablehlo.if" => Propagation::DeclaredElsewhere,
                                name if name.starts_with("sdy.") => Propagation::DeclaredElsewhere,
                                _ if shardy::is_elementwise(&operation) => Propagation::Elementwise,
                                _ => Propagation::Other,
                            };
                            Ok((operation, propagation))
                        })
                        .collect::<Result<Vec<_>, Error>>()?;

                    let find =
                        |value: ValueRef<'b, 'c, 't>,
                         dimensions: &[(ValueRef<'b, 'c, 't>, Rc<[ShardingDimension]>)]| {
                            dimensions
                                .iter()
                                .find(|(candidate, _)| *candidate == value)
                                .map(|(_, dimensions)| Rc::clone(dimensions))
                        };

                    // Track input placements forward and output placements backward before any constraint replaces a
                    // use. An input keeps the splits along auto mesh axes that `constrained_dimensions` reads from
                    // its constraint. Its type cannot record these splits.
                    let mut forward_dimensions = Vec::new();
                    for (value, r#type) in input_values.iter().zip(&input_types) {
                        if let Type::Array(r#type) = r#type
                            && let Some(sharding) = r#type.sharding()
                            && pending_reductions.iter().any(|(candidate, _)| candidate == value)
                        {
                            let dimensions = dimensions_along_auto_axes(
                                constrained_dimensions(*value)?,
                                sharding.dimensions_with_unconstrained_replicated().into(),
                                mesh,
                            );
                            forward_dimensions.push((*value, dimensions));
                        }
                    }

                    let mut backward_dimensions = outputs
                        .iter()
                        .zip(&output_types)
                        .filter_map(|(value, r#type)| match r#type {
                            Type::Array(r#type) => r#type
                                .sharding()
                                .map(|sharding| (*value, sharding.dimensions_with_unconstrained_replicated().into())),
                            _ => None,
                        })
                        .collect::<Vec<_>>();

                    // Propagate known output placements backward through same-shape elementwise operations, such as
                    // a mean's division, and between corresponding barrier values. Other operations may change which
                    // dimensions are split.
                    for &(operation, propagation) in operations.iter().rev() {
                        if propagation == Propagation::OptimizationBarrier {
                            for (index, operand) in operation.operand_values().enumerate() {
                                let operand = operand?;
                                if let Some(dimensions) = find(operation.result(index)?.as_ref(), &backward_dimensions)
                                    && find(operand, &backward_dimensions).is_none()
                                {
                                    backward_dimensions.push((operand, dimensions));
                                }
                            }

                            continue;
                        }

                        if propagation != Propagation::Elementwise || operation.result_count() != 1 {
                            continue;
                        }

                        let result = operation.result(0)?.as_ref();
                        let Some(dimensions) = find(result, &backward_dimensions) else { continue };
                        let shape = result.tensor_shape()?;
                        for operand in operation.operand_values() {
                            let operand = operand?;
                            if find(operand, &backward_dimensions).is_none() && operand.tensor_shape()? == shape {
                                backward_dimensions.push((operand, Rc::clone(&dimensions)));
                            }
                        }
                    }

                    // Follow reduction state forward in block order. A constraint declares its own reduction state,
                    // while a loop carry or barrier result takes it from the matching operand. Each device computes
                    // other operations on its local contributions, so all their tensor results inherit the union of
                    // the operands' unreduced axes, even if the element type changes. Shardy requires a common
                    // reduction kind.
                    for (operation, propagation) in operations {
                        let result_reductions = match propagation {
                            Propagation::ShardingConstraint => vec![PendingReduction::of_constraint(operation)?],
                            Propagation::DeclaredElsewhere => continue,
                            Propagation::While | Propagation::OptimizationBarrier => {
                                let reductions = operation
                                    .operand_values()
                                    .map(|operand| {
                                        let operand = operand?;
                                        Ok(pending_reductions
                                            .iter()
                                            .find(|(candidate, _)| *candidate == operand)
                                            .map(|(_, reduction)| reduction.clone()))
                                    })
                                    .collect::<Result<Vec<_>, Error>>()?;

                                if propagation == Propagation::OptimizationBarrier {
                                    let mut kinds = reductions.iter().flatten().map(|reduction| reduction.kind);
                                    if let Some(first) = kinds.next()
                                        && let Some(other) = kinds.find(|kind| *kind != first)
                                    {
                                        return Err(Error::Lowering(LoweringError::UnsupportedOperation {
                                            operation: operation.name().to_string(),
                                            reason: format!(
                                                "Shardy cannot represent pending reductions of different kinds \
                                                 `{first}` and `{other}` on the results of one optimization barrier",
                                            ),
                                        }));
                                    }
                                }

                                reductions
                            }
                            Propagation::Elementwise | Propagation::Other => {
                                let mut merged = None::<PendingReduction>;
                                for operand in operation.operand_values() {
                                    let operand = operand?;
                                    let Some(reduction) = pending_reductions
                                        .iter()
                                        .find(|(candidate, _)| *candidate == operand)
                                        .map(|(_, reduction)| reduction.clone())
                                    else {
                                        continue;
                                    };

                                    match &mut merged {
                                        None => merged = Some(reduction),
                                        Some(merged) if merged.kind == reduction.kind => {
                                            merged.axes.extend(reduction.axes)
                                        }
                                        Some(merged) => {
                                            return Err(Error::Lowering(LoweringError::UnsupportedOperation {
                                                operation: operation.name().to_string(),
                                                reason: format!(
                                                    "operands with pending reductions of different kinds `{}` and `{}`",
                                                    merged.kind, reduction.kind,
                                                ),
                                            }));
                                        }
                                    }
                                }

                                if merged.is_none() {
                                    continue;
                                }

                                vec![merged; operation.result_count()]
                            }
                        };

                        let constrains = propagation != Propagation::ShardingConstraint;
                        let mut anchor = operation;
                        for (index, reduction) in result_reductions.into_iter().enumerate() {
                            let Some(reduction) = reduction else {
                                continue;
                            };

                            let result = operation.result(index)?.as_ref();

                            // An effect token orders uses of tensor values and carries no sharding of its own.
                            let Some(tensor_type) = result.r#type()?.cast::<TensorTypeRef>() else { continue };
                            let mut dimensions = None;
                            if propagation == Propagation::Elementwise {
                                let shape = result.tensor_shape()?;
                                let mut operand_dimensions = Vec::new();
                                for operand in operation.operand_values() {
                                    let operand = operand?;
                                    if let Some(dimensions) = find(operand, &forward_dimensions)
                                        && operand.tensor_shape()? == shape
                                    {
                                        operand_dimensions.push(dimensions);
                                    }
                                }

                                dimensions = match operand_dimensions.as_slice() {
                                    [] => None,
                                    [first] => Some(Rc::clone(first)),
                                    [first, ..] => {
                                        // Each dimension takes the split specified by the operands that split it.
                                        // Unsplit operands are sliced locally. Conflicting splits retain only the
                                        // non-auto axes, where the types agree.
                                        let dimensions = (0..first.len())
                                            .map(|index| {
                                                let mut splits =
                                                    operand_dimensions.iter().filter_map(|dimensions| match dimensions
                                                        .get(index)
                                                    {
                                                        Some(ShardingDimension::Sharded(axes)) => Some(axes),
                                                        _ => None,
                                                    });

                                                let Some(split) = splits.next() else { return first[index].clone() };

                                                if splits.all(|other| other == split) {
                                                    return ShardingDimension::Sharded(split.clone());
                                                }

                                                let axes = split
                                                    .iter()
                                                    .filter(|axis| mesh.axis_type(axis) != Some(MeshAxisType::Auto))
                                                    .cloned()
                                                    .collect::<Vec<_>>();
                                                if axes.is_empty() {
                                                    ShardingDimension::Replicated
                                                } else {
                                                    ShardingDimension::Sharded(axes)
                                                }
                                            })
                                            .collect::<Vec<_>>();

                                        // An axis that operands use to split different dimensions splits none of them
                                        // in the result. The operands are resharded to that placement regardless of
                                        // their order.
                                        let crossed = dimensions
                                            .iter()
                                            .flat_map(|dimension| match dimension {
                                                ShardingDimension::Sharded(axes) => axes
                                                    .iter()
                                                    .filter(|axis| {
                                                        dimensions
                                                            .iter()
                                                            .filter(|dimension| match dimension {
                                                                ShardingDimension::Sharded(dimension_axes) => {
                                                                    dimension_axes.contains(axis)
                                                                }
                                                                _ => false,
                                                            })
                                                            .count()
                                                            > 1
                                                    })
                                                    .cloned()
                                                    .collect(),
                                                _ => Vec::new(),
                                            })
                                            .collect::<Vec<_>>();

                                        Some(if crossed.is_empty() {
                                            dimensions.into()
                                        } else {
                                            dimensions
                                                .into_iter()
                                                .map(|dimension| match dimension {
                                                    ShardingDimension::Sharded(axes) => {
                                                        let axes = axes
                                                            .into_iter()
                                                            .filter(|axis| !crossed.contains(axis))
                                                            .collect::<Vec<_>>();
                                                        if axes.is_empty() {
                                                            ShardingDimension::Replicated
                                                        } else {
                                                            ShardingDimension::Sharded(axes)
                                                        }
                                                    }
                                                    dimension => dimension,
                                                })
                                                .collect()
                                        })
                                    }
                                };
                            } else if matches!(propagation, Propagation::While | Propagation::OptimizationBarrier) {
                                dimensions = find(operation.operand_value(index)?, &forward_dimensions);
                            } else if propagation == Propagation::ShardingConstraint {
                                dimensions = constrained_dimensions(result)?;
                            }

                            let dimensions = dimensions.or_else(|| find(result, &backward_dimensions));
                            let mut needs_constraint = constrains && !outputs.contains(&result);

                            // Nested regions inlined into this block already constrain their own intermediate values.
                            if needs_constraint {
                                for operand in result.uses()? {
                                    if operand?.operation()?.name().as_str() == Ok("sdy.sharding_constraint") {
                                        needs_constraint = false;
                                        break;
                                    }
                                }
                            }
                            if !needs_constraint {
                                if let Some(dimensions) = dimensions {
                                    forward_dimensions.push((result, dimensions));
                                }
                                pending_reductions.push((result, reduction));
                                continue;
                            }

                            // Keep known splits to avoid gathering partitioned values. Unknown placements replicate,
                            // and every dimension is closed so Shardy cannot reduce the operand and recreate the
                            // pending reduction.
                            let sharding = reduction.sharding(mesh, tensor_type.rank(), dimensions.as_deref())?;
                            let constrained =
                                context.lower_pending_reduction_constraint(&sharding, result, &mut block, location)?;
                            let constraint = constrained.cast::<OperationResultRef>().unwrap().operation()?;

                            // The constraint is appended to the block, and moved right after the operation that
                            // produces its operand (or after the constraint of the previous result), so that it
                            // dominates every later use of that operand.
                            anchor = unsafe { constraint.move_after(&anchor) };
                            result.replace_uses_except(constrained, &[&anchor]);

                            if let Some(dimensions) = dimensions {
                                forward_dimensions.push((constrained, dimensions));
                            }

                            pending_reductions.push((constrained, reduction));
                        }
                    }

                    // Keep the output placements that propagated forward, such as auto-axis splits that `x + x`
                    // inherits from `x`.
                    let output_dimensions =
                        outputs.iter().map(|output| find(*output, &forward_dimensions)).collect::<Vec<_>>();

                    // SAFETY: nothing uses the result of the anchor, so removing it from the block and dropping the
                    // detached operation that `remove_operation` returns destroys it without leaving a dangling use.
                    unsafe { block.remove_operation(anchor)? };

                    output_dimensions
                } else {
                    Vec::new()
                };

                // Constrain outputs to their tracked sharding outside manual axes, retaining any known splits
                // along auto axes. Outputs of Shardy operations already declare their sharding.
                for (index, (output, output_type)) in outputs.iter_mut().zip(&output_types).enumerate() {
                    if let Type::Array(output_type) = output_type
                        && let Some(sharding) = output_type.sharding()
                        && sharding.unreduced_axes().iter().any(|axis| !bound_manual_axes.contains(axis))
                        && !output.cast::<OperationResultRef>().and_then(|result| result.operation().ok()).is_some_and(
                            |operation| operation.name().as_str().is_ok_and(|name| name.starts_with("sdy.")),
                        )
                    {
                        let dimensions = output_dimensions.get(index).cloned().flatten();
                        let placed;
                        let sharding = match dimensions_along_auto_axes(
                            dimensions,
                            sharding.dimensions_with_unconstrained_replicated().into(),
                            sharding.mesh(),
                        ) {
                            dimensions if *dimensions != *sharding.dimensions_with_unconstrained_replicated() => {
                                placed = sharding
                                    .with_dimensions(dimensions.to_vec())
                                    .map_err(|error| ProgramError::InvalidArgument { message: error.to_string() })?;
                                &placed
                            }
                            _ => sharding,
                        };
                        *output =
                            context.lower_pending_reduction_constraint(sharding, *output, &mut block, location)?;
                    }
                }

                if context.effect_tokens().ordered_assertion().is_some() {
                    program_context.require_assertion_handler();
                }

                Ok(outputs)
            },
        );

        context.replace_location(scope_location);
        context.replace_regions(scope_regions);

        outputs
    }
}

/// Read analysis for a program on one target platform, using the lowering rules of the module.
pub(crate) struct RegionReadAnalysis<'a> {
    /// Target used to decide which computation regions lowering emits.
    target_platform: Option<&'a str>,

    /// Rules of the module. A rule for an operation can read operands that the built-in lowering of the operation
    /// skips, and a rule that replaces a named composite call omits the body of the call.
    lowering_rules: &'a LoweringRules,

    /// Unread array inputs by callee region, capture count, and public-input pruning policy.
    unread_call_inputs: HashMap<(RegionId, usize, bool), Option<Arc<[bool]>>>,
}

impl<'a> RegionReadAnalysis<'a> {
    /// Starts an analysis of what lowering for `target_platform` with `lowering_rules` emits and reads.
    #[inline]
    pub(crate) fn new(target_platform: Option<&'a str>, lowering_rules: &'a LoweringRules) -> Self {
        Self { target_platform, lowering_rules, unread_call_inputs: HashMap::new() }
    }

    /// Visits the computation regions that can contribute reads. A registered scan rule can enter the body even
    /// when the built-in scan lowering skips it. A named composite replaced by its backend has no attached body.
    pub(crate) fn emitted_regions<'r, O: ProgramLoweringOperation>(
        &self,
        region: RegionRef<'r, Constant, O>,
        calls: CallTraversal,
    ) -> impl Iterator<Item = RegionRef<'r, Constant, O>> + use<'a, 'r, O> {
        let (target_platform, lowering_rules) = (self.target_platform, self.lowering_rules);
        let mut visited = vec![false; region.arena().len()];
        let mut pending = vec![region.id()];
        std::iter::from_fn(move || {
            while let Some(id) = pending.pop() {
                if std::mem::replace(&mut visited[id.index()], true) {
                    continue;
                }

                // Every pending identifier is this region or an attachment in the same arena.
                let region = region.with_id(id).unwrap();
                for instruction in region.instructions() {
                    let operation = instruction.operation();
                    if (calls == CallTraversal::Skip && operation.projected_payload::<CallOperation<Type>>().is_some())
                        || operation.omits_regions(target_platform, lowering_rules, || {
                            region.instruction_boundary_types(instruction)
                        })
                    {
                        continue;
                    }

                    pending.extend(instruction.regions().iter().copied().enumerate().filter_map(|(index, id)| {
                        (operation.region_role(index) == Some(RegionRole::Computation)).then_some(id)
                    }));
                }

                return Some(region);
            }

            None
        })
    }
}

/// Analyzes instruction boundaries, emitted computations, and capture use in an XLA program region.
pub(crate) trait RegionLoweringExtension<O: ProgramLoweringOperation>: Sized {
    /// Returns the input and output types of an instruction in this region, in operand and result order.
    fn instruction_boundary_types(self, instruction: &Instruction<O>) -> (Vec<Type>, Vec<Type>);

    /// Visits this region and its emitted computation descendants once each, in the
    /// order of [`RegionRef::computation_regions`]. Dormant rules and bodies omitted by
    /// [`ProgramLoweringOperation::omits_regions`] are skipped. Use [`CallTraversal::Enter`] for
    /// whole-program analyses and [`CallTraversal::Skip`] when resolving captures in this region's scope.
    fn emitted_regions<'a>(
        self,
        target_platform: Option<&'a str>,
        rules: &'a LoweringRules,
        calls: CallTraversal,
    ) -> impl Iterator<Item = Self>;

    /// Returns one flag per capture, set when lowering reads that capture in this region or an emitted descendant in
    /// the same capture scope. A captured constant names its position through [`Value::capture_index`]. When `lifted`
    /// is set, the first `capture_count` entry inputs also name the captures in order. Callees have their own capture
    /// indices. At each call, [`Self::visit_atom_reads`] checks the forwarded operands against the callee's unread
    /// inputs. Compilation and lowering use these flags so that a capture read only inside an omitted body, such
    /// as a zero-length scan, can be skipped at the executable boundary.
    fn used_captures(self, capture_count: usize, lifted: bool, analysis: &mut RegionReadAnalysis<'_>) -> Vec<bool>;

    /// Returns one flag per input of this region, set when lowering reads that input. This is the read analysis of
    /// [`Self::used_captures`] for the inputs of this region, so forwarding an input to an omitted call operand does
    /// not read it. Unlike [`Self::used_captures`] with `lifted` set, it maps only the inputs of this region and never
    /// the capture indices of constants, which would collide with the positions of the inputs in a program whose
    /// captures are not lifted. Compilation uses these flags to drop the public inputs that a compiled function
    /// never reads from its executable.
    fn used_inputs(self, analysis: &mut RegionReadAnalysis<'_>) -> Vec<bool>;

    /// Returns the static array inputs of this callee that no emitted computation reads. The first `capture_count`
    /// inputs are lifted captures, which can always be omitted when unread. The other inputs can be omitted when
    /// `prunes_unused_inputs` is set. A missing mask means every input is retained.
    fn unread_call_inputs(
        self,
        capture_count: usize,
        prunes_unused_inputs: bool,
        analysis: &mut RegionReadAnalysis<'_>,
    ) -> Option<Arc<[bool]>>;

    /// Visits each instruction input and each output of this region, passing its atom ID and whether the read is live.
    /// Outputs are always live. A call can skip unread operands. A scan proven to run zero iterations reads its
    /// carries, runtime length, and any stacks checked by its entry guard. A registered lowering rule can read
    /// every operand.
    fn visit_atom_reads<F: FnMut(AtomId, bool)>(self, analysis: &mut RegionReadAnalysis<'_>, visit: F);
}

impl<O: ProgramLoweringOperation> RegionLoweringExtension<O> for RegionRef<'_, Constant, O> {
    fn instruction_boundary_types(self, instruction: &Instruction<O>) -> (Vec<Type>, Vec<Type>) {
        let types =
            |atoms: &[AtomId]| atoms.iter().map(|atom| self.atoms()[atom.index()].r#type().into_owned()).collect();
        (types(instruction.inputs()), types(instruction.outputs()))
    }

    fn emitted_regions<'a>(
        self,
        target_platform: Option<&'a str>,
        rules: &'a LoweringRules,
        calls: CallTraversal,
    ) -> impl Iterator<Item = Self> {
        RegionReadAnalysis::new(target_platform, rules).emitted_regions(self, calls)
    }

    fn used_captures(self, capture_count: usize, lifted: bool, analysis: &mut RegionReadAnalysis<'_>) -> Vec<bool> {
        let mut is_read = vec![false; capture_count];
        for region in analysis.emitted_regions(self, CallTraversal::Skip) {
            let mut lifted_captures = HashMap::new();
            if lifted && region.id() == self.id() {
                let inputs = region.input_ids().iter().take(capture_count);
                lifted_captures.extend(inputs.enumerate().map(|(index, id)| (*id, index)));
            }

            region.visit_atom_reads(analysis, |id, is_live| {
                if !is_live {
                    return;
                }

                let index = lifted_captures.get(&id).copied().or_else(|| {
                    region.atoms().get(id.index()).and_then(|atom| atom.as_constant()).and_then(Value::capture_index)
                });

                if let Some(index) = index.filter(|index| *index < capture_count) {
                    is_read[index] = true;
                }
            });
        }

        is_read
    }

    fn used_inputs(self, analysis: &mut RegionReadAnalysis<'_>) -> Vec<bool> {
        let inputs = self.input_ids().iter().enumerate().map(|(index, id)| (*id, index)).collect::<HashMap<_, _>>();
        let mut is_read = vec![false; inputs.len()];
        self.visit_atom_reads(analysis, |id, is_live| {
            if is_live && let Some(index) = inputs.get(&id) {
                is_read[*index] = true;
            }
        });
        is_read
    }

    fn unread_call_inputs(
        self,
        capture_count: usize,
        prunes_unused_inputs: bool,
        analysis: &mut RegionReadAnalysis<'_>,
    ) -> Option<Arc<[bool]>> {
        let key = (self.id(), capture_count, prunes_unused_inputs);
        if let Some(unread) = analysis.unread_call_inputs.get(&key) {
            return unread.clone();
        }

        let used_captures = (capture_count != 0).then(|| self.used_captures(capture_count, true, analysis));
        let used_inputs = prunes_unused_inputs.then(|| self.used_inputs(analysis));
        let unread = self
            .interface()
            .input_types()
            .iter()
            .enumerate()
            .map(|(index, r#type)| {
                let is_read = if index < capture_count { used_captures.as_ref() } else { used_inputs.as_ref() };
                matches!(r#type, Type::Array(r#type) if r#type.static_shape().is_some())
                    && is_read.is_some_and(|flags| flags.get(index) == Some(&false))
            })
            .collect::<Vec<_>>();
        let unread = unread.contains(&true).then(|| Arc::from(unread));

        analysis.unread_call_inputs.insert(key, unread.clone());

        unread
    }

    fn visit_atom_reads<F: FnMut(AtomId, bool)>(self, analysis: &mut RegionReadAnalysis<'_>, mut visit: F) {
        for instruction in self.instructions() {
            let operation = instruction.operation();
            let unread = instruction.regions().first().and_then(|&id| {
                if analysis.lowering_rules.get(operation.name()).is_some() {
                    return None;
                }

                let body = self.with_id(id).ok()?;
                if let Some(call) = operation.projected_payload::<CallOperation<Type>>()
                    && (call.capture_count() != 0 || call.prunes_unused_inputs())
                {
                    return body.unread_call_inputs(call.capture_count(), call.prunes_unused_inputs(), analysis);
                }

                let scan =
                    operation.projected_payload::<ScanOperation<Type>>().filter(|scan| scan.has_zero_iterations())?;

                let body_types = body.interface().input_types();
                let input_types = instruction
                    .inputs()
                    .iter()
                    .map(|id| self.atoms()[id.index()].r#type().into_owned())
                    .collect::<Vec<_>>();
                let entry_types = scan.entry_input_types(body_types, &input_types).ok()?;
                let guard = GuardOperation::for_entry(SCAN_OPERATION_NAME, &entry_types, &input_types).ok()?;

                // The body takes an iteration index before its carries and slices. The scan takes the carries
                // and stacks first, then its runtime length, if any. Only stacks outside the entry guard are dead.
                let mut unread = vec![false; input_types.len()];
                unread[scan.carry_count()..body_types.len() - 1].fill(true);
                if let Some((_, members)) = guard {
                    for index in members {
                        unread[index] = false;
                    }
                }
                Some(Arc::from(unread))
            });

            for (index, id) in instruction.inputs().iter().enumerate() {
                visit(*id, !unread.as_deref().is_some_and(|unread| unread.get(index).copied().unwrap_or(false)));
            }
        }

        for id in self.output_ids() {
            visit(*id, true);
        }
    }
}

/// Derives the [`RegionPlacementRequests`] of the program that lowering emits for a region, and the devices that its
/// placement requests name.
pub(crate) trait RegionPlacementRequestsExtension: Sized {
    /// Returns the [`RegionPlacementRequests`] of the program that lowering emits for `region` and `target_platform`,
    /// every output of `region` being used (refer to [`ProgramLoweringAnalysisExtension::pruned_for_lowering`]). For
    /// a target platform, the regions of the instructions whose lowering for that platform omits them are not analyzed
    /// (refer to [`RegionPlacementRequests::for_target`]), and [`None`] analyzes the program for no target (refer to
    /// [`RegionPlacementRequests::new`]). The summary is derived once for each region and platform and retained with
    /// the region.
    fn for_lowering<O: 'static + ProgramLoweringOperation>(
        region: RegionRef<'_, Constant, O>,
        target_platform: Option<&str>,
        rules: &LoweringRules,
    ) -> Self;

    /// Returns the devices that the placement requests of the program name (refer to
    /// [`RegionPlacementRequests::requests`]), as the mesh of a request that names devices together with the name
    /// of the operation that makes it, or [`None`] when no request names devices. A device target is resolved as
    /// [`RequestedPlacement`] documents, and a request over a named mesh of the same devices takes precedence over the
    /// canonical mesh (refer to [`merge_requested_placement`]), so that the result does not depend on the order of the
    /// requests. The caller merges the requests of other regions with [`merge_requested_placement`].
    ///
    /// # Errors
    ///
    /// Returns [`LoweringError::UnsupportedOperation`] when two requests name different devices, which no single mesh
    /// runs.
    fn requested_mesh(&self) -> Result<Option<(DeviceMesh, &'static str)>, Error>;
}

impl RegionPlacementRequestsExtension for RegionPlacementRequests {
    #[inline]
    fn for_lowering<O: 'static + ProgramLoweringOperation>(
        region: RegionRef<'_, Constant, O>,
        target_platform: Option<&str>,
        rules: &LoweringRules,
    ) -> Self {
        // The summary is retained by its target key, which also names the rules that decide what lowering omits.
        match target_platform {
            None => Self::new(region),
            Some(target_platform) => {
                Self::for_target(region, &rules.target_key(target_platform), |region, instruction| {
                    instruction
                        .operation()
                        .omits_regions(Some(target_platform), rules, || region.instruction_boundary_types(instruction))
                })
            }
        }
    }

    #[inline]
    fn requested_mesh(&self) -> Result<Option<(DeviceMesh, &'static str)>, Error> {
        let mut requested = None;
        for (request, operation) in self.requests() {
            if let RequestedPlacement::Devices(mesh) = request {
                merge_requested_placement(&mut requested, Cow::Borrowed(mesh), operation)?;
            }
        }
        Ok(requested.map(|(mesh, operation)| (mesh.into_owned(), operation)))
    }
}

/// Whether a traversal follows a [`CallOperation`] into its callee.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) enum CallTraversal {
    /// Visit the computations that execute across call boundaries.
    Enter,

    /// Stay in the current capture scope. A callee's capture indices refer to its own inputs.
    Skip,
}

/// Source of the sharding of one output of a program, as [`ProgramLoweringAnalysisExtension::output_sharding_sources`]
/// returns it.
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum OutputShardingSource {
    /// The program determines the sharding of the output.
    Determined(Sharding),

    /// The output inherits the sharding of the region input at this index.
    Input(usize),
}

/// Merges `mesh`, the devices that a placement request of the operation named `operation` names, into `requested`, the
/// request that names devices among those seen before it, if any, together with the name of its operation. A request
/// over the canonical mesh of one device (i.e., [`LogicalMesh::single_device`], over which a device target whose input
/// tracks no mesh is resolved, refer to [`RegionPlacementRequestsExtension::requested_mesh`]) gives way to a request
/// over another logical mesh of the same device, whichever comes first, so that a bare device and a named mesh of that
/// device select the named mesh in either order. Requests over two named meshes of the same devices keep the first.
///
/// # Errors
///
/// Returns [`LoweringError::UnsupportedOperation`] when `mesh` names other devices than `requested`, which no single
/// mesh runs.
pub(crate) fn merge_requested_placement<'r>(
    requested: &mut Option<(Cow<'r, DeviceMesh>, &'static str)>,
    mesh: Cow<'r, DeviceMesh>,
    operation: &'static str,
) -> Result<(), Error> {
    match requested {
        None => *requested = Some((mesh, operation)),
        Some((first, _)) if first.devices() == mesh.devices() => {
            let canonical = LogicalMesh::single_device();
            if first.logical_mesh() == &canonical && mesh.logical_mesh() != &canonical {
                *requested = Some((mesh, operation));
            }
        }
        Some((first, _)) => {
            return Err(Error::Lowering(LoweringError::UnsupportedOperation {
                operation: operation.to_string(),
                reason: format!(
                    "it requests a placement onto the devices [{}], while another placement request of the same \
                     program names the devices [{}], and the two do not form one mesh",
                    mesh.devices().iter().map(ToString::to_string).collect::<Vec<_>>().join(", "),
                    first.devices().iter().map(ToString::to_string).collect::<Vec<_>>().join(", "),
                ),
            }));
        }
    }
    Ok(())
}

/// Returns the sharding with which the entry function of a program annotates each of its outputs, whose types are
/// `output_types`, and which describes the buffers that the outputs are returned in. These are the `output_shardings`
/// overrides when they are provided, and otherwise the placement that the program gives each output (i.e., the
/// corresponding element of `sharding_sources`, as [`ProgramLoweringAnalysisExtension::output_sharding_sources`]
/// returns them, where an entry input is placed as the corresponding element of `logical_input_shardings`), or the
/// sharding of the output type when the program gives it none (e.g., when that input has no sharding). An output
/// without either has no sharding. Compilation for a [`Session`](crate::Session) and the StableHLO export of a
/// [`TracedProgram`](crate::TracedProgram) both choose the shardings of outputs with this function, so that an
/// exported module places its outputs as the executable that a session compiles for it does.
///
/// An override, a `place` target, an input placement, or an output type may leave dimensions unconstrained, but the
/// runtime placement of an array reads such a dimension as replicated, and the output type records it exactly, so it
/// cannot record the placement that the compiler would choose for it. These dimensions are therefore replicated here
/// (refer to [`Sharding::with_unconstrained_dimensions_replicated`]), whatever operation produces the output (e.g.,
/// arithmetic whose output type inherits an unconstrained dimension from the target of a `place` that precedes it),
/// so that the executable returns the buffers that the runtime placement of the output describes, while the dimensions
/// that they constrain keep their placement. Provided overrides are not checked against `output_types`, so that a count
/// mismatch is still reported when the module is lowered.
///
/// A placement that the program gives an output never keeps reduction state that the output type does not record (i.e.,
/// a pending reduction or a completed-reduction marker over auto mesh axes). No value of a program carries such state:
/// an input whose input sharding override states a pending reduction is reduced where it enters the program (refer to
/// the lowering of entry inputs, which constrains it to its placement with only the unreduced axes that its type
/// records), and a marker states nothing about the buffers, so an output that returns that input, directly, through
/// operations that keep its placement, or through a call whose boundary states the state, returns the completed value.
/// Annotating the output with the placement of the input as it arrives would instead make the executable introduce the
/// pending reduction again, and return an array whose runtime sharding states a reduction that its type does not record
/// and that every consumer of the array rejects, or whose marker makes every consumer move it again.
pub(crate) fn entry_output_shardings(
    output_types: &[ArrayType],
    output_shardings: Option<&[Sharding]>,
    sharding_sources: &[Option<OutputShardingSource>],
    logical_input_shardings: &[Option<Sharding>],
) -> Result<Vec<Option<Sharding>>, Error> {
    match output_shardings {
        Some(shardings) => shardings
            .iter()
            .map(|sharding| Ok(Some(sharding.with_unconstrained_dimensions_replicated())))
            .collect(),
        None => output_types
            .iter()
            .zip(sharding_sources)
            .map(|(output_type, source)| {
                let stated = match source {
                    Some(OutputShardingSource::Determined(sharding)) => Some(sharding),
                    Some(OutputShardingSource::Input(index)) => {
                        logical_input_shardings.get(*index).and_then(Option::as_ref)
                    }
                    None => None,
                };
                let (unreduced_axes, reduced_axes) = (output_type.unreduced_axes(), output_type.reduced_axes());
                match stated {
                    Some(sharding)
                        if sharding.unreduced_axes().iter().any(|axis| !unreduced_axes.contains(axis))
                            || sharding.reduced_axes().iter().any(|axis| !reduced_axes.contains(axis)) =>
                    {
                        let unreduced = sharding.clone().with_unreduced_axes(unreduced_axes.iter().cloned())?;
                        let reduced = unreduced.with_reduced_axes(reduced_axes.iter().cloned())?;
                        Ok(Some(reduced.with_unconstrained_dimensions_replicated()))
                    }
                    stated => {
                        Ok(stated.or(output_type.sharding()).map(Sharding::with_unconstrained_dimensions_replicated))
                    }
                }
            })
            .collect(),
    }
}

/// Returns whether the entry function of a program leaves each of its outputs, whose types are `output_types`
/// and whose annotations are `output_annotations` (i.e., the shardings that [`entry_output_shardings`] returns for
/// `output_shardings` and `sharding_sources`), open over the auto mesh axes of its annotation, so that the compiler
/// chooses the placement of the output along those axes, like JAX lowers the outputs of a `jit` function without
/// `out_shardings`. Compilation for a [`Session`](crate::Session) and the StableHLO export of a
/// [`TracedProgram`](crate::TracedProgram) both decide this with this function, so that an exported module
/// leaves open the outputs whose placement the compiler chooses for the executable that a session compiles for it.
///
/// An output is open when it has an annotation over a mesh with an auto axis larger than one (i.e., one along which the
/// compiler has a choice), and when nothing else fixes its placement. An output sharding override, a placement that the
/// program gives the output (i.e., that a `place` produces it or that it returns an input), reduction state or
/// manual variation in the annotation, which the compiler must not change, and unconstrained dimensions in the output
/// type, which the runtime placement of the output must record as its type does and read as replicated, all fix it.
/// Outputs without an annotation are never open, because they have no annotation that could be.
///
/// Export lowers a program without a device mesh, so it can only decide what the program and its signature state.
/// It cannot know whether compilation runs the program partitioned, because a program with bounded dynamic shapes
/// runs as fully replicated replicas whose outputs are never open, nor which placements the compiler then chooses
/// for the open outputs, which only the compiled executable reports. It also cannot know the runtime placements of
/// inputs without signature shardings, whose types do not record auto mesh axes, so that their annotations and
/// those of the outputs that return them are left to Shardy.
pub(crate) fn entry_outputs_with_compiler_chosen_placement(
    output_types: &[ArrayType],
    output_shardings: Option<&[Sharding]>,
    sharding_sources: &[Option<OutputShardingSource>],
    output_annotations: &[Option<Sharding>],
) -> Vec<bool> {
    output_types
        .iter()
        .zip(sharding_sources)
        .zip(output_annotations)
        .map(|((output_type, source), annotation)| {
            output_shardings.is_none()
                && source.is_none()
                && annotation.as_ref().is_some_and(|sharding| {
                    sharding.mesh().has_untracked_auto_axes()
                        && sharding.unreduced_axes().is_empty()
                        && sharding.reduced_axes().is_empty()
                        && sharding.varying_manual_axes().is_empty()
                })
                && !output_type
                    .sharding()
                    .is_some_and(|sharding| sharding.dimensions().contains(&ShardingDimension::Unconstrained))
        })
        .collect()
}

/// A reduction that still needs to combine a value's per-device contributions.
#[derive(Clone)]
struct PendingReduction {
    /// Non-empty set of mesh axes along which devices hold separate contributions. Axes bound by enclosing manual
    /// regions are excluded.
    axes: BTreeSet<String>,

    /// Operation that combines the contributions across all of these axes, such as a sum or maximum.
    kind: UnreducedKind,
}

impl PendingReduction {
    /// Returns the pending reduction of a value of type `r#type`, if it has one over an axis that is not one of the
    /// `bound_manual_axes`.
    fn of_type(r#type: &Type, bound_manual_axes: &[String]) -> Option<Self> {
        let Type::Array(r#type) = r#type else {
            return None;
        };
        let axes = r#type
            .unreduced_axes()
            .iter()
            .filter(|axis| !bound_manual_axes.contains(axis))
            .cloned()
            .collect::<BTreeSet<_>>();
        (!axes.is_empty()).then(|| Self { axes, kind: r#type.unreduced_kind() })
    }

    /// Returns the pending reduction that a `sdy.sharding_constraint` operation declares for its result, if any.
    fn of_constraint<'o, 'c: 'o, 't: 'c>(operation: OperationRef<'o, 'c, 't>) -> Result<Option<Self>, Error> {
        let Some(constraint) = (unsafe { operation.cast::<shardy::ShardingConstraintOperationRef>() }) else {
            return Ok(None);
        };
        let sharding = shardy::ShardingConstraintOperation::sharding(&constraint)?;
        let axes = sharding
            .unreduced_axes()
            .iter()
            .map(|axis| axis.name().as_str().map(str::to_string))
            .collect::<Result<BTreeSet<_>, _>>()
            .map_err(|error| ProgramError::InvalidArgument { message: error.to_string() })?;
        let kind = match sharding.reduction_operation()? {
            shardy::ReductionOperation::Sum => UnreducedKind::Sum,
            shardy::ReductionOperation::Max => UnreducedKind::Max,
            shardy::ReductionOperation::Min => UnreducedKind::Min,
        };
        Ok((!axes.is_empty()).then_some(Self { axes, kind }))
    }

    /// Returns the sharding of rank `rank` over `mesh` that declares this pending reduction for a value whose
    /// dimensions are partitioned as `dimensions`, if known, and are otherwise replicated. Replication is also
    /// the fallback when `dimensions` partitions a dimension along an axis of the pending reduction.
    fn sharding(
        &self,
        mesh: &LogicalMesh,
        rank: usize,
        dimensions: Option<&[ShardingDimension]>,
    ) -> Result<Sharding, Error> {
        let declare = |sharding: Sharding| {
            sharding
                .with_unreduced_axes(self.axes.iter().cloned())
                .and_then(|sharding| sharding.with_unreduced_kind(self.kind))
        };
        let partitioned = dimensions
            .filter(|dimensions| dimensions.len() == rank)
            .and_then(|dimensions| Sharding::new(mesh.clone(), dimensions.to_vec()).and_then(declare).ok());
        match partitioned {
            Some(sharding) => Ok(sharding),
            None => declare(Sharding::replicated(mesh.clone(), rank))
                .map_err(|error| ProgramError::InvalidArgument { message: error.to_string() }.into()),
        }
    }
}

/// Returns the private `func.func` named `symbol`, whose body is the lowering of `program`, for a module to hold.
/// The function returns the outputs of `program`, without attributes. It takes the inputs of `program`, followed by
/// one input for each session constant that a region which lowering emits for `program` reads, callees included, in
/// the order of [`ProgramSessionConstants::inputs`]. Whatever calls the function passes the values that its own scope
/// binds for those constants (refer to `lower_shared_call`), because only the entry function of a module receives
/// the hidden inputs that carry them. Statically shaped arrays passed only to unread instruction inputs are
/// bound to values that require no buffer, as the entry function binds them. The first `capture_count` inputs of
/// `program` are its lifted captures, which its captured constants refer to.
///
/// The repeated `call`s of `program` lower to calls of the shared functions that the module of `lowering_context`
/// plans for them, if any, and inline otherwise. The body is lowered outside any manual region and with the
/// `lowering_context` of the module, so that it shares the channel allocator, the mesh, and the target platform of the
/// entry function. `program` must have no effects when it is lowered (e.g., `register_shared_call_functions` leaves out
/// callees whose lowering has effects, including synthesized entry guards), because the function threads no effect
/// token.
///
/// # Errors
///
/// Returns [`LoweringError::MissingCapturedConstant`] when `program` has fewer than `capture_count` inputs.
fn lower_private_function<'c, 't: 'c, O: ProgramLoweringOperation>(
    symbol: &str,
    program: &FlatProgram<EagerContext<Constant, O>>,
    capture_count: usize,
    lowering_context: &ProgramLoweringContext,
    mlir_context: &'c MlirContext<'t>,
    location: LocationRef<'c, 't>,
) -> Result<func::DetachedFuncOperation<'c, 't>, Error> {
    let input_count = program.input_count();
    if input_count < capture_count {
        return Err(Error::Lowering(LoweringError::MissingCapturedConstant { index: input_count }));
    }

    let analysis = lowering_context.read_analysis();
    let regions = analysis.emitted_regions(program.entry_region_ref(), CallTraversal::Enter);
    let session_constants = ProgramSessionConstants::from_regions(regions, analysis);
    let session_constant_types =
        session_constants.inputs.iter().map(|constant| Type::Array(constant.r#type().into_owned()));
    let input_tensor_types = program
        .input_types()
        .iter()
        .cloned()
        .chain(session_constant_types)
        .map(|r#type| r#type.lower(mlir_context, location))
        .collect::<Result<Vec<_>, _>>()?;
    let output_tensor_types = program
        .output_types()
        .iter()
        .map(|r#type| r#type.lower(mlir_context, location))
        .collect::<Result<Vec<_>, _>>()?;
    let argument_types = input_tensor_types.iter().map(|r#type| (*r#type, location)).collect::<Vec<_>>();
    let function_block = mlir_context.block(argument_types.as_slice());
    let argument_values = (0..input_tensor_types.len())
        .map(|index| function_block.argument(index).unwrap().as_ref())
        .collect::<Vec<_>>();
    let (input_values, session_constant_values) = argument_values.split_at(input_count);

    // The capture table of the function holds its lifted captures, then the session constants that it receives,
    // and then the arrays passed only to unread instruction inputs, as the capture table of the entry function does.
    let mut function_block_ref = function_block.as_ref();
    let mut captured_values = input_values[..capture_count].to_vec();
    captured_values.extend_from_slice(session_constant_values);
    for constant in &session_constants.forwarded {
        captured_values.push(constant.r#type().lower_i64_splat(0, &mut function_block_ref, location)?);
    }

    let mut function_context = LoweringContext::new(lowering_context.clone(), function_block_ref, location)
        .with_session_constants(session_constants.inputs.iter().chain(&session_constants.forwarded))
        .with_captured_values(captured_values.as_slice());
    let outputs = program.lower_inline(&mut function_context, input_values)?;

    function_block_ref.append_operation(func::r#return(outputs.as_slice(), location)?)?;
    let mut function_region = mlir_context.region();
    function_region.append_block(function_block)?;
    Ok(func::func(
        symbol,
        func::FuncAttributes {
            arguments: input_tensor_types
                .iter()
                .map(|r#type| TypeAndAttributes { r#type: r#type.as_ref(), attributes: None })
                .collect(),
            results: output_tensor_types
                .iter()
                .map(|r#type| TypeAndAttributes { r#type: r#type.as_ref(), attributes: None })
                .collect(),
            visibility: SymbolVisibility::Private,
            ..Default::default()
        },
        function_region,
        location,
    )?)
}

/// Returns the dimension shardings that the `sdy.sharding_constraint` that produces `value` declares, including
/// along auto mesh axes, which no type records, or [`None`] when `value` is not the result of such a constraint or the
/// constraint partitions a dimension along a part of an axis. An empty dimension is replicated when it is closed and
/// unconstrained when it is open.
/// [Constraints for pending reductions](LoweringContext::lower_pending_reduction_constraint) record a value's
/// placement along auto mesh axes, so the placement of an input or earlier result can be read directly from the
/// program.
fn constrained_dimensions(value: ValueRef<'_, '_, '_>) -> Result<Option<Rc<[ShardingDimension]>>, Error> {
    let Some(result) = value.cast::<OperationResultRef>() else {
        return Ok(None);
    };

    let operation = result.operation()?;
    if operation.name().as_str() != Ok("sdy.sharding_constraint") {
        return Ok(None);
    }

    let Some(constraint) = (unsafe { operation.cast::<shardy::ShardingConstraintOperationRef>() }) else {
        return Ok(None);
    };

    let sharding = shardy::ShardingConstraintOperation::sharding(&constraint)?;
    let mut dimensions = Vec::new();
    for dimension in sharding.dim_shardings() {
        let mut axes = Vec::new();
        for axis in dimension.axes() {
            if axis.sub_axis_info()?.is_some() {
                return Ok(None);
            }

            let name = axis.name();
            let name = name.as_str().map_err(|error| ProgramError::InvalidArgument { message: error.to_string() })?;
            axes.push(name.to_string());
        }

        dimensions.push(if !axes.is_empty() {
            ShardingDimension::Sharded(axes)
        } else if dimension.is_closed() {
            ShardingDimension::Replicated
        } else {
            ShardingDimension::Unconstrained
        });
    }

    Ok(Some(dimensions.into()))
}

/// Returns `dimensions`, dimension shardings over `mesh` that the program states for a value (e.g., with
/// [`constrained_dimensions`]), if they agree with `stated`, the closed dimension shardings of the type of that value
/// (refer to [`Sharding::dimensions_with_unconstrained_replicated`]), along every mesh axis that is not an auto axis,
/// which is all that a type records, and `stated` otherwise. A value whose type tracks a placement is placed as its
/// type says along those axes, so the program can only add the placement along auto mesh axes, which its type cannot
/// record.
fn dimensions_along_auto_axes(
    dimensions: Option<Rc<[ShardingDimension]>>,
    stated: Rc<[ShardingDimension]>,
    mesh: &LogicalMesh,
) -> Rc<[ShardingDimension]> {
    let without_auto_axes = |dimension: &ShardingDimension| match dimension {
        ShardingDimension::Sharded(axes) => {
            let axes = axes
                .iter()
                .filter(|axis| mesh.axis_type(axis) != Some(MeshAxisType::Auto))
                .cloned()
                .collect::<Vec<_>>();
            if axes.is_empty() { ShardingDimension::Replicated } else { ShardingDimension::Sharded(axes) }
        }
        ShardingDimension::Replicated | ShardingDimension::Unconstrained => ShardingDimension::Replicated,
    };

    match dimensions {
        Some(dimensions)
            if dimensions.len() == stated.len()
                && dimensions.iter().map(without_auto_axes).eq(stated.iter().cloned()) =>
        {
            dimensions
        }
        _ => stated,
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use indoc::indoc;
    use pretty_assertions::assert_eq;

    use ryft_core::{
        AddOperation, ArrayOperation, ArrayType, CALL_OPERATION_NAME, CaptureReference, CastOperation,
        CompilationCacheDomain, CompositeKey, CompositeOperation, ConditionOperation, ConstrainSharding, Context, Cos,
        CustomRuleDefinition, CustomRuleRegistration, DataType, Device, DeviceMesh, Dimension, DimensionBounds,
        DimensionToScalarOperation, DimensionType, DimensionValue, DimensionVariable, DomainTracingContext, Dot,
        DotDimensionNumbers, EffectClass, FlatProgram, ImportingContext, LinearCallOperation, LogicalMesh,
        MaxOperation, Maximum, Memory, MeshAxis, MeshAxisType, MulOperation, NamedComposite, NegOperation, OneLike,
        PLACE_OPERATION_NAME, Place, PlaceOperation, Placeholder, Placement, PlacementRequest, Print, PrintOperation,
        ProgramBuilder, Provenance, ProvenanceScope, ReferenceAccessMode, ReferenceFreezeOperation,
        ReferenceNewOperation, ReferenceReadOperation, ReferenceRoot, ReferenceSource, ReferenceType,
        ReferenceWriteOperation, ReshapeOperation, Reshard, SCAN_OPERATION_NAME, ScaledDotOperation, ScanOperation,
        Shape, ShardMapOptions, Sharding, ShardingDimension, Sin, StopGradient, StridedLayout, Tag, TiledLayout,
        TransferToMemory, Transpose, TypeError, Typed, ValueProjection, ZeroLike, differentiate_in_parent_at,
        shard_map,
    };
    use ryft_pjrt::{
        BufferType, Client, ClientOptions, CpuClientOptions, ExecutionDeviceInputs, ExecutionInput,
        Program as PjrtProgram, load_cpu_plugin,
    };

    use crate::lowering::rules::tests::{DefaultLoweringRule, test_lowering_rules};
    use crate::lowering::tests::{
        add_call, dynamic_dimension, neg_branch, shard_map_module, test_manual_mesh, test_matrix_type, test_sharding,
        test_vector_type, unproject_plain_program,
    };
    use crate::operations::composites::tests::SquareLoweringRule;
    use crate::sessions::tests::{domain_mesh, f32_scalar, read_first_shard, replicated_scalar_type, two_device_mesh};
    use crate::tests::{
        PrintCaptureExecution, cpu_client, peer_devices, replicated_array, session_with_remote_devices,
        test_compilation_options, values_from_bytes, values_to_bytes,
    };
    use crate::{
        Array, ArrayCompilationTracer, ArrayConstant, ArrayTracer, CompilationError, CompilationOptions,
        CompiledFunction, Constant, FromPjrt, Operation, PlacementOptions, PrintCapture, RetainedArray, Session,
        StagedFunction, ThroughSession, TracedProgram, Tracer, Type, Value, compile,
        ensure_print_handler_is_registered, stage, trace, trace_with_context,
    };

    use super::*;

    impl MlirProgram {
        /// Returns this program with `stable_hlo` in place of its module and with the digest of `stable_hlo` itself,
        /// for tests that compile a module which lowering itself would never produce.
        pub(crate) fn with_stable_hlo(mut self, stable_hlo: String) -> Self {
            self.digest = Sha256::digest(stable_hlo.as_bytes()).into();
            self.stable_hlo = stable_hlo;
            self
        }
    }

    /// Returns a program that calls the named composite `ryft.tests.xla_named_square` version 1 once, with a body
    /// that adds `constant` to its input. A backend implementation replaces the call on CUDA (refer to
    /// `omits_regions`), so the body, and with it `constant`, is only lowered for other platforms.
    fn named_square_program_with_session_constant(constant: &RetainedArray) -> FlatProgram<Session> {
        let scalar_type = Type::Array(constant.r#type().into_owned());
        let body = {
            let mut builder = ProgramBuilder::<Constant, Operation>::new();
            let input = builder.add_input(scalar_type.clone());
            let constant = builder.add_constant(Constant::Session(constant.clone()));
            let output =
                builder.add_instruction(AddOperation::new(), Vec::new(), vec![input, constant], None).unwrap()[0];
            Arc::new(builder.build(vec![output], vec![Placeholder], vec![Placeholder]).unwrap())
        };
        let key = CompositeKey::new("ryft.tests.xla_named_square".to_string(), 1);
        let named = NamedComposite::new(key, |types: &[Type]| Ok(types.to_vec()), |inputs| Ok(vec![inputs[0].clone()]));
        let rules = CustomRuleRegistration::new(CustomRuleDefinition::new("adding").with_named_composite(named));
        let mut builder = ProgramBuilder::<Constant, Operation>::new();
        let input = builder.add_input(scalar_type);
        let operation = Operation::Composite(CompositeOperation::new(rules.reference()));
        let regions = vec![builder.intern_callee(&body, None).unwrap()];
        let output = builder.add_instruction(operation, regions, vec![input], None).unwrap()[0];
        builder
            .build::<Vec<Constant>, Vec<Constant>>(vec![output], vec![Placeholder], vec![Placeholder])
            .unwrap()
    }

    /// Computes `f(x, y) = x * y + sin(x)` for the pair `inputs` of `(x, y)`.
    fn scalar_bilinear_sin<T>(inputs: (T, T)) -> T
    where
        T: Clone + Sin + std::ops::Add<Output = T> + std::ops::Mul<Output = T>,
    {
        inputs.0.clone() * inputs.1 + inputs.0.sin().unwrap()
    }

    /// Builds a scalar region that multiplies a residual by a linear input. When `extended` is set, `extend` adds
    /// instructions that take the residual and the product and returns the region's output.
    fn scalar_linear_region(
        scalar_type: &ArrayType,
        extended: bool,
        extend: impl Fn(&mut ProgramBuilder<Constant, Operation>, AtomId, AtomId) -> AtomId,
    ) -> FlatProgram<Session> {
        let scalar_type = Type::Array(scalar_type.clone());
        let mut builder = ProgramBuilder::<Constant, Operation>::new();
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

    /// Builds a program whose single `linear_call` emits `forward` and holds `transpose` as a dormant rule region.
    fn linear_call_program(forward: &FlatProgram<Session>, transpose: &FlatProgram<Session>) -> FlatProgram<Session> {
        let scalar_type = forward.input_types()[0].clone();
        let mut builder = ProgramBuilder::<Constant, Operation>::new();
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

    /// Extends a [`scalar_linear_region`] with a reference that is allocated with its `value`, overwritten with its
    /// `residual`, and frozen into its output.
    fn add_reference_state(
        builder: &mut ProgramBuilder<Constant, Operation>,
        residual: AtomId,
        value: AtomId,
    ) -> AtomId {
        let reference = builder
            .add_instruction(Operation::ReferenceNew(ReferenceNewOperation::new()), Vec::new(), vec![value], None)
            .unwrap()[0];
        builder
            .add_instruction(
                Operation::ReferenceWrite(ReferenceWriteOperation::new()),
                Vec::new(),
                vec![reference, residual],
                None,
            )
            .unwrap();
        builder
            .add_instruction(
                Operation::ReferenceFreeze(ReferenceFreezeOperation::new()),
                Vec::new(),
                vec![reference],
                None,
            )
            .unwrap()[0]
    }

    /// Builds a program whose scan of `length` iterations carries a scalar through a body that extends it with
    /// reference state (refer to [`add_reference_state`]).
    fn stateful_scan_program(length: usize) -> FlatProgram<Session> {
        let scalar_type = Type::Array(ArrayType::scalar(DataType::F32));
        let mut builder = ProgramBuilder::<Constant, Operation>::new();
        builder.add_input(ArrayType::scalar(DataType::I64).into());
        let carry = builder.add_input(scalar_type.clone());
        let output = add_reference_state(&mut builder, carry, carry);
        let body = Arc::new(builder.build(vec![output], vec![Placeholder; 2], vec![Placeholder]).unwrap());
        let mut builder = ProgramBuilder::<Constant, Operation>::new();
        let input = builder.add_input(scalar_type);
        let regions = vec![builder.intern_callee(&body, None).unwrap()];
        let scan = ScanOperation::<Type>::new(1, length);
        let output = builder.add_instruction(scan, regions, vec![input], None).unwrap()[0];
        builder.build(vec![output], vec![Placeholder], vec![Placeholder]).unwrap()
    }

    /// Traces a program over a sharded `f64[4]` input that invokes a `shard_map` over the manual mesh of two devices,
    /// whose body prints its local shard with the [`EffectClass::DeviceOrderedIo`] effect and whose only output is
    /// dead, and that returns its input unchanged.
    fn traced_effectful_dead_shard_map() -> (TracedProgram<ArrayType, ArrayType>, Sharding) {
        let mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Manual).unwrap()]).unwrap();
        let sharding = Sharding::new(mesh.clone(), vec![ShardingDimension::sharded(["x"])]).unwrap();
        let traced = trace(
            {
                let sharding = sharding.clone();
                move |x: ArrayTracer| {
                    let _printed = shard_map(
                        |local_x: ArrayTracer| local_x.print_with_effect_class("body", EffectClass::DeviceOrderedIo),
                        x.clone(),
                        mesh.clone(),
                        sharding.clone(),
                        sharding.clone(),
                        ShardMapOptions::new(),
                    )
                    .unwrap();
                    x
                }
            },
            ArrayType::new_static(DataType::F64, [4]),
        )
        .unwrap();
        (traced, sharding)
    }

    #[test]
    fn test_boundary_mapping_new() {
        // Only bounded dynamic axes add hidden extent inputs, so the unbounded dynamic input gets a slot and no extent.
        let static_zero = ArrayType::new(DataType::Zero, Shape::new(vec![Dimension::Static(3)]));
        let dynamic_zero = ArrayType::new(DataType::Zero, Shape::new(vec![dynamic_dimension("dynamic_zero", Some(3))]));
        let boolean = ArrayType::new(DataType::Boolean, Shape::new(vec![Dimension::Static(3)]));
        let unbounded = ArrayType::new(DataType::F32, Shape::new(vec![dynamic_dimension("free", None)]));
        let boundary_mapping = BoundaryMapping::new(
            &[static_zero.clone(), boolean.clone(), dynamic_zero.clone(), unbounded],
            &[dynamic_zero, static_zero],
        );

        assert_eq!(boundary_mapping.input_mapping(), &[None, Some(0), Some(1), Some(2)]);
        assert_eq!(boundary_mapping.output_mapping(), &[Some(0), None]);
        assert_eq!(boundary_mapping.executable_input_count(), 4);
        assert_eq!(boundary_mapping.executable_output_count(), 2);
        assert_eq!(boundary_mapping.input_dimensions().len(), 1);
        assert_eq!(boundary_mapping.input_dimensions()[0].logical_input_index(), 2);
        assert_eq!(boundary_mapping.input_dimensions()[0].axis(), 0);
        assert_eq!(boundary_mapping.input_dimensions()[0].executable_input_index(), 3);
        assert_eq!(boundary_mapping.output_dimensions().len(), 1);
        assert_eq!(boundary_mapping.output_dimensions()[0].logical_output_index(), 0);
        assert_eq!(boundary_mapping.output_dimensions()[0].axis(), 0);
        assert_eq!(boundary_mapping.output_dimensions()[0].executable_output_index(), 1);
    }

    #[test]
    fn test_boundary_mapping_with_unread_inputs() {
        // An unread input is erased whatever its data type and recorded as unread, while an input of the zero data type
        // that is read is erased without being recorded, and the hidden extent inputs follow the remaining arrays.
        let static_zero = ArrayType::new(DataType::Zero, Shape::new(vec![Dimension::Static(3)]));
        let vector = ArrayType::new(DataType::F32, Shape::new(vec![Dimension::Static(3)]));
        let dynamic = ArrayType::new(DataType::F32, Shape::new(vec![dynamic_dimension("rows", Some(3))]));
        let input_types = [vector.clone(), static_zero.clone(), static_zero, vector, dynamic];
        let boundary_mapping = BoundaryMapping::new(&input_types, &[]);
        assert!(!boundary_mapping.is_unread_input(0));
        assert_eq!(boundary_mapping.clone().with_unread_inputs(&[false; 5]), boundary_mapping);
        let boundary_mapping = boundary_mapping.with_unread_inputs(&[true, true, false, false, false]);
        assert_eq!(boundary_mapping.input_mapping(), &[None, None, None, Some(0), Some(1)]);
        assert_eq!(boundary_mapping.unread_inputs(), &[true, true, false, false, false]);
        assert_eq!([0, 1, 2].map(|index| boundary_mapping.is_unread_input(index)), [true, true, false]);
        assert!(!boundary_mapping.is_unread_input(5));
        assert_eq!(boundary_mapping.input_dimensions()[0].executable_input_index(), 2);
        assert_eq!(boundary_mapping.executable_input_count(), 3);
    }

    #[test]
    fn test_boundary_mapping_with_platform_index() {
        // The platform index follows every other executable input, including the ordered I/O token.
        let scalar_type = ArrayType::scalar(DataType::F32);
        let boundary_mapping = BoundaryMapping::new(&[scalar_type.clone(), scalar_type], &[]);
        assert_eq!(boundary_mapping.platform_index_input_index(), None);
        assert_eq!(boundary_mapping.executable_input_count(), 2);
        let boundary_mapping = boundary_mapping.with_platform_index();
        assert_eq!(boundary_mapping.platform_index_input_index(), Some(2));
        assert_eq!(boundary_mapping.executable_input_count(), 3);
        let boundary_mapping = boundary_mapping.with_effects(true, false, false, false);
        assert_eq!(boundary_mapping.ordered_io_input_index(), Some(2));
        assert_eq!(boundary_mapping.platform_index_input_index(), Some(3));
        assert_eq!(boundary_mapping.executable_input_count(), 4);
    }

    #[test]
    fn test_boundary_mapping_require_assertion_handler() {
        let mut boundary_mapping = BoundaryMapping::new(&[], &[]);
        assert!(!boundary_mapping.requires_assertion_handler());
        boundary_mapping.require_assertion_handler();
        assert!(boundary_mapping.requires_assertion_handler());
        assert!(boundary_mapping.has_effects());
    }

    #[test]
    fn test_boundary_mapping_with_effects() {
        let scalar = ArrayType::scalar(DataType::F32);
        let dynamic = ArrayType::new(DataType::F32, Shape::new(vec![dynamic_dimension("count", Some(3))]));
        let boundary_mapping = BoundaryMapping::new(&[scalar.clone(), dynamic.clone()], &[dynamic, scalar]);

        // Without effects, the boundary has no token and does not participate in the effect barrier.
        assert!(!boundary_mapping.has_ordered_io());
        assert!(!boundary_mapping.has_device_ordered_io());
        assert!(!boundary_mapping.has_unordered_io());
        assert!(!boundary_mapping.requires_assertion_handler());
        assert!(!boundary_mapping.has_effects());
        assert_eq!(boundary_mapping.ordered_io_input_index(), None);
        assert_eq!(boundary_mapping.ordered_io_output_index(), None);
        assert_eq!(boundary_mapping.input_array_count(), 3);
        assert_eq!(boundary_mapping.output_array_count(), 3);
        assert_eq!(boundary_mapping.executable_input_count(), 3);
        assert_eq!(boundary_mapping.executable_output_count(), 3);

        // Ordered I/O appends one token after every array and hidden extent input and output.
        let ordered = boundary_mapping.clone().with_effects(true, false, false, true);
        assert!(ordered.has_ordered_io());
        assert!(ordered.has_device_ordered_io());
        assert!(!ordered.has_unordered_io());
        assert!(ordered.has_effects());
        assert_eq!(ordered.ordered_io_input_index(), Some(3));
        assert_eq!(ordered.ordered_io_output_index(), Some(3));
        assert_eq!(ordered.input_array_count(), 3);
        assert_eq!(ordered.output_array_count(), 3);
        assert_eq!(ordered.executable_input_count(), 4);
        assert_eq!(ordered.executable_output_count(), 4);

        // Device ordering only applies together with ordered I/O, while unordered I/O and runtime assertions still
        // participate in the effect barrier.
        let unordered = boundary_mapping.clone().with_effects(false, true, false, true);
        assert!(!unordered.has_device_ordered_io());
        assert!(unordered.has_unordered_io());
        assert!(unordered.has_effects());
        assert_eq!(unordered.executable_input_count(), 3);
        let asserting = boundary_mapping.with_effects(false, false, true, false);
        assert!(asserting.requires_assertion_handler());
        assert!(asserting.has_effects());
    }

    #[test]
    fn test_boundary_mapping_executable_input_types() {
        // Every bounded dynamic axis of a materialized input uses its maximum extent and adds a hidden `i32`
        // extent input, while statically shaped structural zeros are erased.
        let static_zero = ArrayType::new(DataType::Zero, Shape::new(vec![Dimension::Static(3)]));
        let dynamic = ArrayType::new(
            DataType::F32,
            Shape::new(vec![dynamic_dimension("rows", Some(3)), dynamic_dimension("columns", Some(5))]),
        );
        let boundary_mapping = BoundaryMapping::new(&[static_zero.clone(), dynamic.clone()], &[]);
        assert_eq!(
            boundary_mapping.executable_input_types(&[static_zero.clone(), dynamic]).unwrap(),
            vec![
                ArrayType::new_static(DataType::F32, [2, 4]),
                ArrayType::scalar(DataType::I32),
                ArrayType::scalar(DataType::I32),
            ],
        );
        assert_eq!(
            boundary_mapping.executable_input_types(&[static_zero]),
            Err(ProgramError::InvalidInputCount { expected: 2, actual: 1 }.into()),
        );
    }

    #[test]
    fn test_boundary_mapping_executable_output_types() {
        // Dynamic outputs keep their logical types and each bounded dynamic axis appends a hidden `i64` extent output.
        let static_zero = ArrayType::new(DataType::Zero, Shape::new(vec![Dimension::Static(3)]));
        let dynamic = ArrayType::new(DataType::F32, Shape::new(vec![dynamic_dimension("rows", Some(3))]));
        let boundary_mapping = BoundaryMapping::new(&[], &[dynamic.clone(), static_zero.clone()]);
        assert_eq!(
            boundary_mapping.executable_output_types(&[dynamic.clone(), static_zero]).unwrap(),
            vec![dynamic.clone(), ArrayType::scalar(DataType::I64)],
        );
        assert_eq!(
            boundary_mapping.executable_output_types(&[dynamic]),
            Err(ProgramError::InvalidOutputCount { expected: 2, actual: 1 }.into()),
        );
    }

    #[test]
    fn test_boundary_mapping_executable_input_shardings() {
        // Each hidden extent input is a replicated scalar on the mesh of the input that owns the extent.
        let mesh = test_manual_mesh("x", 2);
        let static_zero = ArrayType::new(DataType::Zero, Shape::new(vec![Dimension::Static(3)]));
        let dynamic = ArrayType::new(DataType::F32, Shape::new(vec![dynamic_dimension("rows", Some(3))]));
        let boundary_mapping = BoundaryMapping::new(&[static_zero, dynamic.clone(), dynamic], &[]);
        let vector_sharding = Sharding::replicated(mesh.clone(), 1);
        let scalar_sharding = Sharding::replicated(mesh, 0);
        assert_eq!(
            boundary_mapping
                .executable_input_shardings(&[
                    vector_sharding.clone(),
                    vector_sharding.clone(),
                    vector_sharding.clone(),
                ])
                .unwrap(),
            vec![vector_sharding.clone(), vector_sharding.clone(), scalar_sharding.clone(), scalar_sharding],
        );
        assert_eq!(
            boundary_mapping.executable_input_shardings(std::slice::from_ref(&vector_sharding)),
            Err(ProgramError::InvalidInputCount { expected: 3, actual: 1 }.into()),
        );
    }

    #[test]
    fn test_boundary_mapping_executable_optional_input_shardings() {
        // A hidden extent input stays unannotated when the input that owns it is unannotated.
        let mesh = test_manual_mesh("x", 2);
        let static_zero = ArrayType::new(DataType::Zero, Shape::new(vec![Dimension::Static(3)]));
        let dynamic = ArrayType::new(DataType::F32, Shape::new(vec![dynamic_dimension("rows", Some(3))]));
        let boundary_mapping = BoundaryMapping::new(&[static_zero, dynamic.clone(), dynamic], &[]);
        let vector_sharding = Sharding::replicated(mesh.clone(), 1);
        let scalar_sharding = Sharding::replicated(mesh, 0);
        assert_eq!(
            boundary_mapping
                .executable_optional_input_shardings(&[None, Some(vector_sharding.clone()), None])
                .unwrap(),
            vec![Some(vector_sharding), None, Some(scalar_sharding), None],
        );
        assert_eq!(
            boundary_mapping.executable_optional_input_shardings(&[None]),
            Err(ProgramError::InvalidInputCount { expected: 3, actual: 1 }.into()),
        );
    }

    #[test]
    fn test_boundary_mapping_executable_optional_output_shardings() {
        let mesh = test_manual_mesh("x", 2);
        let dynamic = ArrayType::new(DataType::F32, Shape::new(vec![dynamic_dimension("rows", Some(3))]));
        let boundary_mapping = BoundaryMapping::new(&[], &[dynamic.clone(), dynamic]);
        let vector_sharding = Sharding::replicated(mesh.clone(), 1);
        assert_eq!(
            boundary_mapping
                .executable_optional_output_shardings(&[Some(vector_sharding.clone()), None])
                .unwrap(),
            vec![Some(vector_sharding), None, Some(Sharding::replicated(mesh, 0)), None],
        );
        assert_eq!(
            boundary_mapping.executable_optional_output_shardings(&[None]),
            Err(ProgramError::InvalidOutputCount { expected: 2, actual: 1 }.into()),
        );
    }

    #[test]
    fn test_boundary_mapping_select_input_entries() {
        // The erased static zero has no executable slot, and the hidden extent input of the dynamic zero is not an
        // entry of the selection.
        let static_zero = ArrayType::new(DataType::Zero, Shape::new(vec![Dimension::Static(3)]));
        let dynamic_zero = ArrayType::new(DataType::Zero, Shape::new(vec![dynamic_dimension("rows", Some(3))]));
        let boolean = ArrayType::new_static(DataType::Boolean, [3]);
        let boundary_mapping = BoundaryMapping::new(&[static_zero, boolean, dynamic_zero], &[]);
        assert_eq!(boundary_mapping.select_input_entries(&[0, 1, 2]).unwrap(), vec![1, 2]);
        assert_eq!(
            boundary_mapping.select_input_entries(&[0, 1]),
            Err(ProgramError::InvalidInputCount { expected: 3, actual: 2 }.into()),
        );
    }

    #[test]
    fn test_boundary_mapping_select_output_entries() {
        let static_zero = ArrayType::new(DataType::Zero, Shape::new(vec![Dimension::Static(3)]));
        let dynamic_zero = ArrayType::new(DataType::Zero, Shape::new(vec![dynamic_dimension("rows", Some(3))]));
        let boundary_mapping = BoundaryMapping::new(&[], &[dynamic_zero, static_zero]);
        assert_eq!(boundary_mapping.select_output_entries(&[0, 1]).unwrap(), vec![0]);
        assert_eq!(
            boundary_mapping.select_output_entries(&[0, 1, 2]),
            Err(ProgramError::InvalidOutputCount { expected: 2, actual: 3 }.into()),
        );
    }

    #[test]
    fn test_program_to_mlir() {
        let mesh = LogicalMesh::new(vec![MeshAxis::new("x", 4, MeshAxisType::Explicit).unwrap()]).unwrap();
        let sharding = test_sharding(&mesh, vec![ShardingDimension::sharded(["x"])], vec![]);
        let output_type = test_vector_type(8).with_sharding(sharding.clone()).unwrap();
        let traced: TracedProgram<ArrayType, ArrayType> =
            trace(move |x: ArrayTracer| x.sin().unwrap().reshard(&sharding).unwrap(), test_vector_type(8)).unwrap();
        let lowered = traced.to_mlir("main", &LoweringOptions::new()).unwrap();
        assert_eq!(lowered.mesh(), Some(&mesh));
        assert_eq!(lowered.platforms(), &[] as &[String]);
        let (stable_hlo, boundary_mapping, runtime_requirements) = lowered.into_parts();
        assert_eq!(
            stable_hlo,
            indoc! {"
                module {
                  sdy.mesh @mesh = <[\"x\"=4]>
                  func.func @main(%arg0: tensor<8xf32>) -> \
                        (tensor<8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{\"x\"}]>}) {
                    %0 = stablehlo.sine %arg0 : tensor<8xf32>
                    %cst = stablehlo.constant dense<1.17549435E-38> : tensor<f32>
                    %1 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f32>) -> tensor<8xf32>
                    %2 = stablehlo.abs %arg0 : tensor<8xf32>
                    %3 = stablehlo.compare LT, %2, %1, FLOAT : (tensor<8xf32>, tensor<8xf32>) -> tensor<8xi1>
                    %4 = stablehlo.select %3, %arg0, %0 : tensor<8xi1>, tensor<8xf32>
                    %5 = sdy.sharding_constraint %4 <@mesh, [{\"x\"}]> : tensor<8xf32>
                    return %5 : tensor<8xf32>
                  }
                }
            "},
        );
        assert_eq!(boundary_mapping, BoundaryMapping::new(&[test_vector_type(8)], &[output_type]));
        assert_eq!(runtime_requirements.as_ref(), &[] as &[RuntimeRequirement]);
    }

    #[test]
    fn test_program_to_mlir_keeps_the_session_constants_that_a_scan_rule_can_read() {
        let session = Session::builder().client(cpu_client(1)).build().unwrap();
        let static_type = test_matrix_type(0, 2);
        let stack = Array::from_host_buffer(&session, static_type.clone(), None, None, []).unwrap();
        let stack = RetainedArray::new(&stack);
        let width = dynamic_dimension("width", Some(4));
        let dynamic_type = static_type.clone().with_shape(Shape::new(vec![Dimension::Static(0), width.clone()]));

        // The body adds a captured vector to a slice of the first stack. The second stack has the same underlying
        // array, declared with a dynamic width whose runtime value must still enter the module.
        let vector_type = test_vector_type(2);
        let width_type = ArrayType::new(DataType::F32, Shape::new(vec![width]));
        let offset =
            Array::from_host_buffer(&session, vector_type.clone(), None, None, values_to_bytes(&[1f32, 2.0])).unwrap();
        let mut body = ProgramBuilder::<Constant, Operation>::new();
        body.add_input(ArrayType::scalar(DataType::I64).into());
        let item = body.add_input(vector_type.clone().into());
        body.add_input(width_type.clone().into());
        let offset =
            body.add_constant(Constant::Session(RetainedArray::new(&offset).with_declared_type(vector_type.clone())));
        let sum = body.add_instruction(AddOperation::new(), vec![], vec![item, offset], None).unwrap()[0];
        let body: FlatProgram<Session> = body.build(vec![sum], vec![Placeholder; 3], vec![Placeholder]).unwrap();
        let mut builder = ProgramBuilder::<Constant, Operation>::new();

        // The public input establishes the symbolic width used by the retained array.
        builder.add_input(width_type.clone().into());
        let region = builder.import_region(body.entry_region_ref());
        let fixed = builder.add_constant(Constant::Session(stack.with_declared_type(static_type.clone())));
        let dynamic = builder.add_constant(Constant::Session(stack.with_declared_type(dynamic_type.clone())));
        let output = builder
            .add_instruction(ScanOperation::<Type>::new(0, 0), vec![region], vec![fixed, dynamic], None)
            .unwrap()[0];
        let program: FlatProgram<Session> = builder.build(vec![output], vec![Placeholder], vec![Placeholder]).unwrap();

        // Lower the scan itself so that region pruning cannot remove its inputs before their reads are classified.
        let options = LoweringOptions::new().without_pruning().without_boundary_shardings();
        let builtin = program.to_mlir("main", &options).unwrap();
        assert_eq!(
            builtin.boundary_mapping(),
            &BoundaryMapping::new(&[dynamic_type.clone(), width_type.clone()], std::slice::from_ref(&static_type)),
        );

        // A registered rule receives both stacks and can enter the body, so its hidden inputs also bind the offset.
        let overridden = program
            .to_mlir("main", &options.with_lowering_rule(SCAN_OPERATION_NAME, DefaultLoweringRule))
            .unwrap();
        assert_eq!(
            overridden.boundary_mapping(),
            &BoundaryMapping::new(&[static_type.clone(), dynamic_type, vector_type, width_type], &[static_type]),
        );
    }

    #[test]
    fn test_program_to_mlir_omits_shardy_for_targets_without_the_dialect() {
        // A device target that completes a pending reduction over a mesh axis of size one constrains its output, and
        // the signature shardings annotate the entry function. A target whose plugin lacks the Shardy dialect gets
        // neither, nor the mesh that both refer to.
        let mesh = LogicalMesh::new(vec![MeshAxis::new("x", 1, MeshAxisType::Explicit).unwrap()]).unwrap();
        let replicated = Sharding::replicated(mesh.clone(), 1);
        let unreduced = replicated.clone().with_unreduced_axes(["x"]).unwrap();
        let input_type = test_vector_type(4).with_sharding(unreduced.clone()).unwrap();
        let mut builder = ProgramBuilder::<Constant, Operation>::new();
        let input = builder.add_input(input_type.clone().into());
        let output = builder
            .add_instruction(PlaceOperation::new(Device::new(0, 0), None), Vec::new(), vec![input], None)
            .unwrap()[0];
        let program = builder
            .build::<Vec<Constant>, Vec<Constant>>(vec![output], vec![Placeholder], vec![Placeholder])
            .unwrap();
        let output_types = program
            .output_types()
            .iter()
            .map(|r#type| <&ArrayType>::try_from(r#type).cloned().unwrap())
            .collect::<Vec<_>>();
        let lower = |supports_shardy| {
            program
                .to_mlir(
                    "main",
                    &LoweringOptions::new()
                        .without_pruning()
                        .with_input_types(&vec![input_type.clone()])
                        .with_output_types(&output_types)
                        .with_exact_input_shardings(vec![Some(unreduced.clone())])
                        .with_exact_output_shardings(vec![Some(replicated.clone())])
                        .with_target_platform(Some("cpu"))
                        .with_shardy_support(supports_shardy)
                        .with_reference_bindings(Vec::new(), Vec::new(), Vec::new()),
                )
                .unwrap()
        };
        let lowered = lower(true);
        assert_eq!(lowered.mesh(), Some(&mesh));
        assert_eq!(
            lowered.into_stable_hlo(),
            indoc! {r#"
                module {
                  sdy.mesh @mesh = <["x"=1]>
                  func.func @main(%arg0: tensor<4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}], unreduced={"x"}>}) -> (tensor<4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}], replicated={"x"}>}) {
                    %0 = sdy.sharding_constraint %arg0 <@mesh, [{}], replicated={"x"}> : tensor<4xf32>
                    return %0 : tensor<4xf32>
                  }
                }
            "#},
        );
        let lowered = lower(false);
        assert_eq!(lowered.mesh(), Some(&mesh));
        assert_eq!(
            lowered.into_stable_hlo(),
            indoc! {"
                module {
                  func.func @main(%arg0: tensor<4xf32>) -> tensor<4xf32> {
                    return %arg0 : tensor<4xf32>
                  }
                }
            "},
        );
    }

    #[test]
    fn test_program_to_mlir_rejects_manual_computations_for_targets_without_shardy() {
        // The ordered print keeps the manual computation live even though its output is unused.
        let (program, sharding) = traced_effectful_dead_shard_map();
        assert_eq!(
            program
                .to_mlir(
                    "main",
                    &LoweringOptions::new()
                        .with_input_shardings(vec![sharding.clone()])
                        .with_output_shardings(vec![sharding])
                        .with_shardy_support(false),
                )
                .err(),
            Some(Error::Lowering(LoweringError::UnsupportedOperation {
                operation: "sdy.manual_computation".to_string(),
                reason: "the target plugin cannot compile with Shardy".to_string(),
            })),
        );
    }

    #[test]
    fn test_program_to_mlir_rejects_unresolved_reference_state() {
        // The reference scan over the whole artifact catches the reference atoms and intrinsic semantics before token
        // threading, so two representative reference operations are enough to pin the diagnostic.
        let array_type = ArrayType::scalar(DataType::F32);
        let mut builder = ProgramBuilder::<Constant, Operation>::new();
        let input = builder.add_input(Type::Array(array_type.clone()));
        let reference = builder
            .add_instruction(Operation::ReferenceNew(ReferenceNewOperation::new()), Vec::new(), vec![input], None)
            .unwrap()[0];
        builder
            .add_instruction(
                Operation::ReferenceWrite(ReferenceWriteOperation::new()),
                Vec::new(),
                vec![reference, input],
                None,
            )
            .unwrap();
        let output = builder
            .add_instruction(
                Operation::ReferenceFreeze(ReferenceFreezeOperation::new()),
                Vec::new(),
                vec![reference],
                None,
            )
            .unwrap()[0];
        let program = builder
            .build::<Vec<Constant>, Vec<Constant>>(vec![output], vec![Placeholder], vec![Placeholder])
            .unwrap();

        // The reference scan runs before the generic state scan at the module entry, so a program whose state comes
        // from reference operations receives the dedicated reference diagnostic. The state error remains behind it for
        // future state that does not come from references.
        assert_eq!(
            program.to_mlir("main", &LoweringOptions::new()).err(),
            Some(Error::Lowering(LoweringError::UnresolvedReference { construct: "program".to_string() })),
        );
    }

    #[test]
    fn test_program_to_mlir_rejects_preserved_reference_entries() {
        let mut builder = ProgramBuilder::<Constant, Operation>::new();
        let scalar_type = ArrayType::scalar(DataType::F32);
        let reference = builder.add_input(Type::Reference(ReferenceType::new(scalar_type.clone())));
        let snapshot =
            builder.add_instruction(ReferenceReadOperation::new(), Vec::new(), vec![reference], None).unwrap()[0];
        let program = builder
            .build::<Vec<Constant>, Vec<Constant>>(vec![snapshot], vec![Placeholder], vec![Placeholder])
            .unwrap();

        // The reference is valid and only read, but ordinary XLA lowering requires it to be discharged first.
        let analysis = program.entry_region_ref().reference_view_analysis(0).unwrap();
        let root = ReferenceRoot::RegionInput { region: program.entry(), input_index: 0 };
        assert_eq!(analysis.analysis().access_modes_for(root).collect::<Vec<_>>(), vec![ReferenceAccessMode::Read]);
        assert_eq!(
            program
                .to_mlir(
                    "main",
                    &LoweringOptions::new()
                        .with_input_types(&vec![scalar_type.clone()])
                        .with_output_types(&vec![scalar_type]),
                )
                .err(),
            Some(Error::Lowering(LoweringError::UnresolvedReference { construct: "program".to_string() })),
        );
    }

    #[test]
    fn test_program_to_mlir_aliases_reference_bindings() {
        let mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Explicit).unwrap()]).unwrap();
        let zero_type = ArrayType::new(DataType::Zero, Shape::new(vec![Dimension::Static(3)]));
        let state_type = ArrayType::new_static(DataType::F32, [4]);
        let mut builder = ProgramBuilder::<Constant, Operation>::new();
        let _zero = builder.add_input(Type::Array(zero_type.clone()));
        let mutated = builder.add_input(Type::Array(state_type.clone()));
        let _read_only = builder.add_input(Type::Array(state_type.clone()));
        let program: FlatProgram<Session> =
            builder.build(vec![mutated], vec![Placeholder; 3], vec![Placeholder]).unwrap();
        let input_types = vec![zero_type.clone(), state_type.clone(), state_type.clone()];
        let output_types = vec![state_type.clone()];
        let input_shardings = [
            Sharding::replicated(mesh.clone(), 1),
            Sharding::new(mesh.clone(), vec![ShardingDimension::sharded(["x"])]).unwrap(),
            Sharding::new(mesh.clone(), vec![ShardingDimension::sharded(["x"])]).unwrap(),
        ];
        let output_shardings = [Sharding::new(mesh.clone(), vec![ShardingDimension::sharded(["x"])]).unwrap()];
        let states = [
            ExternalReferenceBinding::new(ReferenceSource::Input { index: 1 }, Some(0)),
            ExternalReferenceBinding::new(ReferenceSource::Input { index: 2 }, None),
        ];

        let lowered = program
            .to_mlir(
                "main",
                &LoweringOptions::new()
                    .without_pruning()
                    .with_input_types(&input_types)
                    .with_output_types(&output_types)
                    .with_exact_input_shardings(input_shardings.iter().cloned().map(Some).collect())
                    .with_exact_output_shardings(output_shardings.iter().cloned().map(Some).collect())
                    .with_reference_bindings(states.to_vec(), Vec::new(), Vec::new()),
            )
            .unwrap();
        assert_eq!(lowered.boundary_mapping().input_mapping(), &[None, Some(0), Some(1)]);
        assert_eq!(lowered.boundary_mapping().output_mapping(), &[Some(0)]);
        assert_eq!(
            lowered.stable_hlo(),
            indoc! {"
                module {
                  sdy.mesh @mesh = <[\"x\"=2]>
                  func.func @main(%arg0: tensor<4xf32> \
                      {sdy.sharding = #sdy.sharding<@mesh, [{\"x\"}]>, tf.aliasing_output = 0 : i64}, \
                      %arg1: tensor<4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{\"x\"}]>}) -> \
                      (tensor<4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{\"x\"}]>}) {
                    %c = stablehlo.constant dense<false> : tensor<i1>
                    %0 = stablehlo.broadcast_in_dim %c, dims = [] : (tensor<i1>) -> tensor<3xi1>
                    return %arg0 : tensor<4xf32>
                  }
                }
            "},
        );

        // A state input must survive the executable boundary, so the erased input of the zero data type cannot hold
        // state.
        let invalid_state = ExternalReferenceBinding::new(ReferenceSource::Input { index: 0 }, None);
        assert_eq!(
            program
                .to_mlir(
                    "main",
                    &LoweringOptions::new()
                        .without_pruning()
                        .with_input_types(&input_types)
                        .with_output_types(&output_types)
                        .with_exact_input_shardings(input_shardings.iter().cloned().map(Some).collect())
                        .with_exact_output_shardings(output_shardings.iter().cloned().map(Some).collect())
                        .with_reference_bindings(vec![invalid_state], Vec::new(), Vec::new()),
                )
                .err(),
            Some(Error::Lowering(LoweringError::InvalidReferenceStateAbi {
                message: "logical state input 0 is erased from the executable boundary".to_string(),
            })),
        );

        // An alias needs sharding metadata on both of its sides or on neither, so annotating only one side is rejected.
        let options = LoweringOptions::new()
            .without_pruning()
            .with_input_types(&input_types)
            .with_output_types(&output_types)
            .without_boundary_shardings()
            .with_reference_bindings(states.to_vec(), Vec::new(), Vec::new());
        for options in [
            options.clone().with_exact_input_shardings(input_shardings.iter().cloned().map(Some).collect()),
            options.with_exact_output_shardings(output_shardings.iter().cloned().map(Some).collect()),
        ] {
            assert_eq!(
                program.to_mlir("main", &options).err(),
                Some(Error::Lowering(LoweringError::InvalidReferenceStateAbi {
                    message: "reference-state aliases require both input and output sharding metadata or neither"
                        .to_string(),
                })),
            );
        }

        // A mutated state input and its output must use the same sharding.
        let mismatched_output_shardings = [Sharding::replicated(mesh, 1)];
        assert_eq!(
            program
                .to_mlir(
                    "main",
                    &LoweringOptions::new()
                        .without_pruning()
                        .with_input_types(&input_types)
                        .with_output_types(&output_types)
                        .with_exact_input_shardings(input_shardings.iter().cloned().map(Some).collect())
                        .with_exact_output_shardings(mismatched_output_shardings.iter().cloned().map(Some).collect())
                        .with_reference_bindings(states.to_vec(), Vec::new(), Vec::new()),
                )
                .err(),
            Some(Error::Lowering(LoweringError::InvalidReferenceStateAbi {
                message: "state input 1 and output 0 must use the same sharding".to_string(),
            })),
        );
    }

    #[test]
    fn test_program_to_mlir_rejects_bounded_dynamic_reference_binding_aliases() {
        let extent = DimensionVariable::new("length", DimensionBounds::new(0, Some(5)).unwrap());
        let state_type = ArrayType::new(DataType::F32, Shape::new(vec![Dimension::Dynamic(extent)]));
        let mesh = LogicalMesh::new(vec![MeshAxis::new("x", 1, MeshAxisType::Explicit).unwrap()]).unwrap();
        let sharding = Sharding::replicated(mesh, 1);
        let mut builder = ProgramBuilder::<Constant, Operation>::new();
        let state = builder.add_input(Type::Array(state_type.clone()));
        let program: FlatProgram<Session> = builder.build(vec![state], vec![Placeholder], vec![Placeholder]).unwrap();
        let reference_state = ExternalReferenceBinding::new(ReferenceSource::Input { index: 0 }, Some(0));

        assert_eq!(
            program
                .to_mlir(
                    "main",
                    &LoweringOptions::new()
                        .without_pruning()
                        .with_input_types(&vec![state_type.clone()])
                        .with_output_types(&vec![state_type])
                        .with_exact_input_shardings(vec![Some(sharding.clone())])
                        .with_exact_output_shardings(vec![Some(sharding)])
                        .with_reference_bindings(vec![reference_state], Vec::new(), Vec::new()),
                )
                .err(),
            Some(Error::Lowering(LoweringError::InvalidReferenceStateAbi {
                message: "state input 0 and output 0 must be static because bounded dynamic mutation alias \
                          compatibility is unsupported"
                    .to_string(),
            })),
        );
    }

    #[test]
    fn test_program_to_mlir_aliases_donated_inputs() {
        let vector_type = ArrayType::new_static(DataType::F32, [4]);
        let pair_type = ArrayType::new_static(DataType::F32, [2]);
        let mut builder = ProgramBuilder::<Constant, Operation>::new();
        let first = builder.add_input(Type::Array(vector_type.clone()));
        let second = builder.add_input(Type::Array(vector_type.clone()));
        let third = builder.add_input(Type::Array(pair_type.clone()));
        let program: FlatProgram<Session> =
            builder.build(vec![second, first, third], vec![Placeholder; 3], vec![Placeholder; 3]).unwrap();
        let input_types = vec![vector_type.clone(), vector_type.clone(), pair_type.clone()];
        let output_types = vec![vector_type.clone(), vector_type.clone(), pair_type.clone()];
        let lower_with =
            |shardings: Option<(&[Sharding], &[Sharding])>, donated_inputs: &[bool], open_outputs: &[bool]| {
                let options = LoweringOptions::new()
                    .without_pruning()
                    .with_input_types(&input_types)
                    .with_output_types(&output_types)
                    .with_reference_bindings(Vec::new(), donated_inputs.to_vec(), Vec::new())
                    .with_open_outputs(open_outputs.to_vec());
                let options = match shardings {
                    Some((inputs, outputs)) => options
                        .with_exact_input_shardings(inputs.iter().cloned().map(Some).collect())
                        .with_exact_output_shardings(outputs.iter().cloned().map(Some).collect()),
                    None => options.without_boundary_shardings(),
                };
                program.to_mlir("main", &options)
            };
        let lower = |shardings: Option<&[Sharding]>, donated_inputs: &[bool], open_outputs: &[bool]| {
            lower_with(shardings.map(|shardings| (shardings, shardings)), donated_inputs, open_outputs)
        };
        let signature = |lowered: MlirProgram| {
            let line = lowered.stable_hlo().lines().find(|line| line.contains("func.func @main")).unwrap();
            line.trim().to_string()
        };

        // Pairs of the index of each aliased input and the index of its output.
        let aliases = |lowered: MlirProgram| {
            signature(lowered)
                .split("%arg")
                .skip(1)
                .enumerate()
                .filter_map(|(index, argument)| {
                    let (_, alias) = argument.split_once("tf.aliasing_output = ")?;
                    Some((index, alias.split(' ').next().unwrap().parse::<usize>().unwrap()))
                })
                .collect::<Vec<_>>()
        };

        // Each donated input is paired with the first unpaired output of its type, and other inputs with none.
        assert_eq!(
            signature(lower(None, &[true, true, false], &[]).unwrap()),
            concat!(
                "func.func @main(%arg0: tensor<4xf32> {tf.aliasing_output = 0 : i64}, ",
                "%arg1: tensor<4xf32> {tf.aliasing_output = 1 : i64}, %arg2: tensor<2xf32>) -> ",
                "(tensor<4xf32>, tensor<4xf32>, tensor<2xf32>) {",
            ),
        );
        assert_eq!(
            signature(lower(None, &[false, true, true], &[]).unwrap()),
            concat!(
                "func.func @main(%arg0: tensor<4xf32>, %arg1: tensor<4xf32> {tf.aliasing_output = 0 : i64}, ",
                "%arg2: tensor<2xf32> {tf.aliasing_output = 2 : i64}) -> ",
                "(tensor<4xf32>, tensor<4xf32>, tensor<2xf32>) {",
            ),
        );
        assert_eq!(aliases(lower(None, &[], &[]).unwrap()), vec![]);

        // A donation that finds an output can be used, and the flags are empty when nothing is donated.
        assert_eq!(lower(None, &[true, true, false], &[]).unwrap().unusable_donations(), &[false, false, false]);
        assert_eq!(lower(None, &[], &[]).unwrap().unusable_donations(), &[] as &[bool]);

        // An open output is only paired on a single device, where the compiler cannot place it differently.
        let shardings = |device_count: usize| {
            let mesh = LogicalMesh::new(vec![MeshAxis::new("x", device_count, MeshAxisType::Auto).unwrap()]).unwrap();
            vec![Sharding::replicated(mesh, 1); 3]
        };
        let open_outputs = [true, false, false];
        assert_eq!(aliases(lower(Some(&shardings(1)), &[true, false, false], &open_outputs).unwrap()), vec![(0, 0)]);
        assert_eq!(aliases(lower(Some(&shardings(2)), &[true, false, false], &open_outputs).unwrap()), vec![(0, 1)]);
        assert_eq!(
            lower(Some(&shardings(2)), &[true, false, false], &[true, true, false])
                .unwrap()
                .unusable_donations(),
            &[false, false, false],
        );

        // An input that finds no output of its own sharding is paired with an output under which every device holds
        // shards of the same type, such as one that completes its pending sum or splits it along another axis of the
        // same size, and only after every donated input was paired with an output of its own sharding where one is
        // free.
        let mesh = LogicalMesh::new(vec![
            MeshAxis::new("x", 2, MeshAxisType::Auto).unwrap(),
            MeshAxis::new("y", 2, MeshAxisType::Auto).unwrap(),
        ])
        .unwrap();
        let split = |axes: &[&str]| {
            Sharding::new(mesh.clone(), vec![ShardingDimension::sharded(axes.iter().copied())]).unwrap()
        };
        let replicated = Sharding::replicated(mesh.clone(), 1);
        let pending = replicated.clone().with_unreduced_axes(["x"]).unwrap();
        let cases = [
            ("completed sum", [pending, replicated.clone()], [replicated.clone(), replicated.clone()], [true, false]),
            ("other axis", [split(&["x"]), replicated.clone()], [replicated.clone(), split(&["y"])], [true, false]),
            (
                "other extents",
                [split(&["x"]), replicated.clone()],
                [replicated.clone(), split(&["x", "y"])],
                [true, false],
            ),
            ("own sharding first", [split(&["x"]), split(&["x"])], [split(&["y"]), split(&["x"])], [true, true]),
        ];
        let outcomes = cases
            .into_iter()
            .map(|(name, [first_input, second_input], [first_output, second_output], [first, second])| {
                let input_shardings = [first_input, second_input, replicated.clone()];
                let output_shardings = [first_output, second_output, replicated.clone()];
                let donated_inputs = [first, second, false];
                let lowered = lower_with(Some((&input_shardings, &output_shardings)), &donated_inputs, &[]).unwrap();
                let unusable_donations = lowered.unusable_donations().to_vec();
                (name, aliases(lowered), unusable_donations)
            })
            .collect::<Vec<_>>();
        assert_eq!(
            outcomes,
            [
                ("completed sum", vec![(0, 0)], vec![false, false, false]),
                ("other axis", vec![(0, 1)], vec![false, false, false]),
                ("other extents", vec![], vec![true, false, false]),
                ("own sharding first", vec![(0, 1), (1, 0)], vec![false, false, false]),
            ],
        );

        // The only open output has two elements. The first input has four, and neither closed output has shards
        // of the right size for it.
        let input_shardings = [split(&["x"]), replicated.clone(), replicated.clone()];
        let output_shardings = [replicated.clone(), replicated.clone(), replicated];
        let lowered =
            lower_with(Some((&input_shardings, &output_shardings)), &[true, false, false], &[false, false, true])
                .unwrap();
        assert_eq!(lowered.unusable_donations(), &[true, false, false]);
        assert!(!lowered.stable_hlo().contains("jax.buffer_donor"));

        assert_eq!(
            lower(None, &[true], &[]).err(),
            Some(Error::Compilation(CompilationError::DonationFlagCountMismatch { expected: 3, actual: 1 })),
        );
    }

    #[test]
    fn test_program_to_mlir_prefers_known_alias_to_open_output_donation() {
        let mesh = LogicalMesh::new(vec![
            MeshAxis::new("x", 2, MeshAxisType::Explicit).unwrap(),
            MeshAxis::new("y", 2, MeshAxisType::Auto).unwrap(),
        ])
        .unwrap();
        let split = |axis: &str| Sharding::new(mesh.clone(), vec![ShardingDimension::sharded([axis])]).unwrap();
        let program = trace(
            |(x, y): (ArrayTracer, ArrayTracer)| (x.clone() + x, y.clone() + y),
            (test_vector_type(4), test_vector_type(4)),
        )
        .unwrap();
        // Both inputs can use the second output since x and y split it into shards of equal size. The first input
        // gets that known alias. The first output replicates x but leaves y open, so XLA can still split it on y
        // and reuse the second input's buffer.
        let options = LoweringOptions::new()
            .with_exact_input_shardings(vec![Some(split("x")); 2])
            .with_exact_output_shardings(vec![Some(Sharding::replicated(mesh.clone(), 1)), Some(split("y"))])
            .with_open_outputs(vec![true, false])
            .with_reference_bindings(Vec::new(), vec![true, true], Vec::new());
        let lowered = program.to_mlir("main", &options).unwrap();
        assert_eq!(lowered.unusable_donations(), &[false, false]);
        let (_, signature) = lowered.stable_hlo().split_once("func.func @main(").unwrap();
        assert_eq!(
            signature.split_once(") -> ").unwrap().0,
            concat!(
                "%arg0: tensor<4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{\"x\"}]>, tf.aliasing_output = 1 : i64}, ",
                "%arg1: tensor<4xf32> {jax.buffer_donor = true, sdy.sharding = #sdy.sharding<@mesh, [{\"x\"}]>}",
            ),
        );
    }

    #[test]
    fn test_program_to_mlir_declares_the_mesh_of_lowered_shardings() {
        let mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Explicit).unwrap()]).unwrap();
        let sharding = Sharding::replicated(mesh.clone(), 2);
        let input_type = test_vector_type(4);
        let mut builder = ProgramBuilder::<ArrayConstant, ArrayOperation<ArrayConstant>>::new();
        let input = builder.add_input(input_type.clone());
        builder
            .add_instruction(
                ReshapeOperation::new(vec![4], vec![2, 2]).with_output_sharding(sharding),
                Vec::new(),
                vec![input],
                None,
            )
            .unwrap();
        let program = builder
            .build::<Vec<ArrayConstant>, Vec<ArrayConstant>>(vec![], vec![Placeholder], vec![])
            .unwrap()
            .into_unprojected::<Constant, Operation>()
            .unwrap();

        // The mesh exists only on an internal value. The module still declares the symbol that the constraint of the
        // reshape refers to, even though neither the signature nor a sharding operation supplies it.
        let lowered = program.to_mlir("main", &LoweringOptions::new().without_pruning()).unwrap();
        assert_eq!(lowered.mesh(), Some(&mesh));
        assert_eq!(
            lowered.into_stable_hlo(),
            indoc! {r#"
                module {
                  sdy.mesh @mesh = <["x"=2]>
                  func.func @main(%arg0: tensor<4xf32>) {
                    %0 = stablehlo.reshape %arg0 : (tensor<4xf32>) -> tensor<2x2xf32>
                    %1 = sdy.sharding_constraint %0 <@mesh, [{}, {}], replicated={"x"}> : tensor<2x2xf32>
                    return
                  }
                }
            "#},
        );

        // The sharding of a type alone refers to no mesh, so a module in which no sharding is lowered declares none.
        let mut builder = ProgramBuilder::<ArrayConstant, ArrayOperation<ArrayConstant>>::new();
        builder.add_input(input_type.clone().with_sharding(Sharding::replicated(mesh.clone(), 1)).unwrap());
        let metadata_only = builder
            .build::<Vec<ArrayConstant>, Vec<ArrayConstant>>(vec![], vec![Placeholder], vec![])
            .unwrap()
            .into_unprojected::<Constant, Operation>()
            .unwrap();
        let lowered = metadata_only.to_mlir("main", &LoweringOptions::new().without_boundary_shardings()).unwrap();
        assert_eq!(lowered.mesh(), None);
        assert_eq!(
            lowered.into_stable_hlo(),
            indoc! {"
                module {
                  func.func @main(%arg0: tensor<4xf32>) {
                    return
                  }
                }
            "},
        );

        // The mesh of a cast that changes the explicit placement of its input can be the only mesh that the module
        // refers to, including when the output of the cast is internal.
        let output_type = input_type.clone().with_sharding(Sharding::replicated(mesh.clone(), 1)).unwrap();
        for operation in [
            CastOperation::<Type>::checked(output_type.clone().into(), vec![input_type.clone().into()])
                .unwrap()
                .into(),
            Operation::Array(ArrayOperation::Cast(
                CastOperation::checked(output_type, vec![input_type.clone()]).unwrap(),
            )),
        ] {
            let mut builder = ProgramBuilder::<Constant, Operation>::new();
            let input = builder.add_input(input_type.clone().into());
            builder.add_instruction(operation, vec![], vec![input], None).unwrap();
            let program = builder.build::<Vec<Constant>, Vec<Constant>>(vec![], vec![Placeholder], vec![]).unwrap();
            let lowered = program.to_mlir("main", &LoweringOptions::new()).unwrap();
            assert_eq!(lowered.mesh(), Some(&mesh));
            assert_eq!(
                lowered.into_stable_hlo(),
                indoc! {r#"
                    module {
                      sdy.mesh @mesh = <["x"=2]>
                      func.func @main(%arg0: tensor<4xf32>) {
                        %0 = sdy.sharding_constraint %arg0 <@mesh, [{}], replicated={"x"}> : tensor<4xf32>
                        return
                      }
                    }
                "#},
            );
        }
    }

    #[test]
    fn test_program_to_mlir_requires_one_mesh_topology() {
        let mesh_2x2 = |names: [&str; 2], r#type: MeshAxisType| {
            LogicalMesh::new(names.map(|name| MeshAxis::new(name, 2, r#type).unwrap()).to_vec()).unwrap()
        };
        let mesh = mesh_2x2(["x", "y"], MeshAxisType::Explicit);
        let input_type = test_vector_type(4);
        let mut builder = ProgramBuilder::<ArrayConstant, ArrayOperation<ArrayConstant>>::new();
        let input = builder.add_input(input_type.clone());
        builder
            .add_instruction(
                ReshapeOperation::new(vec![4], vec![2, 2]).with_output_sharding(Sharding::replicated(mesh.clone(), 2)),
                Vec::new(),
                vec![input],
                None,
            )
            .unwrap();
        let program = builder
            .build::<Vec<ArrayConstant>, Vec<ArrayConstant>>(vec![], vec![Placeholder], vec![])
            .unwrap()
            .into_unprojected::<Constant, Operation>()
            .unwrap();
        // The signature places the input over `signature_mesh`, while the constraint of the reshape refers to `mesh`.
        let lower = |signature_mesh: &LogicalMesh| {
            program.to_mlir(
                "main",
                &LoweringOptions::new()
                    .without_pruning()
                    .with_input_types(&vec![input_type.clone()])
                    .with_output_types(&Vec::<ArrayType>::new())
                    .without_boundary_shardings()
                    .with_exact_input_shardings(vec![Some(Sharding::replicated(signature_mesh.clone(), 1))]),
            )
        };

        // Device ids follow the order of the axes of the module mesh, so a reordered mesh is another topology.
        let reordered = mesh_2x2(["y", "x"], MeshAxisType::Explicit);
        assert_eq!(
            lower(&reordered).err(),
            Some(Error::Lowering(LoweringError::MeshTopologyMismatch { expected: reordered, actual: mesh.clone() })),
        );

        // Meshes with other axes are not merged into a union.
        let other_axes = mesh_2x2(["x", "z"], MeshAxisType::Explicit);
        assert_eq!(
            lower(&other_axes).err(),
            Some(Error::Lowering(LoweringError::MeshTopologyMismatch { expected: other_axes, actual: mesh.clone() })),
        );

        // A mesh with other axis sizes is another topology as well.
        let other_sizes = LogicalMesh::new(vec![
            MeshAxis::new("x", 2, MeshAxisType::Explicit).unwrap(),
            MeshAxis::new("y", 3, MeshAxisType::Explicit).unwrap(),
        ])
        .unwrap();
        assert_eq!(
            lower(&other_sizes).err(),
            Some(Error::Lowering(LoweringError::MeshTopologyMismatch { expected: other_sizes, actual: mesh })),
        );

        // Meshes that differ only in axis types share the module mesh, which keeps the axis types of the first mesh
        // that lowering refers to, which is that of the signature.
        let manual = mesh_2x2(["x", "y"], MeshAxisType::Manual);
        let lowered = lower(&manual).unwrap();
        assert_eq!(lowered.mesh(), Some(&manual));
        assert_eq!(
            lowered.into_stable_hlo(),
            indoc! {"
                module {
                  sdy.mesh @mesh = <[\"x\"=2, \"y\"=2]>
                  func.func @main(%arg0: tensor<4xf32> \
                      {sdy.sharding = #sdy.sharding<@mesh, [{}], replicated={\"x\", \"y\"}>}) {
                    %0 = stablehlo.reshape %arg0 : (tensor<4xf32>) -> tensor<2x2xf32>
                    %1 = sdy.sharding_constraint %0 <@mesh, [{}, {}], replicated={\"x\", \"y\"}> : tensor<2x2xf32>
                    return
                  }
                }
            "},
        );
    }

    #[test]
    fn test_program_to_mlir_declares_no_mesh_for_bodies_that_the_target_replaces() {
        // A named composite call whose body places its input on another mesh refers to that mesh where lowering emits
        // the body, and to none on a target whose backend implementation replaces the whole call
        // (`ryft.tests.xla_named_square` version 1 on CUDA, refer to `omits_regions`), which never lowers the body,
        // as the validation of placements skips it.
        let vector_type = ArrayType::new_static(DataType::F32, [4]);
        let other = LogicalMesh::new(vec![MeshAxis::new("other", 2, MeshAxisType::Explicit).unwrap()]).unwrap();
        let other_devices = DeviceMesh::new(other.clone(), vec![Device::new(2, 0), Device::new(3, 0)]).unwrap();
        let placement = Placement::new(other_devices, Sharding::replicated(other.clone(), 1)).unwrap();
        let body = {
            let mut builder = ProgramBuilder::<Constant, Operation>::new();
            let input = builder.add_input(vector_type.clone().into());
            let operation = PlaceOperation::new(PlacementRequest::from(placement), None);
            let output = builder.add_instruction(operation, Vec::new(), vec![input], None).unwrap()[0];
            Arc::new(builder.build(vec![output], vec![Placeholder], vec![Placeholder]).unwrap())
        };
        let key = CompositeKey::new("ryft.tests.xla_named_square".to_string(), 1);
        let named = NamedComposite::new(key, |types: &[Type]| Ok(types.to_vec()), |inputs| Ok(vec![inputs[0].clone()]));
        let rules = CustomRuleRegistration::new(CustomRuleDefinition::new("placing").with_named_composite(named));
        let mut builder = ProgramBuilder::<Constant, Operation>::new();
        let input = builder.add_input(vector_type.into());
        let operation = Operation::Composite(CompositeOperation::new(rules.reference()));
        let regions = vec![builder.intern_callee(&body, None).unwrap()];
        let output = builder.add_instruction(operation, regions, vec![input], None).unwrap()[0];
        let program = builder.build::<Vec<Constant>, Vec<Constant>>(vec![output], vec![Placeholder], vec![Placeholder]);
        let program = program.unwrap();

        // The signature is lowered without shardings, so that only the body can refer to a mesh.
        let lower = |target_platform| {
            let options = LoweringOptions::new()
                .without_boundary_shardings()
                .with_target_platform(Some(target_platform))
                .with_lowering_rules(test_lowering_rules());
            program.to_mlir("main", &options).unwrap()
        };
        let lowered = lower("cuda");
        assert_eq!(lowered.mesh(), None);
        assert_eq!(
            lowered.into_stable_hlo(),
            indoc! {"
                module {
                  func.func @main(%arg0: tensor<4xf32>) -> tensor<4xf32> {
                    %0 = stablehlo.multiply %arg0, %arg0 : tensor<4xf32>
                    return %0 : tensor<4xf32>
                  }
                }
            "},
        );
        let lowered = lower("cpu");
        assert_eq!(lowered.mesh(), Some(&other));
        assert_eq!(
            lowered.into_stable_hlo(),
            indoc! {r#"
                module {
                  sdy.mesh @mesh = <["other"=2]>
                  func.func @main(%arg0: tensor<4xf32>) -> tensor<4xf32> {
                    %0 = sdy.sharding_constraint %arg0 <@mesh, [{}], replicated={"other"}> : tensor<4xf32>
                    return %0 : tensor<4xf32>
                  }
                }
            "#},
        );
    }

    #[test]
    fn test_program_to_mlir_declares_the_mesh_of_call_boundaries() {
        // A call constrains its output to the override of the boundary of its callee, which no type records because the
        // override is over an auto mesh axis, so the module declares the mesh of the override even when it is lowered
        // without signature shardings, both for a static program and for one with a bounded dynamic value. The call
        // also constrains its input replicated over that mesh, as an execution of its callee, whose input type has no
        // sharding, places its input (refer to `CallOperation::boundary_input_sharding`).
        let mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Auto).unwrap()]).unwrap();
        let device_mesh = DeviceMesh::new(mesh.clone(), vec![Device::new(0, 0), Device::new(1, 0)]).unwrap();
        let replicated = Sharding::replicated(mesh.clone(), 1);
        let lower = |array_type: ArrayType| {
            let callee = {
                let mut builder = ProgramBuilder::<Constant, Operation>::new();
                let input = builder.add_input(array_type.clone().into());
                Arc::new(
                    builder
                        .build::<Vec<Constant>, Vec<Constant>>(vec![input], vec![Placeholder], vec![Placeholder])
                        .unwrap(),
                )
            };
            let mut builder = ProgramBuilder::<Constant, Operation>::new();
            let input = builder.add_input(array_type.clone().into());
            let callee_region = builder.intern_callee(&callee, None).unwrap();
            let call =
                CallOperation::new(0).with_boundary(Some(&device_mesh), Vec::new(), vec![Some(replicated.clone())]);
            let output =
                builder.add_instruction(Operation::Call(call), vec![callee_region], vec![input], None).unwrap()[0];
            let program = builder
                .build::<Vec<Constant>, Vec<Constant>>(vec![output], vec![Placeholder], vec![Placeholder])
                .unwrap();
            let types = vec![array_type];
            let lowered = program
                .to_mlir(
                    "main",
                    &LoweringOptions::new()
                        .with_input_types(&types)
                        .with_output_types(&types)
                        .without_boundary_shardings(),
                )
                .unwrap();
            assert_eq!(lowered.mesh(), Some(&mesh));
            lowered.into_stable_hlo()
        };
        assert_eq!(
            lower(test_vector_type(4)),
            indoc! {r#"
                module {
                  sdy.mesh @mesh = <["x"=2]>
                  func.func @main(%arg0: tensor<4xf32>) -> tensor<4xf32> {
                    %0 = sdy.sharding_constraint %arg0 <@mesh, [{}]> : tensor<4xf32>
                    %1 = sdy.sharding_constraint %0 <@mesh, [{}]> : tensor<4xf32>
                    return %1 : tensor<4xf32>
                  }
                }
            "#},
        );
        let length = DimensionVariable::new("length", DimensionBounds::new(1, Some(4)).unwrap());
        assert_eq!(
            lower(ArrayType::new(DataType::F32, Shape::new(vec![Dimension::Dynamic(length)]))),
            indoc! {r#"
                module {
                  sdy.mesh @mesh = <["x"=2]>
                  func.func @main(%arg0: tensor<3xf32>, %arg1: tensor<i32>) -> (tensor<?xf32, #stablehlo.bounds<3>>, tensor<i64>) {
                    %0 = stablehlo.set_dimension_size %arg0, %arg1, dim = 0 : (tensor<3xf32>, tensor<i32>) -> tensor<?xf32, #stablehlo.bounds<3>>
                    %1 = sdy.sharding_constraint %0 <@mesh, [{}]> : tensor<?xf32, #stablehlo.bounds<3>>
                    %2 = sdy.sharding_constraint %1 <@mesh, [{}]> : tensor<?xf32, #stablehlo.bounds<3>>
                    %3 = stablehlo.get_dimension_size %2, dim = 0 : (tensor<?xf32, #stablehlo.bounds<3>>) -> tensor<i32>
                    %4 = stablehlo.convert %3 : (tensor<i32>) -> tensor<i64>
                    return %2, %4 : tensor<?xf32, #stablehlo.bounds<3>>, tensor<i64>
                  }
                }
            "#},
        );
    }

    #[test]
    fn test_program_to_mlir_declares_the_mesh_of_completed_device_reductions() {
        // A device target that completes a pending reduction over a mesh axis of size one constrains its output over
        // the mesh of its type, which neither the signature nor a payload names, so the module declares the mesh
        // because the lowered constraint refers to it.
        let mesh = LogicalMesh::new(vec![MeshAxis::new("x", 1, MeshAxisType::Explicit).unwrap()]).unwrap();
        let unreduced = Sharding::replicated(mesh.clone(), 1).with_unreduced_axes(["x"]).unwrap();
        let input_type = test_vector_type(4).with_sharding(unreduced).unwrap();
        let mut builder = ProgramBuilder::<Constant, Operation>::new();
        let input = builder.add_input(input_type.clone().into());
        let output = builder
            .add_instruction(PlaceOperation::new(Device::new(0, 0), None), Vec::new(), vec![input], None)
            .unwrap()[0];
        let program = builder
            .build::<Vec<Constant>, Vec<Constant>>(vec![output], vec![Placeholder], vec![Placeholder])
            .unwrap();
        let output_types = program
            .output_types()
            .iter()
            .map(|r#type| <&ArrayType>::try_from(r#type).cloned().unwrap())
            .collect::<Vec<_>>();
        let lowered = program
            .to_mlir(
                "main",
                &LoweringOptions::new()
                    .with_input_types(&[input_type])
                    .with_output_types(&output_types)
                    .without_boundary_shardings(),
            )
            .unwrap();
        assert_eq!(lowered.mesh(), Some(&mesh));
        assert_eq!(
            lowered.into_stable_hlo(),
            indoc! {r#"
                module {
                  sdy.mesh @mesh = <["x"=1]>
                  func.func @main(%arg0: tensor<4xf32>) -> tensor<4xf32> {
                    %0 = sdy.sharding_constraint %arg0 <@mesh, [{}], replicated={"x"}> : tensor<4xf32>
                    return %0 : tensor<4xf32>
                  }
                }
            "#},
        );
    }

    #[test]
    fn test_program_to_mlir_emits_the_decompositions_that_lowered_scaled_dots_request() {
        // A scaled dot in the body of a scan requests its decomposition when the length of the scan admits an
        // iteration. When its length is zero, lowering emits nothing of the body (refer to `omits_regions`), so
        // nothing requests the decomposition and the module holds no private function.
        let element_type = ArrayType::new(DataType::F4E2M1FN, Shape::new(vec![2.into(), 16.into()]));
        let scale_type = ArrayType::new(DataType::F8E4M3FN, Shape::new(vec![2.into(), 1.into()]));
        let output_type = ArrayType::new(DataType::F32, Shape::new(vec![2.into(), 2.into()]));
        let carry_types = [output_type, element_type.clone(), element_type, scale_type.clone(), scale_type];
        let body = {
            let mut builder = ProgramBuilder::<Constant, Operation>::new();
            builder.add_input(ArrayType::scalar(DataType::I64).into());
            let carries = carry_types.iter().map(|r#type| builder.add_input(r#type.clone().into())).collect::<Vec<_>>();
            let dimensions = DotDimensionNumbers::new(vec![1], vec![1], Vec::new(), Vec::new());
            let operation = ScaledDotOperation::new(dimensions, DataType::F32, true, true);
            let output = builder.add_instruction(operation, Vec::new(), carries[1..].to_vec(), None).unwrap()[0];
            let outputs = std::iter::once(output).chain(carries[1..].iter().copied()).collect();
            Arc::new(builder.build(outputs, vec![Placeholder; 6], vec![Placeholder; 5]).unwrap())
        };
        let lower = |length: usize| {
            let mut builder = ProgramBuilder::<Constant, Operation>::new();
            let inputs = carry_types.iter().map(|r#type| builder.add_input(r#type.clone().into())).collect();
            let regions = vec![builder.intern_callee(&body, None).unwrap()];
            let scan = ScanOperation::<Type>::new(5, length);
            let outputs = builder.add_instruction(scan, regions, inputs, None).unwrap().to_vec();
            let program = builder
                .build::<Vec<Constant>, Vec<Constant>>(outputs, vec![Placeholder; 5], vec![Placeholder; 5])
                .unwrap();
            program.to_mlir("main", &LoweringOptions::new()).unwrap().into_stable_hlo()
        };
        assert_eq!(
            lower(0),
            indoc! {"
                module {
                  func.func @main(%arg0: tensor<2x2xf32>, %arg1: tensor<2x16xf4E2M1FN>, \
                      %arg2: tensor<2x16xf4E2M1FN>, %arg3: tensor<2x1xf8E4M3FN>, %arg4: tensor<2x1xf8E4M3FN>) -> \
                      (tensor<2x2xf32>, tensor<2x16xf4E2M1FN>, tensor<2x16xf4E2M1FN>, tensor<2x1xf8E4M3FN>, \
                      tensor<2x1xf8E4M3FN>) {
                    return %arg0, %arg1, %arg2, %arg3, %arg4 : tensor<2x2xf32>, tensor<2x16xf4E2M1FN>, \
                        tensor<2x16xf4E2M1FN>, tensor<2x1xf8E4M3FN>, tensor<2x1xf8E4M3FN>
                  }
                }
            "},
        );

        // The module of a scan of length one holds the whole decomposition, so only its private functions are pinned.
        let private_functions = lower(1)
            .lines()
            .filter_map(|line| line.trim_start().strip_prefix("func.func private @"))
            .map(|line| line.split('(').next().unwrap().to_string())
            .collect::<Vec<_>>();
        assert_eq!(private_functions, vec!["xla.scaled_dot".to_string()]);
    }

    #[test]
    fn test_program_to_mlir_shares_one_body_between_platforms_with_one_lowering() {
        // The program lowers to the same module on both platforms, so the entry function holds its body directly. A
        // module for several platforms still takes the platform index as its last input, whatever its bodies are.
        let traced: TracedProgram<ArrayType, ArrayType> =
            trace(|x: ArrayTracer| x.sin().unwrap(), test_vector_type(4)).unwrap();
        let options = LoweringOptions::new().with_target_platforms(["cpu", "cuda"]);
        let lowered = traced.to_mlir("main", &options).unwrap();
        assert_eq!(lowered.platforms(), ["cpu".to_string(), "cuda".to_string()]);
        assert_eq!(lowered.boundary_mapping().platform_index_input_index(), Some(1));
        assert_eq!(lowered.boundary_mapping().executable_input_count(), 2);
        assert_eq!(
            lowered.into_stable_hlo(),
            indoc! {"
                module {
                  func.func @main(%arg0: tensor<4xf32>, %arg1: tensor<i32>) -> tensor<4xf32> {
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

        // A module for one platform takes no platform index.
        let lowered = traced.to_mlir("main", &options.with_target_platforms(["cuda"])).unwrap();
        assert_eq!(lowered.platforms(), ["cuda".to_string()]);
        assert_eq!(lowered.boundary_mapping().platform_index_input_index(), None);
    }

    #[test]
    fn test_program_to_mlir_dispatches_between_platforms_with_different_lowerings() {
        // A floating-point maximum lowers to the native operation on CUDA and to arithmetic elsewhere, so the first and
        // the last platform share one body and CUDA has a body of its own. The entry function calls the body of the
        // platform that its last input selects, and each body is a private function over the same boundary.
        let traced: TracedProgram<(ArrayType, ArrayType), ArrayType> = trace(
            |(x, y): (ArrayTracer, ArrayTracer)| x.maximum(&y).unwrap(),
            (test_vector_type(4), test_vector_type(4)),
        )
        .unwrap();
        let options = LoweringOptions::new().with_target_platforms(["cpu", "cuda", "rocm"]);
        let lowered = traced.to_mlir("main", &options).unwrap();
        assert_eq!(lowered.platforms(), ["cpu".to_string(), "cuda".to_string(), "rocm".to_string()]);
        assert_eq!(lowered.boundary_mapping().platform_index_input_index(), Some(2));
        let module = lowered.into_stable_hlo();
        assert_eq!(
            module,
            indoc! {r#"
                module {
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
                  func.func private @main.cuda(%arg0: tensor<4xf32>, %arg1: tensor<4xf32>) -> tensor<4xf32> {
                    %0 = stablehlo.maximum %arg0, %arg1 : tensor<4xf32>
                    %1 = stablehlo.compare NE, %arg0, %arg0, FLOAT : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xi1>
                    %2 = stablehlo.compare NE, %arg1, %arg1, FLOAT : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xi1>
                    %3 = stablehlo.select %2, %arg1, %0 : tensor<4xi1>, tensor<4xf32>
                    %4 = stablehlo.select %1, %arg0, %3 : tensor<4xi1>, tensor<4xf32>
                    return %4 : tensor<4xf32>
                  }
                  func.func @main(%arg0: tensor<4xf32>, %arg1: tensor<4xf32>, %arg2: tensor<i32>) -> tensor<4xf32> {
                    %0 = "stablehlo.case"(%arg2) ({
                      %1 = func.call @main.cpu(%arg0, %arg1) : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>
                      stablehlo.return %1 : tensor<4xf32>
                    }, {
                      %1 = func.call @main.cuda(%arg0, %arg1) : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>
                      stablehlo.return %1 : tensor<4xf32>
                    }, {
                      %1 = func.call @main.cpu(%arg0, %arg1) : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>
                      stablehlo.return %1 : tensor<4xf32>
                    }) : (tensor<i32>) -> tensor<4xf32>
                    return %0 : tensor<4xf32>
                  }
                }
            "#},
        );

        // Every body computes the same maximum on CPU, whichever platform index the execution passes.
        let client = cpu_client(1);
        let executable = client
            .compile(&PjrtProgram::Mlir { bytecode: module.into_bytes() }, &test_compilation_options(client, None))
            .unwrap();
        let device = executable.addressable_devices().unwrap().remove(0);
        for platform_index in 0..3_i32 {
            let buffer = |bytes: Vec<u8>, r#type: BufferType, dimensions: &[u64]| {
                let buffer = client.buffer(bytes.as_slice(), r#type, dimensions, None, device.clone(), None).unwrap();
                ExecutionInput { buffer: Arc::new(buffer), donatable: false }
            };
            let inputs = [
                buffer(values_to_bytes::<f32>(&[1.0, 5.0, -3.0, 0.0]), BufferType::F32, &[4]),
                buffer(values_to_bytes::<f32>(&[2.0, 4.0, -4.0, 0.5]), BufferType::F32, &[4]),
                buffer(values_to_bytes::<i32>(&[platform_index]), BufferType::I32, &[]),
            ];
            let execution = executable
                .execute(
                    vec![ExecutionDeviceInputs { inputs: &inputs, ..Default::default() }],
                    Vec::new(),
                    0,
                    None,
                    Some(file!()),
                    None,
                    None,
                    &[],
                )
                .unwrap();
            let output = execution.block_until_ready().unwrap().remove(0).outputs.remove(0);
            let output = output.copy_to_host(None).unwrap().r#await().unwrap();
            assert_eq!(values_from_bytes::<f32>(output.as_slice()), vec![2.0, 5.0, -3.0, 0.5], "{platform_index}");
        }
    }

    #[test]
    fn test_program_to_mlir_lowers_the_private_functions_of_each_platform() {
        // The repeated callee lowers differently on the two platforms, so each body calls a shared function of its
        // own platform, and the functions of the two platforms have different symbols.
        let vector_type = test_vector_type(4);
        let callee = {
            let mut builder = ProgramBuilder::<Constant, Operation>::new();
            let left = builder.add_input(vector_type.clone().into());
            let right = builder.add_input(vector_type.clone().into());
            let output = builder.add_instruction(MaxOperation::new(), Vec::new(), vec![left, right], None).unwrap()[0];
            Arc::new(builder.build(vec![output], vec![Placeholder; 2], vec![Placeholder]).unwrap())
        };
        let mut builder = ProgramBuilder::<Constant, Operation>::new();
        let left = builder.add_input(vector_type.clone().into());
        let right = builder.add_input(vector_type.into());
        let first = add_call(&mut builder, &callee, vec![left, right]);
        let second = add_call(&mut builder, &callee, vec![first, right]);
        let program = builder
            .build::<Vec<Constant>, Vec<Constant>>(vec![second], vec![Placeholder; 2], vec![Placeholder])
            .unwrap();
        let options = LoweringOptions::new().with_target_platforms(["cuda", "cpu"]);
        assert_eq!(
            program.to_rendered_mlir("main", &options).unwrap(),
            indoc! {r#"
                module {
                  func.func private @callee_0(%arg0: tensor<4xf32>, %arg1: tensor<4xf32>) -> tensor<4xf32> {
                    %0 = stablehlo.maximum %arg0, %arg1 : tensor<4xf32>
                    %1 = stablehlo.compare NE, %arg0, %arg0, FLOAT : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xi1>
                    %2 = stablehlo.compare NE, %arg1, %arg1, FLOAT : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xi1>
                    %3 = stablehlo.select %2, %arg1, %0 : tensor<4xi1>, tensor<4xf32>
                    %4 = stablehlo.select %1, %arg0, %3 : tensor<4xi1>, tensor<4xf32>
                    return %4 : tensor<4xf32>
                  }
                  func.func private @main.cuda(%arg0: tensor<4xf32>, %arg1: tensor<4xf32>) -> tensor<4xf32> {
                    %0 = call @callee_0(%arg0, %arg1) : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>
                    %1 = call @callee_0(%0, %arg1) : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>
                    return %1 : tensor<4xf32>
                  }
                  func.func private @callee_0_1(%arg0: tensor<4xf32>, %arg1: tensor<4xf32>) -> tensor<4xf32> {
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
                  func.func private @main.cpu(%arg0: tensor<4xf32>, %arg1: tensor<4xf32>) -> tensor<4xf32> {
                    %0 = call @callee_0_1(%arg0, %arg1) : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>
                    %1 = call @callee_0_1(%0, %arg1) : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>
                    return %1 : tensor<4xf32>
                  }
                  func.func @main(%arg0: tensor<4xf32>, %arg1: tensor<4xf32>, %arg2: tensor<i32>) -> tensor<4xf32> {
                    %0 = "stablehlo.case"(%arg2) ({
                      %1 = func.call @main.cuda(%arg0, %arg1) : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>
                      stablehlo.return %1 : tensor<4xf32>
                    }, {
                      %1 = func.call @main.cpu(%arg0, %arg1) : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>
                      stablehlo.return %1 : tensor<4xf32>
                    }) : (tensor<i32>) -> tensor<4xf32>
                    return %0 : tensor<4xf32>
                  }
                }
            "#},
        );
    }

    #[test]
    fn test_program_to_mlir_gives_the_module_the_inputs_of_every_platform() {
        // A backend implementation replaces the call on CUDA, so only the body that is lowered for the CPU reads the
        // session constant. The module receives the constant as a hidden input for both platforms, and the body of the
        // platform that does not read it ignores it.
        let client = cpu_client(1);
        let session = Session::builder().client(client).build().unwrap();
        let constant = RetainedArray::new(&f32_scalar(&session, &domain_mesh(client, "x", 1), 2.0));
        let program = named_square_program_with_session_constant(&constant);
        let options = LoweringOptions::new()
            .without_pruning()
            .without_boundary_shardings()
            .with_target_platforms(["cuda", "cpu"])
            .with_lowering_rules(test_lowering_rules());
        assert_eq!(
            program.to_rendered_mlir("main", &options).unwrap(),
            indoc! {r#"
                module {
                  func.func private @main.cuda(%arg0: tensor<f32>, %arg1: tensor<f32>) -> tensor<f32> {
                    %0 = stablehlo.multiply %arg1, %arg1 : tensor<f32>
                    return %0 : tensor<f32>
                  }
                  func.func private @main.cpu(%arg0: tensor<f32>, %arg1: tensor<f32>) -> tensor<f32> {
                    %0 = stablehlo.add %arg1, %arg0 : tensor<f32>
                    return %0 : tensor<f32>
                  }
                  func.func @main(%arg0: tensor<f32>, %arg1: tensor<f32>, %arg2: tensor<i32>) -> tensor<f32> {
                    %0 = "stablehlo.case"(%arg2) ({
                      %1 = func.call @main.cuda(%arg0, %arg1) : (tensor<f32>, tensor<f32>) -> tensor<f32>
                      stablehlo.return %1 : tensor<f32>
                    }, {
                      %1 = func.call @main.cpu(%arg0, %arg1) : (tensor<f32>, tensor<f32>) -> tensor<f32>
                      stablehlo.return %1 : tensor<f32>
                    }) : (tensor<i32>) -> tensor<f32>
                    return %0 : tensor<f32>
                  }
                }
            "#},
        );
    }

    #[test]
    fn test_program_to_rendered_mlir() {
        let mesh = LogicalMesh::new(vec![MeshAxis::new("x", 4, MeshAxisType::Explicit).unwrap()]).unwrap();
        let sharding = test_sharding(&mesh, vec![ShardingDimension::sharded(["x"])], vec![]);
        let traced: TracedProgram<ArrayType, ArrayType> =
            trace(move |x: ArrayTracer| x.sin().unwrap().reshard(&sharding).unwrap(), test_vector_type(8)).unwrap();
        assert_eq!(
            traced.to_rendered_mlir("main", &LoweringOptions::new()).unwrap(),
            indoc! {"
                module {
                  sdy.mesh @mesh = <[\"x\"=4]>
                  func.func @main(%arg0: tensor<8xf32>) -> \
                        (tensor<8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{\"x\"}]>}) {
                    %0 = stablehlo.sine %arg0 : tensor<8xf32>
                    %cst = stablehlo.constant dense<1.17549435E-38> : tensor<f32>
                    %1 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f32>) -> tensor<8xf32>
                    %2 = stablehlo.abs %arg0 : tensor<8xf32>
                    %3 = stablehlo.compare LT, %2, %1, FLOAT : (tensor<8xf32>, tensor<8xf32>) -> tensor<8xi1>
                    %4 = stablehlo.select %3, %arg0, %0 : tensor<8xi1>, tensor<8xf32>
                    %5 = sdy.sharding_constraint %4 <@mesh, [{\"x\"}]> : tensor<8xf32>
                    return %5 : tensor<8xf32>
                  }
                }
            "},
        );
    }

    #[test]
    fn test_program_to_rendered_mlir_normalizes_function_names() {
        let program = trace(|input: ArrayTracer| input, ArrayType::scalar(DataType::F32)).unwrap();
        let options = LoweringOptions::new();
        let expected = program.to_rendered_mlir("main", &options).unwrap();
        for function_name in [" main ", " @main "] {
            assert_eq!(program.to_rendered_mlir(function_name, &options).unwrap(), expected);
        }
    }

    #[test]
    fn test_program_to_rendered_mlir_rejects_invalid_function_names() {
        let program = trace(|input: ArrayTracer| input, ArrayType::scalar(DataType::F32)).unwrap();
        let options = LoweringOptions::new();
        for (function_name, normalized_name) in [(" @ ", ""), ("main function", "main function")] {
            assert_eq!(
                program.to_rendered_mlir(function_name, &options),
                Err(Error::Lowering(LoweringError::InvalidFunctionName { function_name: normalized_name.to_string() })),
            );
        }
    }

    #[test]
    fn test_program_to_rendered_mlir_rejects_boundaries_that_are_not_arrays() {
        // The export reads array types at the boundary of the program, so a program whose input is a dimension is
        // rejected before anything is lowered.
        let dimension_type = Type::Dimension(DimensionValue::constant(3).unwrap().r#type().into_owned());
        let (_, program) =
            DomainTracingContext::<Session>::trace(|inputs: Vec<Tracer>| Ok(inputs), vec![dimension_type]).unwrap();
        assert_eq!(
            program.to_rendered_mlir("main", &LoweringOptions::new()),
            Err(Error::from(ProgramError::from(TypeError::invalid("expected array type but got dimension type")))),
        );
    }

    #[test]
    fn test_program_to_rendered_mlir_rejects_imports_over_other_topologies() {
        // A plain trace keeps the type of an array that it imports, so a signature over a mesh of another topology
        // cannot hold an array over two devices, and the error names the cause and the way forward.
        let client = cpu_client(2);
        let session = Session::builder().client(client).build().unwrap();
        let mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Auto).unwrap()]).unwrap();
        let sharding = Sharding::replicated(mesh, 1);
        let array_type = test_vector_type(4);
        let array = Array::from_host_buffer(
            &session,
            array_type.clone().with_sharding(sharding.clone()).unwrap(),
            None,
            Some(sharding),
            values_to_bytes(&[0f32, 1., 2., 3.]),
        )
        .unwrap();
        let traced = trace_with_context::<_, ArrayType, ArrayTracer>(
            |context, _| {
                let imported =
                    ImportingContext::<Session, ThroughSession>::import(context, Value::Array(array.clone()))?;
                Ok(ValueProjection::<ArrayType>::into_projected(imported)?)
            },
            array_type,
        )
        .unwrap();
        let signature = Sharding::replicated(LogicalMesh::single_device(), 1);
        let signatures = vec![signature.clone()];
        assert_eq!(
            traced.to_rendered_mlir(
                "main",
                &LoweringOptions::new()
                    .with_input_shardings(signatures.clone())
                    .with_output_shardings(signatures.clone())
            ),
            Err(Error::from(ProgramError::InvalidArgument {
                message: "the traced program imports an array of type \
                          `f32[4][sharding={mesh<['x'=2:auto]>, [{}]}]`, whose mesh does not have the topology of the \
                          mesh `['device'=1:auto]` of the signature of the module, because a plain `trace` keeps the \
                          type of an array that it imports; stage or compile the function for a device mesh over \
                          `['device'=1:auto]` through a `Session` instead (e.g., with `stage` or `compile`), which \
                          receives the array on that mesh"
                    .to_string(),
            })),
        );
    }

    #[test]
    fn test_program_to_rendered_mlir_rejects_wrong_open_output_flag_count() {
        let traced = trace(|input: ArrayTracer| (input.clone(), input), test_vector_type(4)).unwrap();
        for (flags, reason) in [
            (vec![true], "expected 2 open output flags or an empty list, but got 1"),
            (vec![true, false, true], "expected 2 open output flags or an empty list, but got 3"),
        ] {
            assert_eq!(
                traced.to_rendered_mlir("main", &LoweringOptions::new().with_open_outputs(flags)),
                Err(Error::Compilation(CompilationError::InvalidOptions { reason: reason.to_string() })),
            );
        }
    }

    #[test]
    fn test_program_to_rendered_mlir_lowers_manual_computations() {
        let global_input_type = test_vector_type(8);
        let mesh = test_manual_mesh("x", 4);
        let module = shard_map_module::<_, ArrayType, ArrayType>(
            |_, x| Ok(x.clone() + x),
            global_input_type,
            mesh.clone(),
            Sharding::new(mesh.clone(), vec![ShardingDimension::sharded(["x"])]).unwrap(),
            Sharding::new(mesh, vec![ShardingDimension::sharded(["x"])]).unwrap(),
            ShardMapOptions::new(),
        )
        .unwrap();

        assert_eq!(
            module,
            indoc! {r#"
                module {
                  sdy.mesh @mesh = <["x"=4]>
                  func.func @main(%arg0: tensor<8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>}) -> (tensor<8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>}) {
                    %0 = sdy.manual_computation(%arg0) in_shardings=[<@mesh, [{"x"}]>] out_shardings=[<@mesh, [{"x"}]>] manual_axes={"x"} (%arg1: tensor<2xf32>) {
                      %1 = stablehlo.add %arg1, %arg1 : tensor<2xf32>
                      sdy.return %1 : tensor<2xf32>
                    } : (tensor<8xf32>) -> tensor<8xf32>
                    return %0 : tensor<8xf32>
                  }
                }
            "#},
        );
    }

    #[test]
    fn test_program_to_rendered_mlir_lowers_rank_zero_inputs() {
        let scalar = ArrayType::scalar(DataType::F64);
        let program: TracedProgram<(ArrayType, ArrayType), ArrayType> =
            trace(scalar_bilinear_sin, (scalar.clone(), scalar)).unwrap();
        let stablehlo = program.to_rendered_mlir("main", &LoweringOptions::new()).unwrap();
        assert_eq!(
            stablehlo,
            indoc! {r#"
                module {
                  func.func @main(%arg0: tensor<f64>, %arg1: tensor<f64>) -> tensor<f64> {
                    %0 = stablehlo.multiply %arg0, %arg1 : tensor<f64>
                    %1 = stablehlo.sine %arg0 : tensor<f64>
                    %cst = stablehlo.constant dense<2.2250738585072014E-308> : tensor<f64>
                    %2 = stablehlo.abs %arg0 : tensor<f64>
                    %3 = stablehlo.compare LT, %2, %cst, FLOAT : (tensor<f64>, tensor<f64>) -> tensor<i1>
                    %4 = stablehlo.select %3, %arg0, %1 : tensor<i1>, tensor<f64>
                    %5 = stablehlo.add %0, %4 : tensor<f64>
                    return %5 : tensor<f64>
                  }
                }
            "#},
        );
    }

    #[test]
    fn test_program_to_rendered_mlir_lowers_gradients_of_one_input() {
        let program: TracedProgram<ArrayType, ArrayType> = trace(
            |x: ArrayTracer| {
                differentiate_in_parent_at(x)
                    .gradient(|x| Ok(x.clone() * x.clone() * x.clone() * x.clone() + x.sin()?))
                    .unwrap()
            },
            ArrayType::scalar(DataType::F64),
        )
        .unwrap();
        let stablehlo = program.to_rendered_mlir("main", &LoweringOptions::new()).unwrap();

        // The gradient computes one cosine for the derivative of `sin(x)`, expands the `x^4` chain rule into
        // multiplications, accumulates the cotangent contributions with additions, and contains no sine.
        assert_eq!(
            stablehlo,
            indoc! {r#"
                module {
                  func.func @main(%arg0: tensor<f64>) -> tensor<f64> {
                    %0 = stablehlo.multiply %arg0, %arg0 : tensor<f64>
                    %1 = stablehlo.multiply %0, %arg0 : tensor<f64>
                    %2 = stablehlo.cosine %arg0 : tensor<f64>
                    %cst = stablehlo.constant dense<1.000000e+00> : tensor<f64>
                    %3 = stablehlo.multiply %2, %cst : tensor<f64>
                    %4 = stablehlo.multiply %1, %cst : tensor<f64>
                    %5 = stablehlo.add %3, %4 : tensor<f64>
                    %6 = stablehlo.multiply %arg0, %cst : tensor<f64>
                    %7 = stablehlo.multiply %0, %6 : tensor<f64>
                    %8 = stablehlo.add %5, %7 : tensor<f64>
                    %9 = stablehlo.multiply %arg0, %6 : tensor<f64>
                    %10 = stablehlo.multiply %arg0, %9 : tensor<f64>
                    %11 = stablehlo.add %8, %10 : tensor<f64>
                    %12 = stablehlo.multiply %arg0, %9 : tensor<f64>
                    %13 = stablehlo.add %11, %12 : tensor<f64>
                    return %13 : tensor<f64>
                  }
                }
            "#},
        );
    }

    #[test]
    fn test_program_to_rendered_mlir_lowers_standalone_pullbacks() {
        // Linearize at concrete values and lower the standalone transposed program. Its public inputs are the
        // output cotangent followed by the residuals saved at that point (i.e., the factors cos(x), x, and y).
        let client = cpu_client(1);
        let session = Session::builder().client(client).build().unwrap();
        let mesh = domain_mesh(client, "x", 1);
        let scalar = |value: f64| replicated_array(&session, &mesh, DataType::F64, &[], &value.to_ne_bytes());
        let (_, pullback) = differentiate_in_parent_at((scalar(2.0), scalar(3.0)))
            .vjp(|inputs| Ok(scalar_bilinear_sin(inputs)))
            .unwrap();
        let pullback = pullback.inner().transposed_program(&[]).unwrap().into_program();
        let stablehlo =
            pullback.to_rendered_mlir("main", &LoweringOptions::new().without_boundary_shardings()).unwrap();
        assert_eq!(
            stablehlo,
            indoc! {r#"
                module {
                  func.func @main(%arg0: tensor<f64>, %arg1: tensor<f64>, %arg2: tensor<f64>, %arg3: tensor<f64>) -> (tensor<f64>, tensor<f64>) {
                    %0 = stablehlo.multiply %arg3, %arg0 : tensor<f64>
                    %1 = stablehlo.multiply %arg2, %arg0 : tensor<f64>
                    %2 = stablehlo.multiply %arg1, %arg0 : tensor<f64>
                    %3 = stablehlo.add %0, %2 : tensor<f64>
                    return %3, %1 : tensor<f64>, tensor<f64>
                  }
                }
            "#},
        );
    }

    #[test]
    fn test_program_to_rendered_mlir_lowers_gradients_of_several_inputs() {
        let scalar = ArrayType::scalar(DataType::F64);
        let program: TracedProgram<(ArrayType, ArrayType), (ArrayType, ArrayType)> = trace(
            |inputs: (ArrayTracer, ArrayTracer)| {
                differentiate_in_parent_at(inputs).gradient(|inputs| Ok(scalar_bilinear_sin(inputs))).unwrap()
            },
            (scalar.clone(), scalar),
        )
        .unwrap();
        let stablehlo = program.to_rendered_mlir("main", &LoweringOptions::new()).unwrap();

        // `cos(x)` is computed symbolically from `%arg0` rather than baked in as a constant, both inputs are
        // referenced, and the gradient contains no sine, because the derivative of sine is cosine.
        assert_eq!(
            stablehlo,
            indoc! {r#"
                module {
                  func.func @main(%arg0: tensor<f64>, %arg1: tensor<f64>) -> (tensor<f64>, tensor<f64>) {
                    %0 = stablehlo.cosine %arg0 : tensor<f64>
                    %cst = stablehlo.constant dense<1.000000e+00> : tensor<f64>
                    %1 = stablehlo.multiply %0, %cst : tensor<f64>
                    %2 = stablehlo.multiply %arg0, %cst : tensor<f64>
                    %3 = stablehlo.multiply %arg1, %cst : tensor<f64>
                    %4 = stablehlo.add %1, %3 : tensor<f64>
                    return %4, %2 : tensor<f64>, tensor<f64>
                  }
                }
            "#},
        );
    }

    #[test]
    fn test_program_to_rendered_mlir_renders_provenance_locations() {
        let global_input_type = test_vector_type(8);
        let mesh = test_manual_mesh("x", 4);
        let module = shard_map_module::<_, ArrayType, ArrayType>(
            |_, x| {
                let context = x.value().context().clone();

                // One instruction staged under nested scopes, one under a fused origin, and one with unknown
                // provenance, covering every provenance shape in one lowered module.
                let scoped = context.invoke_with_provenance_scope(ProvenanceScope::new("outer"), || {
                    context.invoke_with_provenance_scope(ProvenanceScope::new("inner"), || x.clone() + x.clone())
                });
                let fused = Provenance::fused([
                    Provenance::scope(ProvenanceScope::new("a"), Provenance::unknown()),
                    Provenance::scope(ProvenanceScope::new("b"), Provenance::unknown()),
                ]);
                let product = context.invoke_with_provenance_origin(fused, || scoped.clone() * scoped);
                Ok(product + x)
            },
            global_input_type,
            mesh.clone(),
            Sharding::new(mesh.clone(), vec![ShardingDimension::sharded(["x"])]).unwrap(),
            Sharding::new(mesh, vec![ShardingDimension::sharded(["x"])]).unwrap(),
            ShardMapOptions::new(),
        )
        .unwrap();

        // The scoped addition carries the nested chain of name locations, the fused multiplication carries a fused
        // location without metadata, the addition with unknown provenance keeps the unknown base location, and the
        // module and function scaffolding keeps the base location. Locations render because modules that carry
        // provenance serialize with debug information enabled, in the parsable form that is not pretty printed.
        assert_eq!(
            module,
            indoc! {r#"
                #loc = loc(unknown)
                module {
                  sdy.mesh @mesh = <["x"=4]> loc(#loc)
                  func.func @main(%arg0: tensor<8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>} loc(unknown)) -> (tensor<8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>}) {
                    %0 = sdy.manual_computation(%arg0) in_shardings=[<@mesh, [{"x"}]>] out_shardings=[<@mesh, [{"x"}]>] manual_axes={"x"} (%arg1: tensor<2xf32> loc(unknown)) {
                      %1 = stablehlo.add %arg1, %arg1 : tensor<2xf32> loc(#loc4)
                      %2 = stablehlo.multiply %1, %1 : tensor<2xf32> loc(#loc5)
                      %3 = stablehlo.add %2, %arg1 : tensor<2xf32> loc(#loc)
                      sdy.return %3 : tensor<2xf32> loc(#loc)
                    } : (tensor<8xf32>) -> tensor<8xf32> loc(#loc)
                    return %0 : tensor<8xf32> loc(#loc)
                  } loc(#loc)
                } loc(#loc)
                #loc1 = loc("inner")
                #loc2 = loc("a")
                #loc3 = loc("b")
                #loc4 = loc("outer"(#loc1))
                #loc5 = loc(fused[#loc2, #loc3])
            "#},
        );
    }

    #[test]
    fn test_session_lower_program_preserves_provenance_locations() {
        let client = cpu_client(1);
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap().with_device_mesh(mesh.clone());
        let input_type = replicated_scalar_type(&mesh, DataType::F64);

        // Builds `-(x * x)` with the multiplication carrying the provided provenance.
        fn build_program(input_type: &ArrayType, provenance: Provenance) -> FlatProgram<Session> {
            let mut builder = ProgramBuilder::<Constant, Operation>::new();
            let input = builder.add_input(input_type.clone().into());
            let product = builder
                .add_instruction(MulOperation::new(), Vec::new(), vec![input, input], Some(provenance))
                .unwrap()[0];
            let negated = builder.add_instruction(NegOperation::new(), Vec::new(), vec![product], None).unwrap()[0];
            builder.build(vec![negated], vec![Placeholder], vec![Placeholder]).unwrap()
        }

        let coordinate_basis = Provenance::scope(
            ProvenanceScope::new("ryft"),
            Provenance::scope(
                ProvenanceScope::new("differentiation"),
                Provenance::scope(ProvenanceScope::new("coordinate_basis"), Provenance::unknown()),
            ),
        );
        let scoped = build_program(&input_type, coordinate_basis);
        let options = CompilationOptions::new(mesh.clone());
        let lowered = session.lower_program(&scoped, 0, &options).unwrap();

        // The nested framework scopes survive lowering as a chain of nested name locations that is visible in the
        // serialized module and therefore in dumped MLIR and HLO metadata, while the negation with unknown provenance
        // and the module scaffolding keep the base location.
        assert_eq!(
            lowered.stable_hlo(),
            indoc! {r#"
                #loc = loc(unknown)
                module {
                  sdy.mesh @mesh = <["x"=1]> loc(#loc)
                  func.func @main(%arg0: tensor<f64> {sdy.sharding = #sdy.sharding<@mesh, []>} loc(unknown)) -> (tensor<f64> {sdy.sharding = #sdy.sharding<@mesh, []>}) {
                    %0 = stablehlo.multiply %arg0, %arg0 : tensor<f64> loc(#loc3)
                    %1 = stablehlo.negate %0 : tensor<f64> loc(#loc)
                    return %1 : tensor<f64> loc(#loc)
                  } loc(#loc)
                } loc(#loc)
                #loc1 = loc("coordinate_basis")
                #loc2 = loc("differentiation"(#loc1))
                #loc3 = loc("ryft"(#loc2))
            "#},
        );

        // Provenance does not affect numeric results.
        let compiled = session.compile_program(&lowered).unwrap();
        let value =
            Array::from_host_buffer(&session, input_type.clone(), mesh.clone(), None, 3.0f64.to_ne_bytes().as_slice())
                .unwrap();
        let outputs = session.execute_using_arrays(&compiled, vec![value]).unwrap();
        assert_eq!(read_first_shard::<f64>(client, &outputs[0]), vec![-9.0]);

        // Two semantically equal programs with different scope names serialize differently and therefore key
        // differently, so neither can receive the other's labeled executable, while a program without provenance keeps
        // the serialization without locations, and hence the cache key that it had before provenance existed.
        let relabeled =
            build_program(&input_type, Provenance::scope(ProvenanceScope::new("other_label"), Provenance::unknown()));
        let relabeled = session.lower_program(&relabeled, 0, &options).unwrap();
        assert_ne!(session.compilation_key(&lowered).unwrap(), session.compilation_key(&relabeled).unwrap());
        let unlabeled = build_program(&input_type, Provenance::unknown());
        let unlabeled = session.lower_program(&unlabeled, 0, &options).unwrap();
        assert_eq!(
            unlabeled.stable_hlo(),
            indoc! {r#"
                module {
                  sdy.mesh @mesh = <["x"=1]>
                  func.func @main(%arg0: tensor<f64> {sdy.sharding = #sdy.sharding<@mesh, []>}) -> (tensor<f64> {sdy.sharding = #sdy.sharding<@mesh, []>}) {
                    %0 = stablehlo.multiply %arg0, %arg0 : tensor<f64>
                    %1 = stablehlo.negate %0 : tensor<f64>
                    return %1 : tensor<f64>
                  }
                }
            "#},
        );
    }

    #[test]
    fn test_program_to_rendered_mlir_constrains_constants_inside_manual_computations() {
        let global_input_type = test_matrix_type(4, 4);
        let mesh = test_manual_mesh("x", 2);
        let module = shard_map_module::<_, ArrayType, ArrayType>(
            |_, x| {
                let product = x.transpose(vec![1, 0])?.dot(&x, &DotDimensionNumbers::matmul())?;
                let waveform = (-product).cos()?.sin()?;
                Ok((waveform.clone() * waveform.one_like()?) + waveform.zero_like()?)
            },
            global_input_type,
            mesh.clone(),
            Sharding::new(mesh.clone(), vec![ShardingDimension::sharded(["x"]), ShardingDimension::replicated()])
                .unwrap(),
            Sharding::new(mesh, vec![ShardingDimension::sharded(["x"]), ShardingDimension::replicated()]).unwrap(),
            ShardMapOptions::new(),
        )
        .unwrap();

        // A constant inside a manual computation lowers to a broadcast scalar constrained replicated over the mesh.
        assert_eq!(
            module,
            indoc! {r#"
                module {
                  sdy.mesh @mesh = <["x"=2]>
                  func.func @main(%arg0: tensor<4x4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}]>}) -> (tensor<8x4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}]>}) {
                    %0 = sdy.manual_computation(%arg0) in_shardings=[<@mesh, [{"x"}, {}]>] out_shardings=[<@mesh, [{"x"}, {}]>] manual_axes={"x"} (%arg1: tensor<2x4xf32>) {
                      %1 = stablehlo.transpose %arg1, dims = [1, 0] : (tensor<2x4xf32>) -> tensor<4x2xf32>
                      %2 = stablehlo.dot_general %1, %arg1, contracting_dims = [1] x [0], precision = [DEFAULT, DEFAULT] : (tensor<4x2xf32>, tensor<2x4xf32>) -> tensor<4x4xf32>
                      %3 = stablehlo.negate %2 : tensor<4x4xf32>
                      %4 = stablehlo.cosine %3 : tensor<4x4xf32>
                      %5 = stablehlo.sine %4 : tensor<4x4xf32>
                      %cst = stablehlo.constant dense<1.17549435E-38> : tensor<f32>
                      %6 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f32>) -> tensor<4x4xf32>
                      %7 = stablehlo.abs %4 : tensor<4x4xf32>
                      %8 = stablehlo.compare LT, %7, %6, FLOAT : (tensor<4x4xf32>, tensor<4x4xf32>) -> tensor<4x4xi1>
                      %9 = stablehlo.select %8, %4, %5 : tensor<4x4xi1>, tensor<4x4xf32>
                      %cst_0 = stablehlo.constant dense<1.000000e+00> : tensor<f32>
                      %10 = stablehlo.broadcast_in_dim %cst_0, dims = [] : (tensor<f32>) -> tensor<4x4xf32>
                      %11 = sdy.sharding_constraint %10 <@mesh, [{}, {}]> : tensor<4x4xf32>
                      %12 = stablehlo.multiply %9, %11 : tensor<4x4xf32>
                      %cst_1 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
                      %13 = stablehlo.broadcast_in_dim %cst_1, dims = [] : (tensor<f32>) -> tensor<4x4xf32>
                      %14 = sdy.sharding_constraint %13 <@mesh, [{}, {}]> : tensor<4x4xf32>
                      %15 = stablehlo.add %12, %14 : tensor<4x4xf32>
                      sdy.return %15 : tensor<4x4xf32>
                    } : (tensor<4x4xf32>) -> tensor<8x4xf32>
                    return %0 : tensor<8x4xf32>
                  }
                }
            "#},
        );
    }

    #[test]
    fn test_program_to_rendered_mlir_preserves_boundary_layouts() {
        let array_type = ArrayType::new_static(DataType::F32, [2, 3])
            .with_layout(Layout::Tiled(TiledLayout::new(vec![0, 1], vec![])));
        let zero_type = ArrayType::new_static(DataType::Zero, [2, 3]);
        let mut builder = ProgramBuilder::<Constant, Operation>::new();
        let input = builder.add_input(array_type.clone().into());
        let zero = builder.add_input(zero_type.clone().into());
        let program = builder
            .build::<Vec<Constant>, Vec<Constant>>(vec![zero, input], vec![Placeholder; 2], vec![Placeholder; 2])
            .unwrap();
        assert_eq!(
            program.to_rendered_mlir("main", &LoweringOptions::new()).unwrap(),
            indoc! {"
                module {
                  func.func @main(%arg0: tensor<2x3xf32> {mhlo.layout_mode = \"{0,1}\"}) \
                      -> (tensor<2x3xf32> {mhlo.layout_mode = \"{0,1}\"}) {
                    %c = stablehlo.constant dense<false> : tensor<i1>
                    %0 = stablehlo.broadcast_in_dim %c, dims = [] : (tensor<i1>) -> tensor<2x3xi1>
                    return %arg0 : tensor<2x3xf32>
                  }
                }
            "},
        );
    }

    #[test]
    fn test_program_to_rendered_mlir_maps_automatic_layouts_to_data_slots() {
        let capture_type = test_vector_type(4);
        let mut builder = ProgramBuilder::<Constant, Operation>::new();
        let zero = builder.add_input(ArrayType::new_static(DataType::Zero, [3]).into());
        let dynamic =
            builder.add_input(ArrayType::new(DataType::F32, Shape::new(vec![dynamic_dimension("n", Some(4))])).into());
        let capture = builder.add_constant(Constant::Captured(CaptureReference::new(0, capture_type.clone().into())));
        let printed = builder
            .add_instruction(PrintOperation::<ArrayType>::new("zero"), Vec::new(), vec![zero], None)
            .unwrap()[0];
        let program: FlatProgram<Session> =
            builder.build(vec![printed, dynamic, capture], vec![Placeholder; 2], vec![Placeholder; 3]).unwrap();
        let options = LoweringOptions::new()
            .without_pruning()
            .with_capture_types(vec![capture_type])
            .with_reference_bindings(Vec::new(), Vec::new(), Vec::new())
            .with_automatic_input_layouts(vec![true, true])
            .with_automatic_output_layouts(vec![true, true, false]);
        let module = program.to_rendered_mlir("main", &options).unwrap();

        // The erased zeros have no slots. The capture, its result, the hidden extents, and the I/O tokens retain
        // their ordinary layouts. Only the bounded rank-one input and result carry the request.
        assert_eq!(
            module.lines().find(|line| line.contains("func.func @main")).unwrap().trim(),
            "func.func @main(%arg0: tensor<4xf32>, %arg1: tensor<3xf32> {mhlo.layout_mode = \"auto\"}, \
             %arg2: tensor<i32>, %arg3: !stablehlo.token) -> \
             (tensor<?xf32, #stablehlo.bounds<3>> {mhlo.layout_mode = \"auto\"}, tensor<4xf32>, tensor<i64>, \
             !stablehlo.token) {",
        );
    }

    #[test]
    fn test_program_to_mlir_validates_automatic_layouts_before_erasure() {
        let explicit = ArrayType::new_static(DataType::Zero, [2, 3])
            .with_layout(Layout::Tiled(TiledLayout::new(vec![0, 1], vec![])));
        let mut builder = ProgramBuilder::<Constant, Operation>::new();
        let zero = builder.add_input(explicit.into());
        let program: FlatProgram<Session> = builder.build(vec![zero], vec![Placeholder], vec![Placeholder]).unwrap();
        let options = LoweringOptions::new();
        for (options, reason) in [
            (
                options.clone().with_automatic_input_layouts(vec![true]),
                "public input 0 requests both an automatic layout and `tiled{0,1}`",
            ),
            (
                options.clone().with_automatic_output_layouts(vec![true]),
                "public output 0 requests both an automatic layout and `tiled{0,1}`",
            ),
            (
                options.clone().with_automatic_input_layouts(vec![false; 2]),
                "expected 1 automatic input layout flags or an empty list, but got 2",
            ),
            (
                options.with_automatic_output_layouts(vec![false; 2]),
                "expected 1 automatic output layout flags or an empty list, but got 2",
            ),
        ] {
            assert_eq!(
                program.to_mlir("main", &options).err(),
                Some(Error::Compilation(CompilationError::InvalidOptions { reason: reason.to_string() })),
            );
        }
    }

    #[test]
    fn test_program_to_rendered_mlir_automatic_layouts_preserve_reference_aliases() {
        let mut builder = ProgramBuilder::<Constant, Operation>::new();
        let read = builder.add_input(test_vector_type(4).into());
        let mutated = builder.add_input(test_vector_type(4).into());
        let program: FlatProgram<Session> =
            builder.build(vec![read, mutated], vec![Placeholder; 2], vec![Placeholder; 2]).unwrap();
        let states = vec![
            ExternalReferenceBinding::new(ReferenceSource::Input { index: 0 }, None),
            ExternalReferenceBinding::new(ReferenceSource::Input { index: 1 }, Some(1)),
        ];
        let options = LoweringOptions::new()
            .with_reference_bindings(states, Vec::new(), Vec::new())
            .with_automatic_input_layouts(vec![true, false])
            .with_automatic_output_layouts(vec![true]);
        let module = program.to_rendered_mlir("main", &options).unwrap();
        assert_eq!(
            module.lines().find(|line| line.contains("func.func @main")).unwrap().trim(),
            "func.func @main(%arg0: tensor<4xf32> {mhlo.layout_mode = \"auto\"}, \
             %arg1: tensor<4xf32> {tf.aliasing_output = 1 : i64}) -> \
             (tensor<4xf32> {mhlo.layout_mode = \"auto\"}, tensor<4xf32>) {",
        );
        let options = options.with_automatic_input_layouts(vec![false, true]);
        assert_eq!(
            program.to_mlir("main", &options).err(),
            Some(Error::Compilation(CompilationError::InvalidOptions {
                reason: "mutated reference-state input 1 cannot request an automatic layout".to_string(),
            })),
        );
    }

    #[test]
    fn test_program_to_rendered_mlir_lowers_captures_as_hidden_inputs() {
        let array_type = test_vector_type(4);
        let mut builder = ProgramBuilder::<Constant, Operation>::new();
        let input = builder.add_input(array_type.clone().into());
        let capture = builder.add_constant(Constant::Captured(CaptureReference::new(0, array_type.clone().into())));
        let output = builder.add_instruction(AddOperation::new(), Vec::new(), vec![input, capture], None).unwrap()[0];
        let program = builder
            .build::<Vec<Constant>, Vec<Constant>>(vec![output], vec![Placeholder], vec![Placeholder])
            .unwrap();
        let capture_types = vec![array_type.clone()];
        let input_types = vec![array_type.clone()];
        let output_types = vec![array_type];
        let stablehlo = program
            .to_rendered_mlir(
                "main",
                &LoweringOptions::new()
                    .without_pruning()
                    .with_capture_types(capture_types)
                    .with_input_types(&input_types)
                    .with_output_types(&output_types)
                    .without_boundary_shardings(),
            )
            .unwrap();

        assert_eq!(
            stablehlo,
            indoc! {r#"
                module {
                  func.func @main(%arg0: tensor<4xf32>, %arg1: tensor<4xf32>) -> tensor<4xf32> {
                    %0 = stablehlo.add %arg1, %arg0 : tensor<4xf32>
                    return %0 : tensor<4xf32>
                  }
                }
            "#},
        );
    }

    #[test]
    fn test_program_to_rendered_mlir_lowers_immediate_dimension_constants_in_place() {
        // An immediate dimension constant carries its own extent from the host, so unlike a capture reference, it
        // materializes as a scalar `i64` `stablehlo.constant` in the function body instead of consuming a hidden
        // capture input. That is exactly what makes first-class extents usable where no capture table is reachable,
        // such as inside a `shard_map` manual region.
        let extent_type = DimensionType::new("extent", DimensionBounds::positive(Some(8)).unwrap());
        let mut builder = ProgramBuilder::<Constant, Operation>::new();
        let extent = builder.add_constant(Constant::Dimension(DimensionValue::new(extent_type, 4).unwrap()));
        let output = builder.add_instruction(DimensionToScalarOperation, Vec::new(), vec![extent], None).unwrap()[0];
        let program =
            builder.build::<Vec<Constant>, Vec<Constant>>(vec![output], Vec::new(), vec![Placeholder]).unwrap();
        let stablehlo = program.to_rendered_mlir("main", &LoweringOptions::new()).unwrap();
        assert_eq!(
            stablehlo,
            indoc! {r#"
                module {
                  func.func @main() -> tensor<i64> {
                    %c = stablehlo.constant dense<4> : tensor<i64>
                    return %c : tensor<i64>
                  }
                }
            "#},
        );
    }

    #[test]
    fn test_program_to_rendered_mlir_lowers_capture_output_as_a_hidden_input() {
        let array_type = test_vector_type(4);
        let mut builder = ProgramBuilder::<Constant, Operation>::new();
        let output = builder.add_constant(Constant::Captured(CaptureReference::new(0, array_type.clone().into())));
        let program =
            builder.build::<Vec<Constant>, Vec<Constant>>(vec![output], Vec::new(), vec![Placeholder]).unwrap();
        let input_types: [ArrayType; 0] = [];
        let output_types = vec![array_type.clone()];
        let stablehlo = program
            .to_rendered_mlir(
                "main",
                &LoweringOptions::new()
                    .without_pruning()
                    .with_capture_types(vec![array_type])
                    .with_input_types(&input_types)
                    .with_output_types(&output_types)
                    .without_boundary_shardings(),
            )
            .unwrap();

        assert_eq!(
            stablehlo,
            indoc! {r#"
                module {
                  func.func @main(%arg0: tensor<4xf32>) -> tensor<4xf32> {
                    return %arg0 : tensor<4xf32>
                  }
                }
            "#},
        );
    }

    #[test]
    fn test_program_to_rendered_mlir_forwards_capture_into_nested_regions() {
        let array_type = test_vector_type(4);
        let branch = || {
            let mut builder = ProgramBuilder::<Constant, Operation>::new();
            let output = builder.add_constant(Constant::Captured(CaptureReference::new(0, array_type.clone().into())));
            builder.build::<Vec<Constant>, Vec<Constant>>(vec![output], Vec::new(), vec![Placeholder]).unwrap()
        };
        let mut builder = ProgramBuilder::<Constant, Operation>::new();
        let true_region = builder.import_program(branch());
        let false_region = builder.import_program(branch());
        let predicate = builder.add_input(ArrayType::scalar(DataType::Boolean).into());
        let output = builder
            .add_instruction(
                Operation::Condition(ConditionOperation::new()),
                vec![true_region, false_region],
                vec![predicate],
                None,
            )
            .unwrap()[0];
        let program = builder
            .build::<Vec<Constant>, Vec<Constant>>(vec![output], vec![Placeholder], vec![Placeholder])
            .unwrap();
        let output_types = vec![array_type.clone()];
        let stablehlo = program
            .to_rendered_mlir(
                "main",
                &LoweringOptions::new()
                    .without_pruning()
                    .with_capture_types(vec![array_type])
                    .with_input_types(&[ArrayType::scalar(DataType::Boolean)])
                    .with_output_types(&output_types)
                    .without_boundary_shardings(),
            )
            .unwrap();

        assert_eq!(
            stablehlo,
            indoc! {r#"
                module {
                  func.func @main(%arg0: tensor<4xf32>, %arg1: tensor<i1>) -> tensor<4xf32> {
                    %0 = "stablehlo.if"(%arg1) ({
                      stablehlo.return %arg0 : tensor<4xf32>
                    }, {
                      stablehlo.return %arg0 : tensor<4xf32>
                    }) : (tensor<i1>) -> tensor<4xf32>
                    return %0 : tensor<4xf32>
                  }
                }
            "#},
        );
    }

    #[test]
    fn test_program_to_rendered_mlir_erases_static_zero_space_boundary() {
        let zero_type = ArrayType::new(DataType::Zero, Shape::new(vec![Dimension::Static(3)]));
        let mut builder = ProgramBuilder::<Constant, Operation>::new();
        let input = builder.add_input(zero_type.clone().into());
        let program: FlatProgram<Session> = builder.build(vec![input], vec![Placeholder], vec![Placeholder]).unwrap();
        let stablehlo = program.to_rendered_mlir("main", &LoweringOptions::new()).unwrap();
        assert_eq!(
            stablehlo,
            indoc! {r#"
                module {
                  func.func @main() {
                    %c = stablehlo.constant dense<false> : tensor<i1>
                    %0 = stablehlo.broadcast_in_dim %c, dims = [] : (tensor<i1>) -> tensor<3xi1>
                    return
                  }
                }
            "#},
        );
    }

    #[test]
    fn test_program_to_rendered_mlir_preserves_effects_that_produce_an_erased_output() {
        let zero_type = ArrayType::new(DataType::Zero, Shape::new(vec![Dimension::Static(3)]));
        let mut builder = ProgramBuilder::<Constant, Operation>::new();
        let input = builder.add_input(zero_type.clone().into());
        let output = builder
            .add_instruction(PrintOperation::<ArrayType>::new("zero"), Vec::new(), vec![input], None)
            .unwrap()[0];
        let program: FlatProgram<Session> = builder.build(vec![output], vec![Placeholder], vec![Placeholder]).unwrap();

        let stablehlo = program.to_rendered_mlir("main", &LoweringOptions::new()).unwrap();

        assert_eq!(
            stablehlo,
            indoc! {"
                module {
                  func.func @main() {
                    %c = stablehlo.constant dense<false> : tensor<i1>
                    %0 = stablehlo.broadcast_in_dim %c, dims = [] : (tensor<i1>) -> tensor<3xi1>
                    %1 = stablehlo.after_all  : !stablehlo.token
                    %2 = stablehlo.custom_call @ryft.print(%0, %1) {api_version = 4 : i32, \
                        backend_config = {data_type = \"zero\", label = \"zero\"}, has_side_effect = true, \
                        operand_layouts = [dense<0> : tensor<1xindex>, dense<> : tensor<0xindex>], \
                        result_layouts = [dense<> : tensor<0xindex>]} : (tensor<3xi1>, !stablehlo.token) \
                        -> !stablehlo.token
                    return
                  }
                }
            "},
        );
    }

    #[test]
    fn test_program_to_rendered_mlir_preserves_dynamic_zero_space_shape_carrier() {
        let zero_type = ArrayType::new(DataType::Zero, Shape::new(vec![dynamic_dimension("zero", Some(3))]));
        let mut builder = ProgramBuilder::<Constant, Operation>::new();
        let input = builder.add_input(zero_type.clone().into());
        let program: FlatProgram<Session> = builder.build(vec![input], vec![Placeholder], vec![Placeholder]).unwrap();

        let stablehlo = program.to_rendered_mlir("main", &LoweringOptions::new()).unwrap();

        assert_eq!(
            stablehlo,
            indoc! {r#"
                module {
                  func.func @main(%arg0: tensor<2xi1>, %arg1: tensor<i32>) -> (tensor<?xi1, #stablehlo.bounds<2>>, tensor<i64>) {
                    %0 = stablehlo.set_dimension_size %arg0, %arg1, dim = 0 : (tensor<2xi1>, tensor<i32>) -> tensor<?xi1, #stablehlo.bounds<2>>
                    %1 = stablehlo.get_dimension_size %0, dim = 0 : (tensor<?xi1, #stablehlo.bounds<2>>) -> tensor<i32>
                    %2 = stablehlo.convert %1 : (tensor<i32>) -> tensor<i64>
                    return %0, %2 : tensor<?xi1, #stablehlo.bounds<2>>, tensor<i64>
                  }
                }
            "#},
        );
    }

    #[test]
    fn test_program_to_rendered_mlir_isolates_bounded_dynamic_outputs_behind_one_barrier() {
        let dynamic_type = ArrayType::new(DataType::F32, Shape::new(vec![dynamic_dimension("count", Some(4))]));
        let static_type = ArrayType::new(DataType::F32, Shape::new(vec![Dimension::Static(2)]));
        let mut builder = ProgramBuilder::<Constant, Operation>::new();
        let dynamic = builder.add_input(dynamic_type.clone().into());
        let r#static = builder.add_input(static_type.clone().into());
        let program: FlatProgram<Session> =
            builder.build(vec![dynamic, r#static, dynamic], vec![Placeholder; 2], vec![Placeholder; 3]).unwrap();
        let stablehlo = program.to_rendered_mlir("main", &LoweringOptions::new()).unwrap();

        // Both dynamic outputs pass through the barrier, while the static output and the hidden extents bypass it.
        assert_eq!(
            stablehlo,
            indoc! {r#"
                module {
                  func.func @main(%arg0: tensor<3xf32>, %arg1: tensor<2xf32>, %arg2: tensor<i32>) -> (tensor<?xf32, #stablehlo.bounds<3>>, tensor<2xf32>, tensor<?xf32, #stablehlo.bounds<3>>, tensor<i64>, tensor<i64>) {
                    %0 = stablehlo.set_dimension_size %arg0, %arg2, dim = 0 : (tensor<3xf32>, tensor<i32>) -> tensor<?xf32, #stablehlo.bounds<3>>
                    %1:2 = stablehlo.optimization_barrier %0, %0 : tensor<?xf32, #stablehlo.bounds<3>>, tensor<?xf32, #stablehlo.bounds<3>>
                    %2 = stablehlo.get_dimension_size %0, dim = 0 : (tensor<?xf32, #stablehlo.bounds<3>>) -> tensor<i32>
                    %3 = stablehlo.convert %2 : (tensor<i32>) -> tensor<i64>
                    %4 = stablehlo.get_dimension_size %0, dim = 0 : (tensor<?xf32, #stablehlo.bounds<3>>) -> tensor<i32>
                    %5 = stablehlo.convert %4 : (tensor<i32>) -> tensor<i64>
                    return %1#0, %arg1, %1#1, %3, %5 : tensor<?xf32, #stablehlo.bounds<3>>, tensor<2xf32>, tensor<?xf32, #stablehlo.bounds<3>>, tensor<i64>, tensor<i64>
                  }
                }
            "#},
        );
    }

    #[test]
    fn test_program_to_rendered_mlir_merges_tracked_placement_into_sharding_constraint() {
        // The input is tracked as sharded over the explicit axis and the constraint places it over the auto axis, so
        // the emitted constraint must carry both placements rather than the constraint alone, which would contradict
        // the tracked type by marking the explicit axis replicated. The output is not the output of a `place`, so its
        // placement along the auto axis is left to the compiler, as compilation leaves it.
        let mesh = LogicalMesh::new(vec![
            MeshAxis::new("x", 2, MeshAxisType::Explicit).unwrap(),
            MeshAxis::new("a", 2, MeshAxisType::Auto).unwrap(),
        ])
        .unwrap();
        let tracked = test_sharding(&mesh, vec![ShardingDimension::sharded(["x"])], vec![]);
        let constraint = test_sharding(&mesh, vec![ShardingDimension::sharded(["a"])], vec![]);
        let traced: TracedProgram<ArrayType, ArrayType> = trace(
            move |x: ArrayTracer| x.constrain_sharding(&constraint).unwrap(),
            test_vector_type(8).with_sharding(tracked).unwrap(),
        )
        .unwrap();
        assert_eq!(
            traced.to_rendered_mlir("main", &LoweringOptions::new()).unwrap(),
            indoc! {"
                module {
                  sdy.mesh @mesh = <[\"x\"=2, \"a\"=2]>
                  func.func @main(%arg0: tensor<8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{\"x\"}]>}) -> \
                        (tensor<8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{\"x\", ?}]>}) {
                    %0 = sdy.sharding_constraint %arg0 <@mesh, [{\"x\", \"a\"}]> : tensor<8xf32>
                    return %0 : tensor<8xf32>
                  }
                }
            "},
        );
    }

    #[test]
    fn test_program_to_rendered_mlir_annotates_placed_outputs() {
        // An output that a `place` produces, also through an operation that returns its input unchanged, is annotated
        // with the target of that `place`, including its split along the auto axis that the output type drops, as
        // compilation places it.
        let mesh = DeviceMesh::new(
            LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Auto).unwrap()]).unwrap(),
            vec![Device::new(0, 0), Device::new(1, 0)],
        )
        .unwrap();
        let sharding = Sharding::new(mesh.logical_mesh().clone(), vec![ShardingDimension::sharded(["x"])]).unwrap();
        let target = Placement::new(mesh, sharding).unwrap();
        let traced: TracedProgram<ArrayType, ArrayType> =
            trace(move |x: ArrayTracer| x.place(&target, None).unwrap().stop_gradient().unwrap(), test_vector_type(8))
                .unwrap();
        assert_eq!(
            traced.to_rendered_mlir("main", &LoweringOptions::new()).unwrap(),
            indoc! {"
                module {
                  sdy.mesh @mesh = <[\"x\"=2]>
                  func.func @main(%arg0: tensor<8xf32>) -> \
                        (tensor<8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{\"x\"}]>}) {
                    %0 = sdy.sharding_constraint %arg0 <@mesh, [{\"x\"}]> : tensor<8xf32>
                    return %0 : tensor<8xf32>
                  }
                }
            "},
        );
    }

    #[test]
    fn test_program_to_rendered_mlir_passes_imported_arrays_as_inputs() {
        // An array that the traced function imports becomes a session constant, which enters the module as a hidden
        // input that precedes the public inputs and is annotated as the array is placed, as compilation passes it.
        let client = cpu_client(1);
        let session = Session::builder().client(client).build().unwrap();
        let array = Array::from_host_buffer(&session, ArrayType::scalar(DataType::F32), None, None, 4f32.to_ne_bytes())
            .unwrap();
        let device = array.mesh().devices()[0];
        let traced = trace_with_context::<_, (), ArrayTracer>(
            |context, ()| {
                let imported =
                    ImportingContext::<Session, ThroughSession>::import(context, Value::Array(array.clone()))?;
                ValueProjection::<ArrayType>::into_projected(imported)?.place(&device, None)
            },
            (),
        )
        .unwrap();
        assert_eq!(
            traced.to_rendered_mlir("main", &LoweringOptions::new()).unwrap(),
            indoc! {"
                module {
                  sdy.mesh @mesh = <[\"device\"=1]>
                  func.func @main(%arg0: tensor<f32> {sdy.sharding = #sdy.sharding<@mesh, []>}) -> \
                        (tensor<f32> {sdy.sharding = #sdy.sharding<@mesh, []>}) {
                    return %arg0 : tensor<f32>
                  }
                }
            "},
        );
    }

    #[test]
    fn test_program_to_rendered_mlir_annotates_explicit_boundary_shardings() {
        // Explicit shardings annotate the inputs and the outputs of the function. Without them, the signature of a
        // program whose global types have no sharding is not annotated.
        let mesh = LogicalMesh::new(vec![MeshAxis::new("x", 4, MeshAxisType::Explicit).unwrap()]).unwrap();
        let sharding = test_sharding(&mesh, vec![ShardingDimension::sharded(["x"])], vec![]);
        let traced: TracedProgram<ArrayType, ArrayType> =
            trace(|x: ArrayTracer| x.sin().unwrap(), test_vector_type(8)).unwrap();
        let shardings = vec![sharding.clone()];
        assert_eq!(
            traced
                .to_rendered_mlir(
                    "main",
                    &LoweringOptions::new()
                        .with_input_shardings(shardings.clone())
                        .with_output_shardings(shardings.clone())
                )
                .unwrap(),
            indoc! {"
                module {
                  sdy.mesh @mesh = <[\"x\"=4]>
                  func.func @main(%arg0: tensor<8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{\"x\"}]>}) -> \
                        (tensor<8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{\"x\"}]>}) {
                    %0 = stablehlo.sine %arg0 : tensor<8xf32>
                    %cst = stablehlo.constant dense<1.17549435E-38> : tensor<f32>
                    %1 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f32>) -> tensor<8xf32>
                    %2 = stablehlo.abs %arg0 : tensor<8xf32>
                    %3 = stablehlo.compare LT, %2, %1, FLOAT : (tensor<8xf32>, tensor<8xf32>) -> tensor<8xi1>
                    %4 = stablehlo.select %3, %arg0, %0 : tensor<8xi1>, tensor<8xf32>
                    return %4 : tensor<8xf32>
                  }
                }
            "},
        );
        assert_eq!(
            traced.to_rendered_mlir("main", &LoweringOptions::new()).unwrap(),
            indoc! {"
                module {
                  func.func @main(%arg0: tensor<8xf32>) -> tensor<8xf32> {
                    %0 = stablehlo.sine %arg0 : tensor<8xf32>
                    %cst = stablehlo.constant dense<1.17549435E-38> : tensor<f32>
                    %1 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f32>) -> tensor<8xf32>
                    %2 = stablehlo.abs %arg0 : tensor<8xf32>
                    %3 = stablehlo.compare LT, %2, %1, FLOAT : (tensor<8xf32>, tensor<8xf32>) -> tensor<8xi1>
                    %4 = stablehlo.select %3, %arg0, %0 : tensor<8xi1>, tensor<8xf32>
                    return %4 : tensor<8xf32>
                  }
                }
            "},
        );
    }

    #[test]
    fn test_program_to_rendered_mlir_closes_unconstrained_output_placements() {
        // The runtime placement of an output reads an unconstrained dimension of the target of the `place` that
        // produces it, or of an output sharding override, as replicated, so the output is annotated with that dimension
        // closed, as compilation annotates it, while the constraint inside the function keeps it open.
        let mesh = DeviceMesh::new(
            LogicalMesh::new(vec![
                MeshAxis::new("x", 2, MeshAxisType::Auto).unwrap(),
                MeshAxis::new("r", 2, MeshAxisType::Auto).unwrap(),
            ])
            .unwrap(),
            (0..4).map(|id| Device::new(id, 0)).collect(),
        )
        .unwrap();
        let input_sharding = Sharding::new(
            mesh.logical_mesh().clone(),
            vec![ShardingDimension::sharded(["x"]), ShardingDimension::sharded(["r"])],
        )
        .unwrap();
        let open_sharding = Sharding::new(
            mesh.logical_mesh().clone(),
            vec![ShardingDimension::sharded(["x"]), ShardingDimension::unconstrained()],
        )
        .unwrap();
        let target = Placement::new(mesh, open_sharding.clone()).unwrap();
        let traced: TracedProgram<ArrayType, ArrayType> =
            trace(move |x: ArrayTracer| x.place(&target, None).unwrap(), ArrayType::new_static(DataType::I32, [4, 4]))
                .unwrap();
        let expected = indoc! {"
            module {
              sdy.mesh @mesh = <[\"x\"=2, \"r\"=2]>
              func.func @main(%arg0: tensor<4x4xi32> {sdy.sharding = #sdy.sharding<@mesh, [{\"x\"}, {\"r\"}]>}) -> \
                    (tensor<4x4xi32> {sdy.sharding = #sdy.sharding<@mesh, [{\"x\"}, {}]>}) {
                %0 = sdy.sharding_constraint %arg0 <@mesh, [{\"x\"}, {?}]> : tensor<4x4xi32>
                return %0 : tensor<4x4xi32>
              }
            }
        "};
        assert_eq!(
            traced
                .to_rendered_mlir("main", &LoweringOptions::new().with_input_shardings(vec![input_sharding.clone()]))
                .unwrap(),
            expected,
        );
        assert_eq!(
            traced
                .to_rendered_mlir(
                    "main",
                    &LoweringOptions::new()
                        .with_input_shardings(vec![input_sharding])
                        .with_output_shardings(vec![open_sharding])
                )
                .unwrap(),
            expected,
        );
    }

    #[test]
    fn test_program_to_rendered_mlir_closes_unconstrained_output_types() {
        // An output that is computed from the output of a `place` inherits the unconstrained dimension of its target in
        // its type, which its runtime placement reads as replicated as well, so it is annotated with that dimension
        // closed, as compilation annotates it.
        let mesh = DeviceMesh::new(
            LogicalMesh::new(vec![
                MeshAxis::new("x", 2, MeshAxisType::Auto).unwrap(),
                MeshAxis::new("r", 2, MeshAxisType::Auto).unwrap(),
            ])
            .unwrap(),
            (0..4).map(|id| Device::new(id, 0)).collect(),
        )
        .unwrap();
        let input_sharding = Sharding::new(
            mesh.logical_mesh().clone(),
            vec![ShardingDimension::sharded(["x"]), ShardingDimension::replicated()],
        )
        .unwrap();
        let open_sharding = Sharding::new(
            mesh.logical_mesh().clone(),
            vec![ShardingDimension::sharded(["x"]), ShardingDimension::unconstrained()],
        )
        .unwrap();
        let target = Placement::new(mesh, open_sharding).unwrap();
        let traced: TracedProgram<ArrayType, ArrayType> = trace(
            move |x: ArrayTracer| {
                let placed = x.place(&target, None).unwrap();
                placed.clone() + placed
            },
            ArrayType::new_static(DataType::I32, [4, 4]),
        )
        .unwrap();
        assert_eq!(
            traced
                .to_rendered_mlir("main", &LoweringOptions::new().with_input_shardings(vec![input_sharding]))
                .unwrap(),
            indoc! {"
                module {
                  sdy.mesh @mesh = <[\"x\"=2, \"r\"=2]>
                  func.func @main(%arg0: tensor<4x4xi32> {sdy.sharding = #sdy.sharding<@mesh, [{\"x\"}, {}]>}) -> \
                        (tensor<4x4xi32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>}) {
                    %0 = sdy.sharding_constraint %arg0 <@mesh, [{\"x\"}, {?}]> : tensor<4x4xi32>
                    %1 = stablehlo.add %0, %0 : tensor<4x4xi32>
                    return %1 : tensor<4x4xi32>
                  }
                }
            "},
        );
    }

    #[test]
    fn test_program_to_rendered_mlir_leaves_outputs_open_over_auto_axes() {
        // An output that is computed from the output of a `place`, rather than produced by it, has a type that drops
        // the split of the target along the auto axis `x`, so the compiler chooses its placement along that axis, and
        // the output is annotated open over it, as compilation annotates it.
        let mesh = DeviceMesh::new(
            LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Auto).unwrap()]).unwrap(),
            vec![Device::new(0, 0), Device::new(1, 0)],
        )
        .unwrap();
        let replicated = Sharding::replicated(mesh.logical_mesh().clone(), 1);
        let sharded = Sharding::new(mesh.logical_mesh().clone(), vec![ShardingDimension::sharded(["x"])]).unwrap();
        let target = Placement::new(mesh, sharded).unwrap();
        let traced: TracedProgram<ArrayType, ArrayType> = trace(
            move |x: ArrayTracer| {
                let placed = x.place(&target, None).unwrap();
                placed.clone() + placed
            },
            test_vector_type(4),
        )
        .unwrap();
        let options = LoweringOptions::new().with_input_shardings(vec![replicated]);
        let open = indoc! {"
                module {
                  sdy.mesh @mesh = <[\"x\"=2]>
                  func.func @main(%arg0: tensor<4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}]>}) -> \
                        (tensor<4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{?}]>}) {
                    %0 = sdy.sharding_constraint %arg0 <@mesh, [{\"x\"}]> : tensor<4xf32>
                    %1 = stablehlo.add %0, %0 : tensor<4xf32>
                    return %1 : tensor<4xf32>
                  }
                }
            "};
        assert_eq!(traced.to_rendered_mlir("main", &options).unwrap(), open);
        assert_eq!(traced.to_rendered_mlir("main", &options.clone().with_open_outputs(vec![true])).unwrap(), open);
        assert_eq!(
            traced.to_rendered_mlir("main", &options.with_open_outputs(Vec::new())).unwrap(),
            indoc! {"
                module {
                  sdy.mesh @mesh = <[\"x\"=2]>
                  func.func @main(%arg0: tensor<4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}]>}) -> \
                        (tensor<4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}]>}) {
                    %0 = sdy.sharding_constraint %arg0 <@mesh, [{\"x\"}]> : tensor<4xf32>
                    %1 = stablehlo.add %0, %0 : tensor<4xf32>
                    return %1 : tensor<4xf32>
                  }
                }
            "},
        );
    }

    #[test]
    fn test_program_to_rendered_mlir_keeps_effectful_dead_shard_maps() {
        // Pruning keeps a `shard_map` whose ordinary outputs are all dead when its body has observable effects, with no
        // ordinary outputs, so the lowered manual computation only threads the effect token of its body.
        let (traced, sharding) = traced_effectful_dead_shard_map();
        assert_eq!(
            traced
                .to_rendered_mlir(
                    "main",
                    &LoweringOptions::new()
                        .with_input_shardings(vec![sharding.clone()])
                        .with_output_shardings(vec![sharding])
                )
                .unwrap(),
            indoc! {"
                module {
                  sdy.mesh @mesh = <[\"x\"=2]>
                  func.func @main(%arg0: tensor<4xf64> {sdy.sharding = #sdy.sharding<@mesh, [{\"x\"}]>}) -> \
                        (tensor<4xf64> {sdy.sharding = #sdy.sharding<@mesh, [{\"x\"}]>}) {
                    %0 = stablehlo.after_all  : !stablehlo.token
                    %1 = sdy.manual_computation(%arg0, %0) in_shardings=[<@mesh, [{\"x\"}]>, <@mesh, []>] \
                        out_shardings=[<@mesh, []>] manual_axes={\"x\"} \
                        (%arg1: tensor<2xf64>, %arg2: !stablehlo.token) {
                      %2 = stablehlo.custom_call @ryft.print(%arg1, %arg2) {api_version = 4 : i32, \
                          backend_config = {label = \"body\"}, has_side_effect = true, \
                          operand_layouts = [dense<0> : tensor<1xindex>, dense<> : tensor<0xindex>], \
                          result_layouts = [dense<> : tensor<0xindex>]} : (tensor<2xf64>, !stablehlo.token) \
                          -> !stablehlo.token
                      sdy.return %2 : !stablehlo.token
                    } : (tensor<4xf64>, !stablehlo.token) -> !stablehlo.token
                    return %arg0 : tensor<4xf64>
                  }
                }
            "},
        );
    }

    #[test]
    fn test_program_to_rendered_mlir_executes_effectful_dead_shard_maps_on_cpu() {
        let (traced, sharding) = traced_effectful_dead_shard_map();
        let module = traced
            .to_rendered_mlir(
                "main",
                &LoweringOptions::new()
                    .with_input_shardings(vec![sharding.clone()])
                    .with_output_shardings(vec![sharding]),
            )
            .unwrap();
        let client = cpu_client(2);
        ensure_print_handler_is_registered(client).unwrap();
        let executable = client
            .compile(&PjrtProgram::Mlir { bytecode: module.into_bytes() }, &test_compilation_options(client, Some(2)))
            .unwrap();
        let shards = [vec![1.5f64, 2.5], vec![3.5f64, 4.5]];
        let inputs = executable
            .addressable_devices()
            .unwrap()
            .iter()
            .zip(&shards)
            .map(|(device, shard)| {
                let bytes = values_to_bytes(shard.as_slice());
                vec![ExecutionInput {
                    buffer: Arc::new(
                        client.buffer(bytes.as_slice(), BufferType::F64, [2u64], None, device.clone(), None).unwrap(),
                    ),
                    donatable: false,
                }]
            })
            .collect::<Vec<_>>();
        let prints = PrintCapture::new();
        let capture = PrintCaptureExecution::new(client, &prints).unwrap();
        let outputs = executable
            .execute(
                inputs.iter().map(|inputs| ExecutionDeviceInputs { inputs, ..Default::default() }).collect(),
                Vec::new(),
                0,
                Some(capture.context().unwrap()),
                Some(file!()),
                None,
                None,
                capture.options(),
            )
            .unwrap()
            .block_until_ready()
            .unwrap();
        let mut lines = prints.take_lines();

        // Every device returns its own shard and prints it exactly once, although nothing uses the `shard_map` output.
        assert_eq!(outputs.len(), 2);
        for (output, shard) in outputs.iter().zip(&shards) {
            assert_eq!(output.outputs.len(), 1);
            let bytes = output.outputs[0].copy_to_host(None).unwrap().r#await().unwrap();
            assert_eq!(&values_from_bytes::<f64>(&bytes), shard);
        }
        lines.sort();
        assert_eq!(lines, vec!["body: [1.5, 2.5]".to_string(), "body: [3.5, 4.5]".to_string()]);
    }

    #[test]
    fn test_lowering_options_new() {
        let options = LoweringOptions::new();
        assert_eq!(options.capture_types(), None);
        assert_eq!(options.input_types(), None);
        assert_eq!(options.output_types(), None);
        assert_eq!(options.input_shardings(), None);
        assert_eq!(options.output_shardings(), None);
        assert_eq!(options.exact_input_shardings(), None);
        assert_eq!(options.exact_output_shardings(), None);
        assert!(options.prunes());
        assert_eq!(options.target_platforms(), &[] as &[String]);
        assert!(options.supports_shardy());
        assert_eq!(options.reference_bindings(), &[]);
        assert_eq!(options.donated_inputs(), &[] as &[bool]);
        assert_eq!(options.unread_inputs(), &[] as &[bool]);
        assert!(!options.exports_effects());
        assert_eq!(options.ragged_dot_lowering_strategy(), RaggedDotLoweringStrategy::Decomposition);
        assert_eq!(options.open_outputs(), None);
    }

    #[test]
    fn test_lowering_options_with_capture_types() {
        let options = LoweringOptions::new().with_capture_types(vec![ArrayType::scalar(DataType::F32)]);
        assert_eq!(options.capture_types(), Some([ArrayType::scalar(DataType::F32)].as_slice()));
    }

    #[test]
    fn test_lowering_options_with_input_types() {
        // The input types are flattened from their structure.
        let options = LoweringOptions::new().with_input_types(&(test_vector_type(4), ArrayType::scalar(DataType::I64)));
        assert_eq!(options.input_types(), Some([test_vector_type(4), ArrayType::scalar(DataType::I64)].as_slice()));
    }

    #[test]
    fn test_lowering_options_with_output_types() {
        // The output types are flattened from their structure.
        let options =
            LoweringOptions::new().with_output_types(&(test_vector_type(4), ArrayType::scalar(DataType::I64)));
        assert_eq!(options.output_types(), Some([test_vector_type(4), ArrayType::scalar(DataType::I64)].as_slice()));
    }

    #[test]
    fn test_lowering_options_with_input_shardings() {
        let sharding = Sharding::replicated(LogicalMesh::single_device(), 1);
        let options = LoweringOptions::new().with_input_shardings(vec![sharding.clone()]);
        assert_eq!(options.input_shardings(), Some([sharding].as_slice()));
        assert_eq!(options.output_shardings(), None);
        assert_eq!(options.exact_input_shardings(), None);
        assert_eq!(options.exact_output_shardings(), None);
    }

    #[test]
    fn test_lowering_options_with_output_shardings() {
        let sharding = Sharding::replicated(LogicalMesh::single_device(), 1);
        let options = LoweringOptions::new().with_output_shardings(vec![sharding.clone()]);
        assert_eq!(options.input_shardings(), None);
        assert_eq!(options.output_shardings(), Some([sharding].as_slice()));
        assert_eq!(options.exact_input_shardings(), None);
        assert_eq!(options.exact_output_shardings(), None);
    }

    #[test]
    fn test_lowering_options_with_exact_input_shardings() {
        let shardings = vec![Some(Sharding::replicated(LogicalMesh::single_device(), 0)), None];
        let options = LoweringOptions::new().with_exact_input_shardings(shardings.clone());
        assert_eq!(options.exact_input_shardings(), Some(&EntryShardingOverride::Values(shardings)));
        assert_eq!(options.exact_output_shardings(), None);
    }

    #[test]
    fn test_lowering_options_with_exact_output_shardings() {
        let options = LoweringOptions::new().with_exact_output_shardings(vec![None]);
        assert_eq!(options.exact_input_shardings(), None);
        assert_eq!(options.exact_output_shardings(), Some(&EntryShardingOverride::Values(vec![None])));
    }

    #[test]
    fn test_lowering_options_without_boundary_shardings() {
        let options = LoweringOptions::new().without_boundary_shardings();
        assert_eq!(options.exact_input_shardings(), Some(&EntryShardingOverride::Unannotated));
        assert_eq!(options.exact_output_shardings(), Some(&EntryShardingOverride::Unannotated));
    }

    #[test]
    fn test_lowering_options_without_pruning() {
        assert!(!LoweringOptions::new().without_pruning().prunes());
    }

    #[test]
    fn test_lowering_options_with_target_platform() {
        let options = LoweringOptions::new().with_target_platform(Some("cpu"));
        assert_eq!(options.target_platforms(), ["cpu".to_string()]);
        assert_eq!(options.with_target_platform(None).target_platforms(), &[] as &[String]);
    }

    #[test]
    fn test_lowering_options_with_target_platforms() {
        // Repeated platforms are kept once, in the order of their first occurrence, and the platforms replace the ones
        // that the options held.
        let options = LoweringOptions::new().with_target_platforms(["cuda", "cpu", "cuda"]);
        assert_eq!(options.target_platforms(), ["cuda".to_string(), "cpu".to_string()]);
        let options = options.with_target_platforms(["cpu"]);
        assert_eq!(options.target_platforms(), ["cpu".to_string()]);
    }

    #[test]
    fn test_lowering_options_with_shardy_support() {
        assert!(!LoweringOptions::new().with_shardy_support(false).supports_shardy());
    }

    #[test]
    fn test_lowering_options_with_reference_bindings() {
        // Recording reference bindings also makes the entry function export its ordered I/O token chain, even when
        // every vector is empty.
        let binding = ExternalReferenceBinding::new(ReferenceSource::Input { index: 0 }, Some(0));
        let options = LoweringOptions::new().with_reference_bindings(vec![binding], vec![true], vec![false]);
        assert_eq!(options.reference_bindings(), &[binding]);
        assert_eq!(options.donated_inputs(), &[true]);
        assert_eq!(options.unread_inputs(), &[false]);
        assert!(options.exports_effects());
        let options = LoweringOptions::new().with_reference_bindings(Vec::new(), Vec::new(), Vec::new());
        assert!(options.exports_effects());
    }

    #[test]
    fn test_lowering_options_with_default_f32_dot_precision() {
        let options = LoweringOptions::new();
        assert_eq!(options.default_f32_dot_precision(), DotInputPrecision::Default);
        let options = options.with_default_f32_dot_precision(DotInputPrecision::High);
        assert_eq!(options.default_f32_dot_precision(), DotInputPrecision::High);
    }

    #[test]
    fn test_lowering_options_with_ragged_dot_lowering_strategy() {
        let options = LoweringOptions::new().with_ragged_dot_lowering_strategy(RaggedDotLoweringStrategy::Instruction);
        assert_eq!(options.ragged_dot_lowering_strategy(), RaggedDotLoweringStrategy::Instruction);
    }

    #[test]
    fn test_lowering_options_with_lowering_rule() {
        let options = LoweringOptions::new();
        assert!(!options.has_lowering_rule("add"));
        let options = options.with_lowering_rule("add", DefaultLoweringRule);
        assert!(options.has_lowering_rule("add"));
        assert!(!options.has_lowering_rule("mul"));
    }

    #[test]
    fn test_lowering_options_with_open_outputs() {
        // An empty vector closes every annotated output, which differs from the default of no flags.
        let options = LoweringOptions::new().with_open_outputs(vec![true, false]);
        assert_eq!(options.open_outputs(), Some([true, false].as_slice()));
        assert_eq!(options.with_open_outputs(Vec::new()).open_outputs(), Some([].as_slice()));
    }

    #[test]
    fn test_entry_boundary_aliases() {
        // The entry function takes one capture and two public inputs of the same type, and returns one output of
        // another type followed by two outputs of that type.
        let r#type = ArrayType::new_static(DataType::F32, [4]);
        let other_type = ArrayType::new_static(DataType::F32, [2]);
        let input_types = vec![r#type.clone(); 3];
        let output_types = [other_type, r#type.clone(), r#type];
        let boundary_mapping = BoundaryMapping::new(&input_types, &output_types);
        let shardings = [None, None, None];
        let aliases = |donated_inputs: &[bool]| {
            EntryBoundary::aliases(
                &[],
                donated_inputs,
                &[],
                &HashSet::new(),
                &HashSet::new(),
                1,
                &boundary_mapping,
                &input_types,
                &output_types,
                &shardings,
                &shardings,
            )
        };

        // Each donated input is paired with the first output of its type that no earlier input was paired with, and
        // the capture is never paired.
        assert_eq!(aliases(&[]), Ok(HashMap::new()));
        assert_eq!(aliases(&[true, false]), Ok(HashMap::from([(1, InputAlias::Output(1))])));
        assert_eq!(aliases(&[false, true]), Ok(HashMap::from([(2, InputAlias::Output(1))])));
        assert_eq!(aliases(&[true, true]), Ok(HashMap::from([(1, InputAlias::Output(1)), (2, InputAlias::Output(2))])));

        // The donation flags must cover the public inputs exactly.
        assert_eq!(
            aliases(&[true]),
            Err(Error::Compilation(CompilationError::DonationFlagCountMismatch { expected: 2, actual: 1 })),
        );
    }

    #[test]
    fn test_entry_boundary_aliases_automatic_layouts() {
        let types = [test_vector_type(4)];
        let mapping = BoundaryMapping::new(&types, &types);
        let automatic = HashSet::from([0]);
        let default = HashSet::new();
        for (inputs, outputs, alias) in [
            (&automatic, &default, InputAlias::BufferDonor),
            (&default, &automatic, InputAlias::BufferDonor),
            (&automatic, &automatic, InputAlias::Output(0)),
        ] {
            assert_eq!(
                EntryBoundary::aliases(
                    &[],
                    &[true],
                    &[],
                    inputs,
                    outputs,
                    0,
                    &mapping,
                    &types,
                    &types,
                    &[None],
                    &[None],
                ),
                Ok(HashMap::from([(0, alias)])),
            );
        }
    }

    #[test]
    fn test_entry_boundary_aliases_rejects_invalid_reference_states() {
        let r#type = ArrayType::new_static(DataType::F32, [4]);
        let other_type = ArrayType::new_static(DataType::F32, [2]);
        let host_types = [r#type.clone().with_memory(Memory::Host { pinned: true })];
        let state =
            |index: usize, output: usize| ExternalReferenceBinding::new(ReferenceSource::Input { index }, Some(output));
        let aliases = |states: &[ExternalReferenceBinding], input_types: &[ArrayType], output_types: &[ArrayType]| {
            EntryBoundary::aliases(
                states,
                &[],
                &[],
                &HashSet::new(),
                &HashSet::new(),
                0,
                &BoundaryMapping::new(input_types, output_types),
                input_types,
                output_types,
                &vec![None; input_types.len()],
                &vec![None; output_types.len()],
            )
        };
        let invalid = |message: &str| {
            Err(Error::Lowering(LoweringError::InvalidReferenceStateAbi { message: message.to_string() }))
        };
        let pair = [r#type.clone(), r#type.clone()];

        // Each state names a distinct logical input and an output, both within the boundary.
        assert_eq!(
            aliases(&[state(0, 0), state(0, 1)], &pair, &pair),
            invalid("logical state input 0 appears more than once"),
        );
        assert_eq!(aliases(&[state(5, 0)], &pair, &pair), invalid("logical input index 5 is out of range"));
        assert_eq!(aliases(&[state(0, 7)], &pair, &pair), invalid("logical output index 7 is out of range"));

        // A state input and its output must be device arrays of the same type.
        assert_eq!(
            aliases(&[state(0, 0)], &host_types, &host_types),
            invalid("state input 0 and output 0 must use device memory"),
        );
        assert_eq!(
            aliases(&[state(0, 0)], std::slice::from_ref(&r#type), std::slice::from_ref(&other_type)),
            invalid(&format!("state input 0 type `{}` is incompatible with output 0 type `{other_type}`", r#type)),
        );

        // Two states cannot share one output.
        assert_eq!(
            aliases(&[state(0, 0), state(1, 0)], &pair, &pair),
            invalid("reference-state aliases must be injective"),
        );
    }

    #[test]
    fn test_entry_boundary_aliases_execute_in_place_on_cpu() {
        let program = trace(|x: ArrayTracer| x.clone() + x, test_vector_type(4)).unwrap();
        let donated = LoweringOptions::new().with_reference_bindings(Vec::new(), vec![true], Vec::new());
        let module = program.to_rendered_mlir("main", &donated.without_boundary_shardings()).unwrap();
        assert_eq!(
            module,
            indoc! {r#"
                module {
                  func.func @main(%arg0: tensor<4xf32> {tf.aliasing_output = 0 : i64}) -> tensor<4xf32> {
                    %0 = stablehlo.add %arg0, %arg0 : tensor<4xf32>
                    return %0 : tensor<4xf32>
                  }
                }
            "#},
        );

        let client = cpu_client(1);
        let executable = client
            .compile(&PjrtProgram::Mlir { bytecode: module.into_bytes() }, &test_compilation_options(client, None))
            .unwrap();
        let device = executable.addressable_devices().unwrap().remove(0);
        let input = client
            .buffer(values_to_bytes::<f32>(&[1.0, 2.0, 3.0, 4.0]).as_slice(), BufferType::F32, [4], None, device, None)
            .unwrap();
        input.ready().unwrap().r#await().unwrap();

        // The input is ready and remains alive in `inputs` until execution completes, so comparing its opaque address
        // with the synchronized output address does not dereference either device pointer.
        let input_pointer = unsafe { input.unsafe_pointer().unwrap() };
        let inputs = [ExecutionInput { buffer: Arc::new(input), donatable: true }];
        let execution = executable
            .execute(
                vec![ExecutionDeviceInputs { inputs: &inputs, ..Default::default() }],
                Vec::new(),
                0,
                None,
                Some(file!()),
                None,
                None,
                &[],
            )
            .unwrap();
        let mut device_outputs = execution.block_until_ready().unwrap().remove(0);
        let output = device_outputs.outputs.remove(0);
        let output_pointer = unsafe { output.unsafe_pointer().unwrap() };

        // `tf.aliasing_output` is a hint rather than a guarantee, because the copy insertion of XLA may materialize a
        // fresh output. This pointer equality is therefore a deliberate canary pinned to the CPU plugin version that
        // the repository pins. If a plugin upgrade breaks it while the numeric assertion below still passes,
        // re-evaluate whether the alias hint is still honored rather than assuming a correctness bug.
        assert_eq!(output_pointer, input_pointer);
        let output = output.copy_to_host(None).unwrap().r#await().unwrap();
        assert_eq!(values_from_bytes::<f32>(output.as_slice()), vec![2.0, 4.0, 6.0, 8.0]);
    }

    #[test]
    fn test_entry_boundary_lower_layout_attribute() {
        let context = MlirContext::new();
        let lower =
            |array_type: &ArrayType, side| EntryBoundary::lower_layout_attribute(array_type, side, false, &context);
        let plain = ArrayType::new_static(DataType::F32, [2, 3]);
        assert_eq!(lower(&plain, BoundarySide::Input), Ok(None));

        let column_major = plain.clone().with_layout(Layout::Tiled(TiledLayout::new(vec![0, 1], vec![])));
        let layout = Some(context.string_attribute("{0,1}"));
        assert_eq!(lower(&column_major, BoundarySide::Output), Ok(layout));

        // A bounded dynamic input may request the same column-major layout as a static result.
        let bounded =
            column_major.with_shape(Shape::new(vec![dynamic_dimension("rows", Some(3)), Dimension::Static(3)]));
        assert_eq!(lower(&bounded, BoundarySide::Input), Ok(layout));
        assert_eq!(
            lower(&bounded, BoundarySide::Output),
            Err(Error::Lowering(LoweringError::UnsupportedOperation {
                operation: "executable boundary layout".to_string(),
                reason: "non-row-major bounded dynamic output layout `tiled{0,1}`".to_string(),
            })),
        );

        let dynamic_matrix =
            plain.clone().with_shape(Shape::new(vec![dynamic_dimension("rows", Some(3)), Dimension::Static(3)]));
        assert_eq!(
            EntryBoundary::lower_layout_attribute(&dynamic_matrix, BoundarySide::Output, true, &context),
            Err(Error::Lowering(LoweringError::UnsupportedOperation {
                operation: "executable boundary layout".to_string(),
                reason: "automatic bounded dynamic output layout requires rank one".to_string(),
            })),
        );

        let strided = plain.with_layout(Layout::Strided(StridedLayout::new(vec![12, 4])));
        for (side, name) in [(BoundarySide::Input, "input"), (BoundarySide::Output, "output")] {
            assert_eq!(
                lower(&strided, side),
                Err(Error::Lowering(LoweringError::UnsupportedOperation {
                    operation: "executable boundary layout".to_string(),
                    reason: format!("strided {name} layout `strided{{12,4}}`"),
                })),
            );
        }
    }

    #[test]
    fn test_program_session_constants_from_regions() {
        let client = cpu_client(1);
        let session = Session::builder().client(client).build().unwrap();
        let mesh = domain_mesh(client, "x", 1);
        let [first, mixed, unreferenced, last] =
            [1.0, 2.0, 3.0, 4.0].map(|value| RetainedArray::new(&f32_scalar(&session, &mesh, value)));

        // The callee ignores its lifted captures, but independently returns the same array as the middle capture.
        let mut callee = ProgramBuilder::<Constant, Operation>::new();
        for _ in 0..3 {
            callee.add_input(Type::Array(mixed.r#type().into_owned()));
        }
        let output = callee.add_constant(Constant::Session(mixed.clone()));
        let callee = Arc::new(callee.build(vec![output], vec![Placeholder; 3], vec![Placeholder]).unwrap());

        let mut builder = ProgramBuilder::<Constant, Operation>::new();
        let [first_id, mixed_id, _, last_id] =
            [&first, &mixed, &unreferenced, &last].map(|value| builder.add_constant(Constant::Session(value.clone())));
        let region = builder.intern_callee(&callee, None).unwrap();
        let output = builder
            .add_instruction(
                Operation::Call(CallOperation::new(3)),
                vec![region],
                vec![last_id, mixed_id, first_id],
                None,
            )
            .unwrap()[0];
        let program = builder.build::<Vec<Constant>, Vec<Constant>>(vec![output], vec![], vec![Placeholder]).unwrap();
        let entry = program.entry_region_ref();

        // Both groups follow first occurrence in the atom table, even though the call passes its inputs in reverse.
        // A constant with no reads remains a hidden input when the program has not been pruned.
        assert_eq!(
            ProgramSessionConstants::from_regions(
                entry.emitted_regions(None, LoweringRules::builtin(), CallTraversal::Skip),
                RegionReadAnalysis::new(None, LoweringRules::builtin())
            ),
            ProgramSessionConstants {
                inputs: vec![unreferenced.clone().into()],
                forwarded: vec![first.clone().into(), mixed.clone().into(), last.clone().into()],
            },
        );
        assert_eq!(
            ProgramSessionConstants::from_regions(
                entry.emitted_regions(None, LoweringRules::builtin(), CallTraversal::Enter),
                RegionReadAnalysis::new(None, LoweringRules::builtin())
            ),
            ProgramSessionConstants {
                inputs: vec![mixed.into(), unreferenced.into()],
                forwarded: vec![first.into(), last.into()],
            },
        );
    }

    #[test]
    fn test_program_session_constants_union() {
        let client = cpu_client(1);
        let session = Session::builder().client(client).build().unwrap();
        let mesh = domain_mesh(client, "x", 1);
        let [first, second, third] =
            [1.0, 2.0, 3.0].map(|value| SessionConstant::from(RetainedArray::new(&f32_scalar(&session, &mesh, value))));

        // An array that is a hidden input anywhere is a hidden input, even where another group only passes it on,
        // and each array is kept once, in the order of its first occurrence.
        let union = ProgramSessionConstants::union([
            ProgramSessionConstants { inputs: vec![first.clone()], forwarded: vec![second.clone(), third.clone()] },
            ProgramSessionConstants { inputs: vec![second.clone(), first.clone()], forwarded: vec![third.clone()] },
        ]);
        assert_eq!(union, ProgramSessionConstants { inputs: vec![first, second], forwarded: vec![third] });
        assert_eq!(ProgramSessionConstants::union([]), ProgramSessionConstants { inputs: vec![], forwarded: vec![] },);
    }

    #[test]
    fn test_program_session_constants_from_regions_assigns_the_same_inputs_on_every_process() {
        // Two single-device clients stand for two processes. Each independently places its default scalar on global
        // device 0 twice. Only the owner can reuse the original device buffer.
        let clients = [0, 1].map(|process| {
            let options = CpuClientOptions { device_count: Some(1), process_id: Some(process) };
            let client = load_cpu_plugin().unwrap().client(ClientOptions::CPU(options)).unwrap();
            let client: &'static Client<'static> = Box::leak(Box::new(client));
            client
        });
        let first_device = Device::from_pjrt(&clients[0].addressable_devices().unwrap()[0]).unwrap();
        let modules = clients.map(|client| {
            let session = session_with_remote_devices(client, peer_devices(client, &clients));
            let scalar = session.place(4f32, PlacementOptions::default()).unwrap();
            let first = session.place(scalar.clone(), PlacementOptions::to(first_device)).unwrap();
            let second = session.place(scalar.clone(), PlacementOptions::to(first_device)).unwrap();
            let copy = session.place(first.clone(), PlacementOptions::default().with_may_alias(false)).unwrap();
            if client.process_index().unwrap() == 0 {
                let buffer = scalar.shards()[0].buffer().unwrap();
                assert!(Arc::ptr_eq(first.shards()[0].buffer().unwrap(), buffer));
                assert!(Arc::ptr_eq(second.shards()[0].buffer().unwrap(), buffer));
            } else {
                assert_eq!(first.addressable_shards().count(), 0);
                assert_eq!(second.addressable_shards().count(), 0);
            }
            let mut builder = ProgramBuilder::<Constant, Operation>::new();
            let first_clone = first.clone();
            let outputs = [&scalar, &first, &second, &first_clone, &copy]
                .map(|array| builder.add_constant(Constant::Session(RetainedArray::new(array))))
                .to_vec();
            let program = builder.build::<Vec<Constant>, Vec<Constant>>(outputs, vec![], vec![Placeholder; 5]).unwrap();
            let regions =
                program.entry_region_ref().emitted_regions(None, LoweringRules::builtin(), CallTraversal::Enter);
            let constants =
                ProgramSessionConstants::from_regions(regions, RegionReadAnalysis::new(None, LoweringRules::builtin()));
            assert_eq!(
                constants.inputs,
                [&scalar, &first, &second, &copy].map(|array| RetainedArray::new(array).into())
            );
            assert!(constants.forwarded.is_empty());

            // One array declared with one type twice is one constant, and declared with two types (e.g., by a function
            // compiled for a mesh of another topology, refer to `imported_constant`) two, on the process that holds its
            // buffers and on the one that holds none alike.
            let other_mesh = LogicalMesh::new(vec![MeshAxis::new("other", 1, MeshAxisType::Auto).unwrap()]).unwrap();
            let other_type = first.r#type().into_owned().with_sharding(Sharding::replicated(other_mesh, 0)).unwrap();
            let declared = RetainedArray::new(&first).with_declared_type(other_type);
            let mut declared_builder = ProgramBuilder::<Constant, Operation>::new();
            let declared_outputs = [declared.clone(), RetainedArray::new(&first), declared.clone()]
                .map(|constant| declared_builder.add_constant(Constant::Session(constant)))
                .to_vec();
            let declared_program = declared_builder
                .build::<Vec<Constant>, Vec<Constant>>(declared_outputs, vec![], vec![Placeholder; 3])
                .unwrap();
            let regions = declared_program.entry_region_ref().emitted_regions(
                None,
                LoweringRules::builtin(),
                CallTraversal::Enter,
            );
            assert_eq!(
                ProgramSessionConstants::from_regions(regions, RegionReadAnalysis::new(None, LoweringRules::builtin())),
                ProgramSessionConstants {
                    inputs: vec![declared.into(), RetainedArray::new(&first).into()],
                    forwarded: vec![],
                },
            );

            let captures = constants.inputs.iter().map(|constant| constant.r#type().into_owned()).collect::<Vec<_>>();
            let output_types = vec![scalar.r#type().into_owned(); 5];
            program
                .to_rendered_mlir(
                    "main",
                    &LoweringOptions::new()
                        .without_pruning()
                        .with_capture_types(captures)
                        .with_input_types(&())
                        .with_output_types(&output_types)
                        .without_boundary_shardings(),
                )
                .unwrap()
        });

        assert_eq!(modules[0], modules[1]);
        assert_eq!(
            modules[0],
            indoc! {r#"
                module {
                  func.func @main(%arg0: tensor<f32>, %arg1: tensor<f32>, %arg2: tensor<f32>, %arg3: tensor<f32>) -> (tensor<f32>, tensor<f32>, tensor<f32>, tensor<f32>, tensor<f32>) {
                    return %arg0, %arg1, %arg2, %arg1, %arg3 : tensor<f32>, tensor<f32>, tensor<f32>, tensor<f32>, tensor<f32>
                  }
                }
            "#},
        );
    }

    #[test]
    fn test_program_session_constants_from_regions_ignores_dormant_regions() {
        let client = cpu_client(1);
        let session = Session::builder().client(client).build().unwrap();
        let constant = RetainedArray::new(&f32_scalar(&session, &domain_mesh(client, "x", 1), 2.0));
        let scalar_type = constant.r#type().into_owned();
        let with_constant = |extended| {
            scalar_linear_region(&scalar_type, extended, |builder, _, value| {
                let constant = builder.add_constant(Constant::Session(constant.clone()));
                builder.add_instruction(AddOperation::new(), Vec::new(), vec![value, constant], None).unwrap()[0]
            })
        };

        // A session constant that only the dormant transpose region of a `linear_call` refers to is never lowered, so
        // it does not become a hidden input of the entry function, unlike one that its forward region refers to.
        let plain_region = with_constant(false);
        let constant_region = with_constant(true);
        let dormant = linear_call_program(&plain_region, &constant_region);
        let regions = dormant.entry_region_ref().emitted_regions(None, LoweringRules::builtin(), CallTraversal::Enter);
        assert_eq!(
            ProgramSessionConstants::from_regions(regions, RegionReadAnalysis::new(None, LoweringRules::builtin())),
            ProgramSessionConstants { inputs: vec![], forwarded: vec![] }
        );

        let live = linear_call_program(&constant_region, &plain_region);
        let regions = live.entry_region_ref().emitted_regions(None, LoweringRules::builtin(), CallTraversal::Enter);
        assert_eq!(
            ProgramSessionConstants::from_regions(regions, RegionReadAnalysis::new(None, LoweringRules::builtin())),
            ProgramSessionConstants { inputs: vec![constant.into()], forwarded: vec![] }
        );
    }

    #[test]
    fn test_program_session_constants_from_regions_skips_bodies_that_the_target_replaces() {
        // A session constant that only the body of a named composite call refers to becomes a hidden input where
        // lowering emits the body, and not on a target whose backend implementation replaces the whole call
        // (`ryft.tests.xla_named_square` version 1 on CUDA, refer to `omits_regions`), which never lowers the body,
        // as the collection of the module mesh and the validation of placements skip it.
        let client = cpu_client(1);
        let session = Session::builder().client(client).build().unwrap();
        let constant = RetainedArray::new(&f32_scalar(&session, &domain_mesh(client, "x", 1), 2.0));
        let program = named_square_program_with_session_constant(&constant);
        let lowering_rules = test_lowering_rules();
        for (platform, expected) in [("cuda", vec![]), ("cpu", vec![constant.into()])] {
            let regions =
                program.entry_region_ref().emitted_regions(Some(platform), &lowering_rules, CallTraversal::Enter);
            assert_eq!(
                ProgramSessionConstants::from_regions(
                    regions,
                    RegionReadAnalysis::new(Some(platform), &lowering_rules)
                ),
                ProgramSessionConstants { inputs: expected, forwarded: vec![] }
            );
        }
    }

    #[test]
    fn test_program_pruned_for_lowering() {
        // The callee `f(x) = (x, place(x, CPU 1))` names devices only through the `place` that computes its second
        // output, and its call records their mesh. A program that returns both outputs keeps that mesh. A program that
        // drops the second output loses the `place` to pruning, so its call is lowered as one that names no devices.
        let vector_type = test_vector_type(4);
        let device = Device::new(1, 0);
        let mesh = DeviceMesh::new(LogicalMesh::single_device(), vec![device]).unwrap();
        let callee = {
            let mut builder = ProgramBuilder::<Constant, Operation>::new();
            let input = builder.add_input(vector_type.clone().into());
            let operation = PlaceOperation::new(PlacementRequest::from(device), None);
            let placed = builder.add_instruction(operation, Vec::new(), vec![input], None).unwrap()[0];
            Arc::new(builder.build(vec![input, placed], vec![Placeholder], vec![Placeholder; 2]).unwrap())
        };
        let program = |output_indices: &[usize]| {
            let mut builder = ProgramBuilder::<Constant, Operation>::new();
            let input = builder.add_input(vector_type.clone().into());
            let regions = vec![builder.intern_callee(&callee, None).unwrap()];
            let call = Operation::Call(CallOperation::new(0).with_boundary(Some(&mesh), Vec::new(), Vec::new()));
            let outputs = builder.add_instruction(call, regions, vec![input], None).unwrap().to_vec();
            let outputs = output_indices.iter().map(|&index| outputs[index]).collect::<Vec<_>>();
            let output_count = outputs.len();
            builder
                .build::<Vec<Constant>, Vec<Constant>>(outputs, vec![Placeholder], vec![Placeholder; output_count])
                .unwrap()
        };
        assert_eq!(
            program(&[0, 1]).pruned_for_lowering(None, LoweringRules::builtin()).unwrap().to_string(),
            indoc! {"
                lambda %0:f32[4] .
                let %1:f32[4], %2:f32[4] = call [devices=[1]] %0 [
                    callee={
                        lambda %0:f32[4] .
                        let %1:f32[4] = place [target=device(1)] %0
                        in (%0, %1)
                    },
                ]
                in (%1, %2)"},
        );
        assert_eq!(
            program(&[0]).pruned_for_lowering(None, LoweringRules::builtin()).unwrap().to_string(),
            indoc! {"
                lambda %0:f32[4] .
                let %1:f32[4] = call %0 [
                    callee={
                        lambda %0:f32[4] .
                        in (%0)
                    },
                ]
                in (%1)"},
        );
    }

    #[test]
    fn test_program_contains_unresolved_state() {
        let stateful =
            |extended| scalar_linear_region(&ArrayType::scalar(DataType::F32), extended, add_reference_state);

        // State in the dormant transpose region of a `linear_call` is never lowered, unlike state in its forward
        // region, and neither is state in the body of a scan that admits no iteration, unlike state in one that
        // iterates.
        assert!(
            !linear_call_program(&stateful(false), &stateful(true))
                .contains_unresolved_state(None, LoweringRules::builtin()),
        );
        assert!(
            linear_call_program(&stateful(true), &stateful(false))
                .contains_unresolved_state(None, LoweringRules::builtin()),
        );
        assert!(!stateful_scan_program(0).contains_unresolved_state(None, LoweringRules::builtin()));
        assert!(stateful_scan_program(1).contains_unresolved_state(None, LoweringRules::builtin()));

        // A named composite replaced for the target platform omits its stateful body on that platform while remaining
        // detected on other platforms.
        let composite_name = "ryft.tests.unresolved_state_composite";
        let named = NamedComposite::new(
            CompositeKey::new(composite_name.to_string(), 1),
            |types: &[Type]| Ok(types.to_vec()),
            |inputs| Ok(vec![inputs[0].clone()]),
        );
        let registration =
            CustomRuleRegistration::new(CustomRuleDefinition::new("stateful").with_named_composite(named));
        let body = stateful(true);
        let mut builder = ProgramBuilder::<Constant, Operation>::new();
        let input = builder.add_input(ArrayType::scalar(DataType::F32).into());
        let body_region = builder.import_region(body.entry_region_ref());
        let output = builder
            .add_instruction(
                Operation::Composite(CompositeOperation::new(registration.reference())),
                vec![body_region],
                vec![input, input],
                None,
            )
            .unwrap()[0];
        let program = builder
            .build::<Vec<Constant>, Vec<Constant>>(vec![output], vec![Placeholder], vec![Placeholder])
            .unwrap();
        let rules = LoweringRules::default()
            .with_named_composite_rule(composite_name.to_string(), Arc::new(SquareLoweringRule { platform: "cpu" }));
        assert!(!program.contains_unresolved_state(Some("cpu"), &rules));
        assert!(program.contains_unresolved_state(Some("cuda"), &rules));
    }

    #[test]
    fn test_program_contains_unresolved_references() {
        let stateful =
            |extended| scalar_linear_region(&ArrayType::scalar(DataType::F32), extended, add_reference_state);

        // References in the dormant transpose region of a `linear_call` are never lowered, unlike references in its
        // forward region, and neither are references in the body of a scan that admits no iteration.
        assert!(
            !linear_call_program(&stateful(false), &stateful(true))
                .contains_unresolved_references(None, LoweringRules::builtin()),
        );
        assert!(
            linear_call_program(&stateful(true), &stateful(false))
                .contains_unresolved_references(None, LoweringRules::builtin()),
        );
        assert!(!stateful_scan_program(0).contains_unresolved_references(None, LoweringRules::builtin()));
        assert!(stateful_scan_program(1).contains_unresolved_references(None, LoweringRules::builtin()));

        // A named composite replaced for the target platform omits its reference-bearing body on that platform while
        // remaining detected on other platforms.
        let composite_name = "ryft.tests.unresolved_references_composite";
        let named = NamedComposite::new(
            CompositeKey::new(composite_name.to_string(), 1),
            |types: &[Type]| Ok(types.to_vec()),
            |inputs| Ok(vec![inputs[0].clone()]),
        );
        let registration =
            CustomRuleRegistration::new(CustomRuleDefinition::new("references").with_named_composite(named));
        let body = stateful(true);
        let mut builder = ProgramBuilder::<Constant, Operation>::new();
        let input = builder.add_input(ArrayType::scalar(DataType::F32).into());
        let body_region = builder.import_region(body.entry_region_ref());
        let output = builder
            .add_instruction(
                Operation::Composite(CompositeOperation::new(registration.reference())),
                vec![body_region],
                vec![input, input],
                None,
            )
            .unwrap()[0];
        let program = builder
            .build::<Vec<Constant>, Vec<Constant>>(vec![output], vec![Placeholder], vec![Placeholder])
            .unwrap();
        let rules = LoweringRules::default()
            .with_named_composite_rule(composite_name.to_string(), Arc::new(SquareLoweringRule { platform: "cpu" }));
        assert!(!program.contains_unresolved_references(Some("cpu"), &rules));
        assert!(program.contains_unresolved_references(Some("cuda"), &rules));
    }

    #[test]
    fn test_program_contains_unresolved_references_without_ordered_state() {
        // A program that forwards a reference input to its output declares no ordered state, but still leaves a
        // reference value in the regions that lowering emits.
        let mut builder = ProgramBuilder::<Constant, Operation>::new();
        let reference = builder.add_input(Type::Reference(ReferenceType::new(ArrayType::scalar(DataType::F32))));
        let program = builder
            .build::<Vec<Constant>, Vec<Constant>>(vec![reference], vec![Placeholder], vec![Placeholder])
            .unwrap();
        assert!(program.contains_unresolved_references(None, LoweringRules::builtin()));
        assert!(!program.contains_unresolved_state(None, LoweringRules::builtin()));
    }

    #[test]
    fn test_program_has_placement_requests() {
        let sharding = |axis_type: MeshAxisType| {
            let mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, axis_type).unwrap()]).unwrap();
            Sharding::new(mesh, vec![ShardingDimension::sharded(["x"])]).unwrap()
        };
        let (auto_sharding, explicit_sharding) = (sharding(MeshAxisType::Auto), sharding(MeshAxisType::Explicit));
        let device = Device::new(0, 0);
        let has_requests = |traced: TracedProgram<ArrayType, ArrayType>| {
            (
                traced.has_placement_requests(None, LoweringRules::builtin(), true),
                traced.has_placement_requests(None, LoweringRules::builtin(), false),
            )
        };

        // A `place` with a device target and a `constrain_sharding` always count.
        let placed = trace(|x: ArrayTracer| x.place(&device, None).unwrap(), test_vector_type(4)).unwrap();
        assert_eq!(has_requests(placed), (true, true));
        let constrained =
            trace(|x: ArrayTracer| x.constrain_sharding(&auto_sharding).unwrap(), test_vector_type(4)).unwrap();
        assert_eq!(has_requests(constrained), (true, true));

        // A `place` with an in-place target names no devices, so it counts only among the memory requests.
        let moved = trace(|x: ArrayTracer| x.place(&Memory::Host { pinned: true }, None).unwrap(), test_vector_type(4))
            .unwrap();
        assert_eq!(has_requests(moved), (true, false));

        // A `place` without a target, a `reshard`, and operations that place nothing request no placement.
        let kept = trace(|x: ArrayTracer| x.place(&None::<Placement>, None).unwrap(), test_vector_type(4)).unwrap();
        assert_eq!(has_requests(kept), (false, false));
        let resharded = trace(|x: ArrayTracer| x.reshard(&explicit_sharding).unwrap(), test_vector_type(4)).unwrap();
        assert_eq!(has_requests(resharded), (false, false));
        let computed = trace(|x: ArrayTracer| x.sin().unwrap(), test_vector_type(4)).unwrap();
        assert_eq!(has_requests(computed), (false, false));
    }

    #[test]
    fn test_program_output_sharding_sources() {
        let mesh = DeviceMesh::new(
            LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Auto).unwrap()]).unwrap(),
            vec![Device::new(0, 0), Device::new(1, 0)],
        )
        .unwrap();
        let split = Sharding::new(mesh.logical_mesh().clone(), vec![ShardingDimension::sharded(["x"])]).unwrap();
        let replicated = Sharding::replicated(mesh.logical_mesh().clone(), 1);
        let vector_type = test_vector_type(4);

        // An output that a `place` produces, also through an operation that returns its input unchanged, has the
        // placement of the target, an output that returns an input is placed where that input enters, and the
        // program determines no sharding for an output that it computes.
        let target = Placement::new(mesh.clone(), split.clone()).unwrap();
        let traced: TracedProgram<ArrayType, (ArrayType, ArrayType, ArrayType)> = trace(
            move |x: ArrayTracer| {
                let placed = x.place(&target, None).unwrap().stop_gradient().unwrap();
                let computed = x.sin().unwrap();
                (placed, x, computed)
            },
            vector_type.clone(),
        )
        .unwrap();
        assert_eq!(
            traced.output_sharding_sources(3, |constant| constant.sharding().clone()),
            vec![Some(OutputShardingSource::Determined(split.clone())), Some(OutputShardingSource::Input(0)), None],
        );
        assert_eq!(
            traced.output_sharding_sources(1, |constant| constant.sharding().clone()),
            vec![Some(OutputShardingSource::Determined(split.clone()))],
        );

        // An output that returns a session constant is placed as the hidden input that supplies it, whose sharding
        // the caller provides.
        let client = cpu_client(1);
        let session = Session::builder().client(client).build().unwrap();
        let constant = RetainedArray::new(&f32_scalar(&session, &domain_mesh(client, "x", 1), 2.0));
        let mut builder = ProgramBuilder::<Constant, Operation>::new();
        let output = builder.add_constant(Constant::Session(constant));
        let program = builder.build::<Vec<Constant>, Vec<Constant>>(vec![output], vec![], vec![Placeholder]).unwrap();
        assert_eq!(
            program.output_sharding_sources(1, |_| split.clone()),
            vec![Some(OutputShardingSource::Determined(split.clone()))],
        );

        // The boundary of the callee `f(x) = (x, x)` takes precedence over its body. An output of a call with a
        // sharding override has that override, and an output that returns a callee input is placed where the executable
        // of the callee places that input, which is replicated over the mesh that the call names. The same output of a
        // call that names no devices is followed back to the input of the call.
        let callee = {
            let mut builder = ProgramBuilder::<Constant, Operation>::new();
            let input = builder.add_input(vector_type.clone().into());
            Arc::new(builder.build(vec![input, input], vec![Placeholder], vec![Placeholder; 2]).unwrap())
        };
        let mut builder = ProgramBuilder::<Constant, Operation>::new();
        let input = builder.add_input(vector_type.into());
        let regions = vec![builder.intern_callee(&callee, None).unwrap()];
        let call = CallOperation::new(0).with_boundary(Some(&mesh), Vec::new(), vec![Some(split.clone())]);
        let placed =
            builder.add_instruction(Operation::Call(call), regions.clone(), vec![input], None).unwrap().to_vec();
        let call = Operation::Call(CallOperation::new(0));
        let followed = builder.add_instruction(call, regions, vec![input], None).unwrap()[1];
        let program = builder
            .build::<Vec<Constant>, Vec<Constant>>(
                vec![placed[0], placed[1], followed],
                vec![Placeholder],
                vec![Placeholder; 3],
            )
            .unwrap();
        assert_eq!(
            program.output_sharding_sources(3, |constant| constant.sharding().clone()),
            vec![
                Some(OutputShardingSource::Determined(split)),
                Some(OutputShardingSource::Determined(replicated)),
                Some(OutputShardingSource::Input(0)),
            ],
        );
    }

    #[test]
    fn test_program_output_sharding_sources_follow_operations_that_keep_the_placement_of_their_input() {
        let client = cpu_client(2);
        let session = Session::builder().client(client).build().unwrap();
        let mesh = two_device_mesh(client, MeshAxisType::Auto);
        let split = Sharding::new(mesh.logical_mesh().clone(), vec![ShardingDimension::sharded(["x"])]).unwrap();
        let replicated = Sharding::replicated(mesh.logical_mesh().clone(), 1);
        let vector_type = test_vector_type(4);
        let input = Array::from_host_buffer(
            &session,
            vector_type.clone(),
            mesh.clone(),
            Some(replicated),
            values_to_bytes(&[1f32, 2.0, 3.0, 4.0]),
        )
        .unwrap();
        let target = Placement::new(mesh.clone(), split.clone()).unwrap();

        // Every operation that returns its input together with its placement keeps the split that a preceding `place`
        // gives its input along an auto mesh axis, which the type of the output does not record, so that the output
        // of the program is split as well (refer to `ProgramLoweringAnalysisExtension::output_sharding_sources`).
        let operations: [(&str, fn(ArrayCompilationTracer) -> ArrayCompilationTracer); 5] = [
            ("place without a target", |x| x.place(&None::<Placement>, None).unwrap()),
            ("place with an in-place target", |x| x.place(&Memory::Host { pinned: true }, None).unwrap()),
            ("transfer_to_memory", |x| x.transfer_to_memory(Memory::Host { pinned: true }).unwrap()),
            ("stop_gradient", |x| x.stop_gradient().unwrap()),
            ("tag", |x| x.tag("tagged").unwrap()),
        ];
        for (name, operation) in operations {
            let function: CompiledFunction<ArrayType, ArrayType> = compile(
                |x: ArrayCompilationTracer| operation(x.place(&target, None).unwrap()),
                vector_type.clone(),
                &session,
                CompilationOptions::new(mesh.clone()),
            )
            .unwrap();
            let program = function.source_program().program();
            assert_eq!(
                (name, program.output_sharding_sources(1, |constant| constant.sharding().clone())),
                (name, vec![Some(OutputShardingSource::Determined(split.clone()))]),
            );
            let output = function.executable().execute(&session, input.clone()).unwrap();
            assert_eq!((name, output.sharding()), (name, &split));
        }
    }

    #[test]
    fn test_program_unread_logical_inputs() {
        // The program reads its public input and capture 0, and refers to capture 1 without reading it.
        let vector_type = test_vector_type(4);
        let captured = |index: usize| Constant::Captured(CaptureReference::new(index, vector_type.clone().into()));
        let mut builder = ProgramBuilder::<Constant, Operation>::new();
        let input = builder.add_input(vector_type.clone().into());
        let capture = builder.add_constant(captured(0));
        builder.add_constant(captured(1));
        let output = builder.add_instruction(AddOperation::new(), Vec::new(), vec![input, capture], None).unwrap()[0];
        let program = builder
            .build::<Vec<Constant>, Vec<Constant>>(vec![output], vec![Placeholder], vec![Placeholder])
            .unwrap();
        let dynamic_type = ArrayType::new(DataType::F32, Shape::new(vec![dynamic_dimension("n", Some(4))]));

        // The logical inputs are the two captures of the program, one session constant, and one public input.
        let unread = |public_type: &ArrayType, unread_public_inputs: &[bool], state_inputs: &[usize]| {
            let logical_input_types =
                [vector_type.clone(), vector_type.clone(), vector_type.clone(), public_type.clone()];
            program.unread_logical_inputs(
                &logical_input_types,
                3,
                1,
                unread_public_inputs,
                state_inputs,
                RegionReadAnalysis::new(None, LoweringRules::builtin()),
            )
        };

        // A capture that no emitted region reads and a public input that the caller flags are unread, while the
        // session constant counts as read.
        assert_eq!(unread(&vector_type, &[true], &[]), vec![false, true, false, true]);

        // Only a static input outside the reference states can be omitted, and without flags every public input is
        // read.
        assert_eq!(unread(&vector_type, &[true], &[3]), vec![false, true, false, false]);
        assert_eq!(unread(&dynamic_type, &[true], &[]), vec![false, true, false, false]);
        assert_eq!(unread(&vector_type, &[], &[]), vec![false, true, false, false]);
    }

    #[test]
    fn test_program_entry_boundary() {
        // The program `f(x, y) = x + x` never reads `y`.
        let vector_type = test_vector_type(4);
        let mut builder = ProgramBuilder::<Constant, Operation>::new();
        let input = builder.add_input(vector_type.clone().into());
        builder.add_input(vector_type.clone().into());
        let output = builder.add_instruction(AddOperation::new(), Vec::new(), vec![input, input], None).unwrap()[0];
        let program = builder
            .build::<Vec<Constant>, Vec<Constant>>(vec![output], vec![Placeholder; 2], vec![Placeholder])
            .unwrap();
        let input_types = vec![vector_type.clone(); 2];
        let output_types = vec![vector_type.clone()];
        let no_constants = || ProgramSessionConstants { inputs: vec![], forwarded: vec![] };
        let options = LoweringOptions::new().with_reference_bindings(Vec::new(), vec![true, false], vec![false, true]);
        let boundary = |logical_input_shardings: &[Option<Sharding>], output_shardings: &[Option<Sharding>]| {
            ProgramLoweringAnalysisExtension::entry_boundary(
                &[(None, &program)],
                " @main ",
                no_constants(),
                &[],
                &input_types,
                &output_types,
                logical_input_shardings,
                output_shardings,
                &[],
                &options,
            )
        };

        // The function name loses its surrounding whitespace and its symbol prefix, the donated input aliases the
        // output of its type, and the unread static input has no executable slot.
        let entry = boundary(&[None, None], &[None]).unwrap();
        assert_eq!(entry.function_name, "main");
        assert_eq!(entry.aliases, HashMap::from([(0, InputAlias::Output(0))]));
        assert_eq!(entry.logical_input_types, input_types);
        assert_eq!(entry.executable_input_types, vec![vector_type.clone()]);

        // The shardings must cover every logical input and every output.
        let mismatch = |side, expected| CompilationError::ShardingCountMismatch { side, expected, actual: 0 };
        assert_eq!(boundary(&[], &[None]).err(), Some(Error::Compilation(mismatch(BoundarySide::Input, 2))));
        assert_eq!(boundary(&[None, None], &[]).err(), Some(Error::Compilation(mismatch(BoundarySide::Output, 1))));

        // The trailing capture types must be the types of the session constants.
        let client = cpu_client(1);
        let session = Session::builder().client(client).build().unwrap();
        let constant = RetainedArray::new(&f32_scalar(&session, &domain_mesh(client, "x", 1), 2.0));
        let constant_type = constant.r#type().into_owned();
        let mut builder = ProgramBuilder::<Constant, Operation>::new();
        let output = builder.add_constant(Constant::Session(constant.clone()));
        let program = builder.build::<Vec<Constant>, Vec<Constant>>(vec![output], vec![], vec![Placeholder]).unwrap();
        let session_constants = ProgramSessionConstants { inputs: vec![constant.into()], forwarded: vec![] };
        assert_eq!(
            ProgramLoweringAnalysisExtension::entry_boundary(
                &[(None, &program)],
                "main",
                session_constants,
                &[],
                &[],
                &[constant_type],
                &[],
                &[None],
                &[],
                &LoweringOptions::new(),
            )
            .err(),
            Some(Error::from(ProgramError::MalformedProgram(
                "the trailing capture types of the entry function must be the types of its 1 session constant(s)"
                    .to_string(),
            ))),
        );
    }

    #[test]
    fn test_program_lower_inline() {
        let array_type = test_vector_type(2);
        let program =
            trace(|(left, right): (ArrayTracer, ArrayTracer)| left * right, (array_type.clone(), array_type.clone()))
                .unwrap();
        let context = MlirContext::new();
        let location = context.unknown_location();
        let module = context.module(location).unwrap();
        let tensor_type = array_type.lower(&context, location).unwrap();
        let block = context.block(&[(tensor_type, location), (tensor_type, location)]);
        {
            let left = block.argument(0).unwrap().as_ref();
            let right = block.argument(1).unwrap().as_ref();
            let mut block_ref = block.as_ref();
            let mut lowering_context: LoweringContext =
                LoweringContext::new(ProgramLoweringContext::new(), block_ref, location.as_ref());
            let outputs = program.lower_inline(&mut lowering_context, &[left, right]).unwrap();
            let multiply = block.operations().unwrap().next().unwrap().unwrap();
            assert_eq!(outputs, vec![multiply.result(0).unwrap().as_ref()]);
            block_ref.append_operation(func::r#return(outputs.as_slice(), location).unwrap()).unwrap();
        }

        // An unlinked block renders none of its values, so the lowered block is rendered as the body of a function.
        let mut region = context.region();
        region.append_block(block).unwrap();
        let attributes = func::FuncAttributes {
            arguments: vec![tensor_type.into(), tensor_type.into()],
            results: vec![tensor_type.into()],
            ..Default::default()
        };
        let function = func::func("main", attributes, region, location).unwrap();
        module.body().unwrap().append_operation(function).unwrap();
        assert_eq!(
            module.to_string(),
            indoc! {"
                module {
                  func.func @main(%arg0: tensor<2xf32>, %arg1: tensor<2xf32>) -> tensor<2xf32> {
                    %0 = stablehlo.multiply %arg0, %arg1 : tensor<2xf32>
                    return %0 : tensor<2xf32>
                  }
                }
            "},
        );
    }

    #[test]
    fn test_program_lower_inline_rejects_input_count_mismatch() {
        let program = trace(|x: ArrayTracer| x.sin().unwrap(), test_vector_type(2)).unwrap();
        let context = MlirContext::new();
        let location = context.unknown_location();
        let block = context.block_with_no_arguments();
        let mut lowering_context: LoweringContext =
            LoweringContext::new(ProgramLoweringContext::new(), block.as_ref(), location.as_ref());
        let result = program.lower_inline(&mut lowering_context, &[]);
        assert_eq!(result.err(), Some(Error::from(ProgramError::InvalidInputCount { expected: 1, actual: 0 })));
        assert!(block.is_empty());
    }

    #[test]
    fn test_region_ref_instruction_boundary_types() {
        let vector_type = test_vector_type(4);
        let mut builder = ProgramBuilder::<Constant, Operation>::new();
        let left = builder.add_input(vector_type.clone().into());
        let right = builder.add_input(vector_type.clone().into());
        let output = builder.add_instruction(AddOperation::new(), Vec::new(), vec![left, right], None).unwrap()[0];
        let program = builder
            .build::<Vec<Constant>, Vec<Constant>>(vec![output], vec![Placeholder; 2], vec![Placeholder])
            .unwrap();
        let entry = program.entry_region_ref();
        assert_eq!(
            entry.instruction_boundary_types(&entry.instructions()[0]),
            (vec![Type::Array(vector_type.clone()); 2], vec![Type::Array(vector_type)]),
        );
    }

    #[test]
    fn test_region_ref_emitted_regions() {
        let vector = test_vector_type(4);
        let callee = Arc::new(unproject_plain_program(neg_branch(vector.clone())));
        let mut builder = ProgramBuilder::<Constant, Operation>::new();
        let input = builder.add_input(vector.into());
        let first = add_call(&mut builder, &callee, vec![input]);
        let second = add_call(&mut builder, &callee, vec![first]);
        let program = builder
            .build::<Vec<Constant>, Vec<Constant>>(vec![second], vec![Placeholder], vec![Placeholder])
            .unwrap();
        let entry = program.entry_region_ref();
        let shared = entry.instructions()[0].regions()[0];
        assert_eq!(entry.instructions()[1].regions(), &[shared]);
        assert_eq!(
            entry
                .emitted_regions(None, LoweringRules::builtin(), CallTraversal::Enter)
                .map(RegionRef::id)
                .collect::<Vec<_>>(),
            vec![entry.id(), shared],
        );
        assert_eq!(
            entry
                .emitted_regions(None, LoweringRules::builtin(), CallTraversal::Skip)
                .map(RegionRef::id)
                .collect::<Vec<_>>(),
            vec![entry.id()],
        );
    }

    #[test]
    fn test_region_ref_emitted_regions_skips_omitted_regions() {
        // Lowering emits nothing of the body of a scan that admits no iteration, unlike the body of one that iterates.
        let program = stateful_scan_program(0);
        let entry = program.entry_region_ref();
        assert_eq!(
            entry
                .emitted_regions(None, LoweringRules::builtin(), CallTraversal::Enter)
                .map(RegionRef::id)
                .collect::<Vec<_>>(),
            vec![entry.id()],
        );
        let program = stateful_scan_program(1);
        let entry = program.entry_region_ref();
        let body = entry.instructions()[0].regions()[0];
        assert_eq!(
            entry
                .emitted_regions(None, LoweringRules::builtin(), CallTraversal::Enter)
                .map(RegionRef::id)
                .collect::<Vec<_>>(),
            vec![entry.id(), body],
        );
    }

    #[test]
    fn test_region_ref_used_captures() {
        let vector_type = test_vector_type(4);
        let captured = |index: usize| Constant::Captured(CaptureReference::new(index, vector_type.clone().into()));

        // A captured constant counts as a read of its capture only when an instruction input or an output reads it.
        let mut builder = ProgramBuilder::<Constant, Operation>::new();
        let input = builder.add_input(vector_type.clone().into());
        let capture = builder.add_constant(captured(0));
        builder.add_constant(captured(1));
        let output = builder.add_instruction(AddOperation::new(), Vec::new(), vec![input, capture], None).unwrap()[0];
        let program = builder
            .build::<Vec<Constant>, Vec<Constant>>(vec![output], vec![Placeholder], vec![Placeholder])
            .unwrap();
        assert_eq!(
            program.entry_region_ref().used_captures(
                3,
                false,
                &mut RegionReadAnalysis::new(None, LoweringRules::builtin())
            ),
            vec![true, false, false]
        );

        // Only lifted captures are the leading entry inputs.
        let mut builder = ProgramBuilder::<Constant, Operation>::new();
        let first = builder.add_input(vector_type.clone().into());
        builder.add_input(vector_type.clone().into());
        let program = builder
            .build::<Vec<Constant>, Vec<Constant>>(vec![first], vec![Placeholder; 2], vec![Placeholder])
            .unwrap();
        assert_eq!(
            program.entry_region_ref().used_captures(
                2,
                true,
                &mut RegionReadAnalysis::new(None, LoweringRules::builtin())
            ),
            vec![true, false]
        );
        assert_eq!(
            program.entry_region_ref().used_captures(
                2,
                false,
                &mut RegionReadAnalysis::new(None, LoweringRules::builtin())
            ),
            vec![false, false]
        );

        // A capture that only the body of a scan reads is read only when the scan admits an iteration, because
        // lowering otherwise emits nothing of that body.
        let scalar_type = ArrayType::scalar(DataType::F32);
        let body = {
            let mut builder = ProgramBuilder::<Constant, Operation>::new();
            builder.add_input(ArrayType::scalar(DataType::I64).into());
            let carry = builder.add_input(scalar_type.clone().into());
            let capture =
                builder.add_constant(Constant::Captured(CaptureReference::new(0, scalar_type.clone().into())));
            let output =
                builder.add_instruction(AddOperation::new(), Vec::new(), vec![carry, capture], None).unwrap()[0];
            Arc::new(builder.build(vec![output], vec![Placeholder; 2], vec![Placeholder]).unwrap())
        };
        let used_captures = |length: usize| {
            let mut builder = ProgramBuilder::<Constant, Operation>::new();
            let input = builder.add_input(scalar_type.clone().into());
            let regions = vec![builder.intern_callee(&body, None).unwrap()];
            let scan = ScanOperation::<Type>::new(1, length);
            let output = builder.add_instruction(scan, regions, vec![input], None).unwrap()[0];
            let program = builder
                .build::<Vec<Constant>, Vec<Constant>>(vec![output], vec![Placeholder], vec![Placeholder])
                .unwrap();
            program.entry_region_ref().used_captures(
                1,
                false,
                &mut RegionReadAnalysis::new(None, LoweringRules::builtin()),
            )
        };
        assert_eq!(used_captures(0), vec![false]);
        assert_eq!(used_captures(1), vec![true]);
    }

    #[test]
    fn test_region_ref_unread_call_inputs() -> Result<(), Error> {
        // The callee reads a lifted capture and a public input. Its unread public inputs have static and dynamic shapes.
        let vector_type = test_vector_type(4);
        let mut builder = ProgramBuilder::<Constant, Operation>::new();
        let inputs = (0..5).map(|_| builder.add_input(vector_type.clone().into())).collect::<Vec<_>>();
        let dynamic_type = ArrayType::new(DataType::F32, Shape::new(vec![dynamic_dimension("n", Some(4))]));
        builder.add_input(dynamic_type.into());
        let output = builder.add_instruction(AddOperation::new(), Vec::new(), vec![inputs[1], inputs[3]], None)?[0];
        let callee =
            builder.build::<Vec<Constant>, Vec<Constant>>(vec![output], vec![Placeholder; 6], vec![Placeholder])?;
        let region = callee.entry_region_ref();
        let mut analysis = RegionReadAnalysis::new(None, LoweringRules::builtin());
        let keep_unused = region.unread_call_inputs(3, false, &mut analysis);
        assert_eq!(keep_unused.as_deref(), Some([true, false, true, false, false, false].as_slice()));
        let prune_unused = region.unread_call_inputs(3, true, &mut analysis);
        assert_eq!(prune_unused.as_deref(), Some([true, false, true, false, true, false].as_slice()));

        // The analysis caches masks separately for each policy and capture count.
        assert_eq!(region.unread_call_inputs(3, false, &mut analysis), keep_unused);
        assert_eq!(region.unread_call_inputs(3, true, &mut analysis), prune_unused);
        assert_eq!(region.unread_call_inputs(0, false, &mut analysis), None);
        assert_eq!(analysis.unread_call_inputs.len(), 3);
        Ok(())
    }

    #[test]
    fn test_region_ref_visit_atom_reads() {
        let vector_type = test_vector_type(4);
        let visits = |program: &FlatProgram<Session>| {
            let mut visits = Vec::new();
            program
                .entry_region_ref()
                .visit_atom_reads(&mut RegionReadAnalysis::new(None, LoweringRules::builtin()), |id, is_live| {
                    visits.push((id, is_live))
                });
            visits
        };

        // Each instruction input and each output is visited in order, and all of them are live here.
        let mut builder = ProgramBuilder::<Constant, Operation>::new();
        let input = builder.add_input(vector_type.clone().into());
        let output = builder.add_instruction(AddOperation::new(), Vec::new(), vec![input, input], None).unwrap()[0];
        let program = builder.build(vec![output], vec![Placeholder], vec![Placeholder]).unwrap();
        assert_eq!(visits(&program), vec![(input, true), (input, true), (output, true)]);

        // The callee receives three lifted captures and reads only the second of them together with its fourth input,
        // so the call inputs that it passes as the other two captures are dead.
        let callee = {
            let mut builder = ProgramBuilder::<Constant, Operation>::new();
            let inputs = (0..4).map(|_| builder.add_input(vector_type.clone().into())).collect::<Vec<_>>();
            let output =
                builder.add_instruction(AddOperation::new(), Vec::new(), vec![inputs[1], inputs[3]], None).unwrap()[0];
            Arc::new(builder.build(vec![output], vec![Placeholder; 4], vec![Placeholder]).unwrap())
        };
        let mut builder = ProgramBuilder::<Constant, Operation>::new();
        let inputs = (0..4).map(|_| builder.add_input(vector_type.clone().into())).collect::<Vec<_>>();
        let regions = vec![builder.intern_callee(&callee, None).unwrap()];
        let call = Operation::Call(CallOperation::new(3));
        let output = builder.add_instruction(call, regions, inputs.clone(), None).unwrap()[0];
        let program = builder.build(vec![output], vec![Placeholder; 4], vec![Placeholder]).unwrap();
        assert_eq!(
            visits(&program),
            vec![(inputs[0], false), (inputs[1], true), (inputs[2], false), (inputs[3], true), (output, true)],
        );
    }

    #[test]
    fn test_region_placement_requests_for_lowering() {
        // A `place` in the body of a named composite call is a request where lowering emits the body, and not for a
        // target whose backend implementation replaces the whole call (i.e., `ryft.tests.xla_named_square` version 1
        // on CUDA, refer to `omits_regions`), so that the eager placement of the enclosing operation does not read it.
        // The requests are retained for each platform separately.
        let vector_type = test_vector_type(4);
        let other = LogicalMesh::new(vec![MeshAxis::new("other", 2, MeshAxisType::Explicit).unwrap()]).unwrap();
        let other_devices = DeviceMesh::new(other.clone(), vec![Device::new(2, 0), Device::new(3, 0)]).unwrap();
        let placement = Placement::new(other_devices.clone(), Sharding::replicated(other, 1)).unwrap();
        let body = {
            let mut builder = ProgramBuilder::<Constant, Operation>::new();
            let input = builder.add_input(vector_type.clone().into());
            let operation = PlaceOperation::new(PlacementRequest::from(placement), None);
            let output = builder.add_instruction(operation, Vec::new(), vec![input], None).unwrap()[0];
            Arc::new(builder.build(vec![output], vec![Placeholder], vec![Placeholder]).unwrap())
        };
        let key = CompositeKey::new("ryft.tests.xla_named_square".to_string(), 1);
        let named = NamedComposite::new(key, |types: &[Type]| Ok(types.to_vec()), |inputs| Ok(vec![inputs[0].clone()]));
        let rules = CustomRuleRegistration::new(CustomRuleDefinition::new("placing").with_named_composite(named));
        let mut builder = ProgramBuilder::<Constant, Operation>::new();
        let input = builder.add_input(vector_type.into());
        let operation = Operation::Composite(CompositeOperation::new(rules.reference()));
        let regions = vec![builder.intern_callee(&body, None).unwrap()];
        let output = builder.add_instruction(operation, regions, vec![input], None).unwrap()[0];
        let program = builder.build::<Vec<Constant>, Vec<Constant>>(vec![output], vec![Placeholder], vec![Placeholder]);
        let program = program.unwrap();
        let lowering_rules = test_lowering_rules();
        let requests = |target_platform| {
            RegionPlacementRequests::for_lowering(program.entry_region_ref(), target_platform, &lowering_rules)
                .requests()
                .to_vec()
        };
        let placed = vec![(RequestedPlacement::Devices(other_devices), PLACE_OPERATION_NAME)];
        assert_eq!(requests(None), placed);
        assert_eq!(requests(Some("cuda")), vec![]);
        assert_eq!(requests(Some("cpu")), placed);
        assert_eq!(requests(Some("cuda")), vec![]);
    }

    #[test]
    fn test_region_placement_requests_for_lowering_of_nested_calls() {
        // `f(x) = place(x, CPU 0)` wrapped in 40 functions that each call the previous one. The call of each wrapper
        // names devices because the request in the innermost callee does, which the analysis of a wrapper reads from
        // the facts of its callee that it derives in the same pass over the pruned program, rather than by analyzing
        // the callee of every nested call again, which took time exponential in the depth of the nesting (i.e., about
        // 4.5 seconds for 20 wrappers in a debug build), and would not finish for these 40. Staging nests as deeply as
        // the functions do, so the test runs on a thread with a larger stack.
        let depth = 40;
        let requests = std::thread::Builder::new()
            .stack_size(256 << 20)
            .spawn(move || {
                let device = Device::new(0, 0);
                let mesh = DeviceMesh::new(LogicalMesh::single_device(), vec![device]).unwrap();
                let scalar_type = ArrayType::scalar(DataType::F32);
                let options = CompilationOptions::new(mesh.clone());
                let placing = |x: ArrayCompilationTracer| x.place(&device, None).unwrap();
                let mut function: StagedFunction<ArrayType, ArrayType> =
                    stage(placing, scalar_type.clone(), options.clone()).unwrap();
                for _ in 0..depth {
                    function = stage(
                        |x: ArrayCompilationTracer| function.call(x).unwrap(),
                        scalar_type.clone(),
                        options.clone(),
                    )
                    .unwrap();
                }
                let program = function.source_program().program();
                let requested =
                    RegionPlacementRequests::for_lowering(program.entry_region_ref(), None, LoweringRules::builtin())
                        .requested_mesh();
                assert_eq!(requested.unwrap().map(|(requested, _)| requested), Some(mesh.clone()));
                assert_eq!(
                    program.pruned_for_lowering(None, LoweringRules::builtin()).unwrap().to_string(),
                    program.to_string()
                );
                (
                    mesh,
                    RegionPlacementRequests::for_lowering(program.entry_region_ref(), None, LoweringRules::builtin())
                        .requests()
                        .to_vec(),
                )
            })
            .unwrap()
            .join()
            .unwrap();
        let (mesh, requests) = requests;
        assert_eq!(requests.len(), depth + 1);
        assert_eq!(requests[0], (RequestedPlacement::Devices(mesh.clone()), CALL_OPERATION_NAME));
        assert_eq!(requests[depth], (RequestedPlacement::Devices(mesh), PLACE_OPERATION_NAME));
        assert!(requests[1..depth].iter().all(|request| *request == requests[0]));
    }

    #[test]
    fn test_region_placement_requests_for_lowering_skips_the_bodies_of_scans_without_iterations() {
        // A `place` in the body of a scan is a request when the length of the scan admits an iteration, and not on any
        // target when its length is zero, because lowering then emits nothing of its body (refer to `omits_regions`).
        let vector_type = test_vector_type(4);
        let elsewhere = Device::new(1, 0);
        let body = {
            let mut builder = ProgramBuilder::<Constant, Operation>::new();
            builder.add_input(ArrayType::scalar(DataType::I64).into());
            let carry = builder.add_input(vector_type.clone().into());
            let operation = PlaceOperation::new(PlacementRequest::from(elsewhere), None);
            let output = builder.add_instruction(operation, Vec::new(), vec![carry], None).unwrap()[0];
            Arc::new(builder.build(vec![output], vec![Placeholder; 2], vec![Placeholder]).unwrap())
        };
        let program = |length: usize| {
            let mut builder = ProgramBuilder::<Constant, Operation>::new();
            let input = builder.add_input(vector_type.clone().into());
            let regions = vec![builder.intern_callee(&body, None).unwrap()];
            let scan = ScanOperation::<Type>::new(1, length);
            let output = builder.add_instruction(scan, regions, vec![input], None).unwrap()[0];
            builder
                .build::<Vec<Constant>, Vec<Constant>>(vec![output], vec![Placeholder], vec![Placeholder])
                .unwrap()
        };
        let requests = |length, target_platform| {
            RegionPlacementRequests::for_lowering(
                program(length).entry_region_ref(),
                target_platform,
                LoweringRules::builtin(),
            )
            .requests()
            .to_vec()
        };
        let device_mesh = DeviceMesh::new(LogicalMesh::single_device(), vec![elsewhere]).unwrap();
        let placed = vec![(RequestedPlacement::Devices(device_mesh), PLACE_OPERATION_NAME)];
        assert_eq!(requests(0, None), vec![]);
        assert_eq!(requests(0, Some("cpu")), vec![]);
        assert_eq!(requests(1, None), placed);
        assert_eq!(requests(1, Some("cpu")), placed);
    }

    #[test]
    fn test_region_placement_requests_requested_mesh() {
        let vector_type = test_vector_type(4);
        let first = Device::new(0, 0);
        let second = Device::new(1, 0);
        let device_mesh = |device: Device| DeviceMesh::new(LogicalMesh::single_device(), vec![device]).unwrap();
        let program = |targets: Vec<PlacementRequest>| {
            let mut builder = ProgramBuilder::<Constant, Operation>::new();
            let mut value = builder.add_input(vector_type.clone().into());
            for target in targets {
                value = builder
                    .add_instruction(PlaceOperation::new(target, None), Vec::new(), vec![value], None)
                    .unwrap()[0];
            }
            builder
                .build::<Vec<Constant>, Vec<Constant>>(vec![value], vec![Placeholder], vec![Placeholder])
                .unwrap()
        };
        let requested = |program: &FlatProgram<Session>| {
            RegionPlacementRequests::for_lowering(program.entry_region_ref(), None, LoweringRules::builtin())
                .requested_mesh()
                .map(|requested| requested.map(|(mesh, _)| mesh))
        };
        let memory = PlacementRequest::InPlace { memory: Some(Memory::Device), layout: None };

        // A request that only moves a value to another memory names no devices, and requests that name the same
        // devices form one mesh, which a device target names as the canonical mesh of that device.
        assert_eq!(requested(&program(vec![memory.clone()])), Ok(None));
        assert_eq!(
            requested(&program(vec![memory, PlacementRequest::from(first), PlacementRequest::from(first)])),
            Ok(Some(device_mesh(first))),
        );

        // Requests that name different devices do not form one mesh.
        assert_eq!(
            requested(&program(vec![PlacementRequest::from(first), PlacementRequest::from(second)])),
            Err(Error::Lowering(LoweringError::UnsupportedOperation {
                operation: PLACE_OPERATION_NAME.to_string(),
                reason: "it requests a placement onto the devices [1], while another placement request of the same \
                         program names the devices [0], and the two do not form one mesh"
                    .to_string(),
            })),
        );

        // A device target and a named mesh of the same device select the named mesh in either order, and a device
        // target of an input that is tracked over a mesh of one device keeps that logical mesh, as the type rule of
        // `place` does.
        let named = LogicalMesh::new(vec![MeshAxis::new("named", 1, MeshAxisType::Explicit).unwrap()]).unwrap();
        let named_mesh = DeviceMesh::new(named.clone(), vec![second]).unwrap();
        let named_target =
            PlacementRequest::from(Placement::new(named_mesh.clone(), Sharding::replicated(named.clone(), 1)).unwrap());
        for targets in [
            vec![named_target.clone(), PlacementRequest::from(second)],
            vec![PlacementRequest::from(second), named_target.clone()],
        ] {
            assert_eq!(requested(&program(targets)), Ok(Some(named_mesh.clone())));
        }
        let mut builder = ProgramBuilder::<Constant, Operation>::new();
        let named_type = vector_type.clone().with_sharding(Sharding::replicated(named, 1)).unwrap();
        let input = builder.add_input(named_type.into());
        let output = builder
            .add_instruction(PlaceOperation::new(PlacementRequest::from(second), None), Vec::new(), vec![input], None)
            .unwrap()[0];
        let program = builder
            .build::<Vec<Constant>, Vec<Constant>>(vec![output], vec![Placeholder], vec![Placeholder])
            .unwrap();
        assert_eq!(requested(&program), Ok(Some(named_mesh)));
    }

    #[test]
    fn test_merge_requested_placement() {
        let canonical = DeviceMesh::new(LogicalMesh::single_device(), vec![Device::new(0, 0)]).unwrap();
        let named = |name: &str| {
            let mesh = LogicalMesh::new(vec![MeshAxis::new(name, 1, MeshAxisType::Explicit).unwrap()]).unwrap();
            DeviceMesh::new(mesh, vec![Device::new(0, 0)]).unwrap()
        };
        let (first_named, second_named) = (named("first"), named("second"));
        let elsewhere = DeviceMesh::new(LogicalMesh::single_device(), vec![Device::new(1, 0)]).unwrap();

        // The first request that names devices is recorded with the name of its operation.
        let mut requested = None;
        assert_eq!(merge_requested_placement(&mut requested, Cow::Borrowed(&canonical), PLACE_OPERATION_NAME), Ok(()));
        assert_eq!(requested, Some((Cow::Borrowed(&canonical), PLACE_OPERATION_NAME)));

        // A named mesh of the same device replaces the canonical mesh and is kept when the canonical mesh or another
        // named mesh of that device follows it.
        assert_eq!(merge_requested_placement(&mut requested, Cow::Borrowed(&first_named), CALL_OPERATION_NAME), Ok(()));
        assert_eq!(requested, Some((Cow::Borrowed(&first_named), CALL_OPERATION_NAME)));
        assert_eq!(merge_requested_placement(&mut requested, Cow::Borrowed(&canonical), PLACE_OPERATION_NAME), Ok(()));
        assert_eq!(
            merge_requested_placement(&mut requested, Cow::Borrowed(&second_named), PLACE_OPERATION_NAME),
            Ok(()),
        );
        assert_eq!(requested, Some((Cow::Borrowed(&first_named), CALL_OPERATION_NAME)));

        // A request that names other devices does not form one mesh with the recorded request, which is kept.
        assert_eq!(
            merge_requested_placement(&mut requested, Cow::Borrowed(&elsewhere), PLACE_OPERATION_NAME),
            Err(Error::Lowering(LoweringError::UnsupportedOperation {
                operation: PLACE_OPERATION_NAME.to_string(),
                reason: "it requests a placement onto the devices [1], while another placement request of the same \
                         program names the devices [0], and the two do not form one mesh"
                    .to_string(),
            })),
        );
        assert_eq!(requested, Some((Cow::Borrowed(&first_named), CALL_OPERATION_NAME)));
    }

    #[test]
    fn test_entry_output_shardings() {
        let mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Explicit).unwrap()]).unwrap();
        let sharded = |dimension: ShardingDimension| Sharding::new(mesh.clone(), vec![dimension]).unwrap();
        let split = sharded(ShardingDimension::sharded(["x"]));
        let replicated = sharded(ShardingDimension::replicated());
        let open = sharded(ShardingDimension::unconstrained());
        let plain_type = test_vector_type(4);
        let split_type = plain_type.clone().with_sharding(split.clone()).unwrap();

        // Output sharding overrides are used whatever the program and the output types state, with their unconstrained
        // dimensions replicated.
        assert_eq!(
            entry_output_shardings(
                std::slice::from_ref(&split_type),
                Some(std::slice::from_ref(&open)),
                &[Some(OutputShardingSource::Determined(split.clone()))],
                &[],
            ),
            Ok(vec![Some(replicated.clone())]),
        );

        // Without overrides, an output has the placement that the program determines for it or that of the input
        // that it returns, with its unconstrained dimensions replicated, and otherwise the sharding of its type, if
        // any.
        assert_eq!(
            entry_output_shardings(
                &[plain_type.clone(), plain_type.clone(), plain_type.clone(), split_type, plain_type.clone()],
                None,
                &[
                    Some(OutputShardingSource::Determined(split.clone())),
                    Some(OutputShardingSource::Input(0)),
                    Some(OutputShardingSource::Input(1)),
                    None,
                    None,
                ],
                &[Some(open), None],
            ),
            Ok(vec![Some(split.clone()), Some(replicated.clone()), None, Some(split), None]),
        );

        // A placement that the program gives an output keeps only the reduction state that the output type records.
        let pending = replicated.clone().with_unreduced_axes(["x"]).unwrap();
        let pending_type = plain_type.clone().with_sharding(pending.clone()).unwrap();
        assert_eq!(
            entry_output_shardings(
                &[plain_type, pending_type],
                None,
                &[
                    Some(OutputShardingSource::Determined(pending.clone())),
                    Some(OutputShardingSource::Determined(pending.clone())),
                ],
                &[],
            ),
            Ok(vec![Some(replicated), Some(pending)]),
        );
    }

    #[test]
    fn test_entry_outputs_with_compiler_chosen_placement() {
        let mesh = LogicalMesh::new(vec![
            MeshAxis::new("a", 2, MeshAxisType::Auto).unwrap(),
            MeshAxis::new("m", 2, MeshAxisType::Manual).unwrap(),
        ])
        .unwrap();
        let explicit_mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Explicit).unwrap()]).unwrap();
        let annotation = Sharding::replicated(mesh.clone(), 1);
        let plain_type = test_vector_type(4);
        let open_type = plain_type
            .clone()
            .with_sharding(Sharding::new(mesh, vec![ShardingDimension::unconstrained()]).unwrap())
            .unwrap();
        let open = |output_type: &ArrayType,
                    output_shardings: Option<&[Sharding]>,
                    source: Option<OutputShardingSource>,
                    annotation: Option<Sharding>| {
            entry_outputs_with_compiler_chosen_placement(
                std::slice::from_ref(output_type),
                output_shardings,
                &[source],
                &[annotation],
            )
        };

        // An output is open when its annotation is over a mesh with an auto axis along which the compiler has a choice
        // and nothing fixes its placement.
        assert_eq!(open(&plain_type, None, None, Some(annotation.clone())), vec![true]);
        assert_eq!(open(&plain_type, None, None, Some(Sharding::replicated(explicit_mesh, 1))), vec![false]);
        assert_eq!(open(&plain_type, None, None, None), vec![false]);

        // An output sharding override and a placement that the program gives the output fix it.
        let overrides = Some(std::slice::from_ref(&annotation));
        assert_eq!(open(&plain_type, overrides, None, Some(annotation.clone())), vec![false]);
        let source = Some(OutputShardingSource::Input(0));
        assert_eq!(open(&plain_type, None, source, Some(annotation.clone())), vec![false]);

        // Reduction state and manual variation in the annotation fix it, and so does an unconstrained dimension in the
        // output type, which the runtime placement of the output reads as replicated.
        let unreduced = annotation.clone().with_unreduced_axes(["a"]).unwrap();
        assert_eq!(open(&plain_type, None, None, Some(unreduced)), vec![false]);
        let reduced = annotation.clone().with_reduced_axes(["a"]).unwrap();
        assert_eq!(open(&plain_type, None, None, Some(reduced)), vec![false]);
        let varying = annotation.clone().with_varying_manual_axes(["m"]).unwrap();
        assert_eq!(open(&plain_type, None, None, Some(varying)), vec![false]);
        assert_eq!(open(&open_type, None, None, Some(annotation)), vec![false]);
    }

    #[test]
    fn test_pending_reduction_of_type() {
        let mesh = LogicalMesh::new(vec![
            MeshAxis::new("x", 2, MeshAxisType::Explicit).unwrap(),
            MeshAxis::new("m", 2, MeshAxisType::Manual).unwrap(),
        ])
        .unwrap();
        let unreduced = Sharding::replicated(mesh, 1)
            .with_unreduced_axes(["x", "m"])
            .unwrap()
            .with_unreduced_kind(UnreducedKind::Max)
            .unwrap();
        let unreduced_type = test_vector_type(4).with_sharding(unreduced).unwrap();
        let of_type = |r#type: &Type, bound_manual_axes: &[String]| {
            PendingReduction::of_type(r#type, bound_manual_axes).map(|reduction| (reduction.axes, reduction.kind))
        };
        let axes = |names: &[&str]| names.iter().map(|name| name.to_string()).collect::<BTreeSet<_>>();

        // The pending reduction of a value is over the unreduced axes of its type that no enclosing manual region
        // binds.
        let r#type = Type::Array(unreduced_type.clone());
        assert_eq!(of_type(&r#type, &[]), Some((axes(&["m", "x"]), UnreducedKind::Max)));
        assert_eq!(of_type(&r#type, &["m".to_string()]), Some((axes(&["x"]), UnreducedKind::Max)));
        assert_eq!(of_type(&r#type, &["m".to_string(), "x".to_string()]), None);

        // A type without unreduced axes and a type that is not an array have none.
        assert_eq!(of_type(&Type::Array(test_vector_type(4)), &[]), None);
        assert_eq!(of_type(&Type::Reference(ReferenceType::new(unreduced_type)), &[]), None);
    }

    #[test]
    fn test_pending_reduction_sharding() {
        let mesh = LogicalMesh::new(vec![
            MeshAxis::new("x", 2, MeshAxisType::Explicit).unwrap(),
            MeshAxis::new("y", 2, MeshAxisType::Explicit).unwrap(),
        ])
        .unwrap();
        let reduction = PendingReduction { axes: BTreeSet::from(["x".to_string()]), kind: UnreducedKind::Max };
        let declared =
            |sharding: Sharding| sharding.with_unreduced_axes(["x"]).unwrap().with_unreduced_kind(UnreducedKind::Max);
        let replicated = declared(Sharding::replicated(mesh.clone(), 2)).unwrap();

        // Known dimension shardings are kept when they do not partition a dimension along an axis of the reduction.
        let dimensions = [ShardingDimension::sharded(["y"]), ShardingDimension::replicated()];
        assert_eq!(
            reduction.sharding(&mesh, 2, Some(&dimensions)),
            Ok(declared(Sharding::new(mesh.clone(), dimensions.to_vec()).unwrap()).unwrap()),
        );

        // Dimension shardings that partition along an axis of the reduction, dimension shardings of another rank, and
        // unknown dimension shardings fall back to replication.
        let along_reduction = [ShardingDimension::sharded(["x"]), ShardingDimension::replicated()];
        assert_eq!(reduction.sharding(&mesh, 2, Some(&along_reduction)), Ok(replicated.clone()));
        assert_eq!(reduction.sharding(&mesh, 2, Some(&dimensions[..1])), Ok(replicated.clone()));
        assert_eq!(reduction.sharding(&mesh, 2, None), Ok(replicated));
    }

    #[test]
    fn test_dimensions_along_auto_axes() {
        let mesh = LogicalMesh::new(vec![
            MeshAxis::new("a", 2, MeshAxisType::Auto).unwrap(),
            MeshAxis::new("x", 2, MeshAxisType::Explicit).unwrap(),
        ])
        .unwrap();
        let stated: Rc<[ShardingDimension]> =
            Rc::from(vec![ShardingDimension::sharded(["x"]), ShardingDimension::replicated()]);
        let along = |dimensions: Option<Vec<ShardingDimension>>| {
            dimensions_along_auto_axes(dimensions.map(Rc::from), stated.clone(), &mesh)
        };

        // Dimension shardings that agree with the stated ones once their auto axes are removed are returned, and an
        // unconstrained dimension reads as replicated.
        let split = vec![ShardingDimension::sharded(["x", "a"]), ShardingDimension::sharded(["a"])];
        assert_eq!(along(Some(split.clone())), Rc::from(split));
        let open = vec![ShardingDimension::sharded(["x"]), ShardingDimension::unconstrained()];
        assert_eq!(along(Some(open.clone())), Rc::from(open));

        // Dimension shardings that disagree along an axis that is not an auto axis, dimension shardings of another
        // rank, and unknown dimension shardings give the stated ones.
        assert_eq!(along(Some(vec![ShardingDimension::replicated(), ShardingDimension::sharded(["a"])])), stated);
        assert_eq!(along(Some(vec![ShardingDimension::sharded(["x"])])), stated);
        assert_eq!(along(None), stated);
    }
}
