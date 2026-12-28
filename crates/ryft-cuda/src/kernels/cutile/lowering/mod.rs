//! Deterministic Tile IR over the canonical portable kernel arena.
//!
//! Global windows use bounds-checked element loads, stores, and atomic updates, including completely empty edge
//! windows. Tile values use power-of-two physical shapes. Reductions and prefix scans mask logical padding with the
//! operator identity before combining elements. The `F32` argmax returns an `I32` index. It selects the lowest index
//! among valid NaNs, otherwise the lowest index of the maximum, treating signed zeros as equal. The argmin is the
//! argmax of the negated input.
//!
//! Tile IR extracts only blocks that start at a multiple of their own power-of-two extent. Slices and concatenations
//! therefore join the largest such blocks of their inputs, up to 16 along one axis. A shift limits its amount to the
//! bit width minus one because Tile IR does not define larger amounts.
//!
//! The validity mask of a window excludes its logical tile padding, its elements beyond the enclosing window, and, for
//! a window with [`BoundaryPolicy::Masked`], its elements beyond the end of the array. Reads, writes, and additive
//! updates, including [`TileLoadOperation`](ryft_kernels::TileLoadOperation),
//! [`TileStoreOperation`](ryft_kernels::TileStoreOperation), and
//! [`ReferenceAtomicAddUpdateOperation`](ryft_core::ReferenceAtomicAddUpdateOperation), access memory under that mask,
//! and a [`WindowMaskOperation`](ryft_kernels::WindowMaskOperation) returns the validity mask of a whole or transformed
//! reference view as a Boolean tile whose padding is false. The masked accesses (i.e.,
//! [`MaskedLoadOperation`](ryft_kernels::MaskedLoadOperation),
//! [`MaskedStoreOperation`](ryft_kernels::MaskedStoreOperation),
//! [`MaskedSwapOperation`](ryft_kernels::MaskedSwapOperation), and
//! [`MaskedAtomicAddUpdateOperation`](ryft_kernels::MaskedAtomicAddUpdateOperation)) access memory under the
//! intersection of that mask with their explicit mask, so they never touch padding, and a load or swap takes the
//! corresponding element of its `other` input for every element outside that intersection. A swap reads before writing
//! when its old value is live. The verifier classifies a swap whose old value is dead as a store, including a swap that
//! initializes its output.
//!
//! Successive strict additions use device-scoped acquire-release read-modify-write operations. Each successful update
//! reads the preceding update in its element's modification order, so that order is a happens-before chain. Memory
//! tokens order successive instructions within a program, including across loop iterations. A total order extending
//! these chains preserves both program order and each element's sum. An isolated `F32` addition needs only per-element
//! ordering because no program can observe the intermediate sums or order two updates. A reduction-only parameter
//! admits relaxed updates. Complete aligned tiles use a view reduction and other windows use masked pointer additions.
//!
//! Dynamic reference indices are relative to the current view. Signed indices below zero first add that axis's extent
//! once. The resulting index is then clamped to the view. Checked tile coordinates follow a separate rule. The host
//! rejects an in-bounds tile load or store whose window leaves its view and any tile load or store whose window limit
//! exceeds the canonical dimension width, and the generated kernel cannot report such a failure at run time. Admission
//! therefore requires the start bounds of every tile load and store to rule it out, so an admitted in-bounds access
//! touches only valid elements and lowers like a masked one. Scalar dimension decoding requires the input type, a
//! constant or the bounds of a counted loop to prove the result lies in its declared range. A native assertion can
//! leave its failing block running, so unproved conversions and standalone assertions require a qualified failure path.
//! [`Options::with_clamped_indices`] admits unproved conversions by limiting their results to the declared range.
//!
//! Whole private scratch slots proven by [`VerifiedKernel::private_scratch`] hold immutable tiles. A copy reads its
//! source under the usual mask at issue and publishes the tile at the matching wait. Projecting a singleton batch axis
//! retains the source's offsets and strides. Promotion requests no explicit device allocation and makes no guarantee of
//! hardware overlap.
//!
//! A dot lowers to one rank-2 or batched rank-3 matrix multiply-accumulate after permuting its batching, output, and
//! contracting axes into canonical order and flattening power-of-two axis groups. Narrow floating-point contractions
//! (e.g., `f8e4m3fn`, `f8e5m2`, `bf16`, and `f16`) accumulate in `f32` by default and round once to the output element
//! type. Supported [`DotPrecision`] configurations select the input precision (including `tf32`) and accumulator
//! type. A request for `bf16` accumulation uses an `f32` accumulator and rounds the completed contraction to `bf16`
//! before converting it to the output element type.
//!
//! # Entry Function
//!
//! The entry function takes a device pointer, the `i32` extents, and the `i32` element strides of every parameter, in
//! that order. The extents are static in the canonical kernel, and the function nevertheless reads them from its
//! arguments and states what the static extents imply. Each extent is assumed to be a multiple of the largest power of
//! two that divides its static value, and to be non-negative. All divisibility assumptions come first, and each
//! parameter then repeats the divisibility of its extents after their bounds and builds its tensor view. The strides
//! are static in the view types. With [static shapes](Options::with_static_shapes), both the extents and the
//! strides are constants in the view and the ABI stays the same.
//!
//! The launch grid has one physical axis that enumerates the parallel grid coordinates in row-major order. The decoding
//! takes the block index as a signed `i64` and peels the coordinates off from the last axis to the first with a floor
//! division and a remainder that has the sign of the divisor. A sequential axis with more than one iteration becomes a
//! loop inside the kernel. A grid with a zero extent launches one physical block. A guard requiring a negative block
//! index keeps that block from executing the body. [Persistent workers](KernelSchedule::with_persistent_workers)
//! advance by the physical grid width before decoding each logical index.
//! A [per-shard entry](Options::with_per_shard_launches) adds its starting
//! index after the loop bounds check and before decoding the coordinates.
//!
//! When there are no logical grid axes, the lowering can distribute large whole-array maps across multiple physical
//! blocks. Each block applies the same instructions to disjoint windows. The parameter shapes, strides and reference
//! identities stay unchanged.
//!
//! Reads and writes of complete, aligned tiles use partition views when the grid, the slices and the index bounds prove
//! that every element is valid, unless [`Options::with_pointer_loads`] selects an input for element addressing. Whole
//! reads and writes of a rank-0 parameter access the only tile of a partition view with one element per tile. Other
//! accesses compute one pointer per element and load, store or atomically accumulate under the intersection of the
//! validity mask with the elements whose indices lie inside the runtime extents. `TileIr::accesses` tells which
//! parameters have such accesses.
//!
//! A program that loads a tile through element pointers and later stores to the same elements can need a barrier inside
//! its block, since one thread can store an element that another thread has yet to load. `tileiras` 13.3 omits that
//! barrier for some rearranged tiles (e.g., for a transposed 8x8 tile) and for some small tiles that are combined with
//! row or column reductions. The lowering therefore also loads each window of a parameter that the kernel can store to
//! through a view that starts at the window. The passes in [`tiles`](crate::kernels::cutile::tiles) keep this second
//! load only for these two uses.
//!
//! # Loops and Conditions
//!
//! An exact counted loop uses the native loop counter and the trip count proved by [`VerifiedKernel::counted_loop`].
//! A scalar `U32` counter starting at zero and increasing by one while it is below an invariant `U32` limit also uses
//! the native counter. The loop ends at the smaller of the runtime limit and the iteration bound.
//!
//! Other bounded loops carry a Boolean activity flag after their ordinary values. An iteration evaluates the predicate
//! only while the flag holds, and it runs the body and updates the carried values only when the predicate holds, so
//! every iteration after the first false predicate changes nothing. A `condition` is one Tile IR condition whose
//! results are the array and dimension results of the selected branch while unchanged reference views pass through
//! statically.
//!
//! # Correspondence with the cuTile Python Frontend
//!
//! This backend first generated Python source for the cuTile frontend, and it was qualified through that path.
//! Preserving its evaluation order and the passes in [`tiles`](crate::kernels::cutile::tiles) helps preserve the
//! machine code that `tileiras` generates. Three consequences are visible in this module.
//!
//!   - The frontend compiled some expressions again at every use. The lowering repeats the operations of every
//!     expression other than a materialized tile because `tileiras` generates different code for a kernel that shares
//!     what the frontend repeated.
//!   - A floating-point literal is the bitcast of an integer constant, which preserves every NaN payload.
//!   - Operations appear in the order in which Python evaluates the corresponding expression, which is operands first
//!     and from left to right.

use std::cmp::Ordering;
use std::collections::HashSet;
use std::iter::repeat_n;
use std::ops::RangeInclusive;

use cutile_ir::ir::{MemoryOrdering, PaddingValue, PointerAttribute, ScalarType, Signedness};

use ryft_core::{
    Accuracy, ArgMaxOperation, Array, ArrayAddressing, ArrayIrOperation, ArrayIrType, ArrayIrValue, ArrayOperation,
    ArrayType, Atom, AtomId, CONSTANT_OPERATION_NAME, ComparisonDirection, Concretizable, DataType, DimensionOperation,
    DimensionValue, DotAlgorithmPreset, DotInputPrecision, DotOperation, DotPrecision, EffectClass, Instruction,
    InstructionId, Memory, Operation, ProgramError, ReferenceAccessOperation, RegionRef, RoundingMethod, ShiftKind,
    TypeError, Typed, WhileType, bf16, f16, validated_reference_access_descriptors,
};
use ryft_kernels::{
    BlockMapping, BoundaryPolicy, GridExecution, KERNEL_CALL_OPERATION_NAME, KernelExtensionMemorySemantics,
    KernelInstructionLocation, KernelOperation, KernelParameterAccess, KernelSchedule, KernelSwapLowering, PeerBinding,
    PeerKernel, TileLoadWindowError, VerifiedKernel,
};

use crate::kernels::CUTILE_BLOCK_ELEMENTS;
use crate::kernels::cutile::intrinsics::{CuTileExtension, TileIntrinsic};
use crate::kernels::cutile::lowering::memory::PartitionFailure;
use crate::kernels::cutile::tiles::{
    Function, Value as TileValue, bytecode, element_type, pointer, scalar_bits, tile, validate_module,
};
use crate::kernels::cutile::{
    Error, Options, PARAMETER_ALIGNMENT, Parameter, Target, bytecode_version, launch_grid, validate_local_sharding,
};

pub mod memory;
pub mod reductions;
pub mod staging;

/// Checked Tile IR and the exact logical parameter ABI of its entry function.
#[derive(Debug)]
pub(super) struct TileIr {
    /// Textual form of the module that defines the fixed exported symbol.
    #[cfg(test)]
    text: String,

    /// Tile IR bytecode of that module, which is the input of `tileiras`.
    bytecode: Vec<u8>,

    /// Physical launch grid, including any subdivision of a whole-array map. Sequential axes stay in the kernel.
    grid: [u32; 3],

    /// Number of consecutive programs per physical launch when splitting the grid by rank.
    programs_per_shard: Option<u32>,

    /// Array constraints in canonical body reference order.
    parameters: Vec<Parameter>,

    /// Accesses of the body to each array parameter, in the same order.
    accesses: Vec<Option<Result<(), PointerAccess>>>,

    /// Conversions that limit their index to its valid range because a running kernel cannot report a failed check.
    clamped: HashSet<InstructionId>,
}

impl TileIr {
    /// Returns the Tile IR bytecode of the module.
    pub(super) fn bytecode(&self) -> &[u8] {
        &self.bytecode
    }

    /// Returns the physical parallel launch grid.
    pub(super) fn grid(&self) -> [u32; 3] {
        self.grid
    }

    /// Returns the number of logical programs per shard, or `None` when a single launch covers the full grid.
    pub(super) fn programs_per_shard(&self) -> Option<u32> {
        self.programs_per_shard
    }

    /// Returns the constraints of the array parameters.
    pub(super) fn parameters(&self) -> &[Parameter] {
        &self.parameters
    }

    /// Returns how the body accesses each array parameter. This is [`None`] without any access, `Ok` if all accesses
    /// use partition views and otherwise the first access that does not.
    pub(super) fn accesses(&self) -> &[Option<Result<(), PointerAccess>>] {
        &self.accesses
    }

    /// Returns the index conversions that limit their input instead of checking it.
    pub(super) fn clamped(&self) -> &HashSet<InstructionId> {
        &self.clamped
    }

    /// Takes ownership of the constraints of the array parameters.
    pub(super) fn into_parameters(self) -> Vec<Parameter> {
        self.parameters
    }

    /// Returns the textual form of the module.
    #[cfg(test)]
    fn text(&self) -> &str {
        &self.text
    }
}

/// Access that computes one pointer per element instead of using a partition view.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(super) struct PointerAccess {
    /// Name of the operation.
    operation: &'static str,

    /// Position of the operation in the kernel body.
    instruction: InstructionId,

    /// Condition that rules out a partition view.
    failure: PartitionFailure,
}

impl PointerAccess {
    /// Describes this access to the author of `kernel`, whose lowering recorded it.
    pub(super) fn describe<E: CuTileExtension>(&self, kernel: &VerifiedKernel<'_, E>) -> String {
        let instruction = kernel.definition().body().instruction(self.instruction).unwrap();
        let location = KernelInstructionLocation::new(self.instruction, instruction.provenance().clone());
        format!("element pointers for `{}` at {} because {}", self.operation, location, self.failure)
    }
}

/// Validates and lowers a [`VerifiedKernel`] to Tile IR bytecode for `target` before any compiler process can start.
///
/// # Errors
///
/// Returns [`Error::Invalid`] when construction exceeds the instruction budget in `options` or violates a Tile IR
/// module invariant, [`Error::Unsupported`] when the kernel, schedule, or `target` uses capabilities outside the
/// admitted cuTile subset, and [`Error::Program`] or [`Error::Type`] when canonical program or type queries fail.
/// Failures while lowering an instruction are wrapped in [`Error::Instruction`] with its source location.
#[cfg(test)]
pub(super) fn lower<E: CuTileExtension>(
    kernel: &VerifiedKernel<'_, E>,
    target: Target,
    options: &Options,
    schedule: &KernelSchedule,
) -> Result<TileIr, Error> {
    lower_with_peers(kernel, None, target, options, schedule)
}

/// Classifies the inputs and outputs selected by a [peer definition](ryft_kernels::PeerKernel) for unicast or multicast
/// access. Peer outputs have already been checked for exclusive stores, excluding device-scoped atomics and reads after
/// initialization. The launcher resolves all addresses before any rank starts.
pub(super) fn lower_with_peers<E: CuTileExtension>(
    kernel: &VerifiedKernel<'_, E>,
    peer: Option<&PeerKernel>,
    target: Target,
    options: &Options,
    schedule: &KernelSchedule,
) -> Result<TileIr, Error> {
    if schedule.maximum_scratch_bytes().is_some() {
        return Err(unsupported(
            KERNEL_CALL_OPERATION_NAME,
            "cuTile does not expose a validated compiler scratch-memory bound",
        ));
    }

    if options.cluster_size.is_some_and(|size| size > 1) && target.compute_capability().0 < 9 {
        return Err(unsupported(
            KERNEL_CALL_OPERATION_NAME,
            "cooperative CTAs require compute capability 9.0 or newer",
        ));
    }

    options.validate_pointer_loads(kernel)?;

    let call = kernel.definition().operation();
    if kernel.call_effect_classes().contains(EffectClass::OrderedAssertion) {
        return Err(unsupported(
            KERNEL_CALL_OPERATION_NAME,
            "runtime checks in grid or block mappings require native failure propagation",
        ));
    }

    let peers = peer.map_or(&[][..], PeerKernel::peers);
    let staging = peer.map_or(&[][..], PeerKernel::staged_inputs);
    let gather = peer.and_then(PeerKernel::gathered_input);
    let output = peer.and_then(PeerKernel::multicast_output).map(|(parameter, _)| parameter);
    let multicast = peer.and_then(PeerKernel::summed_input).map(|(parameter, _)| parameter).or(output);
    if let Some(shard) = gather.map(|(_, source)| source).or(output) {
        // Each rank binds its own shard within the larger allocation as an aligned array base.
        let array = call.parameters()[shard].r#type();
        let bytes = ArrayAddressing::new(array.into_owned())?.storage_byte_len();
        if !(bytes as u64).is_multiple_of(PARAMETER_ALIGNMENT) {
            let kind = if gather.is_some() { "gathered" } else { "multicast output" };
            return Err(unsupported(
                KERNEL_CALL_OPERATION_NAME,
                &format!("each {kind} shard must occupy a multiple of {PARAMETER_ALIGNMENT} bytes"),
            ));
        }
    }

    let mut remaining = options.maximum_instructions();
    charge(&mut remaining, call.parameters().len())?;
    charge(&mut remaining, call.grid().rank())?;

    let mut parameters = Vec::new();
    let mut data_types = Vec::new();
    let mut inputs = Vec::new();

    for (index, parameter) in call.parameters().iter().enumerate() {
        let r#type = parameter.r#type();
        charge(&mut remaining, r#type.rank())?;
        data_types.push(r#type.data_type());
        let parameter = Parameter::from_type(&r#type)?;

        // Every data type that a parameter admits has an element type.
        let mut base = pointer(element_type(r#type.data_type()).unwrap());

        // A completed gather lives entirely on this device. A chunked one retains a remote fallback.
        let local = staging.is_empty() && gather.is_some_and(|(parameter, _)| parameter == index);

        if multicast == Some(index) {
            base = base.with_pointer_attribute(PointerAttribute::Multicast);
        } else if !local && peers.binary_search_by_key(&index, PeerBinding::parameter).is_ok() {
            base = base.with_pointer_attribute(PointerAttribute::Unicast);
        }

        inputs.push(base);
        inputs.extend(repeat_n(tile(&[], ScalarType::I32), 2 * parameter.shape.len()));
        parameters.push(parameter);
    }

    let mut grid = launch_grid(kernel)?;
    let programs_per_shard = if options.per_shard {
        // The full grid already fits in `i32`. Each range uses the original array bases and receives a linear offset.
        let count = peer.and_then(PeerKernel::programs_per_shard).ok_or_else(|| {
            unsupported(
                KERNEL_CALL_OPERATION_NAME,
                "per-shard launches require independent rank-ordered gather windows",
            )
        })?;
        grid[0] = count as u32;
        inputs.push(tile(&[], ScalarType::I32));
        Some(grid[0])
    } else {
        None
    };

    let scratch = inputs.len();
    staging::prepare(staging, &data_types, &mut grid, &mut inputs)?;

    // A verified kernel has a grid with static extents.
    let extents = call.grid().static_extents().unwrap();

    // Every parameter contributes its pointer, its extents, and its strides to the arguments, in that order.
    let (mut function, arguments) = Function::new(inputs);

    let mut bases = Vec::new();
    let mut divisible = Vec::new();
    let mut argument = 0;

    for parameter in &parameters {
        bases.push(argument);
        if !options.static_shapes {
            for (axis, extent) in parameter.shape.iter().enumerate() {
                let value = arguments[argument + 1 + axis];
                let divisor = 1u64 << extent.trailing_zeros();
                divisible.push(if divisor > 1 { function.assume_divisible_by(value, divisor)? } else { value });
            }
        }

        argument += 1 + 2 * parameter.shape.len();
    }

    let mut divisible = divisible.into_iter();
    let mut globals = Vec::new();
    for (((parameter, base), data_type), declaration) in
        parameters.iter().zip(bases).zip(data_types).zip(call.parameters())
    {
        let mut assumed = Vec::new();
        for &extent in &parameter.shape {
            if options.static_shapes {
                assumed.push(function.scalar(ScalarType::I32, extent as u64)?);
            } else {
                let bounded = function.assume_non_negative(divisible.next().unwrap())?;
                let divisor = 1u64 << extent.trailing_zeros();
                assumed.push(if divisor > 1 { function.assume_divisible_by(bounded, divisor)? } else { bounded });
            }
        }

        let strides = parameter.strides.iter().map(|&stride| stride as i64).collect::<Vec<_>>();

        // Without this assumption, `tileiras` does not use the Tensor Memory Accelerator. The launchers and XLA check
        // the pointers.
        let pointer = function.assume_divisible_by(arguments[base], PARAMETER_ALIGNMENT)?;

        let view = if options.static_shapes {
            function.static_tensor_view(pointer, &parameter.shape, &strides)?
        } else {
            function.tensor_view(pointer, &assumed, &strides)?
        };

        let stored = declaration.access() != KernelParameterAccess::ReadOnly;
        globals.push(Global { pointer, extents: assumed, strides, view, data_type, stored, access: None });
    }

    let function = function.with_tma_stores(options.tma_stores()).with_cluster_size(options.cluster_size);
    let entry = kernel.definition().body().entry_region_ref();
    let instruction = InstructionId::new(entry.id(), 0);
    let clamped = options.clamped_indices().then(HashSet::new);
    let mut lowering = Lowering { function, globals, target, remaining, depth: 1, instruction, clamped };

    // A zero extent still launches one block. Validate the body under an always-false guard and omit empty loops.
    let guard = if extents.contains(&0) {
        let [index, _, _] = lowering.function.block_index();
        let zero = lowering.function.scalar(ScalarType::I32, 0)?;
        let negative = lowering.function.compare(ComparisonDirection::LessThan, index, zero, Signedness::Signed)?;
        lowering.function.begin(&[]);
        lowering.enter(KERNEL_CALL_OPERATION_NAME)?;
        Some(negative)
    } else {
        None
    };

    let mut block = None;
    let mut producers = Vec::with_capacity(staging.len());
    if !staging.is_empty() {
        let [mut index, _, _] = lowering.function.block_index();
        for (layout, addresses) in staging.iter().zip(arguments[scratch..].as_chunks::<4>().0) {
            let (next, producer) = lowering.begin_staging(index, layout, addresses)?;
            producers.push(producer);
            index = next;
        }
        block = Some(lowering.function.extend(index, ScalarType::I64, Signedness::Signed)?);
    }

    let mut loops = Vec::new();
    if let Some(workers) = schedule.persistent_workers() {
        if !staging.is_empty() || extents.is_empty() || guard.is_some() {
            return Err(unsupported(
                KERNEL_CALL_OPERATION_NAME,
                "persistent workers require a non-empty unstaged grid",
            ));
        }

        let programs = grid[0];
        grid[0] = workers.get().min(programs as usize) as u32;
        if grid[0] < programs {
            if programs - 1 > i32::MAX as u32 - grid[0] {
                return Err(unsupported(KERNEL_CALL_OPERATION_NAME, "persistent worker increment exceeds signed i32"));
            }

            // Each block walks a cyclic subset of the original flattened grid. Decoding the logical coordinate
            // inside this loop keeps grouped mappings and sequential inner axes unchanged, even on a short last wave.
            let [start, _, _] = lowering.function.block_index();
            let end = lowering.function.scalar(ScalarType::I32, programs.into())?;
            let step = lowering.function.scalar(ScalarType::I32, grid[0].into())?;
            loops.push([start, end, step]);
            let index = lowering.function.begin(&[tile(&[], ScalarType::I32)])[0];

            lowering.enter(KERNEL_CALL_OPERATION_NAME)?;
            block = Some(lowering.function.extend(index, ScalarType::I64, Signedness::Signed)?);
        }
    }

    if programs_per_shard.is_some() {
        let index = lowering.block_index(block)?;
        let offset = lowering.function.extend(arguments[scratch - 1], ScalarType::I64, Signedness::Signed)?;
        block = Some(lowering.function.add(index, offset)?);
    }

    let mut coordinates = vec![None; extents.len()];
    for axis in (0..extents.len()).rev() {
        if call.grid().axes()[axis].execution() == GridExecution::Parallel {
            if guard.is_some() {
                coordinates[axis] = Some(Expression::dimension(0));
                continue;
            }
            let extent = Expression::dimension(extents[axis].max(1));
            let index = lowering.block_index(block)?;
            coordinates[axis] = Some(Expression::Tile(lowering.modulo(index, &extent)?));
            let index = lowering.block_index(block)?;
            let extent = lowering.emit(&extent)?;
            block = Some(lowering.function.floor_divide(index, extent)?);
        }
    }

    for axis in 0..extents.len() {
        if call.grid().axes()[axis].execution() == GridExecution::Sequential {
            let extent = extents[axis];
            if extent > i32::MAX as usize {
                return Err(unsupported(
                    KERNEL_CALL_OPERATION_NAME,
                    "sequential grid extent exceeds signed 32-bit indexing",
                ));
            }

            if guard.is_some() || extent <= 1 {
                coordinates[axis] = Some(Expression::dimension(0));
                continue;
            }

            let bounds = lowering.range(extent)?;
            let counter = lowering.function.begin(&[tile(&[], ScalarType::I32)])[0];
            lowering.enter(KERNEL_CALL_OPERATION_NAME)?;
            let counter = lowering.function.extend(counter, ScalarType::I64, Signedness::Signed)?;
            coordinates[axis] = Some(Expression::Tile(counter));
            loops.push(bounds);
        }
    }

    let coordinates = coordinates.into_iter().map(Option::unwrap).collect::<Vec<_>>();
    let mut inputs = Vec::new();
    for (parameter, declaration) in call.parameters().iter().enumerate() {
        let starts = lowering.mapping(declaration.mapping(), &coordinates)?;
        let shape = declaration.mapping().block_shape().to_vec();

        // A masked window may cross the end of its array, so its limits also clip to the array extents. Its mask is
        // then its exact validity, which masked accesses and window masks require, instead of relying on the bounds
        // checks of the element accesses.
        let masked = declaration.mapping().boundary_policy() == BoundaryPolicy::Masked;
        let mut limits = Vec::new();
        for (axis, (start, &extent)) in starts.iter().zip(&shape).enumerate() {
            let limit = Expression::add(start.clone(), Expression::dimension(extent));
            limits.push(if masked {
                let size = parameters[parameter].shape[axis] as usize;
                Expression::minimum(limit, Expression::dimension(size))
            } else {
                limit
            });
        }

        let axes = (0..shape.len()).collect();
        let fixed = vec![None; shape.len()];
        let dimensions = &parameters[parameter].shape;
        let partition = if options.pointer_loads().binary_search(&parameter).is_ok() {
            Err(PartitionFailure::PointerLoads)
        } else if shape.is_empty()
            || declaration
                .mapping()
                .has_complete_tiles(call.grid(), &dimensions.iter().map(|&extent| extent as usize).collect::<Vec<_>>())
        {
            let mut divisors = shape.clone();
            for (divisor, start) in divisors.iter_mut().zip(&starts) {
                if *start == Expression::dimension(0) {
                    *divisor = 0;
                }
            }
            Ok(divisors)
        } else {
            Err(PartitionFailure::Window)
        };

        inputs.push(Value::Reference { parameter, starts, shape, limits, axes, fixed, validity: vec![], partition });
    }

    // An explicit grid fixes the partition, even when it specifies just one invocation. Multicast loads and stores
    // require complete partitions. Subdivision produces masked element pointers.
    if extents.is_empty() && multicast.is_none() {
        grid[0] = lowering.split_elementwise(entry, &parameters, &mut inputs)?;
    }

    inputs.extend(coordinates.into_iter().map(Value::Expression));
    if producers.is_empty() {
        lowering.region(ScalarFacts::new(entry), &inputs, kernel)?;
    } else {
        lowering.end_staging(producers, kernel, &inputs)?;
    }

    for [start, end, step] in loops.into_iter().rev() {
        lowering.function.continue_with(&[]);
        let body = lowering.function.end();
        lowering.depth -= 1;
        lowering.function.repeat(start, end, step, &[], body)?;
    }

    if let Some(negative) = guard {
        lowering.function.yield_with(&[]);
        let then = lowering.function.end();
        lowering.depth -= 1;
        lowering.function.begin(&[]);
        lowering.enter(KERNEL_CALL_OPERATION_NAME)?;
        lowering.function.yield_with(&[]);
        let otherwise = lowering.function.end();
        lowering.depth -= 1;
        lowering.function.branch(negative, then, otherwise, &[])?;
    }

    debug_assert_eq!(lowering.depth, 1);
    let accesses = lowering.globals.iter().map(|global| global.access).collect();
    let clamped = lowering.clamped.take().unwrap_or_default();
    let module =
        lowering
            .function
            .finish_with_hints("ryft_cutile_kernel", options.worker_warps(), options.occupancy())?;

    let version = bytecode_version(peers);
    validate_module(&module, &target.architecture(), version)?;
    let bytecode = bytecode(&module, version)?;

    Ok(TileIr {
        #[cfg(test)]
        text: module.to_mlir_text(),
        bytecode,
        programs_per_shard,
        grid,
        parameters,
        accesses,
        clamped,
    })
}

/// A value that an instruction can use more than once. An expression other than [`Expression::Tile`] is appended again
/// at every use, as the [module documentation](self) explains.
#[derive(Clone, Debug, PartialEq, Eq)]
enum Expression {
    /// Result of an operation that was appended once.
    Tile(TileValue),

    /// Scalar constant of the given element type with the given bits.
    Scalar(ScalarType, u64),

    /// Wrapping sum of two integer expressions.
    Add(Box<Expression>, Box<Expression>),

    /// Signed minimum of two integer expressions.
    Minimum(Box<Expression>, Box<Expression>),

    /// Signed comparison that holds where the first integer expression is smaller than the second.
    LessThan(Box<Expression>, Box<Expression>),

    /// Conjunction of two Boolean expressions.
    And(Box<Expression>, Box<Expression>),
}

impl Expression {
    /// True Boolean scalar constant.
    const TRUE: Self = Self::Scalar(ScalarType::I1, 1);

    /// Returns the signed `i64` scalar constant `value` of canonical dimension arithmetic.
    fn dimension(value: usize) -> Self {
        Self::Scalar(ScalarType::I64, value as u64)
    }

    /// Returns the wrapping sum of `left` and `right`.
    fn add(left: Self, right: Self) -> Self {
        Self::Add(Box::new(left), Box::new(right))
    }

    /// Returns the signed minimum of `left` and `right`.
    fn minimum(left: Self, right: Self) -> Self {
        Self::Minimum(Box::new(left), Box::new(right))
    }

    /// Returns the signed comparison that holds where `left` is smaller than `right`.
    fn less_than(left: Self, right: Self) -> Self {
        Self::LessThan(Box::new(left), Box::new(right))
    }

    /// Returns the conjunction of `left` and `right`.
    fn and(left: Self, right: Self) -> Self {
        Self::And(Box::new(left), Box::new(right))
    }
}

/// An expression, global window, private scratch slot, or pending copy.
#[derive(Clone, Debug, PartialEq, Eq)]
enum Value {
    /// Ordinary immutable tile or dimension value.
    Expression(Expression),

    /// Last completed whole write to a private slot, initially uninitialized.
    Scratch(Option<TileValue>),

    /// Immutable source snapshot to publish at the matching wait.
    PendingCopy { destination: AtomId, snapshot: TileValue },

    /// Global window retaining physical coordinates for dimensions removed by canonical indexing.
    Reference {
        /// Original global parameter position.
        parameter: usize,

        /// Logical window starts along surviving axes.
        starts: Vec<Expression>,

        /// Logical tile extents along surviving axes.
        shape: Vec<usize>,

        /// Exclusive enclosing window limits along surviving axes.
        limits: Vec<Expression>,

        /// Physical parameter axis for each surviving logical axis.
        axes: Vec<usize>,

        /// Fixed physical coordinates for indexed axes. Surviving axes contain `None`.
        fixed: Vec<Option<Expression>>,

        /// Validity constraints retained for indexed axes.
        validity: Vec<Expression>,

        /// Known divisor of the window start on each surviving axis, or the reason a partition view is unavailable.
        /// Zero denotes a start at zero. Every eligible window lies inside its parameter and enclosing windows.
        partition: Result<Vec<usize>, PartitionFailure>,
    },
}

impl Value {
    /// Wraps a tile that has already been emitted, so each use refers to the same result.
    fn computed(value: TileValue) -> Self {
        Self::Expression(Expression::Tile(value))
    }

    /// Extracts a non-reference expression after canonical type checking.
    fn expression(&self) -> Result<&Expression, Error> {
        match self {
            Self::Expression(value) => Ok(value),
            Self::Reference { .. } => Err(unsupported("reference", "reference cannot escape as a tile value")),
            Self::Scratch(_) | Self::PendingCopy { .. } => {
                Err(unsupported("scratch", "private state cannot escape as a tile value"))
            }
        }
    }
}

/// Physical arguments of one global parameter.
#[derive(Debug)]
struct Global {
    /// Device pointer to the first element.
    pointer: TileValue,

    /// Physical extents as non-negative `i32` scalars.
    extents: Vec<TileValue>,

    /// Static element strides of the physical axes.
    strides: Vec<i64>,

    /// Tensor view of the parameter.
    view: TileValue,

    /// Element data type of the parameter.
    data_type: DataType,

    /// Whether the kernel can store to the parameter.
    stored: bool,

    /// Accesses that were lowered so far, as in [`TileIr::accesses`].
    access: Option<Result<(), PointerAccess>>,
}

/// Region-local definitions used to prove that a checked dimension conversion cannot fail.
struct ScalarFacts<'r, E: CuTileExtension> {
    /// Region whose atom identifiers the proof uses.
    region: RegionRef<'r, ArrayIrValue<Array>, KernelOperation<E>>,

    /// Defining instruction of each result, absent for inputs and literal constants.
    producers: Vec<Option<&'r Instruction<KernelOperation<E>>>>,

    /// Values that each input of the region can have whenever the region executes, or [`None`] if they are unknown. An
    /// empty range belongs to a region that never executes.
    ranges: Vec<Option<RangeInclusive<i128>>>,
}

impl<'r, E: CuTileExtension> ScalarFacts<'r, E> {
    /// Maximum number of operations between a scalar and the constants and region inputs that bound it. Partial
    /// unrolling contributes a scale and an offset, and tile indexing a clamp. The author can add a second scale and
    /// offset to group loads within each iteration.
    const MAXIMUM_DEPTH: usize = 5;

    /// Indexes the defining instruction of each result. Initially nothing is known about the inputs.
    fn new(region: RegionRef<'r, ArrayIrValue<Array>, KernelOperation<E>>) -> Self {
        let mut producers = vec![None; region.atoms().len()];
        for instruction in region.instructions() {
            for output in instruction.outputs() {
                producers[output.index()] = Some(instruction);
            }
        }
        Self { region, producers, ranges: vec![None; region.input_ids().len()] }
    }

    /// Returns the portable array operation producing `value` and its input IDs.
    fn array(&self, value: AtomId) -> Option<(&ArrayOperation<Array>, &[AtomId])> {
        let producer = self.producers[value.index()]?;
        let KernelOperation::Portable(ArrayIrOperation::Array(operation)) = producer.operation() else {
            return None;
        };
        Some((operation, producer.inputs()))
    }

    /// Extracts an integer scalar constant without interpreting any non-constant instruction.
    fn integer(&self, value: AtomId) -> Option<i128> {
        let array = match &self.region.atoms()[value.index()] {
            Atom::Constant(ArrayIrValue::Array(array)) => array,
            _ => {
                let (ArrayOperation::Constant(operation), []) = self.array(value)? else { return None };
                operation.value()
            }
        };
        array.concretize().ok()
    }

    /// Extracts a constant of the exact type of the canonical counted loop index.
    fn constant(&self, value: AtomId) -> Option<i64> {
        let r#type = self.region.atoms()[value.index()].r#type();
        if !matches!(r#type.as_ref(), ArrayIrType::Array(array) if array.data_type() == DataType::I64) {
            return None;
        }
        i64::try_from(self.integer(value)?).ok()
    }

    /// Recognizes a constant initial value, a strict upper bound and a unit increment of the same first carry. The
    /// checked sum includes the final increment even though the body never uses the resulting index.
    fn induction(
        &self,
        inputs: &[AtomId],
        condition: &Self,
        body: &Self,
        bound: usize,
    ) -> Option<RangeInclusive<i128>> {
        let start = self.constant(*inputs.first()?)?;

        let (ArrayOperation::Compare(compare), [index, end]) =
            condition.array(*condition.region.output_ids().first()?)?
        else {
            return None;
        };

        if compare.direction() != ComparisonDirection::LessThan || index != condition.region.input_ids().first()? {
            return None;
        }

        let end = condition.constant(*end)?;

        let (ArrayOperation::Add(_), [index, step]) = body.array(*body.region.output_ids().first()?)? else {
            return None;
        };

        if index != body.region.input_ids().first()? || body.constant(*step)? != 1 {
            return None;
        }

        let end = start.checked_add(i64::try_from(bound).ok()?)?.min(end);

        Some(i128::from(start)..=i128::from(end) - 1)
    }

    /// Returns the carry positions of a zero-based `U32` counter and its invariant upper limit. The native loop skips
    /// the condition region, so the comparison must be its only instruction.
    fn runtime_loop(&self, inputs: &[AtomId], condition: &Self, body: &Self) -> Option<(usize, usize)> {
        let (ArrayOperation::Compare(compare), [index, limit]) =
            condition.array(*condition.region.output_ids().first()?)?
        else {
            return None;
        };

        if condition.region.instructions().len() != 1 || compare.direction() != ComparisonDirection::LessThan {
            return None;
        }

        // A mixed comparison can promote the counter to a wider or signed type.
        for value in [index, limit] {
            let r#type = condition.region.atoms()[value.index()].r#type();
            let ArrayIrType::Array(array) = r#type.as_ref() else { return None };
            if array.data_type() != DataType::U32 || array.rank() != 0 {
                return None;
            }
        }

        let counter = condition.region.input_ids().iter().position(|input| input == index)?;
        let limit = condition.region.input_ids().iter().position(|input| input == limit)?;
        if self.integer(inputs[counter])? != 0 || body.region.output_ids()[limit] != body.region.input_ids()[limit] {
            return None;
        }

        let (ArrayOperation::Add(_), [index, step]) = body.array(body.region.output_ids()[counter])? else {
            return None;
        };

        (*index == body.region.input_ids()[counter] && body.integer(*step)? == 1).then_some((counter, limit))
    }

    /// Checks that the scalar `input` always lies in `range`. This also holds if the region never executes.
    fn proves_extent(&self, input: AtomId, range: &RangeInclusive<usize>) -> bool {
        self.ranges.iter().flatten().any(RangeInclusive::is_empty)
            || self.range(input, Self::MAXIMUM_DEPTH).is_some_and(|values| {
                [*values.start(), *values.end()]
                    .into_iter()
                    .all(|value| usize::try_from(value).is_ok_and(|extent| range.contains(&extent)))
            })
    }

    /// Returns bounds of the integer scalar `value`, or [`None`] if they are unknown. Follows at most `remaining`
    /// operations, so the walk is independent of the number of instructions in the region. All intermediate signed
    /// 64-bit arithmetic must be free of overflow. A wrapped index could otherwise address an earlier tile.
    fn range(&self, value: AtomId, remaining: usize) -> Option<RangeInclusive<i128>> {
        if let Some(position) = self.region.input_ids().iter().position(|input| *input == value) {
            return self.ranges[position].clone();
        }

        if let Some(constant) = self.integer(value) {
            return Some(constant..=constant);
        }

        let remaining = remaining.checked_sub(1)?;
        let r#type = |id: AtomId| self.region.atoms()[id.index()].r#type();
        let (left, operation, right) = match self.array(value)? {
            // Tile indexing inserts the monotone clamp `select(i < limit, i, limit)`.
            (ArrayOperation::Select(_), [predicate, left, right]) => {
                let (ArrayOperation::Compare(compare), compared) = self.array(*predicate)? else { return None };
                if compare.direction() != ComparisonDirection::LessThan
                    || compared != [*left, *right]
                    || r#type(*left) != r#type(*right)
                {
                    return None;
                }

                let limit = self.integer(*right)?;
                let (start, end) = self.range(*left, remaining)?.into_inner();
                return Some(start.min(limit)..=end.min(limit));
            }
            (operation, [left, right]) => (*left, operation, *right),
            _ => return None,
        };

        if !matches!(r#type(value).as_ref(), ArrayIrType::Array(array) if array.data_type() == DataType::I64) {
            return None;
        }

        let (left, right) = (self.range(left, remaining)?, self.range(right, remaining)?);
        if let Some(empty) = [&left, &right].into_iter().find(|range| range.is_empty()) {
            return Some(empty.clone());
        }

        // For each fixed input, the first four operations are monotone in the other input. A remainder can wrap between
        // the corners, so bound it by the largest possible positive divisor.
        let corners = |operation: fn(i128, i128) -> i128| {
            let values = [left.start(), left.end()]
                .map(|left| [right.start(), right.end()].map(|right| operation(*left, *right)));
            let values = values.into_iter().flatten();
            values.clone().min().unwrap()..=values.max().unwrap()
        };

        let range = match operation {
            ArrayOperation::Add(_) => corners(|left, right| left + right),
            ArrayOperation::Sub(_) => corners(|left, right| left - right),
            ArrayOperation::Mul(_) => corners(|left, right| left * right),
            ArrayOperation::Div(_) if *right.start() > 0 => corners(|left, right| left / right),
            ArrayOperation::Rem(_) if *left.start() >= 0 && *right.start() > 0 => 0..=*right.end() - 1,
            _ => return None,
        };

        (i64::try_from(*range.start()).is_ok() && i64::try_from(*range.end()).is_ok()).then_some(range)
    }
}

/// Tile IR writer with a checked expansion budget.
struct Lowering {
    /// Entry function under construction.
    function: Function,

    /// Physical arguments of every global parameter.
    globals: Vec<Global>,

    /// Selected CUDA target architecture.
    target: Target,

    /// Remaining canonical instruction and literal work.
    remaining: usize,

    /// Number of blocks around the next operation, counting the function body.
    depth: usize,

    /// Canonical instruction being lowered, which locates its accesses in the report of the compiler.
    instruction: InstructionId,

    /// Index conversions that limit their input instead of checking it, or [`None`] if the options do not allow that.
    clamped: Option<HashSet<InstructionId>>,
}

impl Lowering {
    /// Maximum number of blocks that [`Self::join`] may use along one axis, which keeps its expansion short.
    const MAXIMUM_JOINED_BLOCKS: usize = 16;

    /// Charges lowering work before expanding a canonical instruction or literal.
    fn charge(&mut self, count: usize) -> Result<(), Error> {
        charge(&mut self.remaining, count)
    }

    /// Enters a nested region of `operation`. Canonical control flow nests without a bound of its own, so the lowering
    /// admits at most sixteen regions inside the entry block.
    fn enter(&mut self, operation: &'static str) -> Result<(), Error> {
        if self.depth >= 17 {
            return Err(unsupported(operation, "generated control flow exceeds sixteen nested regions"));
        }
        self.depth += 1;
        Ok(())
    }

    /// Appends the load of a window as [`Self::read`] does. If the load uses element pointers and the kernel can store
    /// to the parameter, the function also receives the equivalent load through a view.
    fn read_window(
        &mut self,
        operation: &'static str,
        reference: &Value,
        other: Option<&Expression>,
    ) -> Result<TileValue, Error> {
        let loaded = self.read(operation, reference, other)?;
        if self.function.is_pointer_load(loaded)
            && let Some((mut view, valid)) = self.window_view(reference)?
        {
            if let Some(other) = other {
                let other = self.emit(other)?;
                view = self.function.select(valid, view, other)?;
            }
            self.function.add_window_view(loaded, view)?;
        }
        Ok(loaded)
    }

    /// Appends the load of the window of `reference` through a view that starts at the window and ends with its last
    /// valid element. Returns the loaded tile, whose invalid elements are zero, and the mask of its valid elements.
    /// Returns [`None`] if the kernel cannot store to the parameter or if the window has at most one element, which no
    /// operation can rearrange.
    fn window_view(&mut self, reference: &Value) -> Result<Option<(TileValue, TileValue)>, Error> {
        let Value::Reference { parameter, starts, shape, limits, axes, fixed, validity, .. } = reference else {
            unreachable!()
        };
        if !self.globals[*parameter].stored || shape.iter().product::<usize>() <= 1 {
            return Ok(None);
        }

        let mut valid = None;
        for condition in validity {
            let condition = self.emit(condition)?;
            valid = Some(match valid {
                Some(valid) => self.function.and(valid, condition)?,
                None => condition,
            });
        }

        // The starts are not negative, so an invalid element can only follow the valid ones along an axis. A window
        // without valid elements has a view without elements, whose base is never accessed.
        let physical = physical_shape(shape);
        let zero = self.function.scalar(ScalarType::I64, 0)?;
        let mut coordinates = fixed.clone();
        let mut extents = Vec::with_capacity(shape.len());
        let mut mask = None;
        for (axis, ((start, limit), &extent)) in starts.iter().zip(limits).zip(shape).enumerate() {
            let size = self.globals[*parameter].extents[axes[axis]];
            let size = self.function.extend(size, ScalarType::I64, Signedness::Signed)?;
            let limit = self.emit(limit)?;
            let end = self.function.minimum(limit, size, Signedness::Signed)?;
            let start = self.emit(start)?;
            let remaining = self.function.subtract(end, start)?;
            let extent = self.function.scalar(ScalarType::I64, extent as u64)?;
            let remaining = self.function.minimum(remaining, extent, Signedness::Signed)?;
            let mut remaining = self.function.maximum(remaining, zero, Signedness::Signed)?;
            if let Some(valid) = valid {
                remaining = self.function.select(valid, remaining, zero)?;
            }

            let remaining = self.function.truncate(remaining, ScalarType::I32)?;
            extents.push(remaining);
            coordinates[axes[axis]] = Some(Expression::Tile(start));

            let mut dimensions = vec![1; shape.len()];
            dimensions[axis] = physical[axis];
            let index = self.function.iota(physical[axis], ScalarType::I32)?;
            let index = self.function.reshape(index, &dimensions)?;
            let inside = self.function.compare(ComparisonDirection::LessThan, index, remaining, Signedness::Signed)?;
            mask = Some(match mask {
                Some(mask) => self.function.and(mask, inside)?,
                None => inside,
            });
        }

        let mut offset = zero;
        for (axis, coordinate) in coordinates.into_iter().enumerate() {
            let coordinate = self.emit(&coordinate.unwrap())?;
            let stride = self.function.scalar(ScalarType::I64, self.globals[*parameter].strides[axis] as u64)?;
            let scaled = self.function.multiply(coordinate, stride)?;
            offset = self.function.add(offset, scaled)?;
        }

        let global = &self.globals[*parameter];
        let strides = axes.iter().map(|&axis| global.strides[axis]).collect::<Vec<_>>();
        let base = self.function.offset(global.pointer, offset)?;
        let view = self.function.tensor_view(base, &extents, &strides)?;
        let dimensions = physical.iter().map(|&extent| extent as i32).collect::<Vec<_>>();
        let view = self.function.partition_view(view, &dimensions, Some(PaddingValue::Zero))?;
        let index = self.function.scalar(ScalarType::I32, 0)?;
        let loaded = self.function.load(view, &vec![index; physical.len()])?;
        Ok(Some((loaded, mask.unwrap())))
    }

    /// Appends the bounds of a loop over `0..extent` and returns its start, its end, and its step.
    fn range(&mut self, extent: usize) -> Result<[TileValue; 3], Error> {
        let end = self.function.scalar(ScalarType::I32, extent as u64)?;
        let start = self.function.scalar(ScalarType::I32, 0)?;
        let step = self.function.scalar(ScalarType::I32, 1)?;
        Ok([start, end, step])
    }

    /// Returns `block` when the decoding of the launch grid has already peeled a coordinate off, and appends the index
    /// of the executing block as a signed `i64` scalar otherwise.
    fn block_index(&mut self, block: Option<TileValue>) -> Result<TileValue, Error> {
        match block {
            Some(block) => Ok(block),
            None => {
                let [index, _, _] = self.function.block_index();
                self.function.extend(index, ScalarType::I64, Signedness::Signed)
            }
        }
    }

    /// Appends the operations of `expression`, operands first and from left to right, and returns its value.
    fn emit(&mut self, expression: &Expression) -> Result<TileValue, Error> {
        match expression {
            Expression::Tile(value) => Ok(*value),
            Expression::Scalar(element, bits) => self.function.scalar(*element, *bits),
            Expression::Add(left, right) => {
                let (left, right) = (self.emit(left)?, self.emit(right)?);
                self.function.add(left, right)
            }
            Expression::Minimum(left, right) => {
                let (left, right) = (self.emit(left)?, self.emit(right)?);
                self.function.minimum(left, right, Signedness::Signed)
            }
            Expression::LessThan(left, right) => {
                let (left, right) = (self.emit(left)?, self.emit(right)?);
                self.function.compare(ComparisonDirection::LessThan, left, right, Signedness::Signed)
            }
            Expression::And(left, right) => {
                let (left, right) = (self.emit(left)?, self.emit(right)?);
                self.function.and(left, right)
            }
        }
    }

    /// Appends the operations of every expression in `expressions`, in order, and returns their values.
    fn emit_all<'e>(&mut self, expressions: impl IntoIterator<Item = &'e Expression>) -> Result<Vec<TileValue>, Error> {
        expressions.into_iter().map(|expression| self.emit(expression)).collect()
    }

    /// Appends the remainder of the signed division of `value` by `divisor` that has the sign of `divisor`. This is a
    /// truncating remainder followed by a correction where the remainder is not zero and its sign differs from the sign
    /// of the divisor. A constant divisor is a canonical extent, which is not negative.
    fn modulo(&mut self, value: TileValue, divisor: &Expression) -> Result<TileValue, Error> {
        let constant = matches!(divisor, Expression::Scalar(..));
        let divisor = self.emit(divisor)?;
        let remainder = self.function.remainder(value, divisor)?;
        let zero = self.function.scalar(ScalarType::I64, 0)?;
        let negative = self.function.compare(ComparisonDirection::LessThan, remainder, zero, Signedness::Signed)?;
        let negative_divisor = if constant {
            self.function.scalar(ScalarType::I1, 0)?
        } else {
            self.function.compare(ComparisonDirection::LessThan, divisor, zero, Signedness::Signed)?
        };

        let opposite = self.function.xor(negative, negative_divisor)?;
        let inexact = self.function.compare(ComparisonDirection::NotEqual, remainder, zero, Signedness::Signed)?;
        let correct = self.function.and(opposite, inexact)?;
        let corrected = self.function.add(remainder, divisor)?;
        self.function.select(correct, corrected, remainder)
    }

    /// Appends a checked [`BlockMapping`] over dimensions using its existing arena.
    fn mapping(&mut self, mapping: &BlockMapping, inputs: &[Expression]) -> Result<Vec<Expression>, Error> {
        let program = mapping.program();
        let mut values = vec![None; program.atoms().len()];
        for (id, input) in program.input_ids().iter().zip(inputs) {
            values[id.index()] = Some(input.clone());
        }
        for (index, atom) in program.atoms().iter().enumerate() {
            if let Atom::Constant(ArrayIrValue::Dimension(value)) = atom {
                values[index] = Some(Expression::dimension(value.extent()));
            }
        }

        for instruction in program.instructions() {
            self.charge(1)?;
            let ArrayIrOperation::Dimension(operation) = instruction.operation() else { unreachable!() };
            let inputs = instruction.inputs().iter().map(|id| values[id.index()].as_ref().unwrap()).collect::<Vec<_>>();
            values[instruction.outputs()[0].index()] = Some(Expression::Tile(self.arithmetic(operation, &inputs)?));
        }

        Ok(program.output_ids().iter().map(|id| values[id.index()].clone().unwrap()).collect())
    }

    /// Appends a [`DimensionOperation`] only when canonical bounds already prove that it cannot raise an assertion.
    fn arithmetic(
        &mut self,
        operation: &DimensionOperation<DimensionValue>,
        inputs: &[&Expression],
    ) -> Result<TileValue, Error> {
        if operation.effects().has_execution_effects() {
            return Err(unsupported(operation.name(), "dimension arithmetic must be proven total"));
        }
        if let DimensionOperation::Constant(operation) = operation {
            return self.function.scalar(ScalarType::I64, operation.value().extent() as u64);
        }
        if let DimensionOperation::Pow(_) = operation {
            return Err(unsupported(operation.name(), "dimension operation is outside the arithmetic subset"));
        }

        let (left, right) = (self.emit(inputs[0])?, self.emit(inputs[1])?);
        match operation {
            DimensionOperation::Constant(_) => unreachable!(),
            DimensionOperation::Max(_) => self.function.maximum(left, right, Signedness::Signed),
            DimensionOperation::Min(_) => self.function.minimum(left, right, Signedness::Signed),
            DimensionOperation::Add(_) => self.function.add(left, right),
            DimensionOperation::Sub(_) => self.function.subtract(left, right),
            DimensionOperation::SaturatingSub(_) => {
                let difference = self.function.subtract(left, right)?;
                let zero = self.function.scalar(ScalarType::I64, 0)?;
                self.function.maximum(difference, zero, Signedness::Signed)
            }
            DimensionOperation::Mul(_) => self.function.multiply(left, right),
            DimensionOperation::Div(_) => self.function.floor_divide(left, right),

            // Canonical dimensions are non-negative and total division proves a positive divisor, so signed remainder
            // already coincides with Euclidean modulo.
            DimensionOperation::Rem(_) => self.function.remainder(left, right),
            DimensionOperation::Pow(_) => unreachable!(),
        }
    }

    /// Splits a whole-array map with no logical grid axes into independent blocks and returns the block count. Returns
    /// one and leaves the windows unchanged when the body needs the ordinary lowering.
    fn split_elementwise<E: CuTileExtension>(
        &mut self,
        region: RegionRef<'_, ArrayIrValue<Array>, KernelOperation<E>>,
        parameters: &[Parameter],
        inputs: &mut [Value],
    ) -> Result<u32, Error> {
        // Large tiles can exhaust the register budget during assembly. On `sm_121`, a 4096-element `i64` complement
        // still fits without spills. Leave invalid tiles to the original instruction so it retains its diagnostic.
        let Some(Value::Reference { shape, .. }) = inputs.first() else { return Ok(1) };
        if tile_size(shape).is_none_or(|size| size <= 4096) {
            return Ok(1);
        }

        // Identical coordinates preserve exact in-place updates. The launcher snapshots shifted inputs using the full
        // array bounds, so these windows must cover the same indices in every parameter.
        for (input, parameter) in inputs.iter().zip(parameters) {
            let Value::Reference { shape: window, starts, .. } = input else { unreachable!() };
            if window != shape
                || window.iter().copied().ne(parameter.shape.iter().map(|&extent| extent as usize))
                || starts.iter().any(|start| *start != Expression::dimension(0))
            {
                return Ok(1);
            }
        }

        if region.instructions().len() > self.remaining
            || region.atoms().iter().any(|atom| matches!(atom, Atom::Constant(_)))
        {
            return Ok(1);
        }

        // A snapshot at kernel entry preserves reads only before the first write. Multiple stores could also overlap
        // each other, so require a single final store even if the declared parameters are distinct.
        let Some((last, instructions)) = region.instructions().split_last() else { return Ok(1) };
        if !matches!(last.operation(), KernelOperation::Portable(ArrayIrOperation::ReferenceWrite(write))
            if write.transforms().is_empty())
        {
            return Ok(1);
        }

        // A scan mixes elements and an iota depends on the original coordinates even though both preserve shape. Only
        // accept operations that act on corresponding elements and derive their tile shape from their inputs.
        for instruction in instructions {
            let KernelOperation::Portable(operation) = instruction.operation() else { return Ok(1) };
            match operation {
                ArrayIrOperation::Array(
                    ArrayOperation::Neg(_)
                    | ArrayOperation::Abs(_)
                    | ArrayOperation::Add(_)
                    | ArrayOperation::Sub(_)
                    | ArrayOperation::Mul(_)
                    | ArrayOperation::Not(_)
                    | ArrayOperation::And(_)
                    | ArrayOperation::Or(_)
                    | ArrayOperation::Xor(_)
                    | ArrayOperation::Shift(_)
                    | ArrayOperation::CountLeadingZeros(_),
                ) => {}
                ArrayIrOperation::ReferenceRead(read) if read.transforms().is_empty() => {}
                _ => return Ok(1),
            }
        }

        // Spend the block budget on the contiguous axes first. Decode each block index just once for all parameters.
        // Keep the original limits so the usual window mask clips the final block on each axis.
        let mut remaining = CUTILE_BLOCK_ELEMENTS;
        let mut blocks = 1;
        let mut index = self.block_index(None)?;

        for (axis, &extent) in parameters[0].shape.iter().enumerate().rev() {
            let extent = extent as usize;
            let width = extent.next_power_of_two().min(remaining);
            remaining /= width;
            let count = extent.div_ceil(width);
            if count == 1 {
                continue;
            }

            // The original padded tile bounds the block count.
            blocks *= count as u32;
            let count = self.function.scalar(ScalarType::I64, count as u64)?;
            let coordinate = self.function.remainder(index, count)?;
            index = self.function.floor_divide(index, count)?;
            let stride = self.function.scalar(ScalarType::I64, width as u64)?;
            let start = self.function.multiply(coordinate, stride)?;

            for input in inputs.iter_mut() {
                let Value::Reference { shape, starts, partition, .. } = input else { unreachable!() };
                *partition = Err(PartitionFailure::Window);
                shape[axis] = width;
                starts[axis] = Expression::Tile(start);
            }
        }
        Ok(blocks)
    }

    /// Replays a canonical [`RegionRef`] as Tile IR without executing or unrolling dynamic control flow.
    fn region<E: CuTileExtension>(
        &mut self,
        facts: ScalarFacts<'_, E>,
        inputs: &[Value],
        kernel: &VerifiedKernel<'_, E>,
    ) -> Result<Vec<Value>, Error> {
        let region = facts.region;
        let references = kernel.definition().references();
        let mut values = vec![None; region.atoms().len()];
        for (id, value) in region.input_ids().iter().zip(inputs) {
            values[id.index()] = Some(value.clone());
        }

        for (index, atom) in region.atoms().iter().enumerate() {
            if let Atom::Constant(value) = atom {
                values[index] = Some(Value::Expression(match value {
                    ArrayIrValue::Array(value) => Expression::Tile(self.constant(CONSTANT_OPERATION_NAME, value)?),
                    ArrayIrValue::Dimension(value) => Expression::dimension(value.extent()),
                    ArrayIrValue::Reference(_) => {
                        return Err(unsupported(CONSTANT_OPERATION_NAME, "captured references are unsupported"));
                    }
                }));
            }
        }

        for (index, instruction) in region.instructions().iter().enumerate() {
            let id = InstructionId::new(region.id(), index);

            // Attach the instruction's source location to failures from any step of its lowering.
            let results = (|| {
                self.instruction = id;
                self.charge(1)?;
                let mut inputs =
                    instruction.inputs().iter().map(|id| values[id.index()].clone().unwrap()).collect::<Vec<_>>();
                let operation = instruction.operation();
                let types = instruction
                    .inputs()
                    .iter()
                    .map(|id| region.atoms()[id.index()].r#type().into_owned())
                    .collect::<Vec<_>>();

                let descriptors = validated_reference_access_descriptors(operation, instruction.inputs().len())?;
                if descriptors.iter().any(Option::is_some) {
                    let count = operation.base_input_count();
                    let (base, bindings) = inputs.split_at_mut(count);
                    for (reference, descriptor) in base.iter_mut().zip(&descriptors) {
                        let Some(descriptor) = descriptor else { continue };
                        let range = descriptor.bindings();
                        self.apply_transforms(
                            operation.name(),
                            reference,
                            descriptor.transforms(),
                            &bindings[range.start - count..range.end - count],
                            &types[range],
                        )?;
                    }
                    inputs.truncate(count);
                }

                let tile_window = |shape: &[usize], validation: Result<(), TileLoadWindowError>| {
                    validation.map_err(|error| match error {
                        TileLoadWindowError::Type(error) => Error::Type(error),
                        TileLoadWindowError::Unproven { reason } => unsupported(operation.name(), reason),
                    })?;
                    let [base, offsets @ .., value] = inputs.as_slice() else { unreachable!() };
                    let positions = &instruction.inputs()[1..1 + offsets.len()];
                    let partition = facts.partition_tile(base, shape, positions);
                    Ok::<_, Error>((base.offset_window(shape, offsets, partition)?, value.expression()?))
                };

                Ok(match operation {
                    KernelOperation::Extension(extension) => {
                        let intrinsic = extension.intrinsic();
                        if !instruction.regions().is_empty()
                            || descriptors.iter().any(Option::is_some)
                            || !extension.effects().classes().is_empty()
                            || !matches!(extension.memory_semantics()?, KernelExtensionMemorySemantics::Synchronous)
                        {
                            return Err(unsupported(
                                operation.name(),
                                "cuTile intrinsics require pure array operations",
                            ));
                        }

                        let expected = intrinsic.infer_output_types(&types, &[])?;
                        let [result] = instruction.outputs() else {
                            return Err(unsupported(operation.name(), "cuTile intrinsics require exactly one result"));
                        };

                        if region.atoms()[result.index()].r#type().as_ref() != &expected[0] {
                            return Err(unsupported(operation.name(), "incorrect cuTile intrinsic result type"));
                        }

                        let left = self.emit(inputs[0].expression()?)?;
                        let right = self.emit(inputs[1].expression()?)?;
                        let accumulator = self.emit(inputs[2].expression()?)?;
                        let result = match intrinsic {
                            TileIntrinsic::Fma => self.function.fused_multiply_add(left, right, accumulator)?,
                            TileIntrinsic::Mma => self.function.multiply_matrices(left, right, accumulator)?,
                        };

                        vec![Value::computed(result)]
                    }
                    // Match the zero-output assertion before array operations with one output.
                    KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::Assert(operation))) => {
                        return Err(unsupported(
                            operation.name(),
                            "runtime assertions require native failure propagation",
                        ));
                    }
                    KernelOperation::Portable(ArrayIrOperation::Array(operation)) => {
                        let input_types = types
                            .iter()
                            .map(|r#type| match r#type {
                                ArrayIrType::Array(r#type) => Ok(r#type.clone()),
                                _ => Err(unsupported(operation.name(), "array operation received a non-array value")),
                            })
                            .collect::<Result<Vec<_>, _>>()?;

                        let [output] = instruction.outputs() else {
                            return Err(unsupported(
                                operation.name(),
                                "array operations must have exactly one array result",
                            ));
                        };
                        let output = region.atoms()[output.index()].r#type();
                        let ArrayIrType::Array(output) = output.as_ref() else { unreachable!() };
                        let inputs = inputs.iter().map(Value::expression).collect::<Result<Vec<_>, _>>()?;
                        vec![Value::Expression(self.array(operation, &inputs, &input_types, output)?)]
                    }
                    KernelOperation::Portable(ArrayIrOperation::Dimension(operation)) => {
                        let inputs = inputs.iter().map(Value::expression).collect::<Result<Vec<_>, _>>()?;
                        vec![Value::computed(self.arithmetic(operation, &inputs)?)]
                    }
                    KernelOperation::Portable(ArrayIrOperation::DimensionSize(operation)) => {
                        let ArrayIrType::Array(input) = &types[0] else {
                            return Err(unsupported(operation.name(), "dimension size requires an array input"));
                        };
                        let extent = input.shape().dimensions()[operation.axis()]
                            .value()
                            .ok_or_else(|| unsupported(operation.name(), "dynamic dimension size is unsupported"))?;

                        validate_shape(operation.name(), input)?;
                        vec![Value::Expression(Expression::dimension(extent))]
                    }
                    KernelOperation::Portable(ArrayIrOperation::DimensionFromScalar(operation)) => {
                        let ArrayIrType::Array(input) = &types[0] else { unreachable!() };
                        let Some(range) = operation.input_extent_range(input.data_type()) else {
                            return Err(unsupported(
                                operation.name(),
                                "input cannot represent any extent in the declared range",
                            ));
                        };

                        let proven = operation.is_infallible_for(input.data_type())
                            || facts.proves_extent(instruction.inputs()[0], &range);
                        if !proven {
                            let Some(clamped) = &mut self.clamped else {
                                return Err(unsupported(
                                    operation.name(),
                                    "a running kernel cannot report an invalid index, so prove that the index \
                                     is valid or limit it with `Options::with_clamped_indices`",
                                ));
                            };
                            clamped.insert(id);
                        }

                        let mut extent = self.converted(
                            operation.name(),
                            inputs[0].expression()?,
                            input.data_type(),
                            DataType::I64,
                        )?;

                        if !proven {
                            // Apply the upper limit first, without a sign for unsigned inputs. A large `u64` value is
                            // negative as an `i64` and would otherwise select the minimum.
                            let maximum = self.function.scalar(ScalarType::I64, *range.end() as u64)?;
                            extent = self.function.minimum(extent, maximum, signedness(input.data_type()))?;
                            let minimum = self.function.scalar(ScalarType::I64, *range.start() as u64)?;
                            extent = self.function.maximum(extent, minimum, Signedness::Signed)?;
                        }
                        vec![Value::computed(extent)]
                    }

                    // A dimension already is a signed `i64` scalar.
                    KernelOperation::Portable(ArrayIrOperation::DimensionToScalar(_)) => {
                        vec![Value::computed(self.emit(inputs[0].expression()?)?)]
                    }
                    KernelOperation::Portable(ArrayIrOperation::ReferenceRead(operation)) => {
                        let tile = if let Value::Scratch(slot) = inputs[0] {
                            slot.ok_or_else(|| unsupported(operation.name(), "uninitialized scratch"))?
                        } else {
                            self.read_window(operation.name(), &inputs[0], None)?
                        };
                        vec![Value::computed(tile)]
                    }
                    KernelOperation::Portable(ArrayIrOperation::ReferenceWrite(operation)) => {
                        if matches!(inputs[0], Value::Scratch(_)) {
                            let tile = self.emit(inputs[1].expression()?)?;
                            values[instruction.inputs()[0].index()] = Some(Value::Scratch(Some(tile)));
                        } else {
                            self.write(operation.name(), &inputs[0], inputs[1].expression()?)?;
                        }
                        vec![]
                    }
                    KernelOperation::Portable(ArrayIrOperation::ReferenceSwap(operation)) => {
                        let previous = if references.swap_lowering(id) == Some(KernelSwapLowering::Store) {
                            vec![]
                        } else {
                            vec![Value::computed(self.read_window(operation.name(), &inputs[0], None)?)]
                        };
                        self.write(operation.name(), &inputs[0], inputs[1].expression()?)?;
                        previous
                    }
                    KernelOperation::Portable(ArrayIrOperation::ReferenceAddUpdate(operation)) => {
                        // The update loads, adds, and stores one window under a single pointer and mask computation. A
                        // rank-0 parameter has no window indices, so its single element is loaded and stored directly.
                        let ArrayIrType::Reference(reference) = &types[0] else { unreachable!() };
                        let ArrayIrType::Array(update_type) = &types[1] else { unreachable!() };
                        let data_type = reference.referent().data_type();
                        if is_fp8(data_type) {
                            return Err(unsupported(
                                operation.name(),
                                "FP8 additive updates require explicit widening",
                            ));
                        }

                        let update = inputs[1].expression()?;
                        let update_type = update_type.data_type();
                        if matches!(&inputs[0], Value::Reference { fixed, .. } if fixed.is_empty()) {
                            let current = self.read(operation.name(), &inputs[0], None)?;
                            let update = self.converted(operation.name(), update, update_type, data_type)?;
                            let sum = self.function.add(current, update)?;
                            self.write(operation.name(), &inputs[0], &Expression::Tile(sum))?;
                        } else {
                            let (_, pointers, mask) = self.window_pointers(operation.name(), &inputs[0])?;

                            let padding = self.function.scalar(element(operation.name(), data_type)?, 0)?;
                            let current = self.function.load_pointers(pointers, mask, padding)?;
                            let update = self.converted(operation.name(), update, update_type, data_type)?;
                            let sum = self.function.add(current, update)?;
                            self.function.store_pointers(pointers, sum, mask)?;
                        }
                        vec![]
                    }
                    KernelOperation::Portable(ArrayIrOperation::ReferenceAtomicAddUpdate(operation)) => {
                        let ArrayIrType::Reference(reference) = &types[0] else { unreachable!() };
                        let ArrayIrType::Array(update_type) = &types[1] else { unreachable!() };
                        let data_type = reference.referent().data_type();
                        self.validate_atomic_add(operation.name(), data_type)?;
                        let (_, pointers, mask) = self.window_pointers(operation.name(), &inputs[0])?;
                        let update = self.converted(
                            operation.name(),
                            inputs[1].expression()?,
                            update_type.data_type(),
                            data_type,
                        )?;
                        self.function.atomic_add(pointers, update, Some(mask), MemoryOrdering::AcqRel)?;
                        vec![]
                    }
                    KernelOperation::Portable(ArrayIrOperation::Compare(operation)) => {
                        let (left, right) = (self.emit(inputs[0].expression()?)?, self.emit(inputs[1].expression()?)?);
                        vec![Value::computed(self.function.compare(
                            operation.direction(),
                            left,
                            right,
                            Signedness::Signed,
                        )?)]
                    }
                    KernelOperation::Portable(ArrayIrOperation::Condition(operation)) => {
                        let ArrayIrType::Array(predicate_type) = &types[0] else { unreachable!() };
                        if predicate_type.rank() != 0 {
                            return Err(unsupported(operation.name(), "batched predicates require per item masking"));
                        }
                        self.condition(&facts, instruction, &inputs, kernel)?
                    }
                    KernelOperation::Portable(ArrayIrOperation::While(operation)) => {
                        // Kernel verification rejects unbounded loops, including loops in nested regions.
                        self.while_loop(&facts, id, inputs, operation.iteration_bound().unwrap(), kernel)?
                    }
                    KernelOperation::Portable(ArrayIrOperation::Assert(operation)) => {
                        return Err(unsupported(
                            operation.name(),
                            "runtime assertions require native failure propagation",
                        ));
                    }
                    KernelOperation::Scratch(operation) => {
                        let slot = kernel.private_scratch(id).ok_or_else(|| {
                            unsupported(operation.name(), "scratch requires whole private accesses in the entry region")
                        })?;
                        let r#type = slot.referent();
                        if !matches!(r#type.data_type(), DataType::F16 | DataType::BF16 | DataType::F32)
                            || r#type.memory() != Memory::Device
                            || r#type.sharding().is_some()
                            || !r#type.has_contiguous_row_major_layout()
                            || slot.alignment() > 16
                        {
                            return Err(unsupported(
                                operation.name(),
                                "scratch requires dense unsharded row-major F16, BF16 or F32 device arrays with \
                                 alignment at most 16",
                            ));
                        }
                        validate_shape(operation.name(), r#type)?;
                        vec![Value::Scratch(None)]
                    }
                    KernelOperation::TileLoad(operation) => {
                        let (reference, padding) =
                            tile_window(operation.block_shape(), operation.validate_total_windows(&types))?;
                        vec![Value::computed(self.read_window(operation.name(), &reference, Some(padding))?)]
                    }
                    KernelOperation::TileStore(operation) => {
                        let (reference, value) =
                            tile_window(operation.block_shape(), operation.validate_total_windows(&types))?;
                        if !operation.is_atomic() {
                            self.write(operation.name(), &reference, value)?;
                        } else if operation.is_reduction()
                            && let Some((view, indices)) = self.partition(operation.name(), &reference)?
                        {
                            let value = self.emit(value)?;
                            self.function.reduce_sum(view, &indices, value)?;
                        } else {
                            let ArrayIrType::Reference(destination) = &types[0] else { unreachable!() };
                            self.validate_atomic_add(operation.name(), destination.referent().data_type())?;
                            let (_, pointers, mask) = self.window_pointers(operation.name(), &reference)?;
                            let value = self.emit(value)?;
                            let ordering =
                                if operation.is_reduction() { MemoryOrdering::Relaxed } else { MemoryOrdering::AcqRel };
                            self.function.atomic_add(pointers, value, Some(mask), ordering)?;
                        }
                        vec![]
                    }
                    KernelOperation::AsyncCopy(operation) if matches!(inputs[1], Value::Scratch(_)) => {
                        // Read the projected window with its original strides at issue. Only the matching wait makes
                        // this program's snapshot visible to reads of its private scratch slot.
                        let snapshot = self.read_window(operation.name(), &inputs[0], None)?;
                        vec![Value::PendingCopy { destination: instruction.inputs()[1], snapshot }]
                    }
                    KernelOperation::Wait(_) => {
                        let Value::PendingCopy { destination, snapshot } = inputs[0] else {
                            return Err(unsupported(operation.name(), "wait requires an outstanding private copy"));
                        };
                        values[destination.index()] = Some(Value::Scratch(Some(snapshot)));
                        vec![]
                    }
                    KernelOperation::MaskedLoad(operation) => {
                        let (parameter, indices, mask) =
                            self.masked_window(operation.name(), &inputs[0], inputs[1].expression()?)?;
                        let other = inputs[2].expression()?;
                        let loaded = self.masked_gather(operation.name(), parameter, &indices, mask, other)?;
                        if let Some((view, _)) = self.window_view(&inputs[0])? {
                            let other = self.emit(other)?;
                            let view = self.function.select(mask, view, other)?;
                            self.function.add_window_view(loaded, view)?;
                        }
                        vec![Value::computed(loaded)]
                    }
                    KernelOperation::MaskedStore(operation) => {
                        let (parameter, indices, mask) =
                            self.masked_window(operation.name(), &inputs[0], inputs[2].expression()?)?;
                        self.scatter(parameter, &indices, inputs[1].expression()?, &Expression::Tile(mask))?;
                        vec![]
                    }
                    KernelOperation::MaskedSwap(operation) => {
                        let (parameter, indices, logical_mask) =
                            self.masked_window(operation.name(), &inputs[0], inputs[2].expression()?)?;
                        if references.swap_lowering(id) == Some(KernelSwapLowering::Store) {
                            self.scatter(
                                parameter,
                                &indices,
                                inputs[1].expression()?,
                                &Expression::Tile(logical_mask),
                            )?;
                            vec![]
                        } else {
                            let indices = self.emit_all(&indices)?;

                            let (pointers, bounded_mask) = self.element_pointers(parameter, &indices, logical_mask)?;
                            let padding = self
                                .function
                                .scalar(element(operation.name(), self.globals[parameter].data_type)?, 0)?;

                            let loaded = self.function.load_pointers(pointers, bounded_mask, padding)?;
                            if let Some((view, _)) = self.window_view(&inputs[0])? {
                                self.function.add_window_view(loaded, view)?;
                            }

                            let other = self.emit(inputs[3].expression()?)?;
                            let previous = self.function.select(logical_mask, loaded, other)?;
                            let value = self.emit(inputs[1].expression()?)?;
                            self.function.store_pointers(pointers, value, bounded_mask)?;
                            vec![Value::computed(previous)]
                        }
                    }
                    KernelOperation::MaskedAtomicAddUpdate(operation) => {
                        let ArrayIrType::Reference(reference) = &types[0] else { unreachable!() };
                        let data_type = reference.referent().data_type();
                        self.validate_atomic_add(operation.name(), data_type)?;
                        let (parameter, indices, mask) =
                            self.masked_window(operation.name(), &inputs[0], inputs[2].expression()?)?;
                        let indices = self.emit_all(&indices)?;
                        let value = self.emit(inputs[1].expression()?)?;
                        let (pointers, bounded_mask) = self.element_pointers(parameter, &indices, mask)?;
                        self.function.atomic_add(pointers, value, Some(bounded_mask), MemoryOrdering::AcqRel)?;
                        vec![]
                    }
                    KernelOperation::WindowMask(operation) => {
                        let mut reference = inputs[0].clone();
                        self.apply_transforms(
                            operation.name(),
                            &mut reference,
                            operation.transforms(),
                            &inputs[1..],
                            &types[1..],
                        )?;
                        let Value::Reference { shape, .. } = &reference else { unreachable!() };
                        let (_, _, mask) = self.window(operation.name(), &reference)?;
                        let shape = physical_shape(shape);
                        vec![Value::computed(if mask == Expression::TRUE {
                            self.function.full(&shape, ScalarType::I1, 1)?
                        } else {
                            let mask = self.emit(&mask)?;
                            self.function.broadcast(mask, &shape)?
                        })]
                    }
                    operation => {
                        return Err(unsupported(operation.name(), "operation is outside the portable cuTile subset"));
                    }
                })
            })()
            .map_err(|error| error.at_instruction(id, instruction.provenance()))?;

            for (id, result) in instruction.outputs().iter().zip(results) {
                values[id.index()] = Some(result);
            }
        }

        Ok(region.output_ids().iter().map(|id| values[id.index()].clone().unwrap()).collect())
    }

    /// Lowers the selected branch's array and dimension results. References pass through unchanged when both branches
    /// select the same window.
    fn condition<E: CuTileExtension>(
        &mut self,
        facts: &ScalarFacts<'_, E>,
        instruction: &Instruction<KernelOperation<E>>,
        inputs: &[Value],
        kernel: &VerifiedKernel<'_, E>,
    ) -> Result<Vec<Value>, Error> {
        let operation = instruction.operation().name();
        let [then, otherwise] = instruction.regions() else {
            return Err(unsupported(operation, "conditions must have exactly two branches"));
        };

        // Both branches receive the inputs after the predicate in the same order.
        let ranges = instruction.inputs()[1..]
            .iter()
            .map(|input| facts.range(*input, ScalarFacts::<E>::MAXIMUM_DEPTH))
            .collect::<Vec<_>>();

        let condition = self.emit(inputs[0].expression()?)?;
        let mut branch = |id| {
            self.function.begin(&[]);
            self.enter(operation)?;
            let branch = ScalarFacts { ranges: ranges.clone(), ..ScalarFacts::new(facts.region.with_id(id)?) };
            let outputs = self.region(branch, &inputs[1..], kernel)?;
            let mut yielded = Vec::new();
            for output in &outputs {
                if let Value::Expression(expression) = output {
                    yielded.push(self.emit(expression)?);
                }
            }

            self.function.yield_with(&yielded);
            let block = self.function.end();
            self.depth -= 1;
            Ok::<_, Error>((block, outputs, yielded))
        };

        let (then, mut outputs, yielded) = branch(*then)?;
        let (otherwise, alternate, _) = branch(*otherwise)?;
        for (left, right) in outputs.iter().zip(&alternate) {
            match (left, right) {
                (Value::Expression(_), Value::Expression(_)) => {}
                (Value::Reference { .. }, Value::Reference { .. }) if left == right => {}
                _ => return Err(unsupported(operation, "branch reference outputs must denote the same window")),
            }
        }

        let types = yielded.iter().map(|&value| self.function.r#type(value).clone()).collect::<Vec<_>>();
        let mut results = self.function.branch(condition, then, otherwise, &types)?.into_iter();
        for output in &mut outputs {
            if let Value::Expression(_) = output {
                *output = Value::computed(results.next().unwrap());
            }
        }

        Ok(outputs)
    }

    /// Emits a loop over a static or runtime trip count when the condition proves one. Otherwise an activity flag stops
    /// evaluation after the first false predicate. Reference windows stay fixed in all three cases.
    fn while_loop<E: CuTileExtension>(
        &mut self,
        facts: &ScalarFacts<'_, E>,
        id: InstructionId,
        mut carries: Vec<Value>,
        bound: usize,
        kernel: &VerifiedKernel<'_, E>,
    ) -> Result<Vec<Value>, Error> {
        let instruction = &facts.region.instructions()[id.index()];
        let operation = instruction.operation().name();
        if bound > i32::MAX as usize {
            return Err(unsupported(operation, "iteration bound exceeds signed 32-bit indexing"));
        }

        let mut condition = ScalarFacts::new(facts.region.with_id(instruction.regions()[0])?);
        if condition.region.output_types()[0].is_batched_while_predicate() {
            return Err(unsupported(operation, "batched predicates require per item masking"));
        }

        let mut body = ScalarFacts::new(facts.region.with_id(instruction.regions()[1])?);

        // Only a carry that the body returns unchanged keeps its range from outside. The condition also sees the final
        // value of the loop index, so the range of the index holds just in the body.
        for (position, input) in instruction.inputs().iter().enumerate() {
            if body.region.input_ids()[position] == body.region.output_ids()[position] {
                body.ranges[position] = facts.range(*input, ScalarFacts::<E>::MAXIMUM_DEPTH);
            }
        }

        // Charge the condition even when the native counter replaces it. Only a static limit consumes a literal.
        let counted = kernel.counted_loop(id);
        let (counter, trips, limit) = if let Some((position, range)) = &counted {
            self.charge(condition.region.instructions().len() + 1)?;
            body.ranges[*position] = Some(range.start as i128..=range.end as i128 - 1);
            (Some(*position), range.len(), None)
        } else if let Some((position, limit)) = facts.runtime_loop(instruction.inputs(), &condition, &body) {
            self.charge(condition.region.instructions().len())?;
            body.ranges[position] = Some(0..=bound as i128 - 1);
            (Some(position), bound, Some(limit))
        } else {
            condition.ranges.clone_from(&body.ranges);
            if let Some(range) = facts.induction(instruction.inputs(), &condition, &body, bound) {
                body.ranges[0] = Some(range);
            }
            (None, bound, None)
        };

        // Capture invariant coordinates directly. Retain floating-point block arguments so a product formed before the
        // loop cannot contract with an addition inside it and change where the product rounds.
        let mut positions = Vec::new();
        let mut initial = Vec::new();
        for (position, carry) in carries.iter().enumerate() {
            match carry {
                Value::Expression(value) => {
                    let input = body.region.input_ids()[position];
                    let floating = matches!(
                        body.region.atoms()[input.index()].r#type().as_ref(),
                        ArrayIrType::Array(array) if array.data_type().is_floating_point()
                    );
                    if Some(position) != counter && (floating || input != body.region.output_ids()[position]) {
                        positions.push(position);
                        initial.push(self.emit(value)?);
                    }
                }
                Value::Reference { .. } => {}
                Value::Scratch(_) | Value::PendingCopy { .. } => {
                    return Err(unsupported(operation, "private scratch cannot cross loop regions"));
                }
            }
        }

        if counter.is_none() {
            initial.push(self.function.scalar(ScalarType::I1, 1)?);
        }

        let [start, end, step] = self.range(trips)?;
        let end = if let Some(limit) = limit {
            // Clamp before interpreting the end as signed. Even a limit above `i32::MAX` then fits the loop counter.
            let limit = self.emit(carries[limit].expression()?)?;
            self.function.minimum(limit, end, Signedness::Unsigned)?
        } else {
            end
        };

        let mut types = vec![tile(&[], ScalarType::I32)];
        types.extend(initial.iter().map(|value| self.function.r#type(*value).clone()));
        let arguments = self.function.begin(&types);
        self.enter(operation)?;

        for (&position, &argument) in positions.iter().zip(&arguments[1..]) {
            carries[position] = Value::computed(argument);
        }

        let predicate = if let Some((position, range)) = &counted {
            // Only the trip count must fit in `i32`. Add the original lower bound after widening the counter.
            let mut index = self.function.extend(arguments[0], ScalarType::I64, Signedness::Signed)?;
            if range.start != 0 {
                let offset = self.function.scalar(ScalarType::I64, range.start as u64)?;
                index = self.function.add(index, offset)?;
            }
            carries[*position] = Value::computed(index);
            None
        } else if let Some(position) = counter {
            carries[position] = Value::computed(self.function.assume_non_negative(arguments[0])?);
            None
        } else {
            // An active iteration evaluates the predicate, which becomes the activity flag.
            self.function.begin(&[]);
            self.enter(operation)?;
            let predicate = self.region(condition, &carries, kernel)?;
            let predicate = self.emit(predicate[0].expression()?)?;

            self.function.begin(&[]);
            self.enter(operation)?;
            Some(predicate)
        };

        let next = self.region(body, &carries, kernel)?;
        for (carry, next) in carries.iter().zip(&next) {
            match (carry, next) {
                (Value::Expression(_), Value::Expression(_)) => {}
                (Value::Reference { .. }, Value::Reference { .. }) if carry == next => {}
                _ => {
                    return Err(unsupported(operation, "loop-carried reference windows must remain unchanged"));
                }
            }
        }

        let mut updated = self.emit_all(positions.iter().map(|&position| next[position].expression().unwrap()))?;
        if let Some(predicate) = predicate {
            self.function.yield_with(&updated);
            let body = self.function.end();
            self.depth -= 1;

            self.function.begin(&[]);
            self.enter(operation)?;
            self.function.yield_with(&arguments[1..=positions.len()]);
            let skipped = self.function.end();
            self.depth -= 1;

            updated = self.function.branch(predicate, body, skipped, &types[1..=positions.len()])?;
            updated.push(predicate);
            self.function.yield_with(&updated);
            let evaluated = self.function.end();
            self.depth -= 1;

            self.function.begin(&[]);
            self.enter(operation)?;
            self.function.yield_with(&arguments[1..]);
            let inactive = self.function.end();
            self.depth -= 1;

            let active = arguments[positions.len() + 1];
            updated = self.function.branch(active, evaluated, inactive, &types[1..])?;
        }

        self.function.continue_with(&updated);
        let iteration = self.function.end();
        self.depth -= 1;

        let results = self.function.repeat(start, end, step, &initial, iteration)?;
        for (position, result) in positions.into_iter().zip(results) {
            carries[position] = Value::computed(result);
        }
        if let Some((position, range)) = counted {
            carries[position] = Value::Expression(Expression::dimension(range.end));
        } else if let Some(position) = counter {
            carries[position] = Value::computed(end);
        }

        Ok(carries)
    }

    /// Validates the element type and target of an atomic addition before constructing any pointers.
    fn validate_atomic_add(&self, operation: &'static str, data_type: DataType) -> Result<(), Error> {
        if !is_atomic_add_type(data_type) {
            return Err(unsupported(
                operation,
                "atomic addition requires 32/64-bit integer or `f16`, `bf16`, `f32`, or `f64` elements",
            ));
        }
        if data_type == DataType::BF16 && self.target.compute_capability().0 < 9 {
            return Err(unsupported(operation, "`bf16` atomic addition requires CUDA target `sm_90` or newer"));
        }
        Ok(())
    }

    /// Appends a uniform [`Array`] literal with its exact element bits.
    fn constant(&mut self, operation: &'static str, value: &Array) -> Result<TileValue, Error> {
        let r#type = value.r#type();
        let shape = validate_shape(operation, &r#type)?;
        self.charge(Array::element_count(&r#type)?)?;
        let size = ArrayAddressing::element_byte_width_for_data_type(r#type.data_type());
        let bytes = value.logical_bytes();
        if bytes.chunks_exact(size).any(|chunk| chunk != &bytes[..size]) {
            return Err(unsupported(operation, "non-uniform array literals are not yet supported"));
        }

        let mut bits = [0u8; 8];
        if !bytes.is_empty() {
            bits[..size].copy_from_slice(&bytes[..size]);
        }
        let scalar = self.literal(operation, r#type.data_type(), u64::from_le_bytes(bits))?;
        self.function.broadcast(scalar, &physical_shape(&shape))
    }

    /// Appends one scalar of `data_type` with its exact little-endian `bits`. A floating-point scalar is the bitcast of
    /// an integer constant of the same width.
    fn literal(&mut self, operation: &'static str, data_type: DataType, bits: u64) -> Result<TileValue, Error> {
        let (integer, float) = match element(operation, data_type)? {
            float @ (ScalarType::F16 | ScalarType::BF16) => (ScalarType::I16, float),
            ScalarType::F32 => (ScalarType::I32, ScalarType::F32),
            ScalarType::F64 => (ScalarType::I64, ScalarType::F64),
            float @ (ScalarType::F8E4M3FN | ScalarType::F8E5M2) => (ScalarType::I8, float),
            integer => return self.function.scalar(integer, bits),
        };
        let bits = self.function.scalar(integer, bits)?;
        self.function.bitcast(bits, float)
    }

    /// Appends the operations of `expression`, whose elements have type `source`, followed by their conversion to
    /// elements of type `target`.
    fn converted(
        &mut self,
        operation: &'static str,
        expression: &Expression,
        source: DataType,
        target: DataType,
    ) -> Result<TileValue, Error> {
        let value = self.emit(expression)?;
        self.convert(operation, value, source, target)
    }

    /// Appends the conversion of `value` from elements of type `source` to elements of type `target`. A Boolean
    /// converts to zero or one, numeric values convert to the Boolean that holds unless they are zero, floating-point
    /// to integer conversions saturate with NaN mapped to zero, and integers of one width share their elements.
    fn convert(
        &mut self,
        operation: &'static str,
        value: TileValue,
        source: DataType,
        target: DataType,
    ) -> Result<TileValue, Error> {
        if source == target {
            return Ok(value);
        }
        let (from, to) = (element(operation, source)?, element(operation, target)?);
        if is_fp8(source) || is_fp8(target) {
            return match (source, target) {
                (DataType::F8E4M3FN | DataType::F8E5M2, DataType::BF16 | DataType::F16 | DataType::F32) => {
                    self.function.float_to_float(value, to)
                }
                (DataType::BF16 | DataType::F16 | DataType::F32, DataType::F8E4M3FN | DataType::F8E5M2) => {
                    self.narrow_to_fp8(value, from, target, to)
                }
                _ => Err(unsupported(operation, "FP8 conversions require `f16`, `bf16`, or `f32` counterparts")),
            };
        }

        match (source.is_floating_point(), target.is_floating_point()) {
            (true, true) => self.function.float_to_float(value, to),
            (true, false) if target == DataType::Boolean => {
                let zero = self.function.scalar(from, 0)?;
                self.function.compare(ComparisonDirection::NotEqual, value, zero, Signedness::Signed)
            }
            (true, false) => self.saturating_float_to_integer(value, source, target, to),
            (false, true) => self.function.integer_to_float(value, to, signedness(source)),
            (false, false) if target == DataType::Boolean => {
                let zero = self.function.scalar(from, 0)?;
                self.function.compare(ComparisonDirection::NotEqual, value, zero, signedness(source))
            }
            (false, false) => match scalar_bits(from).cmp(&scalar_bits(to)) {
                Ordering::Less => self.function.extend(value, to, signedness(source)),
                Ordering::Equal => Ok(value),
                Ordering::Greater => self.function.truncate(value, to),
            },
        }
    }

    /// Appends a non-saturating conversion from `f16`, `bf16`, or `f32` (i.e., `from`) to `f8e4m3fn` or `f8e5m2` (i.e.,
    /// `target` and `to`) matching `ryft-core` rounding, signed NaN preservation, and overflow policies, where `f8e5m2`
    /// overflows to `+-inf` at `|x| >= 61440.0` and `f8e4m3fn` overflows to signed NaN at `|x| > 464.0`, overriding
    /// PTX's saturating `ftof` behavior.
    fn narrow_to_fp8(
        &mut self,
        value: TileValue,
        from: ScalarType,
        target: DataType,
        to: ScalarType,
    ) -> Result<TileValue, Error> {
        let limit = if target == DataType::F8E4M3FN { 464.0f32 } else { 61440.0 };
        let (integer_type, sign_bit, limit_bits) = match from {
            ScalarType::F16 => (ScalarType::I16, 1u64 << 15, f16::from_f32(limit).to_bits() as u64),
            ScalarType::BF16 => (ScalarType::I16, 1u64 << 15, bf16::from_f32(limit).to_bits() as u64),
            ScalarType::F32 => (ScalarType::I32, 1u64 << 31, limit.to_bits() as u64),
            _ => unreachable!(),
        };

        let narrowed = self.function.float_to_float(value, to)?;
        let narrowed_bits = self.function.bitcast(narrowed, ScalarType::I8)?;
        let raw = self.function.bitcast(value, integer_type)?;
        let sign_mask = self.function.scalar(integer_type, sign_bit)?;
        let sign = self.function.and(raw, sign_mask)?;
        let zero = self.function.scalar(integer_type, 0)?;
        let is_negative = self.function.compare(ComparisonDirection::NotEqual, sign, zero, Signedness::Unsigned)?;
        let is_nan = self.function.compare(ComparisonDirection::NotEqual, value, value, Signedness::Signed)?;

        let result_bits = match target {
            DataType::F8E4M3FN => {
                let abs_value = self.function.abs(value)?;
                let limit = self.function.scalar(from, limit_bits)?;
                let overflow =
                    self.function.compare(ComparisonDirection::GreaterThan, abs_value, limit, Signedness::Signed)?;
                let special = self.function.or(overflow, is_nan)?;
                let positive_nan = self.function.scalar(ScalarType::I8, 0x7f)?;
                let negative_nan = self.function.scalar(ScalarType::I8, 0xff)?;
                let signed_nan = self.function.select(is_negative, negative_nan, positive_nan)?;
                self.function.select(special, signed_nan, narrowed_bits)?
            }
            DataType::F8E5M2 => {
                let positive_limit = self.function.scalar(from, limit_bits)?;
                let negative_limit = self.function.scalar(from, limit_bits | sign_bit)?;
                let positive_overflow = self.function.compare(
                    ComparisonDirection::GreaterThanOrEqual,
                    value,
                    positive_limit,
                    Signedness::Signed,
                )?;
                let negative_overflow = self.function.compare(
                    ComparisonDirection::LessThanOrEqual,
                    value,
                    negative_limit,
                    Signedness::Signed,
                )?;

                let positive_infinity = self.function.scalar(ScalarType::I8, 0x7c)?;
                let negative_infinity = self.function.scalar(ScalarType::I8, 0xfc)?;
                let positive_nan = self.function.scalar(ScalarType::I8, 0x7e)?;
                let negative_nan = self.function.scalar(ScalarType::I8, 0xfe)?;
                let signed_nan = self.function.select(is_negative, negative_nan, positive_nan)?;
                let with_positive = self.function.select(positive_overflow, positive_infinity, narrowed_bits)?;
                let with_infinity = self.function.select(negative_overflow, negative_infinity, with_positive)?;
                self.function.select(is_nan, signed_nan, with_infinity)?
            }
            _ => unreachable!(),
        };
        self.function.bitcast(result_bits, to)
    }

    /// Appends a saturating truncating conversion from an IEEE or `bf16` floating-point tile `value` of `source` to the
    /// integer element type `target` (i.e., `to`), mapping NaN to zero and clamping out-of-range values to the numeric
    /// bounds of `target`.
    fn saturating_float_to_integer(
        &mut self,
        value: TileValue,
        source: DataType,
        target: DataType,
        to: ScalarType,
    ) -> Result<TileValue, Error> {
        // Widen half-precision inputs to `f32` so every power-of-two integer bound is exact without overflowing `f16`.
        let (widened, work_float) = if matches!(source, DataType::BF16 | DataType::F16) {
            (self.function.float_to_float(value, ScalarType::F32)?, ScalarType::F32)
        } else {
            (value, if source == DataType::F64 { ScalarType::F64 } else { ScalarType::F32 })
        };
        let bits = target.bit_width() as i32;
        let signed = target.is_signed();
        let lower_bound = if signed { -2.0f64.powi(bits - 1) } else { 0.0 };
        let upper_bound = if signed { 2.0f64.powi(bits - 1) } else { 2.0f64.powi(bits) };
        let [lower_bits, upper_bits] = [lower_bound, upper_bound].map(|number| {
            if work_float == ScalarType::F64 { number.to_bits() } else { (number as f32).to_bits() as u64 }
        });

        let lower_float = self.function.scalar(work_float, lower_bits)?;
        let upper_float = self.function.scalar(work_float, upper_bits)?;
        let zero_float = self.function.scalar(work_float, 0)?;
        let too_low =
            self.function
                .compare(ComparisonDirection::LessThanOrEqual, widened, lower_float, Signedness::Signed)?;
        let too_high =
            self.function
                .compare(ComparisonDirection::GreaterThanOrEqual, widened, upper_float, Signedness::Signed)?;

        let nan = self.function.compare(ComparisonDirection::NotEqual, widened, widened, Signedness::Signed)?;
        let out_of_bounds = self.function.or(too_low, too_high)?;
        let out_of_bounds = self.function.or(out_of_bounds, nan)?;
        let safe = self.function.select(out_of_bounds, zero_float, widened)?;
        let converted = self.function.float_to_integer(safe, to, signedness(target))?;

        if signed {
            let minimum = self.function.scalar(to, 1u64 << (bits - 1))?;
            let maximum = self.function.scalar(to, (1u64 << (bits - 1)) - 1)?;
            let clamped = self.function.select(too_low, minimum, converted)?;
            self.function.select(too_high, maximum, clamped)
        } else {
            let maximum = self.function.scalar(to, u64::MAX)?;
            self.function.select(too_high, maximum, converted)
        }
    }

    /// Lowers an ordinary [`ArrayOperation`], retaining its canonical logical output type.
    fn array(
        &mut self,
        operation: &ArrayOperation<Array>,
        inputs: &[&Expression],
        types: &[ArrayType],
        output: &ArrayType,
    ) -> Result<Expression, Error> {
        let shape = validate_shape(operation.name(), output)?;
        for r#type in types {
            validate_shape(operation.name(), r#type)?;
        }

        let data_type = output.data_type();
        let target = element(operation.name(), data_type)?;
        let physical = physical_shape(&shape);

        // For operations that promote their inputs, convert each input to the common element type chosen by core.
        let sources = types.iter().map(ArrayType::data_type).collect::<Vec<_>>();
        let mut targets = sources.clone();
        if matches!(operation, ArrayOperation::Pow(_)) {
            targets = vec![data_type, data_type];
        } else {
            let promoted_range = match operation {
                ArrayOperation::Min(_)
                | ArrayOperation::Max(_)
                | ArrayOperation::Add(_)
                | ArrayOperation::Sub(_)
                | ArrayOperation::SaturatingSub(_)
                | ArrayOperation::Mul(_)
                | ArrayOperation::Div(_)
                | ArrayOperation::Rem(_)
                | ArrayOperation::Atan2(_)
                | ArrayOperation::LogAddExp(_)
                | ArrayOperation::And(_)
                | ArrayOperation::Or(_)
                | ArrayOperation::Xor(_)
                | ArrayOperation::Compare(_) => Some(0..2),
                ArrayOperation::Clamp(_) => Some(0..3),
                ArrayOperation::Select(_) => Some(1..3),
                _ => None,
            };

            if let Some(range) = promoted_range {
                let promoted = DataType::promoted(&sources[range.clone()]).map_err(TypeError::custom)?;
                for index in range {
                    if sources[index] != promoted {
                        element(operation.name(), promoted)?;
                        targets[index] = promoted;
                    }
                }
            }
        }

        // The verifier checks arity. Convert inputs to Tile IR operands on demand after checking the operation's
        // attributes. Reductions and contractions apply their own conversions.
        let mut operands = inputs
            .iter()
            .enumerate()
            .map(|(index, input)| self.converted(operation.name(), input, sources[index], targets[index]));

        let result = match operation {
            ArrayOperation::Zero(_) | ArrayOperation::ZeroLike(_) => self.function.full(&physical, target, 0)?,
            ArrayOperation::One(_) | ArrayOperation::OneLike(_) => {
                self.function.full(&physical, target, one_bits(target))?
            }
            ArrayOperation::Constant(operation) => {
                return Ok(Expression::Tile(self.constant(operation.name(), operation.value())?));
            }
            ArrayOperation::Iota(iota) => self.iota(operation.name(), &physical, iota.dimension(), data_type)?,
            ArrayOperation::FillLike(operation) => {
                // The fill value is a rank-0 literal, so its logical bytes encode exactly one element.
                let bytes = operation.value().logical_bytes();
                let mut bits = [0u8; 8];
                bits[..bytes.len()].copy_from_slice(&bytes);
                let scalar = self.literal(operation.name(), data_type, u64::from_le_bytes(bits))?;
                self.function.broadcast(scalar, &physical)?
            }
            ArrayOperation::IotaLike(iota) => self.iota(operation.name(), &physical, iota.dimension(), data_type)?,
            ArrayOperation::Min(_) | ArrayOperation::Max(_) if !is_fp8(data_type) => {
                let (left, right) = (operands.next().unwrap()?, operands.next().unwrap()?);
                self.extremum_value(matches!(operation, ArrayOperation::Max(_)), left, right, targets[0])?
            }
            ArrayOperation::Clamp(_) if !is_fp8(data_type) => {
                let (lower, value, upper) =
                    (operands.next().unwrap()?, operands.next().unwrap()?, operands.next().unwrap()?);
                let above_lower = self.extremum_value(true, value, lower, data_type)?;
                self.extremum_value(false, above_lower, upper, data_type)?
            }
            ArrayOperation::Sign(_) if !is_fp8(data_type) => {
                let value = operands.next().unwrap()?;
                self.sign_value(value, data_type, target)?
            }
            ArrayOperation::Neg(_) if !is_fp8(data_type) => {
                let value = operands.next().unwrap()?;
                self.function.negate(value)?
            }
            ArrayOperation::Abs(_) if !is_fp8(data_type) => {
                let value = operands.next().unwrap()?;
                self.function.abs(value)?
            }
            ArrayOperation::Add(_) if !is_fp8(data_type) => {
                let (left, right) = (operands.next().unwrap()?, operands.next().unwrap()?);
                self.function.add(left, right)?
            }
            ArrayOperation::Sub(_) if !is_fp8(data_type) => {
                let (left, right) = (operands.next().unwrap()?, operands.next().unwrap()?);
                self.function.subtract(left, right)?
            }
            ArrayOperation::SaturatingSub(_) if data_type.is_integer() => {
                let (left, right) = (operands.next().unwrap()?, operands.next().unwrap()?);
                self.saturating_sub_value(left, right, data_type, target)?
            }
            ArrayOperation::Mul(_) if !is_fp8(data_type) => {
                let (left, right) = (operands.next().unwrap()?, operands.next().unwrap()?);
                self.function.multiply(left, right)?
            }
            ArrayOperation::Div(_) if is_arithmetic_float(data_type) => {
                let (left, right) = (operands.next().unwrap()?, operands.next().unwrap()?);
                self.function.divide(left, right)?
            }
            ArrayOperation::Div(_) if data_type.is_integer() => {
                let (left, right) = (operands.next().unwrap()?, operands.next().unwrap()?);
                self.integer_div_or_rem(left, right, data_type, target, false)?
            }
            ArrayOperation::Rem(_) if is_arithmetic_float(data_type) => {
                let (left, right) = (operands.next().unwrap()?, operands.next().unwrap()?);
                self.function.float_remainder(left, right)?
            }
            ArrayOperation::Rem(_) if data_type.is_integer() => {
                let (left, right) = (operands.next().unwrap()?, operands.next().unwrap()?);
                self.integer_div_or_rem(left, right, data_type, target, true)?
            }
            ArrayOperation::Pow(_) if is_arithmetic_float(data_type) => {
                let (base, exponent) = (operands.next().unwrap()?, operands.next().unwrap()?);
                self.function.pow(base, exponent)?
            }
            ArrayOperation::Sqrt(sqrt) if is_arithmetic_float(data_type) => {
                validate_accuracy(operation.name(), sqrt.accuracy())?;
                let value = operands.next().unwrap()?;
                self.function.sqrt(value)?
            }
            ArrayOperation::Rsqrt(rsqrt) if is_arithmetic_float(data_type) => {
                validate_accuracy(operation.name(), rsqrt.accuracy())?;
                let value = operands.next().unwrap()?;
                self.function.rsqrt(value)?
            }
            ArrayOperation::Sin(sin) if is_arithmetic_float(data_type) => {
                validate_accuracy(operation.name(), sin.accuracy())?;
                let value = operands.next().unwrap()?;
                self.function.sin(value)?
            }
            ArrayOperation::Cos(cos) if is_arithmetic_float(data_type) => {
                validate_accuracy(operation.name(), cos.accuracy())?;
                let value = operands.next().unwrap()?;
                self.function.cos(value)?
            }
            ArrayOperation::Tan(tan) if is_arithmetic_float(data_type) => {
                validate_accuracy(operation.name(), tan.accuracy())?;
                let value = operands.next().unwrap()?;
                self.function.tan(value)?
            }
            ArrayOperation::Tanh(tanh) if is_arithmetic_float(data_type) => {
                validate_accuracy(operation.name(), tanh.accuracy())?;
                let value = operands.next().unwrap()?;
                self.function.tanh(value)?
            }
            ArrayOperation::Atan2(_) if is_arithmetic_float(data_type) => {
                let (y, x) = (operands.next().unwrap()?, operands.next().unwrap()?);
                self.function.atan2(y, x)?
            }
            ArrayOperation::Exp(exp) if is_arithmetic_float(data_type) => {
                validate_accuracy(operation.name(), exp.accuracy())?;
                let value = operands.next().unwrap()?;
                self.function.exp(value)?
            }
            ArrayOperation::ExpM1(exp_m1) if is_arithmetic_float(data_type) => {
                validate_accuracy(operation.name(), exp_m1.accuracy())?;
                let value = operands.next().unwrap()?;
                self.exp_m1_value(value, target)?
            }
            ArrayOperation::Log(log) if is_arithmetic_float(data_type) => {
                validate_accuracy(operation.name(), log.accuracy())?;
                let value = operands.next().unwrap()?;
                self.function.log(value)?
            }
            ArrayOperation::Ln1p(ln_1p) if is_arithmetic_float(data_type) => {
                validate_accuracy(operation.name(), ln_1p.accuracy())?;
                let value = operands.next().unwrap()?;
                self.ln_1p_value(value, target)?
            }
            ArrayOperation::LogAddExp(_) if is_arithmetic_float(data_type) => {
                let (left, right) = (operands.next().unwrap()?, operands.next().unwrap()?);
                self.log_add_exp_value(left, right, target)?
            }
            ArrayOperation::Logistic(logistic) if is_arithmetic_float(data_type) => {
                validate_accuracy(operation.name(), logistic.accuracy())?;
                let value = operands.next().unwrap()?;
                self.logistic_value(value, target)?
            }
            ArrayOperation::Floor(_) if is_arithmetic_float(data_type) => {
                let value = operands.next().unwrap()?;
                self.function.floor(value)?
            }
            ArrayOperation::Ceil(_) if is_arithmetic_float(data_type) => {
                let value = operands.next().unwrap()?;
                self.function.ceil(value)?
            }
            ArrayOperation::Round(round) if is_arithmetic_float(data_type) => {
                let value = operands.next().unwrap()?;
                self.round_value(value, round.rounding_method(), target)?
            }
            ArrayOperation::Not(_) if data_type == DataType::Boolean || data_type.is_integer() => {
                let value = operands.next().unwrap()?;
                let ones = self.function.scalar(target, if target == ScalarType::I1 { 1 } else { u64::MAX })?;
                self.function.xor(value, ones)?
            }
            ArrayOperation::And(_) if data_type == DataType::Boolean || data_type.is_integer() => {
                let (left, right) = (operands.next().unwrap()?, operands.next().unwrap()?);
                self.function.and(left, right)?
            }
            ArrayOperation::Or(_) if data_type == DataType::Boolean || data_type.is_integer() => {
                let (left, right) = (operands.next().unwrap()?, operands.next().unwrap()?);
                self.function.or(left, right)?
            }
            ArrayOperation::Xor(_) if data_type == DataType::Boolean || data_type.is_integer() => {
                let (left, right) = (operands.next().unwrap()?, operands.next().unwrap()?);
                self.function.xor(left, right)?
            }
            ArrayOperation::Shift(shift) if data_type.is_integer() => {
                let (value, amount) = (operands.next().unwrap()?, operands.next().unwrap()?);
                self.shift_value(value, amount, shift.kind(), target)?
            }
            ArrayOperation::CountLeadingZeros(_) if data_type.is_integer() => {
                let value = operands.next().unwrap()?;
                self.leading_zeros_value(operation.name(), value, data_type, target)?
            }
            ArrayOperation::Reduce(reduce) => self.reduce_array(reduce, inputs[0], &types[0])?,
            ArrayOperation::ArgMax(argmax) => self.argmax_array(argmax, inputs[0], &types[0])?,
            ArrayOperation::ArgMin(argmin)
                if types[0].data_type() == DataType::F32 && argmin.index_data_type() == DataType::I32 =>
            {
                // Negation reverses the order and preserves NaNs and ties, including between signed zeros.
                let value = operands.next().unwrap()?;
                let negated = Expression::Tile(self.function.negate(value)?);
                let argmax = ArgMaxOperation::new(argmin.axis(), argmin.index_data_type());
                self.argmax_array(&argmax, &negated, &types[0])?
            }
            ArrayOperation::Cumulative(cumulative) => {
                self.cumulative_array(cumulative, inputs[0], &types[0], &physical)?
            }
            ArrayOperation::Dot(dot) => self.dot_array(dot, inputs, types, data_type, &physical)?,
            ArrayOperation::ScaledDot(_) => {
                return Err(unsupported(
                    operation.name(),
                    "canonical low-precision byte storage and scaled-dot rounding are not interchangeable with packed \
                     cuTile `mmaf_scaled`",
                ));
            }
            ArrayOperation::Compare(operation) if !is_fp8(targets[0]) => {
                let (left, right) = (operands.next().unwrap()?, operands.next().unwrap()?);
                self.function.compare(operation.direction(), left, right, signedness(targets[0]))?
            }
            ArrayOperation::Select(_) => {
                let (condition, on_true, on_false) =
                    (operands.next().unwrap()?, operands.next().unwrap()?, operands.next().unwrap()?);
                self.function.select(condition, on_true, on_false)?
            }
            ArrayOperation::Transpose(operation) => {
                let permutation = operation.permutation().normalize(shape.len()).map_err(ProgramError::from)?;
                let value = operands.next().unwrap()?;
                self.function.permute(value, &permutation)?
            }
            ArrayOperation::Reshape(reshape) => {
                if reshape.output_sharding().is_some() {
                    return Err(unsupported(operation.name(), "output shardings are unsupported"));
                }
                let source_shape = validate_shape(operation.name(), &types[0])?;
                let power_of_two = source_shape.iter().all(|extent| extent.is_power_of_two())
                    && shape.iter().all(|extent| extent.is_power_of_two());
                let unit_axes_only = source_shape
                    .iter()
                    .copied()
                    .filter(|&extent| extent != 1)
                    .eq(shape.iter().copied().filter(|&extent| extent != 1));
                if !power_of_two && !unit_axes_only {
                    return Err(unsupported(operation.name(), "array operation or shape is outside the cuTile subset"));
                }

                let value = operands.next().unwrap()?;
                self.function.reshape(value, &physical)?
            }
            ArrayOperation::Broadcast(broadcast) => {
                self.broadcast(operation.name(), inputs[0], &types[0], broadcast.output_axes(), &physical)?
            }
            ArrayOperation::BroadcastLike(broadcast) => {
                self.broadcast(operation.name(), inputs[0], &types[0], broadcast.output_axes(), &physical)?
            }
            ArrayOperation::Concatenate(_) | ArrayOperation::Slice(_) if shape.contains(&0) => {
                self.function.full(&physical, target, 0)?
            }
            ArrayOperation::Concatenate(concatenate) => {
                let axis = concatenate.axis();
                let mut runs = Vec::with_capacity(types.len());
                for (value, r#type) in operands.zip(types) {
                    runs.push((value?, 0, validate_shape(operation.name(), r#type)?[axis]));
                }
                let mut blocks = Self::MAXIMUM_JOINED_BLOCKS;
                self.join(operation.name(), &runs, axis, 0, physical[axis], &mut blocks)?
            }
            ArrayOperation::Slice(slice) => {
                let mut value = operands.next().unwrap()?;
                for (axis, (&start, &stride)) in slice.start_indices().iter().zip(slice.strides()).enumerate() {
                    let runs = if stride == 1 {
                        vec![(value, start, shape[axis])]
                    } else {
                        (0..shape[axis]).map(|index| (value, start + index * stride, 1)).collect()
                    };
                    let mut blocks = Self::MAXIMUM_JOINED_BLOCKS;
                    value = self.join(operation.name(), &runs, axis, 0, physical[axis], &mut blocks)?;
                }
                value
            }
            ArrayOperation::ConvertElementType(operation) => {
                if sources[0] == data_type {
                    return Ok(inputs[0].clone());
                }
                if operation.bitcast() {
                    let source = element(operation.name(), sources[0])?;
                    if validate_shape(operation.name(), &types[0])? != shape
                        || sources[0] == DataType::Boolean
                        || data_type == DataType::Boolean
                        || scalar_bits(source) != scalar_bits(target)
                    {
                        return Err(unsupported(
                            operation.name(),
                            "bitcasts require equal-width non-Boolean element types",
                        ));
                    }
                    let value = operands.next().unwrap()?;
                    self.function.bitcast(value, target)?
                } else {
                    let value = operands.next().unwrap()?;
                    self.convert(operation.name(), value, sources[0], data_type)?
                }
            }
            ArrayOperation::StopGradient(_) | ArrayOperation::Tag(_) => return Ok(inputs[0].clone()),
            _ => return Err(unsupported(operation.name(), "array operation or shape is outside the cuTile subset")),
        };

        Ok(Expression::Tile(result))
    }

    /// Appends the coordinates of a tile with the physical shape `physical` along `axis`, converted to elements of type
    /// `data_type`. Coordinates in the physical padding exceed the logical extent, which is harmless because padding
    /// never reaches global memory.
    fn iota(
        &mut self,
        operation: &'static str,
        physical: &[i64],
        axis: usize,
        data_type: DataType,
    ) -> Result<TileValue, Error> {
        let mut expanded = vec![1; physical.len()];
        expanded[axis] = physical[axis];
        let coordinates = self.function.iota(physical[axis], ScalarType::I64)?;
        let coordinates = self.function.reshape(coordinates, &expanded)?;
        let coordinates = self.function.broadcast(coordinates, physical)?;
        self.convert(operation, coordinates, DataType::I64, data_type)
    }

    /// Appends the canonical elementwise extremum of `left` and `right` for `data_type`, propagating NaN on
    /// floating-point elements and using logical conjunction/disjunction on Booleans.
    fn extremum_value(
        &mut self,
        maximum: bool,
        left: TileValue,
        right: TileValue,
        data_type: DataType,
    ) -> Result<TileValue, Error> {
        let sign = signedness(data_type);
        if data_type == DataType::Boolean {
            if maximum { self.function.or(left, right) } else { self.function.and(left, right) }
        } else if data_type.is_floating_point() {
            // Tile IR extrema return the non-NaN operand when one operand is NaN, whereas canonical extrema propagate
            // NaN from either input without re-emitting it.
            let left_nan = self.function.compare(ComparisonDirection::NotEqual, left, left, sign)?;
            let right_nan = self.function.compare(ComparisonDirection::NotEqual, right, right, sign)?;
            let extremum = if maximum {
                self.function.maximum(left, right, sign)?
            } else {
                self.function.minimum(left, right, sign)?
            };
            let extremum = self.function.select(right_nan, right, extremum)?;
            self.function.select(left_nan, left, extremum)
        } else if maximum {
            self.function.maximum(left, right, sign)
        } else {
            self.function.minimum(left, right, sign)
        }
    }

    /// Appends the elementwise sign of `value` for `data_type`, preserving floating-point signed zeros and NaNs.
    fn sign_value(&mut self, value: TileValue, data_type: DataType, target: ScalarType) -> Result<TileValue, Error> {
        let zero = self.function.scalar(target, 0)?;
        let one = self.function.scalar(target, one_bits(target))?;
        if data_type.is_floating_point() {
            let minus_one = self.function.negate(one)?;
            let positive = self.function.compare(ComparisonDirection::GreaterThan, value, zero, Signedness::Signed)?;
            let negative = self.function.compare(ComparisonDirection::LessThan, value, zero, Signedness::Signed)?;
            let positive_or_self = self.function.select(positive, one, value)?;
            self.function.select(negative, minus_one, positive_or_self)
        } else if data_type.is_signed() {
            let minus_one = self.function.scalar(target, u64::MAX)?;
            let positive = self.function.compare(ComparisonDirection::GreaterThan, value, zero, Signedness::Signed)?;
            let negative = self.function.compare(ComparisonDirection::LessThan, value, zero, Signedness::Signed)?;
            let positive_or_zero = self.function.select(positive, one, zero)?;
            self.function.select(negative, minus_one, positive_or_zero)
        } else {
            let non_zero = self.function.compare(ComparisonDirection::NotEqual, value, zero, Signedness::Unsigned)?;
            self.function.select(non_zero, one, zero)
        }
    }

    /// Appends integer saturating subtraction over `left` and `right`.
    fn saturating_sub_value(
        &mut self,
        left: TileValue,
        right: TileValue,
        data_type: DataType,
        target: ScalarType,
    ) -> Result<TileValue, Error> {
        let difference = self.function.subtract(left, right)?;
        let zero = self.function.scalar(target, 0)?;
        if data_type.is_signed() {
            let opposite_signs = self.function.xor(left, right)?;
            let sign_changed = self.function.xor(left, difference)?;
            let overflow_bits = self.function.and(opposite_signs, sign_changed)?;
            let overflow =
                self.function.compare(ComparisonDirection::LessThan, overflow_bits, zero, Signedness::Signed)?;

            let negative_left = self.function.compare(ComparisonDirection::LessThan, left, zero, Signedness::Signed)?;
            let bits = data_type.bit_width();
            let minimum = self.function.scalar(target, 1u64 << (bits - 1))?;
            let maximum = self.function.scalar(target, (1u64 << (bits - 1)) - 1)?;
            let saturated = self.function.select(negative_left, minimum, maximum)?;
            self.function.select(overflow, saturated, difference)
        } else {
            let above = self.function.compare(ComparisonDirection::GreaterThan, left, right, Signedness::Unsigned)?;
            self.function.select(above, difference, zero)
        }
    }

    /// Appends total integer truncating division or remainder matching `ryft-core` semantics without exposing zero
    /// divisors or signed `MIN / -1` overflow to the underlying hardware division instruction.
    fn integer_div_or_rem(
        &mut self,
        left: TileValue,
        right: TileValue,
        data_type: DataType,
        target: ScalarType,
        remainder: bool,
    ) -> Result<TileValue, Error> {
        let sign = signedness(data_type);
        let zero = self.function.scalar(target, 0)?;
        let one = self.function.scalar(target, 1)?;
        let zero_divisor = self.function.compare(ComparisonDirection::Equal, right, zero, sign)?;
        let substitute_one = if data_type.is_signed() {
            let minimum = self.function.scalar(target, 1u64 << (data_type.bit_width() - 1))?;
            let minus_one = self.function.scalar(target, u64::MAX)?;
            let is_minimum = self.function.compare(ComparisonDirection::Equal, left, minimum, Signedness::Signed)?;
            let is_minus_one =
                self.function.compare(ComparisonDirection::Equal, right, minus_one, Signedness::Signed)?;
            let minimum_overflow = self.function.and(is_minimum, is_minus_one)?;
            self.function.or(zero_divisor, minimum_overflow)?
        } else {
            zero_divisor
        };

        let safe_right = self.function.select(substitute_one, one, right)?;
        if remainder {
            let result = self.function.integer_remainder(left, safe_right, sign)?;
            self.function.select(zero_divisor, left, result)
        } else {
            let result = self.function.integer_divide(left, safe_right, sign)?;
            let all_ones = self.function.scalar(target, u64::MAX)?;
            self.function.select(zero_divisor, all_ones, result)
        }
    }

    /// Appends `exp(value) - 1` retaining accuracy near zero and preserving signed zeros, infinities, and NaNs.
    fn exp_m1_value(&mut self, value: TileValue, target: ScalarType) -> Result<TileValue, Error> {
        let work = if matches!(target, ScalarType::F16 | ScalarType::BF16) { ScalarType::F32 } else { target };
        let x = self.function.float_to_float(value, work)?;
        let [half_bits, two_bits] = [0.5f64, 2.0]
            .map(|number| if work == ScalarType::F64 { number.to_bits() } else { (number as f32).to_bits() as u64 });
        let one = self.function.scalar(work, one_bits(work))?;
        let half = self.function.scalar(work, half_bits)?;
        let two = self.function.scalar(work, two_bits)?;

        let u = self.function.exp(x)?;
        let u_minus_one = self.function.subtract(u, one)?;
        let is_unit = self.function.compare(ComparisonDirection::Equal, u, one, Signedness::Signed)?;
        let above_half = self.function.compare(ComparisonDirection::GreaterThan, u, half, Signedness::Signed)?;
        let below_two = self.function.compare(ComparisonDirection::LessThan, u, two, Signedness::Signed)?;
        let needs_compensation = self.function.and(above_half, below_two)?;

        let log_u = self.function.log(u)?;
        let scaled = self.function.divide(x, log_u)?;
        let compensated = self.function.multiply(u_minus_one, scaled)?;
        let non_unit = self.function.select(needs_compensation, compensated, u_minus_one)?;
        let result = self.function.select(is_unit, x, non_unit)?;
        self.function.float_to_float(result, target)
    }

    /// Appends `ln(1 + value)` retaining accuracy near zero and preserving signed zeros, infinities, and NaNs.
    fn ln_1p_value(&mut self, value: TileValue, target: ScalarType) -> Result<TileValue, Error> {
        let work = if matches!(target, ScalarType::F16 | ScalarType::BF16) { ScalarType::F32 } else { target };
        let x = self.function.float_to_float(value, work)?;
        let one = self.function.scalar(work, one_bits(work))?;
        let positive_infinity = self.function.scalar(work, positive_infinity_bits(work))?;

        let u = self.function.add(one, x)?;
        let u_minus_one = self.function.subtract(u, one)?;
        let log_u = self.function.log(u)?;
        let ratio = self.function.divide(x, u_minus_one)?;
        let refined = self.function.multiply(log_u, ratio)?;

        let is_infinite_u =
            self.function.compare(ComparisonDirection::Equal, u, positive_infinity, Signedness::Signed)?;
        let is_one_u = self.function.compare(ComparisonDirection::Equal, u, one, Signedness::Signed)?;
        let result = self.function.select(is_infinite_u, log_u, refined)?;
        let result = self.function.select(is_one_u, x, result)?;
        self.function.float_to_float(result, target)
    }

    /// Appends `ln(exp(left) + exp(right))` without overflow, as the maximum plus `ln(1 + exp(-|left - right|))`.
    fn log_add_exp_value(&mut self, left: TileValue, right: TileValue, target: ScalarType) -> Result<TileValue, Error> {
        let work = if matches!(target, ScalarType::F16 | ScalarType::BF16) { ScalarType::F32 } else { target };
        let left = self.function.float_to_float(left, work)?;
        let right = self.function.float_to_float(right, work)?;
        let difference = self.function.subtract(left, right)?;
        let distance = self.function.abs(difference)?;
        let negated_distance = self.function.negate(distance)?;
        let ratio = self.function.exp(negated_distance)?;
        let correction = self.ln_1p_value(ratio, work)?;
        let maximum = self.function.maximum(left, right, Signedness::Signed)?;
        let result = self.function.add(maximum, correction)?;

        // The difference is NaN for equal infinities, whose sum is the result, and for NaN inputs, which it propagates.
        let undefined =
            self.function.compare(ComparisonDirection::NotEqual, difference, difference, Signedness::Signed)?;
        let sum = self.function.add(left, right)?;
        let result = self.function.select(undefined, sum, result)?;
        self.function.float_to_float(result, target)
    }

    /// Appends the elementwise logistic sigmoid `1 / (1 + exp(-value))` without overflowing on large negative inputs,
    /// preserving NaNs.
    fn logistic_value(&mut self, value: TileValue, target: ScalarType) -> Result<TileValue, Error> {
        let work_type = if matches!(target, ScalarType::F16 | ScalarType::BF16) { ScalarType::F32 } else { target };
        let x = self.function.float_to_float(value, work_type)?;
        let abs_x = self.function.abs(x)?;
        let negated_abs_x = self.function.negate(abs_x)?;
        let exp_term = self.function.exp(negated_abs_x)?;
        let zero = self.function.scalar(work_type, 0)?;
        let one = self.function.scalar(work_type, one_bits(work_type))?;

        let non_negative =
            self.function.compare(ComparisonDirection::GreaterThanOrEqual, x, zero, Signedness::Signed)?;
        let numerator = self.function.select(non_negative, one, exp_term)?;
        let denominator = self.function.add(one, exp_term)?;
        let result = self.function.divide(numerator, denominator)?;
        self.function.float_to_float(result, target)
    }

    /// Appends the integer nearest to each element of `value`, resolving ties with `method` and preserving NaNs,
    /// infinities, and the sign of results that round to zero.
    fn round_value(
        &mut self,
        value: TileValue,
        method: RoundingMethod,
        target: ScalarType,
    ) -> Result<TileValue, Error> {
        let (integer, fraction_bits) = match target {
            ScalarType::F16 => (ScalarType::I16, 10),
            ScalarType::BF16 => (ScalarType::I16, 7),
            ScalarType::F32 => (ScalarType::I32, 23),
            ScalarType::F64 => (ScalarType::I64, 52),
            _ => unreachable!(),
        };

        // Adding `n` to the exponent field of `1` encodes `2^n`.
        let one = one_bits(target);
        let magnitude = self.function.abs(value)?;
        let rounded = match method {
            RoundingMethod::ToNearestEven => {
                // Magnitudes of at least `2^fraction_bits` are integers. Adding this limit to a smaller magnitude
                // leaves no fraction bits, so the addition itself rounds ties to even. The subtraction is exact.
                let limit = self.function.scalar(target, one + (fraction_bits << fraction_bits))?;
                let shifted = self.function.add(magnitude, limit)?;
                let rounded = self.function.subtract(shifted, limit)?;
                let below =
                    self.function.compare(ComparisonDirection::LessThan, magnitude, limit, Signedness::Signed)?;
                self.function.select(below, rounded, magnitude)?
            }
            RoundingMethod::AwayFromZero => {
                // Both subtractions are exact, whereas `floor(magnitude + 0.5)` would round the largest value below
                // `0.5` up to one.
                let half = self.function.scalar(target, one - (1 << fraction_bits))?;
                let one = self.function.scalar(target, one)?;
                let floor = self.function.floor(magnitude)?;
                let fraction = self.function.subtract(magnitude, floor)?;
                let above = self.function.compare(
                    ComparisonDirection::GreaterThanOrEqual,
                    fraction,
                    half,
                    Signedness::Signed,
                )?;
                let next = self.function.add(floor, one)?;
                self.function.select(above, next, floor)?
            }
        };

        let sign_mask = self.function.scalar(integer, 1u64 << (scalar_bits(integer) - 1))?;
        let bits = self.function.bitcast(value, integer)?;
        let sign = self.function.and(bits, sign_mask)?;
        let bits = self.function.bitcast(rounded, integer)?;
        let bits = self.function.or(bits, sign)?;
        self.function.bitcast(bits, target)
    }

    /// Appends `value` shifted by `amount`, which counts as unsigned. An amount of at least the bit width leaves only
    /// the fill bits. Tile IR does not define such shifts, so the shift itself uses the amount limited to the bit
    /// width minus one.
    fn shift_value(
        &mut self,
        value: TileValue,
        amount: TileValue,
        kind: ShiftKind,
        target: ScalarType,
    ) -> Result<TileValue, Error> {
        let maximum = self.function.scalar(target, scalar_bits(target) as u64 - 1)?;
        let limited = self.function.minimum(amount, maximum, Signedness::Unsigned)?;
        let shifted = match kind {
            ShiftKind::Left => self.function.shift_left(value, limited)?,
            ShiftKind::RightLogical => self.function.shift_right(value, limited, Signedness::Unsigned)?,
            // The largest shift already fills every bit with the sign.
            ShiftKind::RightArithmetic => return self.function.shift_right(value, limited, Signedness::Signed),
        };
        let in_range =
            self.function.compare(ComparisonDirection::LessThanOrEqual, amount, maximum, Signedness::Unsigned)?;
        let zero = self.function.scalar(target, 0)?;
        self.function.select(in_range, shifted, zero)
    }

    /// Appends the number of zero bits above the most significant set bit of `value`, or its bit width for zero.
    ///
    /// The exponent of the value as an `f32` is the position `k` of that bit. Clearing every bit that follows a set bit
    /// first keeps the value below `1.5 * 2^k`, so the conversion cannot round it up to `2^(k + 1)`. The exponent field
    /// of zero is zero, which gives a count above the bit width that the minimum limits.
    fn leading_zeros_value(
        &mut self,
        operation: &'static str,
        value: TileValue,
        data_type: DataType,
        target: ScalarType,
    ) -> Result<TileValue, Error> {
        let bits = scalar_bits(target) as u64;
        let one = self.function.scalar(target, 1)?;
        let ones = self.function.scalar(target, u64::MAX)?;
        let following = self.function.shift_right(value, one, Signedness::Unsigned)?;
        let kept = self.function.xor(following, ones)?;
        let sparse = self.function.and(value, kept)?;

        let float = self.function.integer_to_float(sparse, ScalarType::F32, Signedness::Unsigned)?;
        let float = self.function.bitcast(float, ScalarType::I32)?;
        let fraction_bits = self.function.scalar(ScalarType::I32, 23)?;
        let exponent = self.function.shift_right(float, fraction_bits, Signedness::Unsigned)?;

        // The exponent field holds `k + 127` and the count is `bits - 1 - k`.
        let offset = self.function.scalar(ScalarType::I32, bits + 126)?;
        let count = self.function.subtract(offset, exponent)?;
        let maximum = self.function.scalar(ScalarType::I32, bits)?;
        let count = self.function.minimum(count, maximum, Signedness::Signed)?;
        self.convert(operation, count, DataType::I32, data_type)
    }

    /// Appends a generalized floating-point [`DotOperation`] `dot` lowered to one rank-2 or batched rank-3 `mmaf`
    /// operation.
    fn dot_array(
        &mut self,
        dot: &DotOperation,
        inputs: &[&Expression],
        types: &[ArrayType],
        data_type: DataType,
        physical: &[i64],
    ) -> Result<TileValue, Error> {
        let operation = dot.name();
        if dot.output_sharding().is_some() {
            return Err(unsupported(operation, "output shardings are unsupported"));
        }

        let [left, right] = types else { unreachable!() };
        let sources = [left.data_type(), right.data_type()];
        let left_shape = validate_shape(operation, left)?;
        let right_shape = validate_shape(operation, right)?;

        let dimensions = dot.dimensions();
        let left_batching_axes = dimensions.lhs_batching_dimensions();
        let right_batching_axes = dimensions.rhs_batching_dimensions();
        let left_contracting_axes = dimensions.lhs_contracting_dimensions();
        let right_contracting_axes = dimensions.rhs_contracting_dimensions();
        let left_result_axes = dimensions.lhs_result_dimensions(left_shape.len());
        let right_result_axes = dimensions.rhs_result_dimensions(right_shape.len());
        let groups = [
            (left_batching_axes, &left_shape),
            (left_result_axes.as_slice(), &left_shape),
            (left_contracting_axes, &left_shape),
            (right_result_axes.as_slice(), &right_shape),
        ];

        if left_contracting_axes.is_empty()
            || groups
                .iter()
                .any(|(axes, shape)| axes.len() > 1 && axes.iter().any(|&axis| !shape[axis].is_power_of_two()))
        {
            return Err(unsupported(operation, "array operation or shape is outside the cuTile subset"));
        }

        let (input_data_type, mma_input_scalar, mma_accumulator_scalar, post_accumulation_data_type) =
            dot_precision(dot, sources, data_type)?;

        // Only physical padding needs a mask. A full tile already contains the author's chosen values for any
        // out-of-bounds loads. Preserve them and keep the contraction and accumulator precision unchanged.
        let mut operand = |index: usize, shape: &[usize]| {
            let mut value = self.converted(operation, inputs[index], sources[index], input_data_type)?;
            if shape.iter().any(|extent| !extent.is_power_of_two()) {
                let mask = self.shape_mask(shape)?;
                let valid = self.emit(&mask)?;
                let zero = self.function.scalar(element(operation, input_data_type)?, 0)?;
                value = self.function.select(valid, value, zero)?;
            }
            if mma_input_scalar == ScalarType::TF32 {
                self.function.float_to_float(value, ScalarType::TF32)
            } else {
                Ok(value)
            }
        };

        let left = operand(0, &left_shape)?;
        let right = operand(1, &right_shape)?;

        let [batch_extent, rows, contracting_extent, columns] = groups.map(|(axes, shape)| {
            axes.iter().map(|&axis| shape[axis].max(1).next_power_of_two() as i64).product::<i64>()
        });
        let (left_mma_shape, right_mma_shape, accumulator_mma_shape) = if left_batching_axes.is_empty() {
            (vec![rows, contracting_extent], vec![contracting_extent, columns], vec![rows, columns])
        } else {
            (
                vec![batch_extent, rows, contracting_extent],
                vec![batch_extent, contracting_extent, columns],
                vec![batch_extent, rows, columns],
            )
        };

        let left_permutation = [left_batching_axes, left_result_axes.as_slice(), left_contracting_axes].concat();
        let right_permutation = [right_batching_axes, right_contracting_axes, right_result_axes.as_slice()].concat();
        let left = self.function.permute(left, &left_permutation)?;
        let left = self.function.reshape(left, &left_mma_shape)?;
        let right = self.function.permute(right, &right_permutation)?;
        let right = self.function.reshape(right, &right_mma_shape)?;

        let product = self.function.matrix_product(left, right, &accumulator_mma_shape, mma_accumulator_scalar)?;
        let product = if mma_accumulator_scalar == ScalarType::F32 && post_accumulation_data_type == DataType::BF16 {
            let rounded = self.function.float_to_float(product, ScalarType::BF16)?;
            self.convert(operation, rounded, DataType::BF16, data_type)?
        } else {
            let accumulator_data_type = match mma_accumulator_scalar {
                ScalarType::F16 => DataType::F16,
                ScalarType::F64 => DataType::F64,
                _ => DataType::F32,
            };
            self.convert(operation, product, accumulator_data_type, data_type)?
        };
        self.function.reshape(product, physical)
    }

    /// Appends the broadcast of `input` to a tile with the physical shape `physical`, where `output_axes` contains the
    /// output axis of each input axis. Unordered `output_axes` permute the input axes into ascending output order
    /// before inserting unit extents and broadcasting.
    fn broadcast(
        &mut self,
        operation: &'static str,
        input: &Expression,
        input_type: &ArrayType,
        output_axes: &[usize],
        physical: &[i64],
    ) -> Result<TileValue, Error> {
        let input_shape = physical_shape(&validate_shape(operation, input_type)?);
        let mut ordered = output_axes
            .iter()
            .copied()
            .enumerate()
            .map(|(source_axis, output_axis)| (output_axis, source_axis))
            .collect::<Vec<_>>();
        ordered.sort_unstable_by_key(|&(output_axis, _)| output_axis);
        let permutation = ordered.iter().map(|&(_, source_axis)| source_axis).collect::<Vec<_>>();
        let mut expanded = vec![1; physical.len()];
        for &(output_axis, source_axis) in &ordered {
            expanded[output_axis] = input_shape[source_axis];
        }

        let value = self.emit(input)?;
        let value = self.function.permute(value, &permutation)?;
        let value = self.function.reshape(value, &expanded)?;
        self.function.broadcast(value, physical)
    }

    /// Appends the tile with the `extent` elements along `axis` that start at element `start` of the non-empty
    /// concatenation of `runs`. Each run is a tile with its first element and its element count along `axis`.
    /// Elements after the last run are physical padding with unspecified values.
    ///
    /// Tile IR extracts only blocks at multiples of their own extent. A range that is not one such block of one run is
    /// the concatenation of its two halves. `blocks` is the number of blocks that `operation` may still use.
    fn join(
        &mut self,
        operation: &'static str,
        runs: &[(TileValue, usize, usize)],
        axis: usize,
        start: i64,
        extent: i64,
        blocks: &mut usize,
    ) -> Result<TileValue, Error> {
        let total = runs.iter().map(|&(_, _, count)| count as i64).sum::<i64>();
        let mut end = 0;
        let run = runs.iter().find(|&&(_, _, count)| {
            end += count as i64;
            start < end
        });
        let &(value, first, count) = run.unwrap();

        let source = first as i64 + start - (end - count as i64);
        let in_run = start + extent <= end || end == total;
        if in_run && source % extent == 0 && source + extent <= self.function.shape(value)?[axis] {
            *blocks = blocks.checked_sub(1).ok_or_else(|| {
                let maximum = Self::MAXIMUM_JOINED_BLOCKS;
                unsupported(operation, &format!("one axis of the result joins more than {maximum} aligned blocks"))
            })?;
            return self.function.extract(value, axis, source / extent, extent);
        }

        let half = extent / 2;
        let left = self.join(operation, runs, axis, start, half, blocks)?;
        let right =
            if start + half < total { self.join(operation, runs, axis, start + half, half, blocks)? } else { left };
        self.function.concatenate(left, right, axis)
    }
}

/// Returns the logical input type, native operand and accumulator types, and rounding type for an admitted
/// contraction. Use the same precision policy for diagnostics and Tile IR construction.
pub(super) fn dot_precision(
    dot: &DotOperation,
    sources: [DataType; 2],
    data_type: DataType,
) -> Result<(DataType, ScalarType, ScalarType, DataType), Error> {
    let operation = dot.name();
    let precision = dot.precision();
    let conversion = match precision {
        DotPrecision::Inputs { lhs: DotInputPrecision::Default, rhs: DotInputPrecision::Default } => {
            if sources[0] != sources[1] {
                return Err(unsupported(operation, "unsupported cuTile MMA accumulation type"));
            }
            Some(match (sources[0], data_type) {
                (
                    input_type @ (DataType::F8E4M3FN | DataType::F8E5M2 | DataType::BF16 | DataType::F16),
                    DataType::F8E4M3FN | DataType::F8E5M2 | DataType::BF16 | DataType::F16 | DataType::F32,
                )
                | (input_type @ DataType::F32, DataType::F32) => {
                    (input_type, element(operation, input_type)?, ScalarType::F32, DataType::F32)
                }
                (DataType::F64, DataType::F64) => (DataType::F64, ScalarType::F64, ScalarType::F64, DataType::F64),
                _ => return Err(unsupported(operation, "unsupported cuTile MMA accumulation type")),
            })
        }
        DotPrecision::Inputs { .. } => None,
        DotPrecision::Algorithm(algorithm)
            if algorithm.lhs_component_count() == 1
                && algorithm.rhs_component_count() == 1
                && algorithm.primitive_operation_count() == 1
                && !algorithm.allow_imprecise_accumulation()
                && algorithm.lhs_precision_type() == algorithm.rhs_precision_type() =>
        {
            match (algorithm.lhs_precision_type(), algorithm.accumulation_type()) {
                (
                    input_type @ (DataType::F8E4M3FN | DataType::F8E5M2 | DataType::F16),
                    accumulation_type @ (DataType::F16 | DataType::F32),
                ) => Some((
                    input_type,
                    element(operation, input_type)?,
                    element(operation, accumulation_type)?,
                    accumulation_type,
                )),
                (DataType::BF16, accumulation_type @ (DataType::BF16 | DataType::F32)) => {
                    Some((DataType::BF16, ScalarType::BF16, ScalarType::F32, accumulation_type))
                }
                (DataType::F64, DataType::F64) => {
                    Some((DataType::F64, ScalarType::F64, ScalarType::F64, DataType::F64))
                }
                _ => None,
            }
        }
        DotPrecision::Algorithm(_) => None,
        DotPrecision::Preset(preset) => match preset {
            DotAlgorithmPreset::Any_F8_Any_F8_F32 if sources[0] == sources[1] && is_fp8(sources[0]) => {
                Some((sources[0], element(operation, sources[0])?, ScalarType::F32, DataType::F32))
            }
            DotAlgorithmPreset::F16_F16_F16 => Some((DataType::F16, ScalarType::F16, ScalarType::F16, DataType::F16)),
            DotAlgorithmPreset::F16_F16_F32 => Some((DataType::F16, ScalarType::F16, ScalarType::F32, DataType::F32)),
            DotAlgorithmPreset::BF16_BF16_BF16 => {
                Some((DataType::BF16, ScalarType::BF16, ScalarType::F32, DataType::BF16))
            }
            DotAlgorithmPreset::BF16_BF16_F32 => {
                Some((DataType::BF16, ScalarType::BF16, ScalarType::F32, DataType::F32))
            }
            DotAlgorithmPreset::TF32_TF32_F32 => {
                Some((DataType::F32, ScalarType::TF32, ScalarType::F32, DataType::F32))
            }
            DotAlgorithmPreset::F64_F64_F64 => Some((DataType::F64, ScalarType::F64, ScalarType::F64, DataType::F64)),
            _ => None,
        },
    };

    conversion.ok_or_else(|| Error::Unsupported {
        operation,
        reason: format!("precision `{precision}` has no qualified cuTile MMA conversion"),
    })
}

/// Returns how integer operations read the elements of `data_type`.
fn signedness(data_type: DataType) -> Signedness {
    match data_type {
        DataType::Boolean | DataType::U8 | DataType::U16 | DataType::U32 | DataType::U64 => Signedness::Unsigned,
        _ => Signedness::Signed,
    }
}

/// Returns whether `data_type` supports general Tile IR floating-point arithmetic (i.e., `bf16`, `f16`, `f32`, or
/// `f64`).
fn is_arithmetic_float(data_type: DataType) -> bool {
    matches!(data_type, DataType::BF16 | DataType::F16 | DataType::F32 | DataType::F64)
}

/// Returns whether `data_type` is an admitted 8-bit floating-point storage type (i.e., `f8e4m3fn` or `f8e5m2`).
fn is_fp8(data_type: DataType) -> bool {
    matches!(data_type, DataType::F8E4M3FN | DataType::F8E5M2)
}

/// Returns whether `data_type` supports Tile IR atomic addition (i.e., `i32`, `i64`, `u32`, `u64`, `bf16`, `f16`,
/// `f32`, or `f64`).
fn is_atomic_add_type(data_type: DataType) -> bool {
    matches!(
        data_type,
        DataType::I32
            | DataType::I64
            | DataType::U32
            | DataType::U64
            | DataType::BF16
            | DataType::F16
            | DataType::F32
            | DataType::F64,
    )
}

/// Returns the raw constant bit encoding of `1` for `target`.
fn one_bits(target: ScalarType) -> u64 {
    match target {
        ScalarType::F16 => f16::ONE.to_bits() as u64,
        ScalarType::BF16 => bf16::ONE.to_bits() as u64,
        ScalarType::F32 => 1.0f32.to_bits() as u64,
        ScalarType::F64 => 1.0f64.to_bits(),
        ScalarType::F8E4M3FN => 0x38,
        ScalarType::F8E5M2 => 0x3c,
        _ => 1,
    }
}

/// Returns the raw constant bit encoding of `+inf` for an arithmetic floating-point `target`.
fn positive_infinity_bits(target: ScalarType) -> u64 {
    match target {
        ScalarType::F16 => f16::INFINITY.to_bits() as u64,
        ScalarType::BF16 => bf16::INFINITY.to_bits() as u64,
        ScalarType::F32 => f32::INFINITY.to_bits() as u64,
        ScalarType::F64 => f64::INFINITY.to_bits(),
        _ => unreachable!(),
    }
}

/// Returns the raw constant bit encoding of the smallest value of `data_type` (i.e., the neutral identity of `Max`).
fn min_bound_bits(data_type: DataType) -> u64 {
    match data_type {
        DataType::BF16 => bf16::NEG_INFINITY.to_bits() as u64,
        DataType::F16 => f16::NEG_INFINITY.to_bits() as u64,
        DataType::F32 => f32::NEG_INFINITY.to_bits() as u64,
        DataType::F64 => f64::NEG_INFINITY.to_bits(),
        _ if data_type.is_signed() => 1u64 << (data_type.bit_width() - 1),
        _ => 0,
    }
}

/// Returns the raw constant bit encoding of the largest value of `data_type` (i.e., the neutral identity of `Min`).
fn max_bound_bits(data_type: DataType) -> u64 {
    match data_type {
        DataType::BF16 => bf16::INFINITY.to_bits() as u64,
        DataType::F16 => f16::INFINITY.to_bits() as u64,
        DataType::F32 => f32::INFINITY.to_bits() as u64,
        DataType::F64 => f64::INFINITY.to_bits(),
        _ if data_type.is_signed() => (1u64 << (data_type.bit_width() - 1)) - 1,
        _ => u64::MAX,
    }
}

/// Returns power-of-two physical tile extents.
fn physical_shape(shape: &[usize]) -> Vec<i64> {
    shape.iter().map(|extent| (*extent).max(1).next_power_of_two() as i64).collect()
}

/// Returns the padded element count when the tile fits the supported rank and size limits.
fn tile_size(shape: &[usize]) -> Option<usize> {
    if shape.len() > 4 {
        return None;
    }
    shape
        .iter()
        .try_fold(1usize, |size, extent| size.checked_mul((*extent).max(1).checked_next_power_of_two()?))
        .filter(|&size| size <= 1_048_576)
}

/// Returns the physical tile size or reports the admission failure at the operation that uses the tile.
fn validate_tile(operation: &'static str, shape: &[usize]) -> Result<usize, Error> {
    tile_size(shape).ok_or_else(|| unsupported(operation, "tile exceeds rank 4 or 1048576 physical elements"))
}

/// Checks the local sharding, element type, and static physical tile bounds of an intermediate [`ArrayType`].
fn validate_shape(operation: &'static str, r#type: &ArrayType) -> Result<Vec<usize>, Error> {
    element(operation, r#type.data_type())?;
    validate_local_sharding(r#type).map_err(|_| unsupported(operation, "requires local manual-only sharding"))?;
    let shape = r#type
        .static_dimensions()
        .ok_or_else(|| unsupported(operation, "static array shapes are required"))?;
    validate_tile(operation, &shape)?;
    Ok(shape)
}

/// Validates that the [`Accuracy`] `accuracy` does not request an unqualified error tolerance.
fn validate_accuracy(operation: &'static str, accuracy: Accuracy) -> Result<(), Error> {
    match accuracy {
        Accuracy::Default | Accuracy::Highest => Ok(()),
        Accuracy::Tolerance(_) => Err(unsupported(operation, "cuTile has no qualified error tolerance")),
    }
}

/// Returns the qualified Tile IR element type for an array element type.
fn element(operation: &'static str, data_type: DataType) -> Result<ScalarType, Error> {
    match (element_type(data_type), data_type) {
        (Some(element), _) => Ok(element),
        (None, DataType::F4E2M1FN) => Err(unsupported(
            operation,
            "canonical FP4 uses byte-per-value storage whereas packed cuTile FP4 requires an explicit storage and \
             rounding contract",
        )),
        _ => Err(unsupported(operation, "element data type is outside the qualified cuTile subset")),
    }
}

/// Charges lowering work to the budget `remaining` before expanding a canonical instruction or literal.
fn charge(remaining: &mut usize, count: usize) -> Result<(), Error> {
    *remaining = remaining
        .checked_sub(count)
        .ok_or_else(|| Error::Invalid { message: "source construction exceeds the instruction budget".into() })?;
    Ok(())
}

/// Returns the admission failure of `operation` for `reason`.
fn unsupported(operation: &'static str, reason: &str) -> Error {
    Error::Unsupported { operation, reason: reason.to_owned() }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::ffi::c_void;

    use indoc::indoc;
    use pretty_assertions::assert_eq;

    use ryft_core::{
        AbsOperation, AddOperation, AndOperation, ArgMinOperation, ArrayReferenceTransform,
        ArrayReferenceTransformIndex, ArraySliceAxis, AssertOperation, Atan2Operation, BroadcastLikeOperation,
        BroadcastOperation, CeilOperation, ClampOperation, CompareOperation, ConcatenateOperation, Condition,
        ConditionOperation, ConstantOperation, Context, ConvertElementType, ConvertElementTypeOperation, CosOperation,
        CountLeadingZerosOperation, Dimension, DimensionAddOperation, DimensionBounds, DimensionDivOperation,
        DimensionFromScalarOperation, DimensionMaxOperation, DimensionMinOperation, DimensionMulOperation,
        DimensionPowOperation, DimensionRemOperation, DimensionSizeOperation, DimensionSubOperation,
        DimensionToScalarOperation, DimensionType, DimensionVariable, DivOperation, Dot, DotAlgorithm,
        DotDimensionNumbers, ExpM1Operation, ExpOperation, FillLikeOperation, FloorOperation, IotaLikeOperation,
        IotaOperation, Ln1pOperation, LogAddExpOperation, LogOperation, LogicalMesh, LogisticOperation,
        MAX_DIMENSION_EXTENT, MaxOperation, MeshAxis, MeshAxisType, MinOperation, MulOperation, Neg, NegOperation,
        NestedTracingContext, NotOperation, OneLikeOperation, OneOperation, OrOperation, Placeholder, PowOperation,
        ProgramBuilder, Provenance, ProvenanceScope, REFERENCE_READ_OPERATION_NAME, ReduceOperation, ReductionKind,
        ReferenceAtomicAddUpdateOperation, ReferenceRead, ReferenceReadOperation, ReferenceSwap, ReferenceType,
        ReferenceWrite, ReferenceWriteOperation, RegionId, RemOperation, ReshapeOperation, RoundOperation,
        RsqrtOperation, SaturatingSubOperation, ScaledDotOperation, SelectOperation, Shape, Sharding,
        ShardingDimension, ShiftOperation, SignOperation, SinOperation, SliceOperation, SqrtOperation,
        StopGradientOperation, SubOperation, TagOperation, TanOperation, TanhOperation, Tolerance, Tracer,
        TracingContext, TransposeOperation, WhileOperation, XorOperation, ZeroLikeOperation, ZeroOperation, f8e4m3fn,
    };
    use ryft_kernels::{
        Grid, GridAxis, KernelCallOperation, KernelCompilationError, KernelContextExtension, KernelDefinition,
        KernelParameter, KernelParameterAccess, MappingExpression, MaskedAtomicAddUpdateOperation, ParameterWindow,
        PeerKernel, TILE_LOAD_OPERATION_NAME, TILE_STORE_OPERATION_NAME, TileLoadOperation, TileStoreOperation,
        WindowMaskOperation,
    };
    use ryft_macros::kernel;

    use crate::kernels::cutile::Compiler;
    use crate::kernels::cutile::tests::{
        cache_update, intrinsic_product, multicast_output, partial_matmul, peer_copy, private_copy, selected_rows,
        summed_input,
    };
    use crate::launchers::tests::TestContext;
    use crate::{CudaDevicePointer, CudaKernelLauncher, CudaVersion};

    use super::*;

    /// Value of a branch or of a loop body that is traced inside the body of a kernel.
    type NestedTracer = Tracer<NestedTracingContext<TracingContext<ArrayIrValue<Array>, KernelOperation>>>;

    /// Reason for which admission rejects an in-bounds tile load whose window it cannot prove valid.
    const IN_BOUNDS_REASON: &str =
        "in-bounds tile loads require start bounds that prove the window lies inside the source view";

    /// Reason for rejecting an index that needs a runtime check.
    pub(super) const UNCHECKED_INDEX: &str = "a running kernel cannot report an invalid index, so prove that the \
                                              index is valid or limit it with `Options::with_clamped_indices`";

    /// Returns the default `sm_121` target used across lowering tests.
    fn default_target() -> Target {
        Target::new(12, 1).unwrap()
    }

    /// Creates a copy of one `f32` scalar to another that every block of a grid with the given axes performs. With
    /// `round_trip`, each block then reads the copy and writes it back to the source, so that a load follows a store.
    fn scalar_copy(axes: Vec<GridAxis>, round_trip: bool) -> KernelDefinition {
        let r#type = ArrayType::scalar(DataType::F32);
        let (source, target) = match round_trip {
            true => (KernelParameterAccess::ReadWrite, KernelParameterAccess::ReadWrite),
            false => (KernelParameterAccess::ReadOnly, KernelParameterAccess::WriteOnly),
        };

        let parameters =
            vec![(r#type.clone(), source, ParameterWindow::WholeArray), (r#type, target, ParameterWindow::WholeArray)];
        let operation = KernelCallOperation::from_windows(Grid::new(axes).unwrap(), parameters, vec![]).unwrap();
        KernelDefinition::trace(operation, |(references, _)| {
            references[1].write(&references[0].read()?)?;
            if round_trip {
                references[0].write(&references[1].read()?)?;
            }
            Ok(())
        })
        .unwrap()
    }

    /// Verifies and lowers `definition` on `sm_121` with the default options and schedule.
    pub(super) fn lowered(definition: &KernelDefinition) -> TileIr {
        let kernel = definition.verify().unwrap();
        lower(&kernel, default_target(), &Options::default(), &KernelSchedule::default()).unwrap()
    }

    /// Returns a whole array parameter of `r#type` with the access `access`.
    fn whole(r#type: &ArrayType, access: KernelParameterAccess) -> (ArrayType, KernelParameterAccess, ParameterWindow) {
        (r#type.clone(), access, ParameterWindow::WholeArray)
    }

    /// Returns a lowering without global parameters whose entry function has no arguments and whose instruction budget
    /// is `remaining`.
    pub(super) fn empty_lowering(remaining: usize) -> Lowering {
        Lowering {
            function: Function::new(vec![]).0,
            globals: Vec::new(),
            target: Target::new(12, 1).unwrap(),
            remaining,
            depth: 1,
            instruction: InstructionId::new(RegionId::new(0), 0),
            clamped: None,
        }
    }

    /// Builds a call over two parallel programs whose parameters have the given types, accesses, and boundary policies.
    /// Every window has three elements, so the second window of a five-element array has one padding element, and its
    /// physical tile has four elements.
    fn tiled_call(parameters: Vec<(ArrayType, KernelParameterAccess, BoundaryPolicy)>) -> KernelCallOperation {
        KernelCallOperation::from_windows(
            Grid::new(vec![GridAxis::parallel(2usize)]).unwrap(),
            parameters
                .into_iter()
                .map(|(r#type, access, boundary)| {
                    let window = ParameterWindow::BlockIndices {
                        block_shape: vec![3],
                        boundary,
                        indices: vec![MappingExpression::GridCoordinate(0)],
                    };
                    (r#type, access, window)
                })
                .collect(),
            vec![],
        )
        .unwrap()
    }

    /// Returns the operation and reason of the admission failure of `definition` on `sm_121`.
    pub(super) fn rejection(definition: &KernelDefinition) -> (&'static str, String) {
        let kernel = definition.verify().unwrap();
        let result = lower(&kernel, default_target(), &Options::default(), &KernelSchedule::default());
        match result.map_err(Error::into_cause) {
            Err(Error::Unsupported { operation, reason }) => (operation, reason),
            Err(error) => panic!("expected an admission failure, got {error:?}"),
            Ok(_) => panic!("expected an admission failure"),
        }
    }

    /// Loads two elements with padding value `-1` at `start` in the view selected by `transforms` from a four-element
    /// input, then stores them in a two-element output.
    fn tile_load_definition(
        boundary: BoundaryPolicy,
        start: usize,
        transforms: Vec<ArrayReferenceTransform>,
    ) -> KernelDefinition {
        let call = KernelCallOperation::new(
            Grid::new(vec![]).unwrap(),
            vec![
                KernelParameter::whole_array(
                    ArrayType::new_static(DataType::F32, [4]),
                    KernelParameterAccess::ReadOnly,
                )
                .unwrap(),
                KernelParameter::whole_array(
                    ArrayType::new_static(DataType::F32, [2]),
                    KernelParameterAccess::WriteOnly,
                )
                .unwrap(),
            ],
        )
        .unwrap();

        let mut builder = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
        let inputs = call.body_input_types().into_iter().map(|r#type| builder.add_input(r#type)).collect::<Vec<_>>();
        let start = builder.add_constant(ArrayIrValue::Dimension(DimensionValue::constant(start).unwrap()));
        let other = builder.add_constant(ArrayIrValue::Array(Array::scalar(-1f32).unwrap()));
        let operation = TileLoadOperation::new(vec![2], boundary).unwrap().with_transforms(transforms);
        let tile = builder.add_instruction(operation, vec![], vec![inputs[0], start, other], None).unwrap()[0];
        builder
            .add_instruction(ReferenceWriteOperation::new(), vec![], vec![inputs[1], tile], None)
            .unwrap();
        KernelDefinition::new(call, builder.build(vec![], vec![Placeholder; 2], vec![]).unwrap()).unwrap()
    }

    /// Stores a uniform two-element tile at `start` in the view selected by `transforms` of a four-element destination.
    fn tile_store_definition(
        boundary: BoundaryPolicy,
        start: usize,
        transforms: Vec<ArrayReferenceTransform>,
    ) -> KernelDefinition {
        let call = KernelCallOperation::new(
            Grid::new(vec![]).unwrap(),
            vec![
                KernelParameter::whole_array(
                    ArrayType::new_static(DataType::I32, [4]),
                    KernelParameterAccess::ReadWrite,
                )
                .unwrap(),
            ],
        )
        .unwrap();

        let mut builder = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
        let destination = builder.add_input(call.body_input_types()[0].clone());
        let start = builder.add_constant(ArrayIrValue::Dimension(DimensionValue::constant(start).unwrap()));
        let tile = builder.add_constant(ArrayIrValue::Array(Array::vector(vec![7i32, 7]).unwrap()));
        let operation = TileStoreOperation::new(vec![2], boundary).unwrap().with_transforms(transforms);
        builder.add_instruction(operation, vec![], vec![destination, start, tile], None).unwrap();
        KernelDefinition::new(call, builder.build(vec![], vec![Placeholder], vec![]).unwrap()).unwrap()
    }

    /// Builds the assertion fixture that checks the constant `condition` with `operation`, which has no results, and
    /// then copies its one-element input to its output.
    fn assertion_definition(operation: KernelOperation, condition: bool) -> KernelDefinition {
        let r#type = ArrayType::new_static(DataType::F32, [1]);
        let call = KernelCallOperation::new(
            Grid::new(vec![]).unwrap(),
            vec![
                KernelParameter::whole_array(r#type.clone(), KernelParameterAccess::ReadOnly).unwrap(),
                KernelParameter::whole_array(r#type, KernelParameterAccess::WriteOnly).unwrap(),
            ],
        )
        .unwrap();

        let mut builder = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
        let inputs = call.body_input_types().into_iter().map(|r#type| builder.add_input(r#type)).collect::<Vec<_>>();
        let condition = builder.add_constant(ArrayIrValue::Array(Array::scalar(condition).unwrap()));
        builder.add_instruction(operation, vec![], vec![condition], None).unwrap();
        let value = builder.add_instruction(ReferenceReadOperation::new(), vec![], vec![inputs[0]], None).unwrap()[0];
        builder
            .add_instruction(ReferenceWriteOperation::new(), vec![], vec![inputs[1], value], None)
            .unwrap();
        KernelDefinition::new(call, builder.build(vec![], vec![Placeholder; 2], vec![]).unwrap()).unwrap()
    }

    /// Returns an unprojected scalar reference for checking whether a control flow operation changes its window.
    fn reference_window(parameter: usize) -> Value {
        Value::Reference {
            parameter,
            starts: vec![],
            shape: vec![],
            limits: vec![],
            axes: vec![],
            fixed: vec![],
            validity: vec![],
            partition: Err(PartitionFailure::Window),
        }
    }

    /// Constructs an empty body over a static grid to expose the complete generated coordinate traversal.
    fn empty_grid_kernel(axes: Vec<GridAxis>) -> KernelDefinition {
        let call = KernelCallOperation::new(Grid::new(axes).unwrap(), vec![]).unwrap();
        KernelDefinition::trace(call, |_| Ok(())).unwrap()
    }

    /// Builds a kernel that reads one whole input per type in `types`, applies `operation`, and writes its result of
    /// type `output`.
    pub(super) fn fragment_definition(
        operation: &ArrayOperation<Array>,
        types: &[ArrayType],
        output: &ArrayType,
    ) -> KernelDefinition {
        let mut parameters = Vec::new();
        for r#type in types {
            parameters.push(KernelParameter::whole_array(r#type.clone(), KernelParameterAccess::ReadOnly).unwrap());
        }
        parameters.push(KernelParameter::whole_array(output.clone(), KernelParameterAccess::WriteOnly).unwrap());
        let call = KernelCallOperation::new(Grid::new(vec![]).unwrap(), parameters).unwrap();

        let mut builder = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
        let inputs = call.body_input_types().into_iter().map(|r#type| builder.add_input(r#type)).collect::<Vec<_>>();
        let mut values = Vec::new();
        for input in &inputs[..types.len()] {
            values.push(builder.add_instruction(ReferenceReadOperation::new(), vec![], vec![*input], None).unwrap()[0]);
        }

        let operation = KernelOperation::Portable(ArrayIrOperation::Array(operation.clone()));
        let result = builder.add_instruction(operation, vec![], values, None).unwrap()[0];
        builder
            .add_instruction(ReferenceWriteOperation::new(), vec![], vec![inputs[types.len()], result], None)
            .unwrap();

        let body = builder.build(vec![], vec![Placeholder; types.len() + 1], vec![]).unwrap();
        KernelDefinition::new(call, body).unwrap()
    }

    /// Lowers [`fragment_definition`] for `operation` over `types` on `target`, validating target capabilities and
    /// bytecode encoding, and returns the canonicalized operation body without the parameter load/store envelope.
    fn array_body_on(operation: ArrayOperation<Array>, types: &[ArrayType], target: Target) -> Result<String, Error> {
        let output = operation.infer_output_types(types, &[]).unwrap().remove(0);
        let definition = fragment_definition(&operation, types, &output);
        let kernel = definition.verify().unwrap();
        let lowered =
            lower(&kernel, target, &Options::default(), &KernelSchedule::default()).map_err(Error::into_cause)?;
        Ok(slice_body(lowered.text(), output.rank()))
    }

    /// Lowers [`fragment_definition`] for `operation` over `types` on `sm_121` and returns the canonicalized operation
    /// body or the lowering failure.
    pub(super) fn array_body(operation: ArrayOperation<Array>, types: &[ArrayType]) -> Result<String, Error> {
        array_body_on(operation, types, default_target())
    }

    /// Lowers an operation directly on typed tiles when its result cannot be an external kernel parameter.
    pub(super) fn lower_array(operation: &ArrayOperation<Array>, types: &[ArrayType]) -> Result<Expression, Error> {
        let output = operation.infer_output_types(types, &[]).unwrap().remove(0);
        let inputs = types
            .iter()
            .map(|r#type| {
                let shape = physical_shape(&r#type.static_dimensions().unwrap());
                tile(&shape, element_type(r#type.data_type()).unwrap())
            })
            .collect();
        let (function, arguments) = Function::new(inputs);
        let mut lowering = Lowering { function, ..empty_lowering(10) };
        let inputs = arguments.into_iter().map(Expression::Tile).collect::<Vec<_>>();
        lowering.array(operation, &inputs.iter().collect::<Vec<_>>(), types, &output)
    }

    /// Lowers a single [`DimensionOperation`] over constants `7` and `3`, or zero inputs for `Constant`, on `sm_121`
    /// and returns the canonicalized operation body or the lowering failure.
    fn dimension_body(operation: DimensionOperation<DimensionValue>) -> Result<String, Error> {
        let call = KernelCallOperation::new(
            Grid::new(vec![]).unwrap(),
            vec![
                KernelParameter::whole_array(ArrayType::scalar(DataType::I64), KernelParameterAccess::WriteOnly)
                    .unwrap(),
            ],
        )
        .unwrap();

        let mut builder = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
        let output = builder.add_input(call.body_input_types()[0].clone());
        let arguments = if matches!(operation, DimensionOperation::Constant(_)) {
            vec![]
        } else {
            [7, 3]
                .map(|value| builder.add_constant(ArrayIrValue::Dimension(DimensionValue::constant(value).unwrap())))
                .to_vec()
        };

        let dimension = builder.add_instruction(operation, vec![], arguments, None).unwrap()[0];
        let scalar = builder
            .add_instruction(
                ArrayIrOperation::DimensionToScalar(DimensionToScalarOperation),
                vec![],
                vec![dimension],
                None,
            )
            .unwrap()[0];
        builder.add_instruction(ReferenceWriteOperation::new(), vec![], vec![output, scalar], None).unwrap();

        let definition =
            KernelDefinition::new(call, builder.build(vec![], vec![Placeholder], vec![]).unwrap()).unwrap();
        let kernel = definition.verify().unwrap();
        let lowered = lower(&kernel, default_target(), &Options::default(), &KernelSchedule::default())
            .map_err(Error::into_cause)?;
        Ok(slice_body(lowered.text(), 0))
    }

    /// Strips the entry parameter assumptions, input loads, and trailing output store from `text`, renumbering the
    /// loaded input tiles (i.e., `%0`, `%1`, ...) and the remaining body SSA values sequentially in appearance order.
    fn slice_body(text: &str, output_rank: usize) -> String {
        let lines = text.lines().collect::<Vec<_>>();
        let entry_lines = &lines[2..lines.len() - 3];

        // Only the load of a scalar reshapes its partition view of one element.
        let scalar_load = |index: usize| {
            entry_lines[index].contains(" = load_view_tko ")
                && entry_lines[index].contains("tile=(1),")
                && entry_lines[index + 2].contains(" = reshape ")
        };
        let last_join =
            entry_lines.iter().rposition(|line| line.starts_with("    %") && line.contains(" = join_tokens "));
        let start = match last_join {
            Some(index) if scalar_load(index - 1) => index + 2,
            Some(index) => index + 1,
            None => entry_lines
                .iter()
                .position(|line| {
                    !line.contains(" = make_token ")
                        && !line.contains(" = assume ")
                        && !line.contains(" = make_tensor_view ")
                })
                .unwrap_or(entry_lines.len()),
        };

        let end = if output_rank == 0 {
            entry_lines.len() - 4
        } else {
            let store = entry_lines[entry_lines.len() - 1];
            let values = if let Some((_, arguments)) = store.split_once("store_ptr_tko weak ") {
                arguments.split_once(", ").unwrap().1
            } else {
                store.split_once("store_view_tko weak ").unwrap().1
            };
            let result_value = values.split_once(", ").unwrap().0;
            let assign_prefix = format!("    {result_value} = ");
            let tuple_prefix = format!("    {result_value}, ");
            let defined_at = entry_lines
                .iter()
                .position(|line| line.starts_with(&assign_prefix) || line.starts_with(&tuple_prefix))
                .unwrap();

            if defined_at < start {
                start
            } else {
                let mut stop = defined_at;
                if entry_lines[stop].ends_with(" {") {
                    while entry_lines[stop] != "    }" {
                        stop += 1;
                    }
                }
                stop + 1
            }
        };

        let mut mapping = HashMap::new();
        for (index, line) in entry_lines[..start].iter().enumerate() {
            if let Some(prefix) = line.strip_prefix("    ") {
                if scalar_load(index) {
                    let reshape_line = entry_lines[index + 2].strip_prefix("    ").unwrap();
                    let next_id = mapping.len();
                    mapping.insert(reshape_line.split_once(" = ").unwrap().0.to_owned(), next_id);
                } else if prefix.contains(" = load_ptr_tko ") || prefix.contains(" = load_view_tko ") {
                    let next_id = mapping.len();
                    mapping.insert(prefix.split_once(',').unwrap().0.to_owned(), next_id);
                }
            }
        }

        renumber_ssa(&entry_lines[start..end], mapping)
    }

    /// Dedents `lines` by 4 spaces and renumbers `%<digits>` SSA tokens sequentially using `mapping`.
    fn renumber_ssa(lines: &[&str], mut mapping: HashMap<String, usize>) -> String {
        let mut output = String::new();
        for &line in lines {
            let dedented = &line[4..];
            let bytes = dedented.as_bytes();
            let mut cursor = 0;
            while cursor < bytes.len() {
                if bytes[cursor] == b'%' {
                    let start = cursor;
                    cursor += 1;
                    while cursor < bytes.len() && bytes[cursor].is_ascii_digit() {
                        cursor += 1;
                    }
                    let token = &dedented[start..cursor];
                    let next_id = mapping.len();
                    let id = *mapping.entry(token.to_owned()).or_insert(next_id);
                    output.push('%');
                    output.push_str(&id.to_string());
                } else {
                    let character = dedented[cursor..].chars().next().unwrap();
                    output.push(character);
                    cursor += character.len_utf8();
                }
            }
            output.push('\n');
        }
        output
    }

    #[test]
    fn test_tile_ir_bytecode() {
        let definition = scalar_copy(vec![], false);
        let bytecode = lowered(&definition).bytecode().to_vec();
        assert_eq!(&bytecode[..8], &[0x7f, b'T', b'i', b'l', b'e', b'I', b'R', 0x00]);
        assert_eq!(bytecode, lowered(&definition).bytecode());
        assert_ne!(bytecode, lowered(&scalar_copy(vec![], true)).bytecode());
    }

    #[test]
    fn test_tile_ir_grid() {
        assert_eq!(lowered(&scalar_copy(vec![], false)).grid(), [1, 1, 1]);
        let axes = vec![GridAxis::parallel(2usize), GridAxis::sequential(5usize), GridAxis::parallel(3usize)];
        let r#type = ArrayType::new_static(DataType::F32, [2, 3]);
        let window = ParameterWindow::BlockIndices {
            block_shape: vec![1, 1],
            boundary: BoundaryPolicy::InBounds,
            indices: vec![MappingExpression::GridCoordinate(0), MappingExpression::GridCoordinate(2)],
        };
        let parameters = vec![
            (r#type.clone(), KernelParameterAccess::ReadOnly, window.clone()),
            (r#type, KernelParameterAccess::ReadWrite, window),
        ];

        let operation = KernelCallOperation::from_windows(Grid::new(axes).unwrap(), parameters, vec![]).unwrap();
        let definition =
            KernelDefinition::trace(operation, |(references, _)| references[1].write(&references[0].read()?)).unwrap();

        assert_eq!(lowered(&definition).grid(), [6, 1, 1]);
    }

    #[test]
    fn test_tile_ir_parameters() {
        let lowered = lowered(&cache_update());
        assert_eq!(
            lowered.parameters(),
            [
                Parameter::from_type(&ArrayType::scalar(DataType::I32)).unwrap(),
                Parameter::from_type(&ArrayType::new_static(DataType::I32, [6])).unwrap(),
                Parameter::from_type(&ArrayType::new_static(DataType::I32, [3, 6])).unwrap(),
            ],
        );
    }

    #[test]
    fn test_tile_ir_into_parameters() {
        let lowered = lowered(&scalar_copy(vec![], false));
        let parameters = vec![Parameter::from_type(&ArrayType::scalar(DataType::F32)).unwrap(); 2];
        assert_eq!(lowered.into_parameters(), parameters);
    }

    #[test]
    fn test_tile_ir_text() {
        let definition = scalar_copy(vec![], false);
        let lowered = lowered(&definition);
        assert_eq!(
            lowered.text(),
            indoc! {"
                cuda_tile.module @ryft {
                  entry @ryft_cutile_kernel(%0: tile<ptr<f32>>, %1: tile<i32>, %2: tile<i32>, %3: tile<ptr<f32>>, \
                      %4: tile<i32>, %5: tile<i32>) {
                    %6 = make_token : token
                    %7 = assume bounded<0, ?>, %1 : tile<i32>
                    %8 = assume div_by<16>, %0 : tile<ptr<f32>>
                    %9 = make_tensor_view %8, shape = [%7], strides = [1] : tile<i32> -> tensor_view<?xf32, strides=[1]>
                    %10 = assume bounded<0, ?>, %4 : tile<i32>
                    %11 = assume div_by<16>, %3 : tile<ptr<f32>>
                    %12 = make_tensor_view %11, shape = [%10], strides = [1] : \
                        tile<i32> -> tensor_view<?xf32, strides=[1]>
                    %13 = constant <i32: 0> : tile<i32>
                    %14 = make_partition_view %9 : partition_view<tile=(1), tensor_view<?xf32, strides=[1]>>
                    %15, %16 = load_view_tko weak %14[%13] token = %6 : \
                        partition_view<tile=(1), tensor_view<?xf32, strides=[1]>>, tile<i32> -> tile<1xf32>, token
                    %17 = join_tokens %6, %16 : token
                    %18 = reshape %15 : tile<1xf32> -> tile<f32>
                    %19 = constant <i32: 0> : tile<i32>
                    %20 = reshape %18 : tile<f32> -> tile<1xf32>
                    %21 = make_partition_view %12 : partition_view<tile=(1), tensor_view<?xf32, strides=[1]>>
                    %22 = store_view_tko weak %20, %21[%19] token = %17 : \
                        tile<1xf32>, partition_view<tile=(1), tensor_view<?xf32, strides=[1]>>, tile<i32> -> token
                    return
                  }
                }
            "},
        );
    }

    #[test]
    fn test_lower() {
        // Every extent is assumed to be non-negative. The extent 6 is also a multiple of 2 and the extent 8 is a
        // multiple of 8, while 3 has no even divisor.
        let matrix = ArrayType::new_static(DataType::I32, [6, 3]);
        let vector = ArrayType::new_static(DataType::F64, [8]);
        let parameters = vec![
            whole(&matrix, KernelParameterAccess::ReadOnly),
            whole(&vector, KernelParameterAccess::ReadOnly),
            whole(&matrix, KernelParameterAccess::WriteOnly),
            whole(&vector, KernelParameterAccess::WriteOnly),
        ];

        let operation = KernelCallOperation::from_windows(Grid::new(vec![]).unwrap(), parameters, vec![]).unwrap();
        let definition = KernelDefinition::trace(operation, |(references, _)| {
            references[2].write(&references[0].read()?)?;
            references[3].write(&references[1].read()?)
        })
        .unwrap();

        assert_eq!(
            lowered(&definition).text(),
            indoc! {"
                cuda_tile.module @ryft {
                  entry @ryft_cutile_kernel(%0: tile<ptr<i32>>, %1: tile<i32>, %2: tile<i32>, %3: tile<i32>, %4: \
                      tile<i32>, %5: tile<ptr<f64>>, %6: tile<i32>, %7: tile<i32>, %8: tile<ptr<i32>>, %9: tile<i32>, \
                      %10: tile<i32>, %11: tile<i32>, %12: tile<i32>, %13: tile<ptr<f64>>, %14: tile<i32>, %15: \
                      tile<i32>) {
                    %16 = make_token : token
                    %17 = assume div_by<2>, %1 : tile<i32>
                    %18 = assume div_by<8>, %6 : tile<i32>
                    %19 = assume div_by<2>, %9 : tile<i32>
                    %20 = assume div_by<8>, %14 : tile<i32>
                    %21 = assume bounded<0, ?>, %17 : tile<i32>
                    %22 = assume div_by<2>, %21 : tile<i32>
                    %23 = assume bounded<0, ?>, %2 : tile<i32>
                    %24 = assume div_by<16>, %0 : tile<ptr<i32>>
                    %25 = assume bounded<0, ?>, %18 : tile<i32>
                    %26 = assume div_by<8>, %25 : tile<i32>
                    %27 = assume div_by<16>, %5 : tile<ptr<f64>>
                    %28 = make_tensor_view %27, shape = [%26], strides = [1] : tile<i32> -> tensor_view<?xf64, \
                        strides=[1]>
                    %29 = assume bounded<0, ?>, %19 : tile<i32>
                    %30 = assume div_by<2>, %29 : tile<i32>
                    %31 = assume bounded<0, ?>, %10 : tile<i32>
                    %32 = assume div_by<16>, %8 : tile<ptr<i32>>
                    %33 = assume bounded<0, ?>, %20 : tile<i32>
                    %34 = assume div_by<8>, %33 : tile<i32>
                    %35 = assume div_by<16>, %13 : tile<ptr<f64>>
                    %36 = make_tensor_view %35, shape = [%34], strides = [1] : tile<i32> -> tensor_view<?xf64, \
                        strides=[1]>
                    %37 = iota : tile<8xi64>
                    %38 = reshape %37 : tile<8xi64> -> tile<8x1xi64>
                    %39 = constant <i64: 0> : tile<i64>
                    %40 = reshape %39 : tile<i64> -> tile<1x1xi64>
                    %41 = broadcast %40 : tile<1x1xi64> -> tile<8x1xi64>
                    %42 = addi %41, %38 : tile<8x1xi64>
                    %43 = iota : tile<4xi64>
                    %44 = reshape %43 : tile<4xi64> -> tile<1x4xi64>
                    %45 = constant <i64: 0> : tile<i64>
                    %46 = reshape %45 : tile<i64> -> tile<1x1xi64>
                    %47 = broadcast %46 : tile<1x1xi64> -> tile<1x4xi64>
                    %48 = addi %47, %44 : tile<1x4xi64>
                    %49 = constant <i64: 6> : tile<i64>
                    %50 = reshape %49 : tile<i64> -> tile<1x1xi64>
                    %51 = broadcast %50 : tile<1x1xi64> -> tile<8x1xi64>
                    %52 = cmpi less_than %38, %51, signed : tile<8x1xi64> -> tile<8x1xi1>
                    %53 = constant <i64: 0> : tile<i64>
                    %54 = constant <i64: 6> : tile<i64>
                    %55 = addi %53, %54 : tile<i64>
                    %56 = reshape %55 : tile<i64> -> tile<1x1xi64>
                    %57 = broadcast %56 : tile<1x1xi64> -> tile<8x1xi64>
                    %58 = cmpi less_than %42, %57, signed : tile<8x1xi64> -> tile<8x1xi1>
                    %59 = andi %52, %58 : tile<8x1xi1>
                    %60 = constant <i64: 3> : tile<i64>
                    %61 = reshape %60 : tile<i64> -> tile<1x1xi64>
                    %62 = broadcast %61 : tile<1x1xi64> -> tile<1x4xi64>
                    %63 = cmpi less_than %44, %62, signed : tile<1x4xi64> -> tile<1x4xi1>
                    %64 = constant <i64: 0> : tile<i64>
                    %65 = constant <i64: 3> : tile<i64>
                    %66 = addi %64, %65 : tile<i64>
                    %67 = reshape %66 : tile<i64> -> tile<1x1xi64>
                    %68 = broadcast %67 : tile<1x1xi64> -> tile<1x4xi64>
                    %69 = cmpi less_than %48, %68, signed : tile<1x4xi64> -> tile<1x4xi1>
                    %70 = andi %63, %69 : tile<1x4xi1>
                    %71 = broadcast %59 : tile<8x1xi1> -> tile<8x4xi1>
                    %72 = broadcast %70 : tile<1x4xi1> -> tile<8x4xi1>
                    %73 = andi %71, %72 : tile<8x4xi1>
                    %74 = broadcast %42 : tile<8x1xi64> -> tile<8x4xi64>
                    %75 = exti %22 signed : tile<i32> -> tile<i64>
                    %76 = reshape %75 : tile<i64> -> tile<1x1xi64>
                    %77 = broadcast %76 : tile<1x1xi64> -> tile<8x4xi64>
                    %78 = cmpi less_than %74, %77, unsigned : tile<8x4xi64> -> tile<8x4xi1>
                    %79 = constant <i64: 3> : tile<i64>
                    %80 = reshape %79 : tile<i64> -> tile<1x1xi64>
                    %81 = broadcast %80 : tile<1x1xi64> -> tile<8x4xi64>
                    %82 = muli %74, %81 : tile<8x4xi64>
                    %83 = broadcast %48 : tile<1x4xi64> -> tile<8x4xi64>
                    %84 = exti %23 signed : tile<i32> -> tile<i64>
                    %85 = reshape %84 : tile<i64> -> tile<1x1xi64>
                    %86 = broadcast %85 : tile<1x1xi64> -> tile<8x4xi64>
                    %87 = cmpi less_than %83, %86, unsigned : tile<8x4xi64> -> tile<8x4xi1>
                    %88 = andi %78, %87 : tile<8x4xi1>
                    %89 = addi %82, %83 : tile<8x4xi64>
                    %90 = reshape %24 : tile<ptr<i32>> -> tile<1x1xptr<i32>>
                    %91 = broadcast %90 : tile<1x1xptr<i32>> -> tile<8x4xptr<i32>>
                    %92 = offset %91, %89 : tile<8x4xptr<i32>>, tile<8x4xi64> -> tile<8x4xptr<i32>>
                    %93 = andi %88, %73 : tile<8x4xi1>
                    %94 = constant <i32: 0> : tile<i32>
                    %95 = reshape %94 : tile<i32> -> tile<1x1xi32>
                    %96 = broadcast %95 : tile<1x1xi32> -> tile<8x4xi32>
                    %97, %98 = load_ptr_tko weak %92, %93, %96 token=%16 : tile<8x4xptr<i32>>, tile<8x4xi1>, \
                        tile<8x4xi32> -> tile<8x4xi32>, token
                    %99 = join_tokens %16, %98 : token
                    %100 = iota : tile<8xi64>
                    %101 = reshape %100 : tile<8xi64> -> tile<8x1xi64>
                    %102 = constant <i64: 0> : tile<i64>
                    %103 = reshape %102 : tile<i64> -> tile<1x1xi64>
                    %104 = broadcast %103 : tile<1x1xi64> -> tile<8x1xi64>
                    %105 = addi %104, %101 : tile<8x1xi64>
                    %106 = iota : tile<4xi64>
                    %107 = reshape %106 : tile<4xi64> -> tile<1x4xi64>
                    %108 = constant <i64: 0> : tile<i64>
                    %109 = reshape %108 : tile<i64> -> tile<1x1xi64>
                    %110 = broadcast %109 : tile<1x1xi64> -> tile<1x4xi64>
                    %111 = addi %110, %107 : tile<1x4xi64>
                    %112 = constant <i64: 6> : tile<i64>
                    %113 = reshape %112 : tile<i64> -> tile<1x1xi64>
                    %114 = broadcast %113 : tile<1x1xi64> -> tile<8x1xi64>
                    %115 = cmpi less_than %101, %114, signed : tile<8x1xi64> -> tile<8x1xi1>
                    %116 = constant <i64: 0> : tile<i64>
                    %117 = constant <i64: 6> : tile<i64>
                    %118 = addi %116, %117 : tile<i64>
                    %119 = reshape %118 : tile<i64> -> tile<1x1xi64>
                    %120 = broadcast %119 : tile<1x1xi64> -> tile<8x1xi64>
                    %121 = cmpi less_than %105, %120, signed : tile<8x1xi64> -> tile<8x1xi1>
                    %122 = andi %115, %121 : tile<8x1xi1>
                    %123 = constant <i64: 3> : tile<i64>
                    %124 = reshape %123 : tile<i64> -> tile<1x1xi64>
                    %125 = broadcast %124 : tile<1x1xi64> -> tile<1x4xi64>
                    %126 = cmpi less_than %107, %125, signed : tile<1x4xi64> -> tile<1x4xi1>
                    %127 = constant <i64: 0> : tile<i64>
                    %128 = constant <i64: 3> : tile<i64>
                    %129 = addi %127, %128 : tile<i64>
                    %130 = reshape %129 : tile<i64> -> tile<1x1xi64>
                    %131 = broadcast %130 : tile<1x1xi64> -> tile<1x4xi64>
                    %132 = cmpi less_than %111, %131, signed : tile<1x4xi64> -> tile<1x4xi1>
                    %133 = andi %126, %132 : tile<1x4xi1>
                    %134 = broadcast %122 : tile<8x1xi1> -> tile<8x4xi1>
                    %135 = broadcast %133 : tile<1x4xi1> -> tile<8x4xi1>
                    %136 = andi %134, %135 : tile<8x4xi1>
                    %137 = broadcast %105 : tile<8x1xi64> -> tile<8x4xi64>
                    %138 = exti %30 signed : tile<i32> -> tile<i64>
                    %139 = reshape %138 : tile<i64> -> tile<1x1xi64>
                    %140 = broadcast %139 : tile<1x1xi64> -> tile<8x4xi64>
                    %141 = cmpi less_than %137, %140, unsigned : tile<8x4xi64> -> tile<8x4xi1>
                    %142 = constant <i64: 3> : tile<i64>
                    %143 = reshape %142 : tile<i64> -> tile<1x1xi64>
                    %144 = broadcast %143 : tile<1x1xi64> -> tile<8x4xi64>
                    %145 = muli %137, %144 : tile<8x4xi64>
                    %146 = broadcast %111 : tile<1x4xi64> -> tile<8x4xi64>
                    %147 = exti %31 signed : tile<i32> -> tile<i64>
                    %148 = reshape %147 : tile<i64> -> tile<1x1xi64>
                    %149 = broadcast %148 : tile<1x1xi64> -> tile<8x4xi64>
                    %150 = cmpi less_than %146, %149, unsigned : tile<8x4xi64> -> tile<8x4xi1>
                    %151 = andi %141, %150 : tile<8x4xi1>
                    %152 = addi %145, %146 : tile<8x4xi64>
                    %153 = reshape %32 : tile<ptr<i32>> -> tile<1x1xptr<i32>>
                    %154 = broadcast %153 : tile<1x1xptr<i32>> -> tile<8x4xptr<i32>>
                    %155 = offset %154, %152 : tile<8x4xptr<i32>>, tile<8x4xi64> -> tile<8x4xptr<i32>>
                    %156 = andi %151, %136 : tile<8x4xi1>
                    %157 = store_ptr_tko weak %155, %97, %156 token=%99 : tile<8x4xptr<i32>>, tile<8x4xi32>, \
                        tile<8x4xi1> -> token
                    %158 = make_partition_view %28 : partition_view<tile=(8), tensor_view<?xf64, strides=[1]>>
                    %159 = constant <i64: 0> : tile<i64>
                    %160 = trunci %159 : tile<i64> -> tile<i32>
                    %161 = constant <i32: 8> : tile<i32>
                    %162 = divi %160, %161 unsigned : tile<i32>
                    %163, %164 = load_view_tko weak %158[%162] token = %157 : partition_view<tile=(8), \
                        tensor_view<?xf64, strides=[1]>>, tile<i32> -> tile<8xf64>, token
                    %165 = join_tokens %157, %164 : token
                    %166 = make_partition_view %36 : partition_view<tile=(8), tensor_view<?xf64, strides=[1]>>
                    %167 = constant <i64: 0> : tile<i64>
                    %168 = trunci %167 : tile<i64> -> tile<i32>
                    %169 = constant <i32: 8> : tile<i32>
                    %170 = divi %168, %169 unsigned : tile<i32>
                    %171 = store_view_tko weak %163, %166[%170] token = %165 : tile<8xf64>, partition_view<tile=(8), \
                        tensor_view<?xf64, strides=[1]>>, tile<i32> -> token
                    return
                  }
                }
            "},
        );
    }

    #[test]
    fn test_lower_with_peers() {
        let definition = PeerKernel::new(
            peer_copy(0).definition().clone(),
            vec![PeerBinding::Input { parameter: 3, source: 0 }, PeerBinding::Output { parameter: 1 }],
        )
        .unwrap();
        let kernel = definition.definition().verify().unwrap();
        let options = Options::default();
        let schedule = KernelSchedule::new();
        let target = Target::new(10, 0).unwrap();
        let lowered = lower_with_peers(&kernel, Some(&definition), target, &options, &schedule).unwrap();
        assert_eq!(&lowered.bytecode()[8..12], &[13, 5, 0, 0]);
        assert_eq!(
            lowered.text(),
            indoc! {"
                cuda_tile.module @ryft {
                  entry @ryft_cutile_kernel(%0: tile<ptr<f32>>, %1: tile<i32>, %2: tile<i32>, \
                      %3: tile<ptr<f32, #cuda_tile.ptr_attr<unicast>>>, \
                      %4: tile<i32>, %5: tile<i32>, %6: tile<ptr<f32>>, %7: tile<i32>, %8: tile<i32>, \
                      %9: tile<ptr<f32, #cuda_tile.ptr_attr<unicast>>>, %10: tile<i32>, %11: tile<i32>) {
                    %12 = make_token : token
                    %13 = assume bounded<0, ?>, %4 : tile<i32>
                    %14 = assume div_by<16>, %3 : tile<ptr<f32, #cuda_tile.ptr_attr<unicast>>>
                    %15 = make_tensor_view %14, shape = [%13], strides = [1] : tile<i32> -> tensor_view<?xf32, \
                        strides=[1], #cuda_tile.ptr_attr<unicast>>
                    %16 = assume bounded<0, ?>, %10 : tile<i32>
                    %17 = assume div_by<16>, %9 : tile<ptr<f32, #cuda_tile.ptr_attr<unicast>>>
                    %18 = make_tensor_view %17, shape = [%16], strides = [1] : tile<i32> -> tensor_view<?xf32, \
                        strides=[1], #cuda_tile.ptr_attr<unicast>>
                    %19 = constant <i32: 0> : tile<i32>
                    %20 = make_partition_view %18 : partition_view<tile=(1), tensor_view<?xf32, strides=[1], \
                        #cuda_tile.ptr_attr<unicast>>>
                    %21, %22 = load_view_tko weak %20[%19] token = %12 : partition_view<tile=(1), \
                        tensor_view<?xf32, strides=[1], #cuda_tile.ptr_attr<unicast>>>, tile<i32> -> tile<1xf32>, token
                    %23 = join_tokens %12, %22 : token
                    %24 = reshape %21 : tile<1xf32> -> tile<f32>
                    %25 = constant <i32: 0> : tile<i32>
                    %26 = reshape %24 : tile<f32> -> tile<1xf32>
                    %27 = make_partition_view %15 : partition_view<tile=(1), tensor_view<?xf32, strides=[1], \
                        #cuda_tile.ptr_attr<unicast>>>
                    %28 = store_view_tko weak %26, %27[%25] token = %23 : tile<1xf32>, \
                        partition_view<tile=(1), tensor_view<?xf32, strides=[1], #cuda_tile.ptr_attr<unicast>>>, \
                        tile<i32> -> token
                    return
                  }
                }
            "},
        );

        // The same physical program remains a valid local kernel when all arguments are supplied directly.
        let local = lower(&kernel, target, &options, &schedule).unwrap();
        assert_eq!(&local.bytecode()[8..12], &[13, 3, 0, 0]);
    }

    #[test]
    fn test_lower_with_peers_summed_input() {
        let peer = summed_input::<4, 8>();
        let kernel = peer.definition().verify().unwrap();
        let target = Target::new(10, 0).unwrap();
        let schedule = KernelSchedule::default();
        let module = lower_with_peers(&kernel, Some(&peer), target, &Options::default(), &schedule).unwrap();
        assert_eq!(module.text().matches("multimem_load_reduce_view_tko").count(), 1);
        assert_eq!(module.text().matches(" = load_ptr_tko ").count(), 0);

        // Neither an explicitly requested pointer load nor a padded tile may read a multicast mapping.
        let padded = summed_input::<4, 6>();
        for (definition, options) in [(&peer, Options::new().with_pointer_loads([1])), (&padded, Options::default())] {
            let kernel = definition.definition().verify().unwrap();
            let error = lower_with_peers(&kernel, Some(definition), target, &options, &schedule).unwrap_err();
            assert!(matches!(error.into_cause(), Error::Unsupported { reason, .. }
                if reason == "multicast access requires complete aligned power-of-two tiles and partition views"));
        }
    }

    #[test]
    fn test_lower_with_peers_multicast_output() {
        let peer = multicast_output::<4, 8>();
        let kernel = peer.definition().verify().unwrap();
        let target = Target::new(10, 0).unwrap();
        let schedule = KernelSchedule::default();
        let options = Options::default().with_tma_stores(false);
        let module = lower_with_peers(&kernel, Some(&peer), target, &options, &schedule).unwrap();
        assert_eq!(&module.bytecode()[8..12], &[13, 5, 0, 0]);
        assert_eq!(
            module.text(),
            indoc! {"
                cuda_tile.module @ryft {
                  entry @ryft_cutile_kernel(%0: tile<ptr<i32, #cuda_tile.ptr_attr<multicast>>>, %1: tile<i32>, \
                      %2: tile<i32>) {
                    %3 = make_token : token
                    %4 = assume div_by<8>, %1 : tile<i32>
                    %5 = assume bounded<0, ?>, %4 : tile<i32>
                    %6 = assume div_by<8>, %5 : tile<i32>
                    %7 = assume div_by<16>, %0 : tile<ptr<i32, #cuda_tile.ptr_attr<multicast>>>
                    %8 = make_tensor_view %7, shape = [%6], strides = [1] : tile<i32> -> tensor_view<?xi32, \
                        strides=[1], #cuda_tile.ptr_attr<multicast>>
                    %9 = constant <i32: 0> : tile<8xi32>
                    %10 = make_partition_view %8 : partition_view<tile=(8), tensor_view<?xi32, strides=[1], \
                        #cuda_tile.ptr_attr<multicast>>>
                    %11 = constant <i64: 0> : tile<i64>
                    %12 = trunci %11 : tile<i64> -> tile<i32>
                    %13 = constant <i32: 8> : tile<i32>
                    %14 = divi %12, %13 unsigned : tile<i32>
                    %15 = multimem_store_view_tko %10, %9, %14, %3 {memory_ordering_semantics = 1, \
                        memory_scope = 2, inbounds = [true]} : (partition_view<tile=(8), tensor_view<?xi32, \
                        strides=[1], #cuda_tile.ptr_attr<multicast>>>, tile<8xi32>, tile<i32>, token) -> (token)
                    return
                  }
                }
            "},
        );

        // A 12-element shard preserves alignment but would require element stores to mask its padding.
        let padded = multicast_output::<4, 12>();
        let kernel = padded.definition().verify().unwrap();
        let error = lower_with_peers(&kernel, Some(&padded), target, &options, &schedule).unwrap_err();
        assert!(matches!(error.into_cause(), Error::Unsupported { reason, .. }
            if reason == "multicast access requires complete aligned power-of-two tiles and partition views"));

        // A two-element tile would fit a partition but misalign the second rank's base.
        let unaligned = multicast_output::<4, 2>();
        let kernel = unaligned.definition().verify().unwrap();
        let error = lower_with_peers(&kernel, Some(&unaligned), target, &options, &schedule).unwrap_err();
        assert!(matches!(error, Error::Unsupported { reason, .. }
            if reason == "each multicast output shard must occupy a multiple of 16 bytes"));
    }

    #[test]
    fn test_lower_with_peers_masked_output() {
        // Only the destination of this tiled product is remote. Its partial edge tiles use masked pointer stores, which
        // must retain the classification through the address calculation.
        let definition = PeerKernel::new(partial_matmul(), vec![PeerBinding::Output { parameter: 2 }]).unwrap();
        let kernel = definition.definition().verify().unwrap();
        let target = Target::new(10, 0).unwrap();
        let lowered =
            lower_with_peers(&kernel, Some(&definition), target, &Options::default(), &KernelSchedule::new()).unwrap();
        assert_eq!(&lowered.bytecode()[8..12], &[13, 5, 0, 0]);
        assert_eq!(lowered.grid(), [4, 1, 1]);
        let signatures = lowered
            .text()
            .lines()
            .filter_map(|line| line.split_once(" : "))
            .filter_map(|(_, signature)| signature.contains("ptr_attr<unicast>").then_some(signature))
            .collect::<Vec<_>>();
        assert_eq!(
            signatures,
            [
                "tile<ptr<f32, #cuda_tile.ptr_attr<unicast>>>",
                "tile<ptr<f32, #cuda_tile.ptr_attr<unicast>>> -> tile<1x1xptr<f32, #cuda_tile.ptr_attr<unicast>>>",
                "tile<1x1xptr<f32, #cuda_tile.ptr_attr<unicast>>> -> \
                 tile<32x32xptr<f32, #cuda_tile.ptr_attr<unicast>>>",
                "tile<32x32xptr<f32, #cuda_tile.ptr_attr<unicast>>>, tile<32x32xi64> -> \
                 tile<32x32xptr<f32, #cuda_tile.ptr_attr<unicast>>>",
                "tile<32x32xptr<f32, #cuda_tile.ptr_attr<unicast>>>, tile<32x32xf32>, tile<32x32xi1> -> token",
            ],
        );
    }

    #[test]
    fn test_lower_whole_array_map() {
        let operation = ArrayOperation::Not(NotOperation::new());
        let vector = ArrayType::new_static(DataType::I64, [4096]);
        let small = fragment_definition(&operation, std::slice::from_ref(&vector), &vector);
        assert_eq!(lowered(&small).grid(), [1, 1, 1]);

        // One block spans 1024 columns. Both rows need a third block for their final column.
        let matrix = ArrayType::new_static(DataType::I64, [2, 2049]);
        let large = fragment_definition(&operation, std::slice::from_ref(&matrix), &matrix);
        let module = lowered(&large);
        let parameter = Parameter::from_type(&matrix).unwrap();
        assert_eq!(module.grid(), [6, 1, 1]);
        assert_eq!(module.parameters(), &[parameter.clone(), parameter]);

        let shift = ArrayOperation::Shift(ShiftOperation::new(ShiftKind::Left));
        let shifted = fragment_definition(&shift, &[matrix.clone(), matrix.clone()], &matrix);
        assert_eq!(lowered(&shifted).grid(), [6, 1, 1]);

        let leading_zeros = ArrayOperation::CountLeadingZeros(CountLeadingZerosOperation::new());
        let counted = fragment_definition(&leading_zeros, std::slice::from_ref(&matrix), &matrix);
        assert_eq!(lowered(&counted).grid(), [6, 1, 1]);

        // Padding both axes exceeds the physical limit even though the logical size fits. Subdivision must not bypass
        // the original read's admission check.
        let oversized = ArrayType::new_static(DataType::I64, [513, 1025]);
        let invalid = fragment_definition(&operation, std::slice::from_ref(&oversized), &oversized);
        assert_eq!(
            rejection(&invalid),
            (REFERENCE_READ_OPERATION_NAME, "tile exceeds rank 4 or 1048576 physical elements".to_owned()),
        );

        // Transposing this square tile preserves the shape but reads elements from different rows.
        let square = ArrayType::new_static(DataType::I64, [128, 128]);
        let transpose = ArrayOperation::Transpose(TransposeOperation::new(vec![1, 0]));
        let transposed = fragment_definition(&transpose, std::slice::from_ref(&square), &square);
        assert_eq!(lowered(&transposed).grid(), [1, 1, 1]);
    }

    #[test]
    fn test_lower_whole_array_copy() {
        let vector = ArrayType::new_static(DataType::I64, [4097]);
        let copy = |grid, input| {
            let output = whole(&vector, KernelParameterAccess::WriteOnly);
            let call = KernelCallOperation::from_windows(grid, vec![input, output], vec![]).unwrap();
            KernelDefinition::trace(call, |(references, _)| references[1].write(&references[0].read()?)).unwrap()
        };
        let input = whole(&vector, KernelParameterAccess::ReadOnly);
        assert_eq!(lowered(&copy(Grid::empty(), input.clone())).grid(), [5, 1, 1]);

        // Every explicit grid fixes the partition, even when it has just one point.
        let grid = Grid::new(vec![GridAxis::parallel(1usize)]).unwrap();
        assert_eq!(lowered(&copy(grid, input)).grid(), [1, 1, 1]);

        // Equal window shapes alone do not suffice. The input skips the first element of a larger array.
        let source = ArrayType::new_static(DataType::I64, [4098]);
        let window = ParameterWindow::ElementStarts {
            block_shape: vec![4097],
            boundary: BoundaryPolicy::InBounds,
            starts: vec![MappingExpression::Constant(1)],
        };
        let shifted = copy(Grid::empty(), (source, KernelParameterAccess::ReadOnly, window));
        assert_eq!(lowered(&shifted).grid(), [1, 1, 1]);
    }

    #[test]
    fn test_lower_whole_array_map_preserves_write_order() {
        let vector = ArrayType::new_static(DataType::I64, [4097]);
        let parameter = whole(&vector, KernelParameterAccess::ReadWrite);
        let call =
            KernelCallOperation::from_windows(Grid::empty(), vec![parameter.clone(), parameter], vec![]).unwrap();

        // The second read must observe the first store, including when the two buffers partially overlap.
        let definition = KernelDefinition::trace(call, |(references, _)| {
            references[1].write(&references[0].read()?)?;
            references[0].write(&references[1].read()?)
        })
        .unwrap();
        assert_eq!(lowered(&definition).grid(), [1, 1, 1]);
    }

    #[test]
    fn test_lower_memory_ordering() {
        // The second load waits for the first store, and the second store waits for the join of both.
        assert_eq!(
            lowered(&scalar_copy(vec![], true)).text(),
            indoc! {"
                cuda_tile.module @ryft {
                  entry @ryft_cutile_kernel(%0: tile<ptr<f32>>, %1: tile<i32>, %2: tile<i32>, %3: tile<ptr<f32>>, \
                      %4: tile<i32>, %5: tile<i32>) {
                    %6 = make_token : token
                    %7 = assume bounded<0, ?>, %1 : tile<i32>
                    %8 = assume div_by<16>, %0 : tile<ptr<f32>>
                    %9 = make_tensor_view %8, shape = [%7], strides = [1] : tile<i32> -> tensor_view<?xf32, strides=[1]>
                    %10 = assume bounded<0, ?>, %4 : tile<i32>
                    %11 = assume div_by<16>, %3 : tile<ptr<f32>>
                    %12 = make_tensor_view %11, shape = [%10], strides = [1] : \
                        tile<i32> -> tensor_view<?xf32, strides=[1]>
                    %13 = constant <i32: 0> : tile<i32>
                    %14 = make_partition_view %9 : partition_view<tile=(1), tensor_view<?xf32, strides=[1]>>
                    %15, %16 = load_view_tko weak %14[%13] token = %6 : \
                        partition_view<tile=(1), tensor_view<?xf32, strides=[1]>>, tile<i32> -> tile<1xf32>, token
                    %17 = join_tokens %6, %16 : token
                    %18 = reshape %15 : tile<1xf32> -> tile<f32>
                    %19 = constant <i32: 0> : tile<i32>
                    %20 = reshape %18 : tile<f32> -> tile<1xf32>
                    %21 = make_partition_view %12 : partition_view<tile=(1), tensor_view<?xf32, strides=[1]>>
                    %22 = store_view_tko weak %20, %21[%19] token = %17 \
                        optimization_hints = #cuda_tile.optimization_hints<default = {allow_tma = false}> : \
                        tile<1xf32>, partition_view<tile=(1), tensor_view<?xf32, strides=[1]>>, tile<i32> -> token
                    %23 = constant <i32: 0> : tile<i32>
                    %24 = make_partition_view %12 : partition_view<tile=(1), tensor_view<?xf32, strides=[1]>>
                    %25, %26 = load_view_tko weak %24[%23] token = %22 : \
                        partition_view<tile=(1), tensor_view<?xf32, strides=[1]>>, tile<i32> -> tile<1xf32>, token
                    %27 = join_tokens %22, %26 : token
                    %28 = reshape %25 : tile<1xf32> -> tile<f32>
                    %29 = constant <i32: 0> : tile<i32>
                    %30 = reshape %28 : tile<f32> -> tile<1xf32>
                    %31 = make_partition_view %9 : partition_view<tile=(1), tensor_view<?xf32, strides=[1]>>
                    %32 = store_view_tko weak %30, %31[%29] token = %27 : \
                        tile<1xf32>, partition_view<tile=(1), tensor_view<?xf32, strides=[1]>>, tile<i32> -> token
                    return
                  }
                }
            "},
        );
    }

    #[test]
    fn test_lower_parallel_grid() {
        // The parallel coordinates come from the block index, last axis first, and a sequential axis with one iteration
        // has coordinate zero. Each block copies one element. The first parallel axis selects its row and the last
        // selects its column.
        let axes = vec![GridAxis::parallel(2usize), GridAxis::sequential(1usize), GridAxis::parallel(3usize)];
        let r#type = ArrayType::new_static(DataType::F32, [2, 3]);
        let window = ParameterWindow::BlockIndices {
            block_shape: vec![1, 1],
            boundary: BoundaryPolicy::InBounds,
            indices: vec![MappingExpression::GridCoordinate(0), MappingExpression::GridCoordinate(2)],
        };
        let parameters = vec![
            (r#type.clone(), KernelParameterAccess::ReadOnly, window.clone()),
            (r#type, KernelParameterAccess::WriteOnly, window),
        ];

        let operation = KernelCallOperation::from_windows(Grid::new(axes).unwrap(), parameters, vec![]).unwrap();
        let definition: KernelDefinition =
            KernelDefinition::trace(operation, |(references, _)| references[1].write(&references[0].read()?)).unwrap();

        let input = Array::matrix(2, 3, vec![1f32, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
        assert_eq!(definition.interpret(vec![input.clone()], 6), Ok(vec![input]));
        assert_eq!(
            lowered(&definition).text(),
            indoc! {"
                cuda_tile.module @ryft {
                  entry @ryft_cutile_kernel(%0: tile<ptr<f32>>, %1: tile<i32>, %2: tile<i32>, %3: tile<i32>, %4: \
                      tile<i32>, %5: tile<ptr<f32>>, %6: tile<i32>, %7: tile<i32>, %8: tile<i32>, %9: tile<i32>) {
                    %10 = make_token : token
                    %11 = assume div_by<2>, %1 : tile<i32>
                    %12 = assume div_by<2>, %6 : tile<i32>
                    %13 = assume bounded<0, ?>, %11 : tile<i32>
                    %14 = assume div_by<2>, %13 : tile<i32>
                    %15 = assume bounded<0, ?>, %2 : tile<i32>
                    %16 = assume div_by<16>, %0 : tile<ptr<f32>>
                    %17 = make_tensor_view %16, shape = [%14, %15], strides = [3, 1] : tile<i32> -> \
                        tensor_view<?x?xf32, strides=[3,1]>
                    %18 = assume bounded<0, ?>, %12 : tile<i32>
                    %19 = assume div_by<2>, %18 : tile<i32>
                    %20 = assume bounded<0, ?>, %7 : tile<i32>
                    %21 = assume div_by<16>, %5 : tile<ptr<f32>>
                    %22 = make_tensor_view %21, shape = [%19, %20], strides = [3, 1] : tile<i32> -> \
                        tensor_view<?x?xf32, strides=[3,1]>
                    %23, %24, %25 = get_tile_block_id : tile<i32>
                    %26 = exti %23 signed : tile<i32> -> tile<i64>
                    %27 = constant <i64: 3> : tile<i64>
                    %28 = remi %26, %27 signed : tile<i64>
                    %29 = constant <i64: 0> : tile<i64>
                    %30 = cmpi less_than %28, %29, signed : tile<i64> -> tile<i1>
                    %31 = constant <i1: 0> : tile<i1>
                    %32 = xori %30, %31 : tile<i1>
                    %33 = cmpi not_equal %28, %29, signed : tile<i64> -> tile<i1>
                    %34 = andi %32, %33 : tile<i1>
                    %35 = addi %28, %27 : tile<i64>
                    %36 = select %34, %35, %28 : tile<i1>, tile<i64>
                    %37, %38, %39 = get_tile_block_id : tile<i32>
                    %40 = exti %37 signed : tile<i32> -> tile<i64>
                    %41 = constant <i64: 3> : tile<i64>
                    %42 = divi %40, %41 signed rounding negative_inf : tile<i64>
                    %43 = constant <i64: 2> : tile<i64>
                    %44 = remi %42, %43 signed : tile<i64>
                    %45 = constant <i64: 0> : tile<i64>
                    %46 = cmpi less_than %44, %45, signed : tile<i64> -> tile<i1>
                    %47 = constant <i1: 0> : tile<i1>
                    %48 = xori %46, %47 : tile<i1>
                    %49 = cmpi not_equal %44, %45, signed : tile<i64> -> tile<i1>
                    %50 = andi %48, %49 : tile<i1>
                    %51 = addi %44, %43 : tile<i64>
                    %52 = select %50, %51, %44 : tile<i1>, tile<i64>
                    %53 = constant <i64: 1> : tile<i64>
                    %54 = muli %52, %53 : tile<i64>
                    %55 = constant <i64: 1> : tile<i64>
                    %56 = muli %36, %55 : tile<i64>
                    %57 = constant <i64: 1> : tile<i64>
                    %58 = muli %52, %57 : tile<i64>
                    %59 = constant <i64: 1> : tile<i64>
                    %60 = muli %36, %59 : tile<i64>
                    %61 = make_partition_view %17 : partition_view<tile=(1x1), tensor_view<?x?xf32, strides=[3,1]>>
                    %62 = trunci %54 : tile<i64> -> tile<i32>
                    %63 = trunci %56 : tile<i64> -> tile<i32>
                    %64, %65 = load_view_tko weak %61[%62, %63] token = %10 : partition_view<tile=(1x1), \
                        tensor_view<?x?xf32, strides=[3,1]>>, tile<i32> -> tile<1x1xf32>, token
                    %66 = join_tokens %10, %65 : token
                    %67 = make_partition_view %22 : partition_view<tile=(1x1), tensor_view<?x?xf32, strides=[3,1]>>
                    %68 = trunci %58 : tile<i64> -> tile<i32>
                    %69 = trunci %60 : tile<i64> -> tile<i32>
                    %70 = store_view_tko weak %64, %67[%68, %69] token = %66 : tile<1x1xf32>, \
                        partition_view<tile=(1x1), tensor_view<?x?xf32, strides=[3,1]>>, tile<i32> -> token
                    return
                  }
                }
            "},
        );
    }

    #[test]
    fn test_lower_options_and_target_capabilities() {
        let empty_definition = empty_grid_kernel(vec![]);
        let empty = empty_definition.verify().unwrap();
        let options = Options::default()
            .with_worker_warps(Some(8))
            .unwrap()
            .with_occupancy(Some(2))
            .unwrap()
            .with_cluster_size(Some(2))
            .unwrap();
        let hinted = lower(&empty, default_target(), &options, &KernelSchedule::default()).unwrap();
        assert_eq!(
            hinted.text(),
            indoc! {"
                cuda_tile.module @ryft {
                  entry @ryft_cutile_kernel() optimization_hints = #cuda_tile.optimization_hints<\
                      default = {num_cta_in_cga = 2, num_worker_warps_per_cta = 8, occupancy = 2}> {
                    return
                  }
                }
            "},
        );

        assert!(matches!(
            lower(&empty, Target::new(8, 0).unwrap(), &options, &KernelSchedule::default()),
            Err(Error::Unsupported { operation: KERNEL_CALL_OPERATION_NAME, reason })
                if reason == "cooperative CTAs require compute capability 9.0 or newer",
        ));

        // `FP8` element types require `sm_90+`, so `validate_module` inside `lower` admits `sm_90` and rejects `sm_80`.
        let fp8 = ArrayType::scalar(DataType::F8E4M3FN);
        let fp8_to_f32 = ArrayOperation::ConvertElementType(ConvertElementTypeOperation::new(DataType::F32, false));
        assert_eq!(
            array_body_on(fp8_to_f32.clone(), std::slice::from_ref(&fp8), Target::new(9, 0).unwrap()).unwrap(),
            "%1 = ftof %0 : tile<f8e4m3fn> -> tile<f32>\n",
        );
        assert!(matches!(
            array_body_on(fp8_to_f32, &[fp8], Target::new(8, 0).unwrap()),
            Err(Error::Unsupported { operation: "kernel_call", reason }) if reason.contains("sm_90"),
        ));
    }

    #[test]
    fn test_lower_empty_grid() {
        // A grid without blocks still launches one block, which a negative block index never selects, and an empty
        // sequential axis emits no `for 0..0` loop inside that guard.
        let expected = indoc! {"
            cuda_tile.module @ryft {
              entry @ryft_cutile_kernel(%0: tile<ptr<f32>>, %1: tile<i32>, %2: tile<i32>, %3: tile<ptr<f32>>, \
                  %4: tile<i32>, %5: tile<i32>) {
                %6 = make_token : token
                %7 = assume bounded<0, ?>, %1 : tile<i32>
                %8 = assume div_by<16>, %0 : tile<ptr<f32>>
                %9 = make_tensor_view %8, shape = [%7], strides = [1] : tile<i32> -> tensor_view<?xf32, strides=[1]>
                %10 = assume bounded<0, ?>, %4 : tile<i32>
                %11 = assume div_by<16>, %3 : tile<ptr<f32>>
                %12 = make_tensor_view %11, shape = [%10], strides = [1] : \
                    tile<i32> -> tensor_view<?xf32, strides=[1]>
                %13, %14, %15 = get_tile_block_id : tile<i32>
                %16 = constant <i32: 0> : tile<i32>
                %17 = cmpi less_than %13, %16, signed : tile<i32> -> tile<i1>
                if %17 {
                  %18 = constant <i32: 0> : tile<i32>
                  %19 = make_partition_view %9 : partition_view<tile=(1), tensor_view<?xf32, strides=[1]>>
                  %20, %21 = load_view_tko weak %19[%18] token = %6 : \
                      partition_view<tile=(1), tensor_view<?xf32, strides=[1]>>, tile<i32> -> tile<1xf32>, token
                  %22 = join_tokens %6, %21 : token
                  %23 = reshape %20 : tile<1xf32> -> tile<f32>
                  %24 = constant <i32: 0> : tile<i32>
                  %25 = reshape %23 : tile<f32> -> tile<1xf32>
                  %26 = make_partition_view %12 : partition_view<tile=(1), tensor_view<?xf32, strides=[1]>>
                  %27 = store_view_tko weak %25, %26[%24] token = %22 \
                      optimization_hints = #cuda_tile.optimization_hints<default = {allow_tma = false}> : \
                      tile<1xf32>, partition_view<tile=(1), tensor_view<?xf32, strides=[1]>>, tile<i32> -> token
                  %28 = constant <i32: 0> : tile<i32>
                  %29 = make_partition_view %12 : partition_view<tile=(1), tensor_view<?xf32, strides=[1]>>
                  %30, %31 = load_view_tko weak %29[%28] token = %27 : \
                      partition_view<tile=(1), tensor_view<?xf32, strides=[1]>>, tile<i32> -> tile<1xf32>, token
                  %32 = join_tokens %27, %31 : token
                  %33 = reshape %30 : tile<1xf32> -> tile<f32>
                  %34 = constant <i32: 0> : tile<i32>
                  %35 = reshape %33 : tile<f32> -> tile<1xf32>
                  %36 = make_partition_view %9 : partition_view<tile=(1), tensor_view<?xf32, strides=[1]>>
                  %37 = store_view_tko weak %35, %36[%34] token = %32 : \
                      tile<1xf32>, partition_view<tile=(1), tensor_view<?xf32, strides=[1]>>, tile<i32> -> token
                }
                return
              }
            }
        "};
        assert_eq!(lowered(&scalar_copy(vec![GridAxis::parallel(0usize)], true)).text(), expected);
        assert_eq!(lowered(&scalar_copy(vec![GridAxis::sequential(0usize)], true)).text(), expected);
    }

    #[test]
    fn test_lower_sequential_grid() {
        // Each iteration of the sequential axis copies one element of the array.
        let grid = Grid::new(vec![GridAxis::sequential(2usize)]).unwrap();
        let r#type = ArrayType::new_static(DataType::I32, [2]);
        let window = ParameterWindow::BlockIndices {
            block_shape: vec![1],
            boundary: BoundaryPolicy::InBounds,
            indices: vec![MappingExpression::GridCoordinate(0)],
        };

        let call = KernelCallOperation::from_windows(
            grid,
            vec![
                (r#type.clone(), KernelParameterAccess::ReadOnly, window.clone()),
                (r#type, KernelParameterAccess::WriteOnly, window),
            ],
            vec![],
        )
        .unwrap();
        let definition: KernelDefinition =
            KernelDefinition::trace(call, |(references, _)| references[1].write(&references[0].read()?)).unwrap();

        let input = Array::vector(vec![3i32, 7]).unwrap();
        assert_eq!(definition.interpret(vec![input.clone()], 2), Ok(vec![input]));
        assert_eq!(
            lowered(&definition).text(),
            indoc! {"
                cuda_tile.module @ryft {
                  entry @ryft_cutile_kernel(%0: tile<ptr<i32>>, %1: tile<i32>, %2: tile<i32>, %3: tile<ptr<i32>>, %4: \
                      tile<i32>, %5: tile<i32>) {
                    %6 = make_token : token
                    %7 = assume div_by<2>, %1 : tile<i32>
                    %8 = assume div_by<2>, %4 : tile<i32>
                    %9 = assume bounded<0, ?>, %7 : tile<i32>
                    %10 = assume div_by<2>, %9 : tile<i32>
                    %11 = assume div_by<16>, %0 : tile<ptr<i32>>
                    %12 = make_tensor_view %11, shape = [%10], strides = [1] : tile<i32> -> tensor_view<?xi32, \
                        strides=[1]>
                    %13 = assume bounded<0, ?>, %8 : tile<i32>
                    %14 = assume div_by<2>, %13 : tile<i32>
                    %15 = assume div_by<16>, %3 : tile<ptr<i32>>
                    %16 = make_tensor_view %15, shape = [%14], strides = [1] : tile<i32> -> tensor_view<?xi32, \
                        strides=[1]>
                    %17 = constant <i32: 2> : tile<i32>
                    %18 = constant <i32: 0> : tile<i32>
                    %19 = constant <i32: 1> : tile<i32>
                    %20 = constant <i64: 1> : tile<i64>
                    %21 = constant <i64: 1> : tile<i64>
                    %22 = make_partition_view %12 : partition_view<tile=(1), tensor_view<?xi32, strides=[1]>>
                    %23 = make_partition_view %16 : partition_view<tile=(1), tensor_view<?xi32, strides=[1]>>
                    %36, %37 = for %24 in (%18 to %17, step %19) : tile<i32> iter_values(%25 = %6, %26 = %6) -> \
                        (token, token) {
                      %27 = exti %24 signed : tile<i32> -> tile<i64>
                      %28 = muli %27, %20 : tile<i64>
                      %29 = muli %27, %21 : tile<i64>
                      %30 = trunci %28 : tile<i64> -> tile<i32>
                      %31, %32 = load_view_tko weak %22[%30] token = %26 : partition_view<tile=(1), tensor_view<?xi32, \
                          strides=[1]>>, tile<i32> -> tile<1xi32>, token
                      %33 = join_tokens %25, %32 : token
                      %34 = trunci %29 : tile<i64> -> tile<i32>
                      %35 = store_view_tko weak %31, %23[%34] token = %33 : tile<1xi32>, partition_view<tile=(1), \
                          tensor_view<?xi32, strides=[1]>>, tile<i32> -> token
                      continue %35, %35 : token, token
                    }
                    return
                  }
                }
            "},
        );
    }

    #[test]
    fn test_lower_sequential_grid_mapping_wider_than_i32() {
        // The last window starts at 2^31. Widen the counter before multiplying so the last mask stays false. A product
        // that wrapped to a negative `i32` would pass the signed comparison with its clipped limit.
        let window = ParameterWindow::ElementStarts {
            block_shape: vec![1],
            boundary: BoundaryPolicy::Masked,
            starts: vec![MappingExpression::GridCoordinate(0) * MappingExpression::Constant(65_536)],
        };
        let call = KernelCallOperation::from_windows(
            Grid::new(vec![GridAxis::sequential(32_769usize)]).unwrap(),
            vec![
                (ArrayType::new_static(DataType::I32, [1]), KernelParameterAccess::ReadOnly, window),
                whole(&ArrayType::new_static(DataType::Boolean, [1]), KernelParameterAccess::WriteOnly),
            ],
            vec![],
        )
        .unwrap();

        let definition = KernelDefinition::trace(call, |(references, _)| {
            references[1].write(&references[0].context().window_mask(&references[0])?)
        })
        .unwrap();

        assert_eq!(
            lowered(&definition).text(),
            indoc! {"
                cuda_tile.module @ryft {
                  entry @ryft_cutile_kernel(%0: tile<ptr<i32>>, %1: tile<i32>, %2: tile<i32>, %3: tile<ptr<i1>>, %4: \
                      tile<i32>, %5: tile<i32>) {
                    %6 = make_token : token
                    %7 = assume bounded<0, ?>, %4 : tile<i32>
                    %8 = assume div_by<16>, %3 : tile<ptr<i1>>
                    %9 = make_tensor_view %8, shape = [%7], strides = [1] : tile<i32> -> tensor_view<?xi1, strides=[1]>
                    %10 = constant <i32: 32769> : tile<i32>
                    %11 = constant <i32: 0> : tile<i32>
                    %12 = constant <i32: 1> : tile<i32>
                    %13 = constant <i64: 65536> : tile<i64>
                    %14 = iota : tile<1xi64>
                    %15 = constant <i64: 1> : tile<i64>
                    %16 = reshape %15 : tile<i64> -> tile<1xi64>
                    %17 = cmpi less_than %14, %16, signed : tile<1xi64> -> tile<1xi1>
                    %18 = constant <i64: 1> : tile<i64>
                    %19 = constant <i64: 1> : tile<i64>
                    %20 = make_partition_view %9 : partition_view<tile=(1), tensor_view<?xi1, strides=[1]>>
                    %21 = constant <i64: 0> : tile<i64>
                    %22 = trunci %21 : tile<i64> -> tile<i32>
                    %35 = for %23 in (%11 to %10, step %12) : tile<i32> iter_values(%24 = %6) -> (token) {
                      %25 = exti %23 signed : tile<i32> -> tile<i64>
                      %26 = muli %25, %13 : tile<i64>
                      %27 = reshape %26 : tile<i64> -> tile<1xi64>
                      %28 = addi %27, %14 : tile<1xi64>
                      %29 = addi %26, %18 : tile<i64>
                      %30 = mini %29, %19 signed : tile<i64>
                      %31 = reshape %30 : tile<i64> -> tile<1xi64>
                      %32 = cmpi less_than %28, %31, signed : tile<1xi64> -> tile<1xi1>
                      %33 = andi %17, %32 : tile<1xi1>
                      %34 = store_view_tko weak %33, %20[%22] token = %24 : tile<1xi1>, partition_view<tile=(1), \
                          tensor_view<?xi1, strides=[1]>>, tile<i32> -> token
                      continue %34 : token
                    }
                    return
                  }
                }
            "},
        );
    }

    #[test]
    fn test_lower_sequential_grid_matmul() {
        // Every block multiplies 2×2 tiles of two 2×4 and 4×2 matrices over the sequential axis. The first iteration
        // clears the output tile in a branch that stores, and every iteration adds one tile product to it. The loop
        // carries both memory tokens, and so does the condition, although only one branch stores.
        let [lhs, rhs, output] = [[0, 2], [2, 1], [0, 1]].map(|axes| ParameterWindow::BlockIndices {
            block_shape: vec![2, 2],
            boundary: BoundaryPolicy::InBounds,
            indices: axes.map(MappingExpression::GridCoordinate).to_vec(),
        });
        let axes = vec![GridAxis::parallel(1usize), GridAxis::parallel(1usize), GridAxis::sequential(2usize)];
        let parameters = vec![
            (ArrayType::new_static(DataType::F32, [2, 4]), KernelParameterAccess::ReadOnly, lhs),
            (ArrayType::new_static(DataType::F32, [4, 2]), KernelParameterAccess::ReadOnly, rhs),
            (ArrayType::new_static(DataType::F32, [2, 2]), KernelParameterAccess::WriteOnly, output),
        ];

        let operation = KernelCallOperation::from_windows(Grid::new(axes).unwrap(), parameters, vec![]).unwrap();
        let definition: KernelDefinition = KernelDefinition::trace(operation, |(references, coordinates)| {
            let context = references[0].context();
            let first = context.compare_dimension(&coordinates[2], ComparisonDirection::Equal, 0)?;
            first.condition(
                |values: Vec<NestedTracer>| {
                    values[0].write(&values[0].context().zeros::<f32>([2, 2])?)?;
                    Ok(Vec::<NestedTracer>::new())
                },
                |_values: Vec<NestedTracer>| Ok(Vec::<NestedTracer>::new()),
                vec![references[2].clone()],
            )?;

            let product = references[0].read()?.dot(&references[1].read()?, &DotDimensionNumbers::matmul())?;
            context.accumulate(&references[2], &product, BoundaryPolicy::InBounds)
        })
        .unwrap();
        let left = Array::matrix(2, 4, vec![1f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]).unwrap();
        let right = Array::matrix(4, 2, vec![1f32, 0.0, 0.0, 1.0, 2.0, 0.0, 0.0, 2.0]).unwrap();
        let product = Array::matrix(2, 2, vec![7f32, 10.0, 19.0, 22.0]).unwrap();
        assert_eq!(definition.interpret(vec![left, right], 2), Ok(vec![product]));
        assert_eq!(
            lowered(&definition).text(),
            indoc! {"
                cuda_tile.module @ryft {
                  entry @ryft_cutile_kernel(%0: tile<ptr<f32>>, %1: tile<i32>, %2: tile<i32>, %3: tile<i32>, %4: \
                      tile<i32>, %5: tile<ptr<f32>>, %6: tile<i32>, %7: tile<i32>, %8: tile<i32>, %9: tile<i32>, %10: \
                      tile<ptr<f32>>, %11: tile<i32>, %12: tile<i32>, %13: tile<i32>, %14: tile<i32>) {
                    %15 = make_token : token
                    %16 = assume div_by<2>, %1 : tile<i32>
                    %17 = assume div_by<4>, %2 : tile<i32>
                    %18 = assume div_by<4>, %6 : tile<i32>
                    %19 = assume div_by<2>, %7 : tile<i32>
                    %20 = assume div_by<2>, %11 : tile<i32>
                    %21 = assume div_by<2>, %12 : tile<i32>
                    %22 = assume bounded<0, ?>, %16 : tile<i32>
                    %23 = assume div_by<2>, %22 : tile<i32>
                    %24 = assume bounded<0, ?>, %17 : tile<i32>
                    %25 = assume div_by<4>, %24 : tile<i32>
                    %26 = assume div_by<16>, %0 : tile<ptr<f32>>
                    %27 = make_tensor_view %26, shape = [%23, %25], strides = [4, 1] : tile<i32> -> \
                        tensor_view<?x?xf32, strides=[4,1]>
                    %28 = assume bounded<0, ?>, %18 : tile<i32>
                    %29 = assume div_by<4>, %28 : tile<i32>
                    %30 = assume bounded<0, ?>, %19 : tile<i32>
                    %31 = assume div_by<2>, %30 : tile<i32>
                    %32 = assume div_by<16>, %5 : tile<ptr<f32>>
                    %33 = make_tensor_view %32, shape = [%29, %31], strides = [2, 1] : tile<i32> -> \
                        tensor_view<?x?xf32, strides=[2,1]>
                    %34 = assume bounded<0, ?>, %20 : tile<i32>
                    %35 = assume div_by<2>, %34 : tile<i32>
                    %36 = assume bounded<0, ?>, %21 : tile<i32>
                    %37 = assume div_by<2>, %36 : tile<i32>
                    %38 = assume div_by<16>, %10 : tile<ptr<f32>>
                    %39 = make_tensor_view %38, shape = [%35, %37], strides = [2, 1] : tile<i32> -> \
                        tensor_view<?x?xf32, strides=[2,1]>
                    %40, %41, %42 = get_tile_block_id : tile<i32>
                    %43 = exti %40 signed : tile<i32> -> tile<i64>
                    %44 = constant <i64: 1> : tile<i64>
                    %45 = remi %43, %44 signed : tile<i64>
                    %46 = constant <i64: 0> : tile<i64>
                    %47 = cmpi less_than %45, %46, signed : tile<i64> -> tile<i1>
                    %48 = constant <i1: 0> : tile<i1>
                    %49 = xori %47, %48 : tile<i1>
                    %50 = cmpi not_equal %45, %46, signed : tile<i64> -> tile<i1>
                    %51 = andi %49, %50 : tile<i1>
                    %52 = addi %45, %44 : tile<i64>
                    %53 = select %51, %52, %45 : tile<i1>, tile<i64>
                    %54, %55, %56 = get_tile_block_id : tile<i32>
                    %57 = exti %54 signed : tile<i32> -> tile<i64>
                    %58 = constant <i64: 1> : tile<i64>
                    %59 = divi %57, %58 signed rounding negative_inf : tile<i64>
                    %60 = constant <i64: 1> : tile<i64>
                    %61 = remi %59, %60 signed : tile<i64>
                    %62 = constant <i64: 0> : tile<i64>
                    %63 = cmpi less_than %61, %62, signed : tile<i64> -> tile<i1>
                    %64 = constant <i1: 0> : tile<i1>
                    %65 = xori %63, %64 : tile<i1>
                    %66 = cmpi not_equal %61, %62, signed : tile<i64> -> tile<i1>
                    %67 = andi %65, %66 : tile<i1>
                    %68 = addi %61, %60 : tile<i64>
                    %69 = select %67, %68, %61 : tile<i1>, tile<i64>
                    %70 = constant <i32: 2> : tile<i32>
                    %71 = constant <i32: 0> : tile<i32>
                    %72 = constant <i32: 1> : tile<i32>
                    %73 = constant <i64: 2> : tile<i64>
                    %74 = muli %69, %73 : tile<i64>
                    %75 = constant <i64: 2> : tile<i64>
                    %76 = constant <i64: 2> : tile<i64>
                    %77 = constant <i64: 2> : tile<i64>
                    %78 = muli %53, %77 : tile<i64>
                    %79 = constant <i64: 2> : tile<i64>
                    %80 = muli %69, %79 : tile<i64>
                    %81 = constant <i64: 2> : tile<i64>
                    %82 = muli %53, %81 : tile<i64>
                    %83 = constant <i64: 0> : tile<i64>
                    %84 = make_partition_view %27 : partition_view<tile=(2x2), tensor_view<?x?xf32, strides=[4,1]>>
                    %85 = trunci %74 : tile<i64> -> tile<i32>
                    %86 = constant <i32: 2> : tile<i32>
                    %87 = divi %85, %86 unsigned : tile<i32>
                    %88 = constant <i32: 2> : tile<i32>
                    %89 = make_partition_view %33 : partition_view<tile=(2x2), tensor_view<?x?xf32, strides=[2,1]>>
                    %90 = constant <i32: 2> : tile<i32>
                    %91 = trunci %78 : tile<i64> -> tile<i32>
                    %92 = constant <i32: 2> : tile<i32>
                    %93 = divi %91, %92 unsigned : tile<i32>
                    %94 = constant <f32: 0.0> : tile<2x2xf32>
                    %95 = iota : tile<2xi64>
                    %96 = reshape %95 : tile<2xi64> -> tile<2x1xi64>
                    %97 = reshape %80 : tile<i64> -> tile<1x1xi64>
                    %98 = broadcast %97 : tile<1x1xi64> -> tile<2x1xi64>
                    %99 = addi %98, %96 : tile<2x1xi64>
                    %100 = iota : tile<2xi64>
                    %101 = reshape %100 : tile<2xi64> -> tile<1x2xi64>
                    %102 = reshape %82 : tile<i64> -> tile<1x1xi64>
                    %103 = broadcast %102 : tile<1x1xi64> -> tile<1x2xi64>
                    %104 = addi %103, %101 : tile<1x2xi64>
                    %105 = constant <i64: 2> : tile<i64>
                    %106 = reshape %105 : tile<i64> -> tile<1x1xi64>
                    %107 = broadcast %106 : tile<1x1xi64> -> tile<2x1xi64>
                    %108 = cmpi less_than %96, %107, signed : tile<2x1xi64> -> tile<2x1xi1>
                    %109 = constant <i64: 2> : tile<i64>
                    %110 = addi %80, %109 : tile<i64>
                    %111 = reshape %110 : tile<i64> -> tile<1x1xi64>
                    %112 = broadcast %111 : tile<1x1xi64> -> tile<2x1xi64>
                    %113 = cmpi less_than %99, %112, signed : tile<2x1xi64> -> tile<2x1xi1>
                    %114 = andi %108, %113 : tile<2x1xi1>
                    %115 = constant <i64: 2> : tile<i64>
                    %116 = reshape %115 : tile<i64> -> tile<1x1xi64>
                    %117 = broadcast %116 : tile<1x1xi64> -> tile<1x2xi64>
                    %118 = cmpi less_than %101, %117, signed : tile<1x2xi64> -> tile<1x2xi1>
                    %119 = constant <i64: 2> : tile<i64>
                    %120 = addi %82, %119 : tile<i64>
                    %121 = reshape %120 : tile<i64> -> tile<1x1xi64>
                    %122 = broadcast %121 : tile<1x1xi64> -> tile<1x2xi64>
                    %123 = cmpi less_than %104, %122, signed : tile<1x2xi64> -> tile<1x2xi1>
                    %124 = andi %118, %123 : tile<1x2xi1>
                    %125 = broadcast %114 : tile<2x1xi1> -> tile<2x2xi1>
                    %126 = broadcast %124 : tile<1x2xi1> -> tile<2x2xi1>
                    %127 = andi %125, %126 : tile<2x2xi1>
                    %128 = broadcast %99 : tile<2x1xi64> -> tile<2x2xi64>
                    %129 = exti %35 signed : tile<i32> -> tile<i64>
                    %130 = reshape %129 : tile<i64> -> tile<1x1xi64>
                    %131 = broadcast %130 : tile<1x1xi64> -> tile<2x2xi64>
                    %132 = cmpi less_than %128, %131, unsigned : tile<2x2xi64> -> tile<2x2xi1>
                    %133 = constant <i64: 2> : tile<i64>
                    %134 = reshape %133 : tile<i64> -> tile<1x1xi64>
                    %135 = broadcast %134 : tile<1x1xi64> -> tile<2x2xi64>
                    %136 = muli %128, %135 : tile<2x2xi64>
                    %137 = broadcast %104 : tile<1x2xi64> -> tile<2x2xi64>
                    %138 = exti %37 signed : tile<i32> -> tile<i64>
                    %139 = reshape %138 : tile<i64> -> tile<1x1xi64>
                    %140 = broadcast %139 : tile<1x1xi64> -> tile<2x2xi64>
                    %141 = cmpi less_than %137, %140, unsigned : tile<2x2xi64> -> tile<2x2xi1>
                    %142 = andi %132, %141 : tile<2x2xi1>
                    %143 = addi %136, %137 : tile<2x2xi64>
                    %144 = reshape %38 : tile<ptr<f32>> -> tile<1x1xptr<f32>>
                    %145 = broadcast %144 : tile<1x1xptr<f32>> -> tile<2x2xptr<f32>>
                    %146 = offset %145, %143 : tile<2x2xptr<f32>>, tile<2x2xi64> -> tile<2x2xptr<f32>>
                    %147 = andi %142, %127 : tile<2x2xi1>
                    %148 = constant <f32: 0.0> : tile<f32>
                    %149 = reshape %148 : tile<f32> -> tile<1x1xf32>
                    %150 = broadcast %149 : tile<1x1xf32> -> tile<2x2xf32>
                    %185, %186 = for %151 in (%71 to %70, step %72) : tile<i32> iter_values(%152 = %15, %153 = %15) -> \
                        (token, token) {
                      %154 = exti %151 signed : tile<i32> -> tile<i64>
                      %155 = muli %154, %75 : tile<i64>
                      %156 = muli %154, %76 : tile<i64>
                      %157 = cmpi equal %154, %83, signed : tile<i64> -> tile<i1>
                      %167, %168 = if %157 -> (token, token) {
                        %158 = constant <f32: 0.0> : tile<2x2xf32>
                        %159 = make_partition_view %39 : partition_view<tile=(2x2), tensor_view<?x?xf32, strides=[2,1]>>
                        %160 = trunci %80 : tile<i64> -> tile<i32>
                        %161 = constant <i32: 2> : tile<i32>
                        %162 = divi %160, %161 unsigned : tile<i32>
                        %163 = trunci %82 : tile<i64> -> tile<i32>
                        %164 = constant <i32: 2> : tile<i32>
                        %165 = divi %163, %164 unsigned : tile<i32>
                        %166 = store_view_tko weak %158, %159[%162, %165] token = %152 \
                            optimization_hints = #cuda_tile.optimization_hints<default = {allow_tma = false}> : \
                            tile<2x2xf32>, partition_view<tile=(2x2), tensor_view<?x?xf32, strides=[2,1]>>, \
                            tile<i32> -> token
                        yield %166, %166 : token, token
                      } else {
                        yield %152, %153 : token, token
                      }
                      %169 = trunci %155 : tile<i64> -> tile<i32>
                      %170 = divi %169, %88 unsigned : tile<i32>
                      %171, %172 = load_view_tko weak %84[%87, %170] token = %168 : partition_view<tile=(2x2), \
                          tensor_view<?x?xf32, strides=[4,1]>>, tile<i32> -> tile<2x2xf32>, token
                      %173 = join_tokens %167, %172 : token
                      %174 = trunci %156 : tile<i64> -> tile<i32>
                      %175 = divi %174, %90 unsigned : tile<i32>
                      %176, %177 = load_view_tko weak %89[%175, %93] token = %168 : partition_view<tile=(2x2), \
                          tensor_view<?x?xf32, strides=[2,1]>>, tile<i32> -> tile<2x2xf32>, token
                      %178 = join_tokens %173, %177 : token
                      %179 = mmaf %171, %176, %94 : tile<2x2xf32>, tile<2x2xf32>, tile<2x2xf32>
                      %180, %181 = load_ptr_tko weak %146, %147, %150 token=%168 : tile<2x2xptr<f32>>, tile<2x2xi1>, \
                          tile<2x2xf32> -> tile<2x2xf32>, token
                      %182 = join_tokens %178, %181 : token
                      %183 = addf %180, %179 : tile<2x2xf32>
                      %184 = store_ptr_tko weak %146, %183, %147 token=%182 : tile<2x2xptr<f32>>, tile<2x2xf32>, \
                          tile<2x2xi1> -> token
                      continue %184, %184 : token, token
                    }
                    return
                  }
                }
            "},
        );
    }

    #[test]
    fn test_lower_scratch_budget() {
        let definition = scalar_copy(vec![], false);
        let kernel = definition.verify().unwrap();

        // Even with no explicit scratch in the body, cuTile cannot guarantee a bound on compiler allocations.
        for limit in [0, 1, usize::MAX] {
            let schedule = KernelSchedule::default().with_maximum_scratch_bytes(limit);
            assert!(matches!(
                lower(&kernel, default_target(), &Options::default(), &schedule),
                Err(Error::Unsupported { operation: "kernel_call", reason })
                    if reason == "cuTile does not expose a validated compiler scratch-memory bound",
            ));
        }
    }

    #[test]
    fn test_lower_checked_mapping() {
        // Runtime checks in block mappings that enumerate cleanly still retain `OrderedAssertion` on the call boundary
        // and are rejected before lowering.
        let coordinate = MappingExpression::GridCoordinate(0);
        let unchecked_mapping = KernelCallOperation::from_windows(
            Grid::new(vec![GridAxis::sequential(2usize)]).unwrap(),
            vec![(
                ArrayType::new_static(DataType::I32, [2]),
                KernelParameterAccess::ReadOnly,
                ParameterWindow::ElementStarts {
                    block_shape: vec![2],
                    boundary: BoundaryPolicy::InBounds,
                    starts: vec![coordinate.clone() * (MappingExpression::Constant(1) - coordinate)],
                },
            )],
            vec![],
        )
        .unwrap();

        let boundary_assertion: KernelDefinition = KernelDefinition::trace(unchecked_mapping, |_| Ok(())).unwrap();
        let verified = boundary_assertion.verify().unwrap();
        assert!(matches!(
            lower(&verified, default_target(), &Options::default(), &KernelSchedule::default()),
            Err(Error::Unsupported { operation: "kernel_call", reason })
                if reason == "runtime checks in grid or block mappings require native failure propagation",
        ));
    }

    #[test]
    fn test_lower_intrinsics() {
        let definition = intrinsic_product();
        let kernel = definition.verify().unwrap();
        let target = Target::new(10, 0).unwrap();
        let schedule = KernelSchedule::new();
        let ordinary = lower(&kernel, target, &Options::new(), &schedule).unwrap();
        let options = Options::new().with_static_shapes(true);
        let specialized = lower(&kernel, target, &options, &schedule).unwrap();
        assert_ne!(ordinary.bytecode(), specialized.bytecode());
        for module in [ordinary, specialized] {
            assert_eq!(
                slice_body(module.text(), 2),
                indoc! {"
                    %3 = mmaf %1, %2, %0 : tile<64x32xbf16>, tile<32x128xbf16>, tile<64x128xf32>
                    %4 = fma %3, %0, %0 : tile<64x128xf32>
                "},
            );
        }
    }

    #[test]
    fn test_lower_signature_budget() {
        let definition = scalar_copy(vec![], false);
        let kernel = definition.verify().unwrap();
        let options = Options::default().with_maximum_instructions(1).unwrap();
        assert!(matches!(
            lower(&kernel, default_target(), &options, &KernelSchedule::default()),
            Err(Error::Invalid { message }) if message == "source construction exceeds the instruction budget",
        ));

        // The two scalar parameters leave exactly two instructions for the read and write.
        let exact = Options::default().with_maximum_instructions(4).unwrap();
        lower(&kernel, default_target(), &exact, &KernelSchedule::default()).unwrap();
        let limited = Options::default().with_maximum_instructions(3).unwrap();
        assert!(matches!(
            lower(&kernel, default_target(), &limited, &KernelSchedule::default()).map_err(Error::into_cause),
            Err(Error::Invalid { message }) if message == "source construction exceeds the instruction budget",
        ));
    }

    #[test]
    fn test_lower_batched_folded_transforms() {
        let definition = scalar_copy(vec![], false).batched(2, &[Some(0), Some(0)], 2).unwrap();
        let lowered = lowered(&definition);
        assert_eq!(lowered.grid(), [2, 1, 1]);
        assert_eq!(
            lowered.parameters(),
            vec![Parameter::from_type(&ArrayType::new_static(DataType::F32, [2])).unwrap(); 2],
        );
        assert_eq!(definition.body().instructions().len(), 2);
    }

    #[test]
    fn test_lower_grid_regions() {
        let empty = indoc! {"
            cuda_tile.module @ryft {
              entry @ryft_cutile_kernel() {
                return
              }
            }
        "};

        for axes in [
            vec![],
            vec![GridAxis::sequential(1usize); 100],
            vec![GridAxis::parallel(2usize), GridAxis::sequential(2usize)],
            vec![GridAxis::parallel(0usize)],
            vec![GridAxis::sequential(0usize)],
        ] {
            assert_eq!(lowered(&empty_grid_kernel(axes)).text(), empty);
        }

        assert_eq!(
            rejection(&empty_grid_kernel(vec![GridAxis::sequential(2usize); 17])),
            ("kernel_call", "generated control flow exceeds sixteen nested regions".to_owned()),
        );
        assert_eq!(
            rejection(&empty_grid_kernel(vec![GridAxis::sequential(i32::MAX as usize + 1)])),
            ("kernel_call", "sequential grid extent exceeds signed 32-bit indexing".to_owned()),
        );
    }

    #[test]
    fn test_lower_repeated_slices() {
        let slice = ArrayReferenceTransform::Slice { axes: vec![ArraySliceAxis::new(0, 4, 1)] };
        let definition = tile_load_definition(BoundaryPolicy::Masked, 3, vec![slice; 205]);

        // Every slice clips its limit once, so the module grows linearly with the number of slices. The tile crosses
        // the end of the array, because a partition view would not use the limits.
        let text = lowered(&definition).text().to_owned();
        assert_eq!(text.lines().filter(|line| line.contains(" = mini ")).count(), 205);
    }

    #[test]
    fn test_lower_dimension_64_bit_literals_and_extrema() {
        let vector_type = ArrayType::new_static(DataType::I32, [3]);
        let call = KernelCallOperation::from_windows(
            Grid::new(vec![GridAxis::sequential(1usize)]).unwrap(),
            vec![
                (vector_type.clone(), KernelParameterAccess::ReadOnly, ParameterWindow::WholeArray),
                (ArrayType::scalar(DataType::I64), KernelParameterAccess::WriteOnly, ParameterWindow::WholeArray),
            ],
            vec![],
        )
        .unwrap();

        let mut builder = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
        let inputs = call.body_input_types().into_iter().map(|r#type| builder.add_input(r#type)).collect::<Vec<_>>();
        let array = builder.add_instruction(ReferenceReadOperation::new(), vec![], vec![inputs[0]], None).unwrap()[0];
        let size = builder
            .add_instruction(
                ArrayIrOperation::DimensionSize(DimensionSizeOperation::new(&vector_type, 0).unwrap()),
                vec![],
                vec![array],
                None,
            )
            .unwrap()[0];

        let large_left =
            builder.add_constant(ArrayIrValue::Dimension(DimensionValue::constant(2_000_000_000).unwrap()));
        let large_right =
            builder.add_constant(ArrayIrValue::Dimension(DimensionValue::constant(2_000_000_005).unwrap()));
        let left_type = DimensionType::from(Dimension::Static(2_000_000_000));
        let right_type = DimensionType::from(Dimension::Static(2_000_000_005));

        let minimum = builder
            .add_instruction(
                DimensionOperation::Min(DimensionMinOperation::new(&left_type, &right_type).unwrap()),
                vec![],
                vec![large_left, large_right],
                None,
            )
            .unwrap()[0];
        let clamped_zero = builder
            .add_instruction(
                DimensionOperation::SaturatingSub(SaturatingSubOperation::new()),
                vec![],
                vec![inputs[2], size],
                None,
            )
            .unwrap()[0];

        let zero_type = DimensionType::from(Dimension::Static(0));
        let maximum = builder
            .add_instruction(
                DimensionOperation::Max(DimensionMaxOperation::new(&zero_type, &left_type).unwrap()),
                vec![],
                vec![clamped_zero, large_left],
                None,
            )
            .unwrap()[0];

        let sum_large = builder
            .add_instruction(
                DimensionOperation::Add(DimensionAddOperation::new(&left_type, &left_type).unwrap()),
                vec![],
                vec![minimum, maximum],
                None,
            )
            .unwrap()[0];

        let sum_type = DimensionType::from(Dimension::Static(4_000_000_000));
        let size_type = DimensionType::from(Dimension::Static(3));
        let total = builder
            .add_instruction(
                DimensionOperation::Add(DimensionAddOperation::new(&sum_type, &size_type).unwrap()),
                vec![],
                vec![sum_large, size],
                None,
            )
            .unwrap()[0];

        let scalar = builder
            .add_instruction(ArrayIrOperation::DimensionToScalar(DimensionToScalarOperation), vec![], vec![total], None)
            .unwrap()[0];
        builder
            .add_instruction(ReferenceWriteOperation::new(), vec![], vec![inputs[1], scalar], None)
            .unwrap();

        let definition =
            KernelDefinition::new(call, builder.build(vec![], vec![Placeholder; 3], vec![]).unwrap()).unwrap();
        assert_eq!(
            slice_body(lowered(&definition).text(), 0),
            indoc! {"
                %0 = constant <i64: 2000000000> : tile<i64>
                %1 = constant <i64: 2000000005> : tile<i64>
                %2 = mini %0, %1 signed : tile<i64>
                %3 = constant <i64: 0> : tile<i64>
                %4 = constant <i64: 3> : tile<i64>
                %5 = subi %3, %4 : tile<i64>
                %6 = constant <i64: 0> : tile<i64>
                %7 = maxi %5, %6 signed : tile<i64>
                %8 = constant <i64: 2000000000> : tile<i64>
                %9 = maxi %7, %8 signed : tile<i64>
                %10 = addi %2, %9 : tile<i64>
                %11 = constant <i64: 3> : tile<i64>
                %12 = addi %10, %11 : tile<i64>
            "},
        );
    }

    #[test]
    fn test_lower_dimension_size_refined() {
        // An array input whose static shape refines a declared dynamic `DimensionSizeOperation` lowers using the
        // refined static extent of the instruction's input type rather than `operation.input_dimension()`.
        let dynamic_type = ArrayType::new(
            DataType::I32,
            Shape::new(vec![Dimension::Dynamic(DimensionVariable::new("n", DimensionBounds::unbounded()))]),
        );
        let static_type = ArrayType::new_static(DataType::I32, [5]);
        let call = KernelCallOperation::new(
            Grid::new(vec![]).unwrap(),
            vec![
                KernelParameter::whole_array(static_type, KernelParameterAccess::ReadOnly).unwrap(),
                KernelParameter::whole_array(ArrayType::scalar(DataType::I64), KernelParameterAccess::WriteOnly)
                    .unwrap(),
            ],
        )
        .unwrap();

        let mut builder = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
        let inputs = call.body_input_types().into_iter().map(|r#type| builder.add_input(r#type)).collect::<Vec<_>>();
        let array = builder.add_instruction(ReferenceReadOperation::new(), vec![], vec![inputs[0]], None).unwrap()[0];
        let size = builder
            .add_instruction(
                ArrayIrOperation::DimensionSize(DimensionSizeOperation::new(&dynamic_type, 0).unwrap()),
                vec![],
                vec![array],
                None,
            )
            .unwrap()[0];

        let scalar = builder
            .add_instruction(ArrayIrOperation::DimensionToScalar(DimensionToScalarOperation), vec![], vec![size], None)
            .unwrap()[0];
        builder
            .add_instruction(ReferenceWriteOperation::new(), vec![], vec![inputs[1], scalar], None)
            .unwrap();

        let definition =
            KernelDefinition::new(call, builder.build(vec![], vec![Placeholder; 2], vec![]).unwrap()).unwrap();
        assert_eq!(slice_body(lowered(&definition).text(), 0), "%0 = constant <i64: 5> : tile<i64>\n");
    }

    #[test]
    fn test_lower_dimension_decoding() {
        let define = |data_type, bounds| {
            let call = KernelCallOperation::new(
                Grid::new(vec![]).unwrap(),
                vec![
                    KernelParameter::whole_array(ArrayType::scalar(data_type), KernelParameterAccess::ReadOnly)
                        .unwrap(),
                    KernelParameter::whole_array(ArrayType::scalar(DataType::I64), KernelParameterAccess::WriteOnly)
                        .unwrap(),
                ],
            )
            .unwrap();
            KernelDefinition::trace(call, |(references, _)| {
                let context = references[0].context();
                let input = references[0].read()?;
                let decode = DimensionFromScalarOperation::new(DimensionType::new("extent", bounds));
                let dimension =
                    context.bind(ArrayIrOperation::DimensionFromScalar(decode), vec![], &[input])?.remove(0);
                let encode = ArrayIrOperation::DimensionToScalar(DimensionToScalarOperation);
                let value = context.bind(encode, vec![], &[dimension])?.remove(0);
                references[1].write(&value)
            })
            .unwrap()
        };

        let unbounded = DimensionBounds::unbounded();
        let u32_definition = define(DataType::U32, unbounded);
        assert_eq!(slice_body(lowered(&u32_definition).text(), 0), "%1 = exti %0 unsigned : tile<i32> -> tile<i64>\n");

        let disjoint = DimensionBounds::at_least(i32::MAX as usize + 1);
        for (data_type, bounds) in [(DataType::I32, unbounded), (DataType::U64, unbounded)] {
            assert_eq!(rejection(&define(data_type, bounds)), ("dimension_from_scalar", UNCHECKED_INDEX.to_owned()));
        }
        assert_eq!(
            rejection(&define(DataType::I32, disjoint)),
            ("dimension_from_scalar", "input cannot represent any extent in the declared range".to_owned()),
        );

        // Bounds `[2, 9)` limit the index to `2..=8`. The upper limit comes first and compares unsigned inputs without
        // a sign, because the largest `u64` values are negative as `i64`.
        let options = Options::default().with_clamped_indices(true);
        let bounds = DimensionBounds::new(2, Some(9)).unwrap();
        for (data_type, conversion, signedness) in [
            (DataType::I8, "exti %0 signed : tile<i8> -> tile<i64>", "signed"),
            (DataType::I32, "exti %0 signed : tile<i32> -> tile<i64>", "signed"),
            (DataType::U32, "exti %0 unsigned : tile<i32> -> tile<i64>", "unsigned"),
            (DataType::I64, "", "signed"),
            (DataType::U64, "", "unsigned"),
        ] {
            let definition = define(data_type, bounds);
            let verified = definition.verify().unwrap();
            let module = lower(&verified, default_target(), &options, &KernelSchedule::default()).unwrap();
            assert_eq!(module.clamped().len(), 1);

            let converted = usize::from(!conversion.is_empty());
            let conversion = if conversion.is_empty() { String::new() } else { format!("%1 = {conversion}\n") };
            let [value, maximum, limited, minimum, result] = std::array::from_fn(|index| index + converted);
            assert_eq!(
                slice_body(module.text(), 0),
                format!(
                    "{conversion}\
                     %{maximum} = constant <i64: 8> : tile<i64>\n\
                     %{limited} = mini %{value}, %{maximum} {signedness} : tile<i64>\n\
                     %{minimum} = constant <i64: 2> : tile<i64>\n\
                     %{result} = maxi %{limited}, %{minimum} signed : tile<i64>\n",
                ),
            );
        }

        // An index that always fits needs no limits, so the option changes nothing.
        let verified = u32_definition.verify().unwrap();
        let module = lower(&verified, default_target(), &options, &KernelSchedule::default()).unwrap();
        assert!(module.clamped().is_empty());
        assert_eq!(module.bytecode(), lowered(&u32_definition).bytecode());
    }

    #[test]
    fn test_lower_dimension_decoding_checked_tile_coordinates() {
        #[kernel(crate = "ryft_kernels")]
        fn invalid(#[inout(data_type = I32, rank = 1)] output: &mut Array) {
            let tiles = output.tiles([4]);
            tiles.store([-1i32], zeros::<i32>([4]));
        }

        #[kernel(crate = "ryft_kernels")]
        fn unknown(
            #[input(data_type = I32, rank = 0)] tile: &Array,
            #[inout(data_type = I32, rank = 1)] output: &mut Array,
        ) {
            let tiles = output.tiles([4]);
            tiles.store([tile.load()], zeros::<i32>([4]));
        }

        let vector = ArrayType::new_static(DataType::I32, [6]);
        for definition in [
            invalid::definition(&vector).unwrap(),
            unknown::definition(&ArrayType::scalar(DataType::I32), &vector).unwrap(),
        ] {
            assert_eq!(rejection(&definition), ("dimension_from_scalar", UNCHECKED_INDEX.to_owned()));
        }
    }

    #[test]
    fn test_lower_dimension_decoding_complete_tile() {
        let definition = selected_rows();
        assert_eq!(rejection(&definition), ("dimension_from_scalar", UNCHECKED_INDEX.to_owned()));

        // The row index is limited and the constant column index is proven. Every remaining index selects a complete
        // tile, so the load reads whole tiles through a partition view instead of masked elements.
        let options = Options::default().with_clamped_indices(true);
        let verified = definition.verify().unwrap();
        let module = lower(&verified, default_target(), &options, &KernelSchedule::default()).unwrap();
        assert_eq!(module.clamped().len(), 1);
        assert_eq!(module.text().matches(" = load_view_tko ").count(), 2);
        assert_eq!(module.text().matches(" = load_ptr_tko ").count(), 0);
    }

    #[test]
    fn test_lower_dimension_decoding_loop() {
        /// Scalar to decode in each iteration. Only the first carry has induction bounds. The second initially holds an
        /// arbitrary input and receives the decoded scalar.
        enum Index {
            Counter,
            Other,
            Quotient(i64),
            Remainder(i64),
            Affine { stride: i64, offset: i64 },
            Reversed { last: i64, scale: i64 },
            Select { compare: i64, fallback: i64 },
        }
        let define = |start: Option<i64>, end: i64, step: i64, index: Index| {
            let scalar = ArrayType::scalar(DataType::I64);
            let parameters =
                vec![whole(&scalar, KernelParameterAccess::ReadOnly), whole(&scalar, KernelParameterAccess::WriteOnly)];
            let call = KernelCallOperation::from_windows(Grid::new(vec![]).unwrap(), parameters, vec![]).unwrap();
            KernelDefinition::trace(call, |(references, _)| {
                let context = references[0].context();
                let input = references[0].read()?;
                let initial = match start {
                    Some(value) => context.lift(ArrayIrValue::Array(Array::scalar(value)?))?,
                    None => input.clone(),
                };

                let types = vec![ArrayIrType::Array(scalar); 2];
                let less = ArrayOperation::Compare(CompareOperation::new(ComparisonDirection::LessThan));
                let (_, condition) = NestedTracingContext::trace(
                    context.clone(),
                    |state: Vec<NestedTracer>| {
                        let context = state[0].context();
                        let end = context.lift(ArrayIrValue::Array(Array::scalar(end)?))?;
                        context.bind(ArrayIrOperation::from(less.clone()), vec![], &[state[0].clone(), end])
                    },
                    types.clone(),
                )?;

                let (_, body) = NestedTracingContext::trace(
                    context.clone(),
                    |state: Vec<NestedTracer>| {
                        let context = state[0].context();
                        let counter = state[0].clone();
                        let selected = match index {
                            Index::Counter => counter.clone(),
                            Index::Other => state[1].clone(),
                            Index::Quotient(divisor) | Index::Remainder(divisor) => {
                                let value = context.lift(ArrayIrValue::Array(Array::scalar(divisor)?))?;
                                let operation = if matches!(index, Index::Quotient(_)) {
                                    ArrayOperation::Div(DivOperation::new())
                                } else {
                                    ArrayOperation::Rem(RemOperation::new())
                                };
                                context
                                    .bind(ArrayIrOperation::from(operation), vec![], &[counter.clone(), value])?
                                    .remove(0)
                            }
                            Index::Affine { stride, offset } => {
                                let stride = context.lift(ArrayIrValue::Array(Array::scalar(stride)?))?;
                                let offset = context.lift(ArrayIrValue::Array(Array::scalar(offset)?))?;
                                let multiply = ArrayIrOperation::from(ArrayOperation::Mul(MulOperation::new()));
                                let add = ArrayIrOperation::from(AddOperation::new());
                                let base = context.bind(multiply, vec![], &[counter.clone(), stride])?.remove(0);
                                context.bind(add, vec![], &[base, offset])?.remove(0)
                            }
                            Index::Reversed { last, scale } => {
                                let last = context.lift(ArrayIrValue::Array(Array::scalar(last)?))?;
                                let scale = context.lift(ArrayIrValue::Array(Array::scalar(scale)?))?;
                                let subtract = ArrayIrOperation::from(ArrayOperation::Sub(SubOperation::new()));
                                let multiply = ArrayIrOperation::from(ArrayOperation::Mul(MulOperation::new()));
                                let base = context.bind(subtract, vec![], &[last, counter.clone()])?.remove(0);
                                context.bind(multiply, vec![], &[base, scale])?.remove(0)
                            }
                            Index::Select { compare, fallback } => {
                                let limit = context.lift(ArrayIrValue::Array(Array::scalar(compare)?))?;
                                let predicate = context
                                    .bind(ArrayIrOperation::from(less), vec![], &[counter.clone(), limit.clone()])?
                                    .remove(0);
                                let fallback = if fallback == compare {
                                    limit
                                } else {
                                    context.lift(ArrayIrValue::Array(Array::scalar(fallback)?))?
                                };
                                let select = ArrayIrOperation::from(ArrayOperation::Select(SelectOperation::new()));
                                context.bind(select, vec![], &[predicate, counter.clone(), fallback])?.remove(0)
                            }
                        };

                        let bounds = DimensionBounds::new(0, Some(3)).unwrap();
                        let decode = DimensionFromScalarOperation::new(DimensionType::new("extent", bounds));
                        let dimension =
                            context.bind(ArrayIrOperation::DimensionFromScalar(decode), vec![], &[selected])?;
                        let encode = ArrayIrOperation::DimensionToScalar(DimensionToScalarOperation);
                        let scalar = context.bind(encode, vec![], &dimension)?.remove(0);

                        let step = context.lift(ArrayIrValue::Array(Array::scalar(step)?))?;
                        let add = ArrayIrOperation::from(AddOperation::new());
                        let next = context.bind(add, vec![], &[counter, step])?.remove(0);
                        Ok(vec![next, scalar])
                    },
                    types,
                )?;

                let loop_operation = ArrayIrOperation::While(WhileOperation::new().with_iteration_bound(4)?);
                let output = context.bind(loop_operation, vec![condition, body], &[initial, input])?;
                references[1].write(&output[1])
            })
            .unwrap()
        };

        for (start, end, index, expected) in [
            (3, 3, Index::Counter, 7i64),
            (2, 3, Index::Counter, 2),
            (0, 3, Index::Counter, 2),
            (2, 6, Index::Quotient(2), 2),
            (1, 5, Index::Remainder(3), 1),
            (0, 2, Index::Affine { stride: 2, offset: 0 }, 2),
            (0, 3, Index::Affine { stride: -1, offset: 2 }, 0),
            (1, 4, Index::Reversed { last: 3, scale: 1 }, 0),
            (0, 4, Index::Select { compare: 2, fallback: 2 }, 2),
            // The exact trip count is one. Adding the full iteration bound to the initial value would overflow.
            (i64::MAX - 1, i64::MAX, Index::Select { compare: 2, fallback: 2 }, 2),
        ] {
            let definition = define(Some(start), end, 1, index);
            let input = Array::scalar(7i64).unwrap();
            assert_eq!(definition.interpret(vec![input], 1), Ok(vec![Array::scalar(expected).unwrap()]));
            assert_eq!(lowered(&definition).grid(), [1, 1, 1]);
        }

        for definition in [
            define(Some(-1), 2, 1, Index::Counter),
            define(Some(0), 4, 1, Index::Counter),
            define(Some(3), 7, 1, Index::Quotient(2)),
            define(Some(0), 3, 1, Index::Quotient(0)),
            // Both endpoints are valid, but the interior iteration at 3 is outside the declared bounds.
            define(Some(2), 6, 1, Index::Remainder(4)),
            define(Some(-1), 2, 1, Index::Remainder(3)),
            define(None, 2, 1, Index::Counter),
            define(Some(0), 2, 1, Index::Other),
            define(Some(0), 2, 2, Index::Counter),
            define(Some(0), 3, 1, Index::Affine { stride: 2, offset: 0 }),
            define(Some(0), 2, 1, Index::Affine { stride: -1, offset: 3 }),
            // A wrapped multiplication or addition could bring the final value back into the valid range.
            define(Some(-1), 0, 1, Index::Reversed { last: i64::MAX, scale: 0 }),
            define(Some(2), 3, 1, Index::Affine { stride: i64::MIN, offset: 1 }),
            define(Some(-1), 0, 1, Index::Affine { stride: i64::MIN, offset: i64::MIN }),
            define(Some(1), 2, 1, Index::Affine { stride: i64::MIN, offset: i64::MIN }),
            define(Some(0), 4, 1, Index::Select { compare: 2, fallback: 3 }),
            define(Some(0), 4, 1, Index::Select { compare: 4, fallback: 2 }),
            define(Some(0), 4, 1, Index::Select { compare: -1, fallback: -1 }),
        ] {
            assert_eq!(rejection(&definition), ("dimension_from_scalar", UNCHECKED_INDEX.to_owned()));
        }
    }

    #[test]
    fn test_lower_dimension_decoding_matmul() {
        let definition = partial_matmul();
        assert!(definition.verify().unwrap().effects().classes().contains(EffectClass::OrderedAssertion));

        // A different factor on each row and column makes every partial edge observable. All 35 products count.
        let left = Array::matrix(33, 35, (0..33 * 35).map(|index| (index / 35 + 1) as f32).collect()).unwrap();
        let right = Array::matrix(35, 34, (0..35 * 34).map(|index| (index % 34 + 1) as f32).collect()).unwrap();
        let expected = (0..33 * 34).map(|index| (35 * (index / 34 + 1) * (index % 34 + 1)) as f32).collect();
        let output = Array::matrix(33, 34, expected).unwrap();
        assert_eq!(definition.interpret(vec![left, right], 4), Ok(vec![output]));
        let product = lowered(&definition);
        assert_eq!(product.grid(), [4, 1, 1]);
        assert_eq!(product.text().matches(" = for ").count(), 1);
        assert_eq!(product.text().matches(" = if ").count(), 0);
        assert_eq!(product.text().matches(" = mmaf ").count(), 1);
    }

    #[test]
    fn test_lower_dimension_decoding_unrolled_matmul() {
        #[kernel(crate = "ryft_kernels")]
        fn product(
            #[input(data_type = F32, rank = 2)] left: &Array,
            #[input(data_type = F32, rank = 2)] right: &Array,
            #[output(data_type = F32, shape = [2, 2])] out: &mut Array,
        ) {
            let left_tiles = left.tiles([2, 2]).pad(0.0);
            let right_tiles = right.tiles([2, 2]).pad(0.0);
            let mut total = zeros::<f32>([2, 2]);
            #[unroll(2)]
            for step in 1..4 {
                total += left_tiles.load([0, step]).dot(right_tiles.load([step, 0]));
            }
            out.store(total);
        }

        // The first two columns are skipped. The final group has one iteration even when its tile is complete.
        for depth in [7, 8] {
            let left = Array::matrix(2, depth, (1..=2 * depth).map(|i| i as f32).collect()).unwrap();
            let right = Array::matrix(depth, 2, vec![1.0f32; depth * 2]).unwrap();
            let definition = product::definition(&left.r#type(), &right.r#type()).unwrap();
            let expected = if depth == 7 { vec![25.0f32, 25.0, 60.0, 60.0] } else { vec![33.0, 33.0, 81.0, 81.0] };
            let output = Array::matrix(2, 2, expected).unwrap();
            let module = lowered(&definition);
            assert_eq!(definition.interpret(vec![left, right], 1), Ok(vec![output]));
            assert_eq!(module.text().matches(" = for ").count(), 2);
            assert_eq!(module.text().matches(" = mmaf ").count(), 3);
            assert_eq!(module.text().matches(" = load_view_tko ").count(), if depth == 8 { 6 } else { 4 });
            assert_eq!(module.text().matches(" = load_ptr_tko ").count(), if depth == 8 { 0 } else { 2 });

            // The right input uses pointers. An incomplete left tile must keep its mask too. Independent loads across
            // the two products in the first group all depend on the same preceding store token.
            let options = Options::default().with_pointer_loads([1]);
            let verified = definition.verify().unwrap();
            let mixed = lower(&verified, Target::new(10, 0).unwrap(), &options, &KernelSchedule::default()).unwrap();
            assert_eq!(mixed.text().matches(" = load_view_tko ").count(), if depth == 8 { 3 } else { 2 });
            assert_eq!(mixed.text().matches(" = load_ptr_tko ").count(), if depth == 8 { 3 } else { 4 });
            assert_eq!(mixed.text().matches(" = store_view_tko ").count(), 1);
            let tokens = mixed
                .text()
                .lines()
                .filter(|line| line.contains(" = load_"))
                .map(|line| line.split_once("token").unwrap().1.split_once(" : ").unwrap().0.replace(' ', ""))
                .collect::<Vec<_>>();
            assert_eq!(tokens.len(), 6);
            assert!(tokens[..4].iter().all(|token| token == &tokens[0]));
        }
    }

    #[test]
    fn test_lower_dimension_decoding_grouped_products() {
        #[kernel(crate = "ryft_kernels")]
        fn product(
            #[input(data_type = F32, rank = 2)] left: &Array,
            #[input(data_type = F32, rank = 2)] right: &Array,
            #[output(data_type = F32, shape = [2, 2])] out: &mut Array,
        ) {
            let a = left.tiles([2, 2]).pad(0.0);
            let b = right.tiles([2, 2]).pad(0.0);
            let mut total = zeros::<f32>([2, 2]);
            #[unroll(2)]
            for step in 0..4 {
                let first = a.load([0, 2 * step]).dot(b.load([2 * step, 0]));
                let second = a.load([0, 1 + 2 * step]).dot(b.load([1 + 2 * step, 0]));
                total += first;
                total += second;
            }
            out.store(total);
        }

        // The unroll factor and the two explicit products both contribute a scale and an offset. Only the second
        // product of the second iteration can reach tile seven.
        for depth in [14, 16] {
            let left = ArrayType::new_static(DataType::F32, [2, depth]);
            let right = ArrayType::new_static(DataType::F32, [depth, 2]);
            let definition = product::definition(&left, &right).unwrap();
            let module = lowered(&definition);
            assert_eq!(module.text().matches(" = mmaf ").count(), 4);
            assert_eq!(module.text().matches(" = load_view_tko ").count(), if depth == 16 { 8 } else { 6 });
        }
    }

    #[test]
    fn test_lower_dimension_decoding_static_indices() {
        #[kernel(crate = "ryft_kernels", grid(group = 2))]
        fn windows<const N: usize>(
            #[input(data_type = F32, rank = 2)] input: &Array,
            #[output(data_type = F32, shape = [4, 2], block = [2, 2], index = [group, 0])] out: &mut Array,
        ) {
            let tiles = input.tiles([2, 2]).pad(0.0);
            let mut total = tiles.load([N, 0u32]);
            #[unroll]
            for window in 0..N {
                total += tiles.load([group * N + window, window / N]);
            }
            out.store(total);
        }

        // With three tiles, only the second window of the second group reaches past the end of the input.
        for (rows, bulk) in [(8, 3), (6, 2)] {
            let input = ArrayType::new_static(DataType::F32, [rows, 2]);
            let module = lowered(&windows::definition::<2>(&input).unwrap());
            assert_eq!(module.text().matches(" = load_view_tko ").count(), bulk);
        }
    }

    #[test]
    fn test_lower_pointer_loads() {
        #[kernel(crate = "ryft_kernels")]
        fn scale(
            #[input(data_type = F32, rank = 0)] factor: &Array,
            #[input(data_type = F32, rank = 3)] input: &Array,
            #[output(data_type = F32, shape = [2, 1, 4])] output: &mut Array,
        ) {
            output.store(input.load() * factor.load());
        }

        let scalar = ArrayType::scalar(DataType::F32);
        let definition = scale::definition(&scalar, &ArrayType::new_static(DataType::F32, [2, 1, 4])).unwrap();
        let kernel = definition.verify().unwrap();
        for (selected, pointers) in [(vec![], 0), (vec![0], 1), (vec![1], 1), (vec![0, 1], 2)] {
            let options = Options::default().with_pointer_loads(selected);
            let module = lower(&kernel, default_target(), &options, &KernelSchedule::default()).unwrap();
            assert_eq!(module.text().matches(" = load_view_tko ").count(), 2 - pointers);
            assert_eq!(module.text().matches(" = load_ptr_tko ").count(), pointers);
        }
    }

    #[test]
    fn test_lower_pointer_loads_invalid_parameter() {
        // A mutable matrix and a missing parameter.
        let kernel = cache_update();
        let verified = kernel.verify().unwrap();
        let target = Target::new(10, 0).unwrap();
        for index in 2..4 {
            let options = Options::default().with_pointer_loads([index]);
            let error = lower(&verified, target, &options, &KernelSchedule::default()).unwrap_err();
            assert!(matches!(error, Error::Invalid { message }
                if message == format!("pointer loads require a read-only array at parameter {index}")));
        }
    }

    #[test]
    fn test_lower_rearranged_windows() {
        // Every kernel first initializes an output window of 16x16 elements. The window may end outside of the array,
        // so its loads use element pointers.
        macro_rules! window_kernel {
            ($name:ident, |$input:ident, $output:ident| { $($body:tt)* }) => {
                #[kernel(crate = "ryft_kernels", grid(i = 2, j = 2))]
                fn $name(
                    #[input(data_type = F32, rank = 2, block = [16, 16], index = [i, j])] $input: &Array,
                    #[output(data_type = F32, shape = [28, 28], block = [16, 16], index = [i, j], boundary = masked)]
                    $output: &mut Array,
                ) {
                    $output.store(zeros::<f32>([16, 16]));
                    $($body)*
                }
            };
        }

        window_kernel!(sliced, |input, output| {
            let window = output.slice([4..12, 5..13]);
            window.store(window.load_or(1.0).transpose([1, 0]));
        });
        window_kernel!(regrouped, |input, output| {
            output.store(output.load_or(1.0).reshape([8, 32]).transpose([1, 0]).reshape([16, 16]));
        });
        window_kernel!(selected, |input, output| {
            let values = input.load();
            output.store(output.load_where(values >= values, 1.0).transpose([1, 0]));
        });
        window_kernel!(swapped, |input, output| {
            let values = input.load();
            let previous = output.swap_where(values, values >= values, 1.0);
            output.store(previous.transpose([1, 0]));
        });
        window_kernel!(normalized, |input, output| {
            let window = output.slice([4..12, 5..13]);
            let values = window.load_or(1.0);
            window.store(values / values.sum([0]).broadcast([8, 8], [1]));
        });
        window_kernel!(shifted, |input, output| {
            let window = output.slice([4..12, 5..13]);
            let sums = input.slice([0..8, 0..8]).load().sum([0]);
            window.store(window.load_or(1.0) + sums.broadcast([8, 8], [1]));
        });
        window_kernel!(shifted_blocks, |input, output| {
            let sums = input.load().sum([0]);
            output.store(output.load_or(1.0) + sums.broadcast([16, 16], [1]));
        });
        window_kernel!(updated, |input, output| {
            output.store(output.load_or(1.0) + input.load());
        });
        window_kernel!(multiplied, |input, output| {
            output.store(output.load_or(1.0).dot(input.load()));
        });
        window_kernel!(summed, |input, output| {
            output.store(output.load_or(1.0).sum([1]).broadcast([16, 16], [0]));
        });

        // Every rearranged output window uses a view, and so does every output window with fewer elements than the
        // block has threads if it is combined with column sums. The other output windows keep element pointers. Every
        // load of the input uses a view.
        let input = ArrayType::new_static(DataType::F32, [32, 32]);
        for (definition, views, pointers) in [
            (sliced::definition(&input).unwrap(), 1, 0),
            (regrouped::definition(&input).unwrap(), 1, 0),
            (selected::definition(&input).unwrap(), 2, 0),
            (swapped::definition(&input).unwrap(), 2, 0),
            (normalized::definition(&input).unwrap(), 1, 0),
            (shifted::definition(&input).unwrap(), 2, 0),
            (shifted_blocks::definition(&input).unwrap(), 1, 1),
            (updated::definition(&input).unwrap(), 1, 1),
            (multiplied::definition(&input).unwrap(), 1, 1),
            (summed::definition(&input).unwrap(), 0, 1),
        ] {
            let module = lowered(&definition);
            assert_eq!(module.text().matches(" = load_view_tko ").count(), views);
            assert_eq!(module.text().matches(" = load_ptr_tko ").count(), pointers);
        }
    }

    #[test]
    fn test_lower_dead_swap() {
        let call = KernelCallOperation::new(
            Grid::new(vec![]).unwrap(),
            vec![
                KernelParameter::whole_array(ArrayType::scalar(DataType::F32), KernelParameterAccess::WriteOnly)
                    .unwrap(),
            ],
        )
        .unwrap();
        let definition: KernelDefinition = KernelDefinition::trace(call, |(references, _)| {
            let value = references[0].context().lift(ArrayIrValue::Array(Array::scalar(7.0f32)?))?;
            references[0].swap(&value)?;
            Ok(())
        })
        .unwrap();

        assert_eq!(
            lowered(&definition).text(),
            indoc! {"
                cuda_tile.module @ryft {
                  entry @ryft_cutile_kernel(%0: tile<ptr<f32>>, %1: tile<i32>, %2: tile<i32>) {
                    %3 = make_token : token
                    %4 = assume bounded<0, ?>, %1 : tile<i32>
                    %5 = assume div_by<16>, %0 : tile<ptr<f32>>
                    %6 = make_tensor_view %5, shape = [%4], strides = [1] : tile<i32> -> tensor_view<?xf32, strides=[1]>
                    %7 = constant <i32: 1088421888> : tile<i32>
                    %8 = bitcast %7 : tile<i32> -> tile<f32>
                    %9 = constant <i32: 0> : tile<i32>
                    %10 = reshape %8 : tile<f32> -> tile<1xf32>
                    %11 = make_partition_view %6 : partition_view<tile=(1), tensor_view<?xf32, strides=[1]>>
                    %12 = store_view_tko weak %10, %11[%9] token = %3 : \
                        tile<1xf32>, partition_view<tile=(1), tensor_view<?xf32, strides=[1]>>, tile<i32> -> token
                    return
                  }
                }
            "},
        );
    }

    #[test]
    fn test_lower_live_swap() {
        let r#type = ArrayType::scalar(DataType::F32);
        let call = KernelCallOperation::new(
            Grid::new(vec![]).unwrap(),
            vec![
                KernelParameter::whole_array(r#type.clone(), KernelParameterAccess::ReadWrite).unwrap(),
                KernelParameter::whole_array(r#type, KernelParameterAccess::WriteOnly).unwrap(),
            ],
        )
        .unwrap();

        let definition: KernelDefinition = KernelDefinition::trace(call, |(references, _)| {
            let value = references[0].context().lift(ArrayIrValue::Array(Array::scalar(7.0f32)?))?;
            references[1].write(&references[0].swap(&value)?)
        })
        .unwrap();

        assert_eq!(
            lowered(&definition).text(),
            indoc! {"
                cuda_tile.module @ryft {
                  entry @ryft_cutile_kernel(%0: tile<ptr<f32>>, %1: tile<i32>, %2: tile<i32>, %3: tile<ptr<f32>>, \
                      %4: tile<i32>, %5: tile<i32>) {
                    %6 = make_token : token
                    %7 = assume bounded<0, ?>, %1 : tile<i32>
                    %8 = assume div_by<16>, %0 : tile<ptr<f32>>
                    %9 = make_tensor_view %8, shape = [%7], strides = [1] : tile<i32> -> tensor_view<?xf32, strides=[1]>
                    %10 = assume bounded<0, ?>, %4 : tile<i32>
                    %11 = assume div_by<16>, %3 : tile<ptr<f32>>
                    %12 = make_tensor_view %11, shape = [%10], strides = [1] : \
                        tile<i32> -> tensor_view<?xf32, strides=[1]>
                    %13 = constant <i32: 1088421888> : tile<i32>
                    %14 = bitcast %13 : tile<i32> -> tile<f32>
                    %15 = constant <i32: 0> : tile<i32>
                    %16 = make_partition_view %9 : partition_view<tile=(1), tensor_view<?xf32, strides=[1]>>
                    %17, %18 = load_view_tko weak %16[%15] token = %6 : \
                        partition_view<tile=(1), tensor_view<?xf32, strides=[1]>>, tile<i32> -> tile<1xf32>, token
                    %19 = join_tokens %6, %18 : token
                    %20 = reshape %17 : tile<1xf32> -> tile<f32>
                    %21 = constant <i32: 0> : tile<i32>
                    %22 = reshape %14 : tile<f32> -> tile<1xf32>
                    %23 = make_partition_view %9 : partition_view<tile=(1), tensor_view<?xf32, strides=[1]>>
                    %24 = store_view_tko weak %22, %23[%21] token = %19 : \
                        tile<1xf32>, partition_view<tile=(1), tensor_view<?xf32, strides=[1]>>, tile<i32> -> token
                    %25 = constant <i32: 0> : tile<i32>
                    %26 = reshape %20 : tile<f32> -> tile<1xf32>
                    %27 = make_partition_view %12 : partition_view<tile=(1), tensor_view<?xf32, strides=[1]>>
                    %28 = store_view_tko weak %26, %27[%25] token = %24 : \
                        tile<1xf32>, partition_view<tile=(1), tensor_view<?xf32, strides=[1]>>, tile<i32> -> token
                    return
                  }
                }
            "},
        );
    }

    #[test]
    fn test_lower_reference_add_update() {
        // The update gathers the window, adds the update to it, and scatters the sum back under the same pointers and
        // mask without recomputing the window address.
        let operation = tiled_call(vec![(
            ArrayType::new_static(DataType::F32, [6]),
            KernelParameterAccess::ReadWrite,
            BoundaryPolicy::InBounds,
        )]);
        let definition: KernelDefinition = KernelDefinition::trace(operation, |(references, _)| {
            let context = references[0].context();
            let value = context.lift(ArrayIrValue::Array(Array::vector(vec![5f32; 3])?))?;
            context.accumulate(&references[0], &value, BoundaryPolicy::InBounds)
        })
        .unwrap();
        assert_eq!(
            lowered(&definition).text(),
            indoc! {"
                cuda_tile.module @ryft {
                  entry @ryft_cutile_kernel(%0: tile<ptr<f32>>, %1: tile<i32>, %2: tile<i32>) {
                    %3 = make_token : token
                    %4 = assume div_by<2>, %1 : tile<i32>
                    %5 = assume bounded<0, ?>, %4 : tile<i32>
                    %6 = assume div_by<2>, %5 : tile<i32>
                    %7 = assume div_by<16>, %0 : tile<ptr<f32>>
                    %8, %9, %10 = get_tile_block_id : tile<i32>
                    %11 = exti %8 signed : tile<i32> -> tile<i64>
                    %12 = constant <i64: 2> : tile<i64>
                    %13 = remi %11, %12 signed : tile<i64>
                    %14 = constant <i64: 0> : tile<i64>
                    %15 = cmpi less_than %13, %14, signed : tile<i64> -> tile<i1>
                    %16 = constant <i1: 0> : tile<i1>
                    %17 = xori %15, %16 : tile<i1>
                    %18 = cmpi not_equal %13, %14, signed : tile<i64> -> tile<i1>
                    %19 = andi %17, %18 : tile<i1>
                    %20 = addi %13, %12 : tile<i64>
                    %21 = select %19, %20, %13 : tile<i1>, tile<i64>
                    %22 = constant <i64: 3> : tile<i64>
                    %23 = muli %21, %22 : tile<i64>
                    %24 = constant <i32: 1084227584> : tile<i32>
                    %25 = bitcast %24 : tile<i32> -> tile<f32>
                    %26 = reshape %25 : tile<f32> -> tile<1xf32>
                    %27 = broadcast %26 : tile<1xf32> -> tile<4xf32>
                    %28 = iota : tile<4xi64>
                    %29 = reshape %23 : tile<i64> -> tile<1xi64>
                    %30 = broadcast %29 : tile<1xi64> -> tile<4xi64>
                    %31 = addi %30, %28 : tile<4xi64>
                    %32 = constant <i64: 3> : tile<i64>
                    %33 = reshape %32 : tile<i64> -> tile<1xi64>
                    %34 = broadcast %33 : tile<1xi64> -> tile<4xi64>
                    %35 = cmpi less_than %28, %34, signed : tile<4xi64> -> tile<4xi1>
                    %36 = constant <i64: 3> : tile<i64>
                    %37 = addi %23, %36 : tile<i64>
                    %38 = reshape %37 : tile<i64> -> tile<1xi64>
                    %39 = broadcast %38 : tile<1xi64> -> tile<4xi64>
                    %40 = cmpi less_than %31, %39, signed : tile<4xi64> -> tile<4xi1>
                    %41 = andi %35, %40 : tile<4xi1>
                    %42 = exti %6 signed : tile<i32> -> tile<i64>
                    %43 = reshape %42 : tile<i64> -> tile<1xi64>
                    %44 = broadcast %43 : tile<1xi64> -> tile<4xi64>
                    %45 = cmpi less_than %31, %44, unsigned : tile<4xi64> -> tile<4xi1>
                    %46 = reshape %7 : tile<ptr<f32>> -> tile<1xptr<f32>>
                    %47 = broadcast %46 : tile<1xptr<f32>> -> tile<4xptr<f32>>
                    %48 = offset %47, %31 : tile<4xptr<f32>>, tile<4xi64> -> tile<4xptr<f32>>
                    %49 = andi %45, %41 : tile<4xi1>
                    %50 = constant <f32: 0.0> : tile<f32>
                    %51 = reshape %50 : tile<f32> -> tile<1xf32>
                    %52 = broadcast %51 : tile<1xf32> -> tile<4xf32>
                    %53, %54 = load_ptr_tko weak %48, %49, %52 token=%3 : \
                        tile<4xptr<f32>>, tile<4xi1>, tile<4xf32> -> tile<4xf32>, token
                    %55 = join_tokens %3, %54 : token
                    %56 = addf %53, %27 : tile<4xf32>
                    %57 = store_ptr_tko weak %48, %56, %49 token=%55 : \
                        tile<4xptr<f32>>, tile<4xf32>, tile<4xi1> -> token
                    return
                  }
                }
            "},
        );

        // `FP8` storage lacks direct Tile IR addition, so additive updates require explicit widening.
        let fp8_call = KernelCallOperation::new(
            Grid::new(vec![]).unwrap(),
            vec![
                KernelParameter::whole_array(ArrayType::scalar(DataType::F8E4M3FN), KernelParameterAccess::ReadWrite)
                    .unwrap(),
            ],
        )
        .unwrap();
        let fp8_update = KernelDefinition::trace(fp8_call, |(references, _)| {
            let context = references[0].context();
            let value = context.lift(ArrayIrValue::Array(Array::scalar(f8e4m3fn::from_f32(1.0).unwrap())?))?;
            context.accumulate(&references[0], &value, BoundaryPolicy::InBounds)
        })
        .unwrap();

        assert_eq!(
            rejection(&fp8_update),
            ("reference_add_update", "FP8 additive updates require explicit widening".to_owned()),
        );

        // A rank-0 parameter has no window, so its only element is loaded and stored directly.
        let r#type = ArrayType::scalar(DataType::F32);
        let call = KernelCallOperation::new(
            Grid::new(vec![]).unwrap(),
            vec![KernelParameter::whole_array(r#type, KernelParameterAccess::ReadWrite).unwrap()],
        )
        .unwrap();

        let definition: KernelDefinition = KernelDefinition::trace(call, |(references, _)| {
            let context = references[0].context();
            let value = context.lift(ArrayIrValue::Array(Array::scalar(5f32)?))?;
            context.accumulate(&references[0], &value, BoundaryPolicy::InBounds)
        })
        .unwrap();

        assert_eq!(
            lowered(&definition).text(),
            indoc! {"
                cuda_tile.module @ryft {
                  entry @ryft_cutile_kernel(%0: tile<ptr<f32>>, %1: tile<i32>, %2: tile<i32>) {
                    %3 = make_token : token
                    %4 = assume bounded<0, ?>, %1 : tile<i32>
                    %5 = assume div_by<16>, %0 : tile<ptr<f32>>
                    %6 = make_tensor_view %5, shape = [%4], strides = [1] : tile<i32> -> tensor_view<?xf32, strides=[1]>
                    %7 = constant <i32: 1084227584> : tile<i32>
                    %8 = bitcast %7 : tile<i32> -> tile<f32>
                    %9 = constant <i32: 0> : tile<i32>
                    %10 = make_partition_view %6 : partition_view<tile=(1), tensor_view<?xf32, strides=[1]>>
                    %11, %12 = load_view_tko weak %10[%9] token = %3 : \
                        partition_view<tile=(1), tensor_view<?xf32, strides=[1]>>, tile<i32> -> tile<1xf32>, token
                    %13 = join_tokens %3, %12 : token
                    %14 = reshape %11 : tile<1xf32> -> tile<f32>
                    %15 = addf %14, %8 : tile<f32>
                    %16 = constant <i32: 0> : tile<i32>
                    %17 = reshape %15 : tile<f32> -> tile<1xf32>
                    %18 = make_partition_view %6 : partition_view<tile=(1), tensor_view<?xf32, strides=[1]>>
                    %19 = store_view_tko weak %17, %18[%16] token = %13 : \
                        tile<1xf32>, partition_view<tile=(1), tensor_view<?xf32, strides=[1]>>, tile<i32> -> token
                    return
                  }
                }
            "},
        );
    }

    #[test]
    fn test_lower_reference_add_update_promotes_scalar() {
        for (shape, expected_text) in [
            (
                vec![],
                indoc! {"
                    cuda_tile.module @ryft {
                      entry @ryft_cutile_kernel(%0: tile<ptr<i64>>, %1: tile<i32>, %2: tile<i32>) {
                        %3 = make_token : token
                        %4 = assume bounded<0, ?>, %1 : tile<i32>
                        %5 = assume div_by<16>, %0 : tile<ptr<i64>>
                        %6 = make_tensor_view %5, shape = [%4], strides = [1] : \
                            tile<i32> -> tensor_view<?xi64, strides=[1]>
                        %7 = constant <i32: 5> : tile<i32>
                        %8 = constant <i32: 0> : tile<i32>
                        %9 = make_partition_view %6 : partition_view<tile=(1), tensor_view<?xi64, strides=[1]>>
                        %10, %11 = load_view_tko weak %9[%8] token = %3 : \
                            partition_view<tile=(1), tensor_view<?xi64, strides=[1]>>, tile<i32> -> tile<1xi64>, token
                        %12 = join_tokens %3, %11 : token
                        %13 = reshape %10 : tile<1xi64> -> tile<i64>
                        %14 = exti %7 unsigned : tile<i32> -> tile<i64>
                        %15 = addi %13, %14 : tile<i64>
                        %16 = constant <i32: 0> : tile<i32>
                        %17 = reshape %15 : tile<i64> -> tile<1xi64>
                        %18 = make_partition_view %6 : partition_view<tile=(1), tensor_view<?xi64, strides=[1]>>
                        %19 = store_view_tko weak %17, %18[%16] token = %12 : \
                            tile<1xi64>, partition_view<tile=(1), tensor_view<?xi64, strides=[1]>>, tile<i32> -> token
                        return
                      }
                    }
                "},
            ),
            (
                vec![2],
                indoc! {"
                    cuda_tile.module @ryft {
                      entry @ryft_cutile_kernel(%0: tile<ptr<i64>>, %1: tile<i32>, %2: tile<i32>) {
                        %3 = make_token : token
                        %4 = assume div_by<2>, %1 : tile<i32>
                        %5 = assume bounded<0, ?>, %4 : tile<i32>
                        %6 = assume div_by<2>, %5 : tile<i32>
                        %7 = assume div_by<16>, %0 : tile<ptr<i64>>
                        %8 = constant <i32: 5> : tile<i32>
                        %9 = iota : tile<2xi64>
                        %10 = constant <i64: 0> : tile<i64>
                        %11 = reshape %10 : tile<i64> -> tile<1xi64>
                        %12 = broadcast %11 : tile<1xi64> -> tile<2xi64>
                        %13 = addi %12, %9 : tile<2xi64>
                        %14 = constant <i64: 2> : tile<i64>
                        %15 = reshape %14 : tile<i64> -> tile<1xi64>
                        %16 = broadcast %15 : tile<1xi64> -> tile<2xi64>
                        %17 = cmpi less_than %9, %16, signed : tile<2xi64> -> tile<2xi1>
                        %18 = constant <i64: 0> : tile<i64>
                        %19 = constant <i64: 2> : tile<i64>
                        %20 = addi %18, %19 : tile<i64>
                        %21 = reshape %20 : tile<i64> -> tile<1xi64>
                        %22 = broadcast %21 : tile<1xi64> -> tile<2xi64>
                        %23 = cmpi less_than %13, %22, signed : tile<2xi64> -> tile<2xi1>
                        %24 = andi %17, %23 : tile<2xi1>
                        %25 = exti %6 signed : tile<i32> -> tile<i64>
                        %26 = reshape %25 : tile<i64> -> tile<1xi64>
                        %27 = broadcast %26 : tile<1xi64> -> tile<2xi64>
                        %28 = cmpi less_than %13, %27, unsigned : tile<2xi64> -> tile<2xi1>
                        %29 = reshape %7 : tile<ptr<i64>> -> tile<1xptr<i64>>
                        %30 = broadcast %29 : tile<1xptr<i64>> -> tile<2xptr<i64>>
                        %31 = offset %30, %13 : tile<2xptr<i64>>, tile<2xi64> -> tile<2xptr<i64>>
                        %32 = andi %28, %24 : tile<2xi1>
                        %33 = constant <i64: 0> : tile<i64>
                        %34 = reshape %33 : tile<i64> -> tile<1xi64>
                        %35 = broadcast %34 : tile<1xi64> -> tile<2xi64>
                        %36, %37 = load_ptr_tko weak %31, %32, %35 token=%3 : \
                            tile<2xptr<i64>>, tile<2xi1>, tile<2xi64> -> tile<2xi64>, token
                        %38 = join_tokens %3, %37 : token
                        %39 = exti %8 unsigned : tile<i32> -> tile<i64>
                        %40 = reshape %39 : tile<i64> -> tile<1xi64>
                        %41 = broadcast %40 : tile<1xi64> -> tile<2xi64>
                        %42 = addi %36, %41 : tile<2xi64>
                        %43 = store_ptr_tko weak %31, %42, %32 token=%38 : \
                            tile<2xptr<i64>>, tile<2xi64>, tile<2xi1> -> token
                        return
                      }
                    }
                "},
            ),
        ] {
            let r#type = ArrayType::new_static(DataType::I64, shape);
            let call = KernelCallOperation::new(
                Grid::new(vec![]).unwrap(),
                vec![KernelParameter::whole_array(r#type, KernelParameterAccess::ReadWrite).unwrap()],
            )
            .unwrap();

            let definition = KernelDefinition::trace(call, |(references, _)| {
                let context = references[0].context();
                let update = context.lift(ArrayIrValue::Array(Array::scalar(5u32)?))?;
                context.accumulate(&references[0], &update, BoundaryPolicy::InBounds)
            })
            .unwrap();

            assert_eq!(lowered(&definition).text(), expected_text);
        }
    }

    #[test]
    fn test_lower_condition() {
        // Both branches store, so the load after the condition waits for the store token that the condition yields, and
        // the last store waits for the join with that load.
        let r#type = ArrayType::new_static(DataType::F32, [4]);
        let parameters = vec![
            whole(&ArrayType::scalar(DataType::Boolean), KernelParameterAccess::ReadOnly),
            whole(&r#type, KernelParameterAccess::ReadOnly),
            whole(&r#type, KernelParameterAccess::ReadWrite),
            whole(&r#type, KernelParameterAccess::WriteOnly),
        ];

        let operation = KernelCallOperation::from_windows(Grid::new(vec![]).unwrap(), parameters, vec![]).unwrap();
        let definition: KernelDefinition = KernelDefinition::trace(operation, |(references, _)| {
            let predicate = references[0].read()?;
            predicate.condition(
                |values: Vec<NestedTracer>| {
                    values[1].write(&values[0].clone().neg()?)?;
                    Ok(Vec::<NestedTracer>::new())
                },
                |values: Vec<NestedTracer>| {
                    values[1].write(&values[0])?;
                    Ok(Vec::<NestedTracer>::new())
                },
                vec![references[1].read()?, references[2].clone()],
            )?;
            references[3].write(&references[2].read()?)
        })
        .unwrap();

        let value = Array::vector(vec![1f32, -2.0, 3.0, 0.5]).unwrap();
        let negated = Array::vector(vec![-1f32, 2.0, -3.0, -0.5]).unwrap();
        for (predicate, expected) in [(true, negated), (false, value.clone())] {
            let inputs = vec![Array::scalar(predicate).unwrap(), value.clone(), value.clone()];
            assert_eq!(definition.interpret(inputs, 1), Ok(vec![expected.clone(), expected]));
        }

        assert_eq!(
            lowered(&definition).text(),
            indoc! {"
                cuda_tile.module @ryft {
                  entry @ryft_cutile_kernel(%0: tile<ptr<i1>>, %1: tile<i32>, %2: tile<i32>, %3: tile<ptr<f32>>, %4: \
                      tile<i32>, %5: tile<i32>, %6: tile<ptr<f32>>, %7: tile<i32>, %8: tile<i32>, %9: tile<ptr<f32>>, \
                      %10: tile<i32>, %11: tile<i32>) {
                    %12 = make_token : token
                    %13 = assume div_by<4>, %4 : tile<i32>
                    %14 = assume div_by<4>, %7 : tile<i32>
                    %15 = assume div_by<4>, %10 : tile<i32>
                    %16 = assume bounded<0, ?>, %1 : tile<i32>
                    %17 = assume div_by<16>, %0 : tile<ptr<i1>>
                    %18 = make_tensor_view %17, shape = [%16], strides = [1] : tile<i32> -> tensor_view<?xi1, \
                        strides=[1]>
                    %19 = assume bounded<0, ?>, %13 : tile<i32>
                    %20 = assume div_by<4>, %19 : tile<i32>
                    %21 = assume div_by<16>, %3 : tile<ptr<f32>>
                    %22 = make_tensor_view %21, shape = [%20], strides = [1] : tile<i32> -> tensor_view<?xf32, \
                        strides=[1]>
                    %23 = assume bounded<0, ?>, %14 : tile<i32>
                    %24 = assume div_by<4>, %23 : tile<i32>
                    %25 = assume div_by<16>, %6 : tile<ptr<f32>>
                    %26 = make_tensor_view %25, shape = [%24], strides = [1] : tile<i32> -> tensor_view<?xf32, \
                        strides=[1]>
                    %27 = assume bounded<0, ?>, %15 : tile<i32>
                    %28 = assume div_by<4>, %27 : tile<i32>
                    %29 = assume div_by<16>, %9 : tile<ptr<f32>>
                    %30 = make_tensor_view %29, shape = [%28], strides = [1] : tile<i32> -> tensor_view<?xf32, \
                        strides=[1]>
                    %31 = constant <i32: 0> : tile<i32>
                    %32 = make_partition_view %18 : partition_view<tile=(1), tensor_view<?xi1, strides=[1]>>
                    %33, %34 = load_view_tko weak %32[%31] token = %12 : partition_view<tile=(1), tensor_view<?xi1, \
                        strides=[1]>>, tile<i32> -> tile<1xi1>, token
                    %35 = join_tokens %12, %34 : token
                    %36 = reshape %33 : tile<1xi1> -> tile<i1>
                    %37 = make_partition_view %22 : partition_view<tile=(4), tensor_view<?xf32, strides=[1]>>
                    %38 = constant <i64: 0> : tile<i64>
                    %39 = trunci %38 : tile<i64> -> tile<i32>
                    %40 = constant <i32: 4> : tile<i32>
                    %41 = divi %39, %40 unsigned : tile<i32>
                    %42, %43 = load_view_tko weak %37[%41] token = %12 : partition_view<tile=(4), tensor_view<?xf32, \
                        strides=[1]>>, tile<i32> -> tile<4xf32>, token
                    %44 = join_tokens %35, %43 : token
                    %58, %59 = if %36 -> (token, token) {
                      %45 = negf %42 : tile<4xf32>
                      %46 = make_partition_view %26 : partition_view<tile=(4), tensor_view<?xf32, strides=[1]>>
                      %47 = constant <i64: 0> : tile<i64>
                      %48 = trunci %47 : tile<i64> -> tile<i32>
                      %49 = constant <i32: 4> : tile<i32>
                      %50 = divi %48, %49 unsigned : tile<i32>
                      %51 = store_view_tko weak %45, %46[%50] token = %44 \
                          optimization_hints = #cuda_tile.optimization_hints<default = {allow_tma = false}> : \
                          tile<4xf32>, partition_view<tile=(4), tensor_view<?xf32, strides=[1]>>, tile<i32> -> token
                      yield %51, %51 : token, token
                    } else {
                      %52 = make_partition_view %26 : partition_view<tile=(4), tensor_view<?xf32, strides=[1]>>
                      %53 = constant <i64: 0> : tile<i64>
                      %54 = trunci %53 : tile<i64> -> tile<i32>
                      %55 = constant <i32: 4> : tile<i32>
                      %56 = divi %54, %55 unsigned : tile<i32>
                      %57 = store_view_tko weak %42, %52[%56] token = %44 \
                          optimization_hints = #cuda_tile.optimization_hints<default = {allow_tma = false}> : \
                          tile<4xf32>, partition_view<tile=(4), tensor_view<?xf32, strides=[1]>>, tile<i32> -> token
                      yield %57, %57 : token, token
                    }
                    %60 = make_partition_view %26 : partition_view<tile=(4), tensor_view<?xf32, strides=[1]>>
                    %61 = constant <i64: 0> : tile<i64>
                    %62 = trunci %61 : tile<i64> -> tile<i32>
                    %63 = constant <i32: 4> : tile<i32>
                    %64 = divi %62, %63 unsigned : tile<i32>
                    %65, %66 = load_view_tko weak %60[%64] token = %59 : partition_view<tile=(4), tensor_view<?xf32, \
                        strides=[1]>>, tile<i32> -> tile<4xf32>, token
                    %67 = join_tokens %58, %66 : token
                    %68 = make_partition_view %30 : partition_view<tile=(4), tensor_view<?xf32, strides=[1]>>
                    %69 = constant <i64: 0> : tile<i64>
                    %70 = trunci %69 : tile<i64> -> tile<i32>
                    %71 = constant <i32: 4> : tile<i32>
                    %72 = divi %70, %71 unsigned : tile<i32>
                    %73 = store_view_tko weak %65, %68[%72] token = %67 : tile<4xf32>, partition_view<tile=(4), \
                        tensor_view<?xf32, strides=[1]>>, tile<i32> -> token
                    return
                  }
                }
            "},
        );

        // A condition over scalars yields the result of the selected branch.
        let call = KernelCallOperation::new(
            Grid::new(vec![]).unwrap(),
            vec![
                KernelParameter::whole_array(ArrayType::scalar(DataType::Boolean), KernelParameterAccess::ReadOnly)
                    .unwrap(),
                KernelParameter::whole_array(ArrayType::scalar(DataType::I32), KernelParameterAccess::ReadOnly)
                    .unwrap(),
                KernelParameter::whole_array(ArrayType::scalar(DataType::I32), KernelParameterAccess::WriteOnly)
                    .unwrap(),
            ],
        )
        .unwrap();
        let definition: KernelDefinition = KernelDefinition::trace(call, |(references, _)| {
            let predicate = references[0].read()?;
            let value = references[1].read()?;
            let output = predicate.condition(|value| value.neg(), Ok, value)?;
            references[2].write(&output)
        })
        .unwrap();

        for (predicate, expected) in [(true, -7i32), (false, 7)] {
            let inputs = vec![Array::scalar(predicate).unwrap(), Array::scalar(7i32).unwrap()];
            assert_eq!(definition.interpret(inputs, 1), Ok(vec![Array::scalar(expected).unwrap()]));
        }

        assert_eq!(
            lowered(&definition).text(),
            indoc! {"
                cuda_tile.module @ryft {
                  entry @ryft_cutile_kernel(%0: tile<ptr<i1>>, %1: tile<i32>, %2: tile<i32>, %3: tile<ptr<i32>>, \
                      %4: tile<i32>, %5: tile<i32>, %6: tile<ptr<i32>>, %7: tile<i32>, %8: tile<i32>) {
                    %9 = make_token : token
                    %10 = assume bounded<0, ?>, %1 : tile<i32>
                    %11 = assume div_by<16>, %0 : tile<ptr<i1>>
                    %12 = make_tensor_view %11, shape = [%10], strides = [1] : \
                        tile<i32> -> tensor_view<?xi1, strides=[1]>
                    %13 = assume bounded<0, ?>, %4 : tile<i32>
                    %14 = assume div_by<16>, %3 : tile<ptr<i32>>
                    %15 = make_tensor_view %14, shape = [%13], strides = [1] : \
                        tile<i32> -> tensor_view<?xi32, strides=[1]>
                    %16 = assume bounded<0, ?>, %7 : tile<i32>
                    %17 = assume div_by<16>, %6 : tile<ptr<i32>>
                    %18 = make_tensor_view %17, shape = [%16], strides = [1] : \
                        tile<i32> -> tensor_view<?xi32, strides=[1]>
                    %19 = constant <i32: 0> : tile<i32>
                    %20 = make_partition_view %12 : partition_view<tile=(1), tensor_view<?xi1, strides=[1]>>
                    %21, %22 = load_view_tko weak %20[%19] token = %9 : \
                        partition_view<tile=(1), tensor_view<?xi1, strides=[1]>>, tile<i32> -> tile<1xi1>, token
                    %23 = join_tokens %9, %22 : token
                    %24 = reshape %21 : tile<1xi1> -> tile<i1>
                    %25 = constant <i32: 0> : tile<i32>
                    %26 = make_partition_view %15 : partition_view<tile=(1), tensor_view<?xi32, strides=[1]>>
                    %27, %28 = load_view_tko weak %26[%25] token = %9 : \
                        partition_view<tile=(1), tensor_view<?xi32, strides=[1]>>, tile<i32> -> tile<1xi32>, token
                    %29 = join_tokens %23, %28 : token
                    %30 = reshape %27 : tile<1xi32> -> tile<i32>
                    %32 = if %24 -> (tile<i32>) {
                      %31 = negi %30 {overflow = 0} : tile<i32>
                      yield %31 : tile<i32>
                    } else {
                      yield %30 : tile<i32>
                    }
                    %33 = constant <i32: 0> : tile<i32>
                    %34 = reshape %32 : tile<i32> -> tile<1xi32>
                    %35 = make_partition_view %18 : partition_view<tile=(1), tensor_view<?xi32, strides=[1]>>
                    %36 = store_view_tko weak %34, %35[%33] token = %29 : \
                        tile<1xi32>, partition_view<tile=(1), tensor_view<?xi32, strides=[1]>>, tile<i32> -> token
                    return
                  }
                }
            "},
        );
    }

    #[test]
    fn test_lower_condition_unreachable() {
        #[kernel(crate = "ryft_kernels")]
        fn sum(
            #[input(data_type = I64, rank = 0)] input: &Array,
            #[output(data_type = I64, shape = [])] output: &mut Array,
        ) {
            let skipped = input.load();
            let mut total = zeros::<i64>([]);
            for index in 1..1 {
                let quotient = 7 / index;
                if index != skipped {
                    total += quotient;
                }
            }
            output.store(total);
        }

        // The loop never runs, so neither its index nor the quotient passed to the branch has any possible value.
        let definition = sum::definition(&ArrayType::scalar(DataType::I64)).unwrap();
        let inputs = vec![Array::scalar(0i64).unwrap()];
        assert_eq!(definition.interpret(inputs, 1), Ok(vec![Array::scalar(0i64).unwrap()]));
        assert_eq!(lowered(&definition).grid(), [1, 1, 1]);
    }

    #[test]
    fn test_lower_condition_dimension_and_reference_outputs() {
        // A condition can return dimension values and pass unchanged reference views through statically.
        let call = KernelCallOperation::from_windows(
            Grid::new(vec![GridAxis::sequential(8usize)]).unwrap(),
            vec![
                (ArrayType::scalar(DataType::Boolean), KernelParameterAccess::ReadOnly, ParameterWindow::WholeArray),
                (ArrayType::scalar(DataType::I64), KernelParameterAccess::WriteOnly, ParameterWindow::WholeArray),
            ],
            vec![],
        )
        .unwrap();
        let body_types = call.body_input_types();
        let reference_type = body_types[1].clone();
        let coordinate_type = body_types[2].clone();
        let build_branch = |write_constant: i64| {
            let mut branch = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
            let destination = branch.add_input(reference_type.clone());
            let coordinate = branch.add_input(coordinate_type.clone());
            let constant = branch.add_constant(ArrayIrValue::Array(Array::scalar(write_constant).unwrap()));
            branch
                .add_instruction(ReferenceWriteOperation::new(), vec![], vec![destination, constant], None)
                .unwrap();
            branch
                .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(
                    vec![coordinate, destination],
                    vec![Placeholder; 2],
                    vec![Placeholder; 2],
                )
                .unwrap()
        };

        let then_branch = build_branch(10);
        let else_branch = build_branch(20);

        let mut entry = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
        let inputs = body_types.into_iter().map(|r#type| entry.add_input(r#type)).collect::<Vec<_>>();
        let predicate = entry.add_instruction(ReferenceReadOperation::new(), vec![], vec![inputs[0]], None).unwrap()[0];
        let then_id = entry.import_region(then_branch.entry_region_ref());
        let else_id = entry.import_region(else_branch.entry_region_ref());
        let conditioned = entry
            .add_instruction(
                ArrayIrOperation::Condition(ConditionOperation::new()),
                vec![then_id, else_id],
                vec![predicate, inputs[1], inputs[2]],
                None,
            )
            .unwrap()
            .to_vec();

        let scalar = entry
            .add_instruction(
                ArrayIrOperation::DimensionToScalar(DimensionToScalarOperation),
                vec![],
                vec![conditioned[0]],
                None,
            )
            .unwrap()[0];
        entry
            .add_instruction(ReferenceWriteOperation::new(), vec![], vec![conditioned[1], scalar], None)
            .unwrap();

        let definition =
            KernelDefinition::new(call, entry.build(vec![], vec![Placeholder; 3], vec![]).unwrap()).unwrap();
        assert_eq!(
            lowered(&definition).text(),
            indoc! {"
                cuda_tile.module @ryft {
                  entry @ryft_cutile_kernel(%0: tile<ptr<i1>>, %1: tile<i32>, %2: tile<i32>, %3: tile<ptr<i64>>, \
                      %4: tile<i32>, %5: tile<i32>) {
                    %6 = make_token : token
                    %7 = assume bounded<0, ?>, %1 : tile<i32>
                    %8 = assume div_by<16>, %0 : tile<ptr<i1>>
                    %9 = make_tensor_view %8, shape = [%7], strides = [1] : tile<i32> -> tensor_view<?xi1, strides=[1]>
                    %10 = assume bounded<0, ?>, %4 : tile<i32>
                    %11 = assume div_by<16>, %3 : tile<ptr<i64>>
                    %12 = make_tensor_view %11, shape = [%10], strides = [1] : \
                        tile<i32> -> tensor_view<?xi64, strides=[1]>
                    %13 = constant <i32: 8> : tile<i32>
                    %14 = constant <i32: 0> : tile<i32>
                    %15 = constant <i32: 1> : tile<i32>
                    %16 = constant <i32: 0> : tile<i32>
                    %17 = make_partition_view %9 : partition_view<tile=(1), tensor_view<?xi1, strides=[1]>>
                    %18 = constant <i32: 0> : tile<i32>
                    %19 = make_partition_view %12 : partition_view<tile=(1), tensor_view<?xi64, strides=[1]>>
                    %42, %43 = for %20 in (%14 to %13, step %15) : \
                        tile<i32> iter_values(%21 = %6, %22 = %6) -> (token, token) {
                      %23 = exti %20 signed : tile<i32> -> tile<i64>
                      %24, %25 = load_view_tko weak %17[%16] token = %22 : \
                          partition_view<tile=(1), tensor_view<?xi1, strides=[1]>>, tile<i32> -> tile<1xi1>, token
                      %26 = join_tokens %21, %25 : token
                      %27 = reshape %24 : tile<1xi1> -> tile<i1>
                      %38, %39 = if %27 -> (tile<i64>, token) {
                        %28 = constant <i64: 10> : tile<i64>
                        %29 = constant <i32: 0> : tile<i32>
                        %30 = reshape %28 : tile<i64> -> tile<1xi64>
                        %31 = make_partition_view %12 : partition_view<tile=(1), tensor_view<?xi64, strides=[1]>>
                        %32 = store_view_tko weak %30, %31[%29] token = %26 : \
                            tile<1xi64>, partition_view<tile=(1), tensor_view<?xi64, strides=[1]>>, tile<i32> -> token
                        yield %23, %32 : tile<i64>, token
                      } else {
                        %33 = constant <i64: 20> : tile<i64>
                        %34 = constant <i32: 0> : tile<i32>
                        %35 = reshape %33 : tile<i64> -> tile<1xi64>
                        %36 = make_partition_view %12 : partition_view<tile=(1), tensor_view<?xi64, strides=[1]>>
                        %37 = store_view_tko weak %35, %36[%34] token = %26 : \
                            tile<1xi64>, partition_view<tile=(1), tensor_view<?xi64, strides=[1]>>, tile<i32> -> token
                        yield %23, %37 : tile<i64>, token
                      }
                      %40 = reshape %38 : tile<i64> -> tile<1xi64>
                      %41 = store_view_tko weak %40, %19[%18] token = %39 : \
                          tile<1xi64>, partition_view<tile=(1), tensor_view<?xi64, strides=[1]>>, tile<i32> -> token
                      continue %41, %41 : token, token
                    }
                    return
                  }
                }
            "},
        );
    }

    #[test]
    fn test_lower_condition_reference_windows() {
        let empty_definition = empty_grid_kernel(vec![]);
        let empty_kernel = empty_definition.verify().unwrap();
        let reference_type = ArrayIrType::Reference(ReferenceType::new(ArrayType::scalar(DataType::I64)));
        let select_branch = |index: usize| {
            let mut branch = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
            let first = branch.add_input(reference_type.clone());
            let second = branch.add_input(reference_type.clone());
            branch
                .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(
                    vec![if index == 0 { first } else { second }],
                    vec![Placeholder; 2],
                    vec![Placeholder],
                )
                .unwrap()
        };

        let first_branch = select_branch(0);
        let second_branch = select_branch(1);
        let mut mismatched = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
        let predicate = mismatched.add_input(ArrayIrType::Array(ArrayType::scalar(DataType::Boolean)));
        let first = mismatched.add_input(reference_type.clone());
        let second = mismatched.add_input(reference_type);
        let first_id = mismatched.import_region(first_branch.entry_region_ref());
        let second_id = mismatched.import_region(second_branch.entry_region_ref());
        let selected = mismatched
            .add_instruction(
                ArrayIrOperation::Condition(ConditionOperation::new()),
                vec![first_id, second_id],
                vec![predicate, first, second],
                None,
            )
            .unwrap()[0];

        let mismatched = mismatched
            .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(
                vec![selected],
                vec![Placeholder; 3],
                vec![Placeholder],
            )
            .unwrap();

        assert!(matches!(
            empty_lowering(10).region(
                ScalarFacts::new(mismatched.entry_region_ref()),
                &[Value::Expression(Expression::TRUE), reference_window(0), reference_window(1)],
                &empty_kernel,
            )
            .map_err(Error::into_cause),
            Err(Error::Unsupported { operation: "condition", reason })
                if reason == "branch reference outputs must denote the same window",
        ));
    }

    #[test]
    fn test_lower_condition_batched_predicate() {
        let empty_definition = empty_grid_kernel(vec![]);
        let empty_kernel = empty_definition.verify().unwrap();
        let empty_branch = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new()
            .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(vec![], vec![], vec![])
            .unwrap();
        let mut batched = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
        let batched_predicate = batched.add_input(ArrayIrType::Array(ArrayType::new_static(DataType::Boolean, [2])));
        let then_empty = batched.import_region(empty_branch.entry_region_ref());
        let else_empty = batched.import_region(empty_branch.entry_region_ref());

        // Core requires a scalar predicate. Build the malformed region explicitly to check the lowering guard.
        batched.add_instruction_unchecked(Instruction::new(
            KernelOperation::Portable(ArrayIrOperation::Condition(ConditionOperation::new())),
            vec![batched_predicate],
            vec![],
            vec![then_empty, else_empty],
        ));
        let batched = batched
            .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(vec![], vec![Placeholder], vec![])
            .unwrap();

        let (function, arguments) = Function::new(vec![tile(&[2], ScalarType::I1)]);
        let mut lowering = Lowering { function, ..empty_lowering(10) };
        assert!(matches!(
            lowering.region(
                ScalarFacts::new(batched.entry_region_ref()),
                &[Value::computed(arguments[0])],
                &empty_kernel,
            )
            .map_err(Error::into_cause),
            Err(Error::Unsupported { operation: "condition", reason })
                if reason == "batched predicates require per item masking",
        ));
    }

    #[test]
    fn test_lower_while() {
        // Three iterations multiply the carried value by the scale and add the offset, which becomes one fused
        // operation, then store the result and carry what a load of it returns. The offset and the scale are read once
        // before the loop, which carries the three arrays and the memory token.
        let r#type = ArrayType::new_static(DataType::F32, [4]);
        let parameters = vec![
            whole(&r#type, KernelParameterAccess::ReadOnly),
            whole(&r#type, KernelParameterAccess::ReadOnly),
            whole(&r#type, KernelParameterAccess::ReadWrite),
        ];

        let operation = KernelCallOperation::from_windows(Grid::new(vec![]).unwrap(), parameters, vec![]).unwrap();
        let definition: KernelDefinition = KernelDefinition::trace(operation, |(references, _)| {
            let context = references[0].context();
            let inputs =
                vec![references[2].read()?, references[0].read()?, references[1].read()?, references[2].clone()];
            context.for_loop(0..3, None, inputs, |_, values: Vec<NestedTracer>| {
                let context = values[0].context();
                let scaled = context
                    .bind(ArrayIrOperation::from(ArrayOperation::Mul(MulOperation::new())), vec![], &values[..2])?
                    .remove(0);
                let updated = context
                    .bind(
                        ArrayIrOperation::from(ArrayOperation::Add(AddOperation::new())),
                        vec![],
                        &[scaled, values[2].clone()],
                    )?
                    .remove(0);
                values[3].write(&updated)?;
                Ok(vec![values[3].read()?, values[1].clone(), values[2].clone(), values[3].clone()])
            })?;
            Ok(())
        })
        .unwrap();

        let scale = Array::vector(vec![2f32, 2.0, 0.5, 1.0]).unwrap();
        let offset = Array::vector(vec![1f32, 0.0, 0.0, -1.0]).unwrap();
        let initial = Array::vector(vec![1f32, 3.0, 8.0, 0.0]).unwrap();
        let expected = Array::vector(vec![15f32, 24.0, 1.0, -3.0]).unwrap();
        assert_eq!(definition.interpret(vec![scale, offset, initial], 1), Ok(vec![expected]));
        assert_eq!(
            lowered(&definition).text(),
            indoc! {"
                cuda_tile.module @ryft {
                  entry @ryft_cutile_kernel(%0: tile<ptr<f32>>, %1: tile<i32>, %2: tile<i32>, %3: tile<ptr<f32>>, %4: \
                      tile<i32>, %5: tile<i32>, %6: tile<ptr<f32>>, %7: tile<i32>, %8: tile<i32>) {
                    %9 = make_token : token
                    %10 = assume div_by<4>, %1 : tile<i32>
                    %11 = assume div_by<4>, %4 : tile<i32>
                    %12 = assume div_by<4>, %7 : tile<i32>
                    %13 = assume bounded<0, ?>, %10 : tile<i32>
                    %14 = assume div_by<4>, %13 : tile<i32>
                    %15 = assume div_by<16>, %0 : tile<ptr<f32>>
                    %16 = make_tensor_view %15, shape = [%14], strides = [1] : tile<i32> -> tensor_view<?xf32, \
                        strides=[1]>
                    %17 = assume bounded<0, ?>, %11 : tile<i32>
                    %18 = assume div_by<4>, %17 : tile<i32>
                    %19 = assume div_by<16>, %3 : tile<ptr<f32>>
                    %20 = make_tensor_view %19, shape = [%18], strides = [1] : tile<i32> -> tensor_view<?xf32, \
                        strides=[1]>
                    %21 = assume bounded<0, ?>, %12 : tile<i32>
                    %22 = assume div_by<4>, %21 : tile<i32>
                    %23 = assume div_by<16>, %6 : tile<ptr<f32>>
                    %24 = make_tensor_view %23, shape = [%22], strides = [1] : tile<i32> -> tensor_view<?xf32, \
                        strides=[1]>
                    %25 = make_partition_view %24 : partition_view<tile=(4), tensor_view<?xf32, strides=[1]>>
                    %26 = constant <i64: 0> : tile<i64>
                    %27 = trunci %26 : tile<i64> -> tile<i32>
                    %28 = constant <i32: 4> : tile<i32>
                    %29 = divi %27, %28 unsigned : tile<i32>
                    %30, %31 = load_view_tko weak %25[%29] token = %9 : partition_view<tile=(4), tensor_view<?xf32, \
                        strides=[1]>>, tile<i32> -> tile<4xf32>, token
                    %32 = join_tokens %9, %31 : token
                    %33 = make_partition_view %16 : partition_view<tile=(4), tensor_view<?xf32, strides=[1]>>
                    %34 = constant <i64: 0> : tile<i64>
                    %35 = trunci %34 : tile<i64> -> tile<i32>
                    %36 = constant <i32: 4> : tile<i32>
                    %37 = divi %35, %36 unsigned : tile<i32>
                    %38, %39 = load_view_tko weak %33[%37] token = %9 : partition_view<tile=(4), tensor_view<?xf32, \
                        strides=[1]>>, tile<i32> -> tile<4xf32>, token
                    %40 = join_tokens %32, %39 : token
                    %41 = make_partition_view %20 : partition_view<tile=(4), tensor_view<?xf32, strides=[1]>>
                    %42 = constant <i64: 0> : tile<i64>
                    %43 = trunci %42 : tile<i64> -> tile<i32>
                    %44 = constant <i32: 4> : tile<i32>
                    %45 = divi %43, %44 unsigned : tile<i32>
                    %46, %47 = load_view_tko weak %41[%45] token = %9 : partition_view<tile=(4), tensor_view<?xf32, \
                        strides=[1]>>, tile<i32> -> tile<4xf32>, token
                    %48 = join_tokens %40, %47 : token
                    %49 = constant <i32: 3> : tile<i32>
                    %50 = constant <i32: 0> : tile<i32>
                    %51 = constant <i32: 1> : tile<i32>
                    %52 = make_partition_view %24 : partition_view<tile=(4), tensor_view<?xf32, strides=[1]>>
                    %53 = constant <i64: 0> : tile<i64>
                    %54 = trunci %53 : tile<i64> -> tile<i32>
                    %55 = constant <i32: 4> : tile<i32>
                    %56 = divi %54, %55 unsigned : tile<i32>
                    %57 = make_partition_view %24 : partition_view<tile=(4), tensor_view<?xf32, strides=[1]>>
                    %58 = constant <i64: 0> : tile<i64>
                    %59 = trunci %58 : tile<i64> -> tile<i32>
                    %60 = constant <i32: 4> : tile<i32>
                    %61 = divi %59, %60 unsigned : tile<i32>
                    %72, %73, %74, %75 = for %62 in (%50 to %49, step %51) : tile<i32> iter_values(%63 = %30, %64 = \
                        %38, %65 = %46, %66 = %48) -> (tile<4xf32>, tile<4xf32>, tile<4xf32>, token) {
                      %67 = fma %63, %64, %65 : tile<4xf32>
                      %68 = store_view_tko weak %67, %52[%56] token = %66 \
                          optimization_hints = #cuda_tile.optimization_hints<default = {allow_tma = false}> : \
                          tile<4xf32>, partition_view<tile=(4), tensor_view<?xf32, strides=[1]>>, tile<i32> -> token
                      %69, %70 = load_view_tko weak %57[%61] token = %68 : partition_view<tile=(4), tensor_view<?xf32, \
                          strides=[1]>>, tile<i32> -> tile<4xf32>, token
                      %71 = join_tokens %68, %70 : token
                      continue %69, %64, %65, %71 : tile<4xf32>, tile<4xf32>, tile<4xf32>, token
                    }
                    return
                  }
                }
            "},
        );
    }

    #[test]
    fn test_lower_while_induction() {
        let define = |start: Option<i64>, end: i64, checked: bool| {
            let scalar = ArrayType::scalar(DataType::I64);
            let parameters =
                vec![whole(&scalar, KernelParameterAccess::ReadOnly), whole(&scalar, KernelParameterAccess::WriteOnly)];
            let call = KernelCallOperation::from_windows(Grid::empty(), parameters, vec![]).unwrap();
            KernelDefinition::trace(call, |(references, _)| {
                let context = references[0].context();
                let input = references[0].read()?;
                let index = match start {
                    Some(start) => context.lift(ArrayIrValue::Array(Array::scalar(start)?))?,
                    None => input.clone(),
                };
                let outputs = context.while_loop(
                    2,
                    None,
                    vec![input, index],
                    |condition, state| {
                        let end = condition.lift(ArrayIrValue::Array(Array::scalar(end)?))?;
                        let compare = ArrayOperation::Compare(CompareOperation::new(ComparisonDirection::LessThan));
                        let predicate =
                            condition.bind(ArrayIrOperation::from(compare), vec![], &[state[1].clone(), end])?;
                        if checked {
                            condition.bind(AssertOperation::<ArrayIrType>::new("index"), vec![], &predicate)?;
                        }
                        Ok(predicate[0].clone())
                    },
                    |body, state| {
                        let total = body.bind(ArrayIrOperation::from(AddOperation::new()), vec![], &state)?;
                        let one = body.lift(ArrayIrValue::Array(Array::scalar(1i64)?))?;
                        let next =
                            body.bind(ArrayIrOperation::from(AddOperation::new()), vec![], &[state[1].clone(), one])?;
                        Ok(vec![total[0].clone(), next[0].clone()])
                    },
                )?;

                // Consume both the total and the final index, which need not equal the condition's upper bound.
                let result = context.bind(ArrayIrOperation::from(AddOperation::new()), vec![], &outputs)?;
                references[1].write(&result[0])
            })
            .unwrap()
        };

        let input = Array::scalar(7i64).unwrap();

        // Truncating the loop at two steps and starting beyond its upper bound both change the final index.
        for (limit, trips, end, result) in [(9, 2, 5, 19i64), (1, 0, 3, 10)] {
            let definition = define(Some(3), limit, false);
            assert_eq!(definition.interpret(vec![input.clone()], 1), Ok(vec![Array::scalar(result).unwrap()]));
            assert_eq!(
                slice_body(lowered(&definition).text(), 0),
                format!(
                    indoc! {"
                        %1 = constant <i32: {}> : tile<i32>
                        %2 = constant <i32: 0> : tile<i32>
                        %3 = constant <i32: 1> : tile<i32>
                        %4 = constant <i64: 3> : tile<i64>
                        %5 = for %6 in (%2 to %1, step %3) : tile<i32> iter_values(%7 = %0) -> (tile<i64>) {{
                          %8 = exti %6 signed : tile<i32> -> tile<i64>
                          %9 = addi %8, %4 : tile<i64>
                          %10 = addi %7, %9 : tile<i64>
                          continue %10 : tile<i64>
                        }}
                        %11 = constant <i64: {}> : tile<i64>
                        %12 = addi %5, %11 : tile<i64>
                    "},
                    trips, end,
                ),
            );
        }

        let dynamic = define(None, 8, false);
        assert_eq!(dynamic.interpret(vec![input], 1), Ok(vec![Array::scalar(22i64).unwrap()]));
        assert_eq!(lowered(&dynamic).text().matches(" = if ").count(), 2);

        // An additional predicate effect must still reach normal admission even for a static trip count.
        let checked = define(Some(3), 9, true);
        assert_eq!(rejection(&checked), ("assert", "runtime assertions require native failure propagation".into()));
    }

    #[test]
    fn test_lower_while_runtime_limit() {
        #[kernel(crate = "ryft_kernels")]
        fn sum(
            #[input(data_type = U32, rank = 0)] limit: &Array,
            #[output(data_type = U32, shape = [])] output: &mut Array,
        ) {
            let count = limit.load();
            let mut total = zeros::<u32>([]);
            let mut index = 0u32;

            #[bound(4)]
            while index < count {
                total += index;
                index += 1u32;
            }

            output.store(total + index);
        }

        // The result includes the final counter even when the loop stops at its bound.
        let scalar = ArrayType::scalar(DataType::U32);
        let definition = sum::definition(&scalar).unwrap();
        for (limit, expected) in [(0u32, 0u32), (3, 6), (4, 10), (u32::MAX, 10)] {
            let input = Array::scalar(limit).unwrap();
            assert_eq!(definition.interpret(vec![input], 1), Ok(vec![Array::scalar(expected).unwrap()]));
        }

        assert_eq!(
            slice_body(lowered(&definition).text(), 0),
            indoc! {"
                %1 = constant <i32: 0> : tile<i32>
                %2 = constant <i32: 4> : tile<i32>
                %3 = constant <i32: 0> : tile<i32>
                %4 = constant <i32: 1> : tile<i32>
                %5 = mini %0, %2 unsigned : tile<i32>
                %6 = for %7 in (%3 to %5, step %4) : tile<i32> iter_values(%8 = %1) -> (tile<i32>) {
                  %9 = assume bounded<0, ?>, %7 : tile<i32>
                  %10 = addi %8, %9 : tile<i32>
                  continue %10 : tile<i32>
                }
                %11 = addi %6, %5 : tile<i32>
            "},
        );
    }

    #[test]
    fn test_lower_while_changing_limit() {
        #[kernel(crate = "ryft_kernels")]
        fn meet(
            #[input(data_type = U32, rank = 0)] limit: &Array,
            #[output(data_type = U32, shape = [])] output: &mut Array,
        ) {
            let mut end = limit.load();
            let mut index = 0u32;

            #[bound(4)]
            while index < end {
                index += 1u32;
                end -= 1u32;
            }

            output.store(index);
        }

        // The two counters meet before either the original limit or the iteration bound.
        let definition = meet::definition(&ArrayType::scalar(DataType::U32)).unwrap();
        assert_eq!(definition.interpret(vec![Array::scalar(4u32).unwrap()], 1), Ok(vec![Array::scalar(2u32).unwrap()]));

        let module = lowered(&definition);
        assert_eq!(module.text().matches(" = mini ").count(), 0);
        assert_eq!(module.text().matches(" = if ").count(), 2);
    }

    #[test]
    fn test_lower_while_non_unit_step() {
        #[kernel(crate = "ryft_kernels")]
        fn stride(
            #[input(data_type = U32, rank = 0)] limit: &Array,
            #[output(data_type = U32, shape = [])] output: &mut Array,
        ) {
            let count = limit.load();
            let mut index = 0u32;

            #[bound(4)]
            while index < count {
                index += 2u32;
            }

            output.store(index);
        }

        // The counter steps past the limit, so neither the limit nor the trip count gives its final value.
        let definition = stride::definition(&ArrayType::scalar(DataType::U32)).unwrap();
        assert_eq!(definition.interpret(vec![Array::scalar(5u32).unwrap()], 1), Ok(vec![Array::scalar(6u32).unwrap()]));

        let module = lowered(&definition);
        assert_eq!(module.text().matches(" = mini ").count(), 0);
        assert_eq!(module.text().matches(" = if ").count(), 2);
    }

    #[test]
    fn test_lower_while_accumulating_product() {
        #[kernel(crate = "ryft_kernels")]
        fn products(
            #[input(data_type = BF16, rank = 2)] left: &Array,
            #[input(data_type = BF16, rank = 2)] right: &Array,
            #[input(data_type = U32, rank = 0)] limit: &Array,
            #[output(data_type = F32, shape = [2, 2])] output: &mut Array,
        ) {
            let rows = left.load();
            let columns = right.load();
            let count = limit.load();
            let mut total = zeros::<f32>([2, 2]);
            let mut scaled = zeros::<f32>([2, 2]);
            let mut index = 0u32;

            #[bound(4)]
            while index < count {
                total += rows.dot::<f32>(columns);
                scaled = scaled * 0.5 + rows.dot::<f32>(columns);
                index += 1u32;
            }

            output.store(total + scaled);
        }

        let matrix = ArrayType::new_static(DataType::BF16, [2, 2]);
        let definition = products::definition(&matrix, &matrix, &ArrayType::scalar(DataType::U32)).unwrap();

        // Only the first product accumulates into the carried sum. Scaling the other sum first keeps its product
        // separate, so the elementwise multiply and addition can fuse instead.
        assert_eq!(
            slice_body(lowered(&definition).text(), 2),
            indoc! {"
                %3 = constant <f32: 0.0> : tile<2x2xf32>
                %4 = constant <f32: 0.0> : tile<2x2xf32>
                %5 = constant <i32: 4> : tile<i32>
                %6 = constant <i32: 0> : tile<i32>
                %7 = constant <i32: 1> : tile<i32>
                %8 = mini %2, %5 unsigned : tile<i32>
                %9 = constant <i32: 1056964608> : tile<i32>
                %10 = bitcast %9 : tile<i32> -> tile<f32>
                %11 = reshape %10 : tile<f32> -> tile<1x1xf32>
                %12 = broadcast %11 : tile<1x1xf32> -> tile<2x2xf32>
                %13 = constant <f32: 0.0> : tile<2x2xf32>
                %14, %15, %16, %17 = for %18 in (%6 to %8, step %7) : tile<i32> iter_values(%19 = %0, %20 = %1, %21 = \
                    %3, %22 = %4) -> (tile<2x2xbf16>, tile<2x2xbf16>, tile<2x2xf32>, tile<2x2xf32>) {
                  %23 = mmaf %19, %20, %21 : tile<2x2xbf16>, tile<2x2xbf16>, tile<2x2xf32>
                  %24 = mmaf %19, %20, %13 : tile<2x2xbf16>, tile<2x2xbf16>, tile<2x2xf32>
                  %25 = fma %22, %12, %24 : tile<2x2xf32>
                  continue %19, %20, %23, %25 : tile<2x2xbf16>, tile<2x2xbf16>, tile<2x2xf32>, tile<2x2xf32>
                }
                %26 = addf %16, %17 : tile<2x2xf32>
            "},
        );
    }

    #[test]
    fn test_lower_while_invariant_product() {
        #[kernel(crate = "ryft_kernels")]
        fn sum(
            #[input(data_type = F32, rank = 0)] left: &Array,
            #[input(data_type = F32, rank = 0)] right: &Array,
            #[input(data_type = F32, rank = 0)] initial: &Array,
            #[output(data_type = F32, shape = [])] result: &mut Array,
        ) {
            let product = left.load() * right.load();
            let mut total = initial.load();
            for _step in 0..1 {
                total += product;
            }
            result.store(total);
        }

        // The product overflows before the first iteration. Contraction could make the first sum finite.
        let scalar = ArrayType::scalar(DataType::F32);
        let definition = sum::definition(&scalar, &scalar, &scalar).unwrap();
        let inputs = [f32::MAX, 2.0, -f32::MAX].map(|value| Array::scalar(value).unwrap());
        assert_eq!(definition.interpret(inputs.into(), 1), Ok(vec![Array::scalar(f32::INFINITY).unwrap()]));

        let module = lowered(&definition);
        assert_eq!(module.text().matches(" = mulf ").count(), 1);
        assert_eq!(module.text().matches(" = addf ").count(), 1);
        assert_eq!(module.text().matches(" = fma ").count(), 0);
    }

    #[test]
    fn test_lower_while_empty_body() {
        let call = KernelCallOperation::new(
            Grid::new(vec![]).unwrap(),
            vec![
                KernelParameter::whole_array(ArrayType::scalar(DataType::Boolean), KernelParameterAccess::ReadOnly)
                    .unwrap(),
            ],
        )
        .unwrap();
        let reference_type = call.body_input_types()[0].clone();
        let mut condition = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
        let reference = condition.add_input(reference_type.clone());
        let predicate =
            condition.add_instruction(ReferenceReadOperation::new(), vec![], vec![reference], None).unwrap()[0];
        let condition = condition
            .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(
                vec![predicate],
                vec![Placeholder],
                vec![Placeholder],
            )
            .unwrap();

        let mut body = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
        let reference = body.add_input(reference_type.clone());
        let body = body
            .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(
                vec![reference],
                vec![Placeholder],
                vec![Placeholder],
            )
            .unwrap();

        let mut entry = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
        let reference = entry.add_input(reference_type);
        let condition = entry.import_region(condition.entry_region_ref());
        let body = entry.import_region(body.entry_region_ref());
        entry
            .add_instruction(
                ArrayIrOperation::While(WhileOperation::new().with_iteration_bound(1).unwrap()),
                vec![condition, body],
                vec![reference],
                None,
            )
            .unwrap();

        let entry = entry.build(vec![], vec![Placeholder], vec![]).unwrap();
        let definition = KernelDefinition::new(call, entry).unwrap();
        assert_eq!(
            lowered(&definition).text(),
            indoc! {"
                cuda_tile.module @ryft {
                  entry @ryft_cutile_kernel(%0: tile<ptr<i1>>, %1: tile<i32>, %2: tile<i32>) {
                    return
                  }
                }
            "},
        );
    }

    #[test]
    fn test_lower_while_limits() {
        for (r#type, bound, reason) in [
            (ArrayType::new_static(DataType::Boolean, [2]), 1, "batched predicates require per item masking"),
            (
                ArrayType::scalar(DataType::Boolean),
                i32::MAX as usize + 1,
                "iteration bound exceeds signed 32-bit indexing",
            ),
        ] {
            let call = KernelCallOperation::new(
                Grid::empty(),
                vec![
                    KernelParameter::whole_array(r#type.clone(), KernelParameterAccess::ReadOnly).unwrap(),
                    KernelParameter::whole_array(r#type.clone(), KernelParameterAccess::WriteOnly).unwrap(),
                ],
            )
            .unwrap();
            let mut identity = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
            let value = identity.add_input(ArrayIrType::Array(r#type));
            let identity = identity
                .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(
                    vec![value],
                    vec![Placeholder],
                    vec![Placeholder],
                )
                .unwrap();

            let mut entry = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
            let inputs = call.body_input_types().into_iter().map(|r#type| entry.add_input(r#type)).collect::<Vec<_>>();
            let value = entry.add_instruction(ReferenceReadOperation::new(), vec![], vec![inputs[0]], None).unwrap()[0];
            let condition = entry.import_region(identity.entry_region_ref());
            let body = entry.import_region(identity.entry_region_ref());
            let result = entry
                .add_instruction(
                    ArrayIrOperation::While(WhileOperation::new().with_iteration_bound(bound).unwrap()),
                    vec![condition, body],
                    vec![value],
                    None,
                )
                .unwrap()[0];
            entry
                .add_instruction(ReferenceWriteOperation::new(), vec![], vec![inputs[1], result], None)
                .unwrap();

            let definition =
                KernelDefinition::new(call, entry.build(vec![], vec![Placeholder; 2], vec![]).unwrap()).unwrap();
            assert_eq!(rejection(&definition), ("while", reason.to_owned()));
        }
    }

    #[test]
    fn test_lower_while_reference_windows() {
        let empty_definition = empty_grid_kernel(vec![]);
        let empty_kernel = empty_definition.verify().unwrap();
        let reference_type = ArrayIrType::Reference(ReferenceType::new(ArrayType::scalar(DataType::F32)));
        let mut carry_condition = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
        carry_condition.add_input(reference_type.clone());
        carry_condition.add_input(reference_type.clone());
        let always_true = carry_condition.add_constant(ArrayIrValue::Array(Array::scalar(true).unwrap()));
        let carry_condition = carry_condition
            .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(
                vec![always_true],
                vec![Placeholder; 2],
                vec![Placeholder],
            )
            .unwrap();

        let mut swapped_body = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
        let first = swapped_body.add_input(reference_type.clone());
        let second = swapped_body.add_input(reference_type.clone());
        let swapped_body = swapped_body
            .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(
                vec![second, first],
                vec![Placeholder; 2],
                vec![Placeholder; 2],
            )
            .unwrap();

        let mut mismatched_while = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
        let first = mismatched_while.add_input(reference_type.clone());
        let second = mismatched_while.add_input(reference_type);
        let condition_id = mismatched_while.import_region(carry_condition.entry_region_ref());
        let body_id = mismatched_while.import_region(swapped_body.entry_region_ref());
        mismatched_while
            .add_instruction(
                ArrayIrOperation::While(WhileOperation::new().with_iteration_bound(1).unwrap()),
                vec![condition_id, body_id],
                vec![first, second],
                None,
            )
            .unwrap();

        let mismatched_while = mismatched_while
            .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(vec![], vec![Placeholder; 2], vec![])
            .unwrap();
        assert!(matches!(
            empty_lowering(10).region(
                ScalarFacts::new(mismatched_while.entry_region_ref()),
                &[reference_window(0), reference_window(1)],
                &empty_kernel,
            )
            .map_err(Error::into_cause),
            Err(Error::Unsupported { operation: "while", reason })
                if reason == "loop-carried reference windows must remain unchanged",
        ));
    }

    #[test]
    fn test_lower_assertions() {
        // Runtime assertions have no native failure channel, so admission rejects both assertion carriers regardless of
        // whether the condition is statically true or false.
        let reason = "runtime assertions require native failure propagation".to_owned();
        for operation in [
            KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::Assert(AssertOperation::new("check")))),
            KernelOperation::Portable(ArrayIrOperation::Assert(AssertOperation::new("check"))),
        ] {
            assert_eq!(rejection(&assertion_definition(operation.clone(), true)), ("assert", reason.clone()));
            assert_eq!(rejection(&assertion_definition(operation, false)), ("assert", reason.clone()));
        }
    }

    #[test]
    fn test_lower_private_scratch() {
        let waited = private_copy();
        let call = waited.operation().clone();
        let direct =
            KernelDefinition::trace(call.clone(), |(references, _)| references[1].write(&references[0].read()?))
                .unwrap();
        let synchronous = KernelDefinition::trace(call, |(references, _)| {
            let slot = references[0].context().scratch::<f32>([67], 4)?;
            slot.write(&references[0].read()?)?;
            references[1].write(&slot.read()?)
        })
        .unwrap();

        // Both promoted slots disappear, leaving exactly the direct load and store with 61 masked padding lanes.
        let expected = lowered(&direct);
        let input = Array::vector((0..67).map(|index| index as f32 - 32.0).collect()).unwrap();
        for definition in [&synchronous, &waited] {
            assert_eq!(definition.interpret(vec![input.clone()], 1), Ok(vec![input.clone()]));
            let actual = lowered(definition);
            assert_eq!(actual.text(), expected.text());
            assert_eq!(actual.bytecode(), expected.bytecode());
        }

        let mutable = waited.with_parameter_access(0, KernelParameterAccess::ReadWrite).unwrap();
        assert_eq!(
            rejection(&mutable),
            ("scratch", "scratch requires whole private accesses in the entry region".to_owned()),
        );
    }

    #[test]
    fn test_lower_private_scratch_batched() {
        let copy = private_copy();
        let direct: KernelDefinition = KernelDefinition::trace(copy.operation().clone(), |(references, _)| {
            references[1].write(&references[0].read()?)
        })
        .unwrap();

        let items = (0..2)
            .map(|item| {
                let input = Array::vector((0..67).map(|index| (100 * item + index) as f32).collect()).unwrap();
                copy.interpret(vec![input], 1).unwrap().remove(0).elements::<f32>().unwrap()
            })
            .collect::<Vec<_>>();

        let leading = Array::matrix(2, 67, items.concat()).unwrap();
        let interior = Array::matrix(67, 2, (0..67).flat_map(|i| [items[0][i], items[1][i]]).collect()).unwrap();
        let first = Array::vector(items[0].clone()).unwrap();
        let repeated = Array::matrix(2, 67, items[0].repeat(2)).unwrap();

        for (axes, input, output) in [
            ([Some(0), Some(0)], leading.clone(), leading.clone()),
            ([Some(1), Some(0)], interior.clone(), leading.clone()),
            ([Some(0), Some(1)], leading, interior),
            ([None, Some(0)], first, repeated),
        ] {
            let batched = copy.batched(2, &axes, 10).unwrap();
            assert_eq!(batched.interpret(vec![input], 10), Ok(vec![output]));
            let module = lowered(&batched);
            assert_eq!(module.grid(), [2, 1, 1]);

            // Compare the complete address calculation and padding masks with ordinary projected reads.
            assert_eq!(module.text(), lowered(&direct.batched(2, &axes, 10).unwrap()).text());
        }

        let [twice, direct_twice] = [&copy, &direct].map(|definition| {
            definition.batched(2, &[Some(0), Some(0)], 10).unwrap().batched(3, &[Some(1), Some(1)], 10).unwrap()
        });
        let matrix = ArrayType::new_static(DataType::F32, [2, 3, 67]);
        let input = Array::from_elements(matrix, &(0..402).map(|index| index as f32).collect::<Vec<_>>()).unwrap();
        assert_eq!(twice.interpret(vec![input.clone()], 10), Ok(vec![input]));
        assert_eq!(lowered(&twice).text(), lowered(&direct_twice).text());

        let empty = copy.batched(0, &[Some(0), Some(0)], 10).unwrap();
        assert_eq!(
            rejection(&empty),
            ("parameter", "zero-sized external arrays have no admitted CUDA pointer contract".to_owned()),
        );
    }

    #[test]
    fn test_lower_private_scratch_snapshots() {
        let vector = ArrayType::new_static(DataType::F32, [67]);
        let parameters = vec![
            whole(&vector, KernelParameterAccess::ReadOnly),
            whole(&vector, KernelParameterAccess::ReadOnly),
            whole(&vector, KernelParameterAccess::WriteOnly),
            whole(&vector, KernelParameterAccess::WriteOnly),
        ];

        let call = KernelCallOperation::from_windows(Grid::new(vec![]).unwrap(), parameters, vec![]).unwrap();
        let direct = KernelDefinition::trace(call.clone(), |(references, _)| {
            let first = references[0].read()?;
            let second = references[1].read()?;
            references[2].write(&first)?;
            references[3].write(&second)
        })
        .unwrap();
        let waited = KernelDefinition::trace(call, |(references, _)| {
            let context = references[0].context();
            let first = context.scratch::<f32>([67], 16)?;
            let second = context.scratch::<f32>([67], 16)?;

            // Wait in reverse order. Loads must still occur in issue order and preserve the snapshot across reuse.
            let first_token = context.async_copy(&references[0], &first)?;
            let second_token = context.async_copy(&references[1], &second)?;
            context.wait(&second_token)?;
            context.wait(&first_token)?;
            let snapshot = first.read()?;
            first.write(&second.read()?)?;
            references[2].write(&snapshot)?;
            references[3].write(&first.read()?)
        })
        .unwrap();
        let inputs = vec![Array::vector(vec![2.0f32; 67]).unwrap(), Array::vector(vec![-3.0f32; 67]).unwrap()];
        assert_eq!(waited.interpret(inputs.clone(), 1), Ok(inputs));
        assert_eq!(lowered(&waited).text(), lowered(&direct).text());
    }

    #[test]
    fn test_lower_private_scratch_limits() {
        let scalar = ArrayType::scalar(DataType::F32);
        let call = KernelCallOperation::from_windows(
            Grid::new(vec![]).unwrap(),
            vec![whole(&scalar, KernelParameterAccess::ReadOnly)],
            vec![],
        )
        .unwrap();

        let allocate = |size, alignment| {
            KernelDefinition::trace(call.clone(), |(references, _)| {
                let context = references[0].context();
                let slot = context.scratch::<f32>([size], alignment)?;
                slot.write(&context.zeros::<f32>([size])?)
            })
            .unwrap()
        };

        let integer = KernelDefinition::trace(call.clone(), |(references, _)| {
            let context = references[0].context();
            let slot = context.scratch::<i32>([4], 4)?;
            slot.write(&context.zeros::<i32>([4])?)
        })
        .unwrap();

        for definition in [integer, allocate(4, 32)] {
            assert_eq!(
                rejection(&definition),
                (
                    "scratch",
                    "scratch requires dense unsharded row-major F16, BF16 or F32 device arrays with \
                     alignment at most 16"
                        .into()
                ),
            );
        }
        lowered(&allocate(1_048_576, 16));
        assert_eq!(
            rejection(&allocate(1_048_577, 4)),
            ("scratch", "tile exceeds rank 4 or 1048576 physical elements".to_owned()),
        );
    }

    #[test]
    fn test_lower_tile_load() {
        // A masked window at element 3 of a four-element source gathers its valid element and takes the padding value
        // for the element beyond the source view.
        let definition = tile_load_definition(BoundaryPolicy::Masked, 3, vec![]);
        assert_eq!(
            lowered(&definition).text(),
            indoc! {"
                cuda_tile.module @ryft {
                  entry @ryft_cutile_kernel(%0: tile<ptr<f32>>, %1: tile<i32>, %2: tile<i32>, %3: tile<ptr<f32>>, %4: \
                      tile<i32>, %5: tile<i32>) {
                    %6 = make_token : token
                    %7 = assume div_by<4>, %1 : tile<i32>
                    %8 = assume div_by<2>, %4 : tile<i32>
                    %9 = assume bounded<0, ?>, %7 : tile<i32>
                    %10 = assume div_by<4>, %9 : tile<i32>
                    %11 = assume div_by<16>, %0 : tile<ptr<f32>>
                    %12 = assume bounded<0, ?>, %8 : tile<i32>
                    %13 = assume div_by<2>, %12 : tile<i32>
                    %14 = assume div_by<16>, %3 : tile<ptr<f32>>
                    %15 = make_tensor_view %14, shape = [%13], strides = [1] : tile<i32> -> tensor_view<?xf32, \
                        strides=[1]>
                    %16 = constant <i32: -1082130432> : tile<i32>
                    %17 = bitcast %16 : tile<i32> -> tile<f32>
                    %18 = iota : tile<2xi64>
                    %19 = constant <i64: 0> : tile<i64>
                    %20 = constant <i64: 3> : tile<i64>
                    %21 = addi %19, %20 : tile<i64>
                    %22 = reshape %21 : tile<i64> -> tile<1xi64>
                    %23 = broadcast %22 : tile<1xi64> -> tile<2xi64>
                    %24 = addi %23, %18 : tile<2xi64>
                    %25 = constant <i64: 2> : tile<i64>
                    %26 = reshape %25 : tile<i64> -> tile<1xi64>
                    %27 = broadcast %26 : tile<1xi64> -> tile<2xi64>
                    %28 = cmpi less_than %18, %27, signed : tile<2xi64> -> tile<2xi1>
                    %29 = constant <i64: 0> : tile<i64>
                    %30 = constant <i64: 4> : tile<i64>
                    %31 = addi %29, %30 : tile<i64>
                    %32 = reshape %31 : tile<i64> -> tile<1xi64>
                    %33 = broadcast %32 : tile<1xi64> -> tile<2xi64>
                    %34 = cmpi less_than %24, %33, signed : tile<2xi64> -> tile<2xi1>
                    %35 = andi %28, %34 : tile<2xi1>
                    %36 = exti %10 signed : tile<i32> -> tile<i64>
                    %37 = reshape %36 : tile<i64> -> tile<1xi64>
                    %38 = broadcast %37 : tile<1xi64> -> tile<2xi64>
                    %39 = cmpi less_than %24, %38, unsigned : tile<2xi64> -> tile<2xi1>
                    %40 = reshape %11 : tile<ptr<f32>> -> tile<1xptr<f32>>
                    %41 = broadcast %40 : tile<1xptr<f32>> -> tile<2xptr<f32>>
                    %42 = offset %41, %24 : tile<2xptr<f32>>, tile<2xi64> -> tile<2xptr<f32>>
                    %43 = andi %39, %35 : tile<2xi1>
                    %44 = reshape %17 : tile<f32> -> tile<1xf32>
                    %45 = broadcast %44 : tile<1xf32> -> tile<2xf32>
                    %46, %47 = load_ptr_tko weak %42, %43, %45 token=%6 : tile<2xptr<f32>>, tile<2xi1>, tile<2xf32> -> \
                        tile<2xf32>, token
                    %48 = join_tokens %6, %47 : token
                    %49 = make_partition_view %15 : partition_view<tile=(2), tensor_view<?xf32, strides=[1]>>
                    %50 = constant <i64: 0> : tile<i64>
                    %51 = trunci %50 : tile<i64> -> tile<i32>
                    %52 = constant <i32: 2> : tile<i32>
                    %53 = divi %51, %52 unsigned : tile<i32>
                    %54 = store_view_tko weak %46, %49[%53] token = %48 : tile<2xf32>, partition_view<tile=(2), \
                        tensor_view<?xf32, strides=[1]>>, tile<i32> -> token
                    return
                  }
                }
            "},
        );

        // Admission rejects every in-bounds load whose start bounds do not prove the window valid.
        let definition = tile_load_definition(BoundaryPolicy::InBounds, 3, vec![]);
        assert_eq!(rejection(&definition), (TILE_LOAD_OPERATION_NAME, IN_BOUNDS_REASON.to_owned()));
    }

    #[test]
    fn test_lower_tile_load_slices() {
        let slice = |start, size| ArrayReferenceTransform::Slice { axes: vec![ArraySliceAxis::new(start, size, 1)] };
        for (start, slices, expected, partition) in [
            (0, vec![slice(2, 2)], [2f32, 3.0], true),
            (2, vec![slice(0, 4)], [2.0, 3.0], true),
            (0, vec![slice(0, 4), slice(2, 2)], [2.0, 3.0], true),
            // The slice starts or ends between two tiles, or the tile lies behind it.
            (0, vec![slice(1, 2)], [1.0, 2.0], false),
            (2, vec![slice(0, 3)], [2.0, -1.0], false),
            (2, vec![slice(2, 2)], [-1.0, -1.0], false),
            // Two slices that start between tiles can cancel out, but their divisors do not show it.
            (0, vec![slice(1, 3), slice(1, 2)], [2.0, 3.0], false),
        ] {
            let definition = tile_load_definition(BoundaryPolicy::Masked, start, slices);
            let input = Array::vector(vec![0f32, 1.0, 2.0, 3.0]).unwrap();
            let output = Array::vector(expected.to_vec()).unwrap();
            assert_eq!(definition.interpret(vec![input], 1), Ok(vec![output]));

            let module = lowered(&definition);
            assert_eq!(module.text().matches(" = load_view_tko ").count(), usize::from(partition));
            assert_eq!(module.text().matches(" = load_ptr_tko ").count(), usize::from(!partition));
        }
    }

    #[test]
    fn test_lower_tile_load_boundaries() {
        // An in-bounds load whose start bounds prove a wholly valid window lowers like the masked load of that window.
        assert_eq!(
            lowered(&tile_load_definition(BoundaryPolicy::InBounds, 2, vec![])).text(),
            lowered(&tile_load_definition(BoundaryPolicy::Masked, 2, vec![])).text(),
        );

        // At offset 1 in the slice `1..3`, the load covers `2..4`. It fits the source but crosses the slice boundary.
        let slice = vec![ArrayReferenceTransform::Slice { axes: vec![ArraySliceAxis::new(1, 2, 1)] }];
        assert_eq!(
            lowered(&tile_load_definition(BoundaryPolicy::InBounds, 0, slice.clone())).text(),
            lowered(&tile_load_definition(BoundaryPolicy::Masked, 0, slice.clone())).text(),
        );
        assert_eq!(
            rejection(&tile_load_definition(BoundaryPolicy::InBounds, 1, slice)),
            (TILE_LOAD_OPERATION_NAME, IN_BOUNDS_REASON.to_owned()),
        );

        // A masked window that starts beyond the view consists entirely of padding.
        assert_eq!(
            lowered(&tile_load_definition(BoundaryPolicy::Masked, 4, vec![])).text(),
            indoc! {"
                cuda_tile.module @ryft {
                  entry @ryft_cutile_kernel(%0: tile<ptr<f32>>, %1: tile<i32>, %2: tile<i32>, %3: tile<ptr<f32>>, %4: \
                      tile<i32>, %5: tile<i32>) {
                    %6 = make_token : token
                    %7 = assume div_by<4>, %1 : tile<i32>
                    %8 = assume div_by<2>, %4 : tile<i32>
                    %9 = assume bounded<0, ?>, %7 : tile<i32>
                    %10 = assume div_by<4>, %9 : tile<i32>
                    %11 = assume div_by<16>, %0 : tile<ptr<f32>>
                    %12 = assume bounded<0, ?>, %8 : tile<i32>
                    %13 = assume div_by<2>, %12 : tile<i32>
                    %14 = assume div_by<16>, %3 : tile<ptr<f32>>
                    %15 = make_tensor_view %14, shape = [%13], strides = [1] : tile<i32> -> tensor_view<?xf32, \
                        strides=[1]>
                    %16 = constant <i32: -1082130432> : tile<i32>
                    %17 = bitcast %16 : tile<i32> -> tile<f32>
                    %18 = iota : tile<2xi64>
                    %19 = constant <i64: 0> : tile<i64>
                    %20 = constant <i64: 4> : tile<i64>
                    %21 = addi %19, %20 : tile<i64>
                    %22 = reshape %21 : tile<i64> -> tile<1xi64>
                    %23 = broadcast %22 : tile<1xi64> -> tile<2xi64>
                    %24 = addi %23, %18 : tile<2xi64>
                    %25 = constant <i64: 2> : tile<i64>
                    %26 = reshape %25 : tile<i64> -> tile<1xi64>
                    %27 = broadcast %26 : tile<1xi64> -> tile<2xi64>
                    %28 = cmpi less_than %18, %27, signed : tile<2xi64> -> tile<2xi1>
                    %29 = constant <i64: 0> : tile<i64>
                    %30 = constant <i64: 4> : tile<i64>
                    %31 = addi %29, %30 : tile<i64>
                    %32 = reshape %31 : tile<i64> -> tile<1xi64>
                    %33 = broadcast %32 : tile<1xi64> -> tile<2xi64>
                    %34 = cmpi less_than %24, %33, signed : tile<2xi64> -> tile<2xi1>
                    %35 = andi %28, %34 : tile<2xi1>
                    %36 = exti %10 signed : tile<i32> -> tile<i64>
                    %37 = reshape %36 : tile<i64> -> tile<1xi64>
                    %38 = broadcast %37 : tile<1xi64> -> tile<2xi64>
                    %39 = cmpi less_than %24, %38, unsigned : tile<2xi64> -> tile<2xi1>
                    %40 = reshape %11 : tile<ptr<f32>> -> tile<1xptr<f32>>
                    %41 = broadcast %40 : tile<1xptr<f32>> -> tile<2xptr<f32>>
                    %42 = offset %41, %24 : tile<2xptr<f32>>, tile<2xi64> -> tile<2xptr<f32>>
                    %43 = andi %39, %35 : tile<2xi1>
                    %44 = reshape %17 : tile<f32> -> tile<1xf32>
                    %45 = broadcast %44 : tile<1xf32> -> tile<2xf32>
                    %46, %47 = load_ptr_tko weak %42, %43, %45 token=%6 : tile<2xptr<f32>>, tile<2xi1>, tile<2xf32> -> \
                        tile<2xf32>, token
                    %48 = join_tokens %6, %47 : token
                    %49 = make_partition_view %15 : partition_view<tile=(2), tensor_view<?xf32, strides=[1]>>
                    %50 = constant <i64: 0> : tile<i64>
                    %51 = trunci %50 : tile<i64> -> tile<i32>
                    %52 = constant <i32: 2> : tile<i32>
                    %53 = divi %51, %52 unsigned : tile<i32>
                    %54 = store_view_tko weak %46, %49[%53] token = %48 : tile<2xf32>, partition_view<tile=(2), \
                        tensor_view<?xf32, strides=[1]>>, tile<i32> -> token
                    return
                  }
                }
            "},
        );

        // A window limit beyond the canonical dimension width would overflow 64-bit window arithmetic, so admission
        // rejects it even for a masked load.
        assert_eq!(
            rejection(&tile_load_definition(BoundaryPolicy::Masked, MAX_DIMENSION_EXTENT - 1, vec![])),
            (
                TILE_LOAD_OPERATION_NAME,
                "tile load start bounds must prove that the window limit fits the canonical dimension width".to_owned(),
            ),
        );
    }

    #[test]
    fn test_lower_tile_load_unreachable() {
        // Admission cannot tell whether an in-bounds load runs, so it rejects the load even in an empty grid or an
        // untaken branch.
        let source = ArrayType::new_static(DataType::F32, [4]);
        let empty_grid = KernelCallOperation::from_windows(
            Grid::new(vec![GridAxis::parallel(0usize)]).unwrap(),
            vec![
                (source.clone(), KernelParameterAccess::ReadOnly, ParameterWindow::WholeArray),
                (
                    ArrayType::new_static(DataType::F32, [2]),
                    KernelParameterAccess::ReadWrite,
                    ParameterWindow::BlockIndices {
                        block_shape: vec![2],
                        boundary: BoundaryPolicy::Masked,
                        indices: vec![MappingExpression::GridCoordinate(0)],
                    },
                ),
            ],
            vec![],
        )
        .unwrap();

        let untaken_branch = KernelCallOperation::new(
            Grid::new(vec![]).unwrap(),
            vec![
                KernelParameter::whole_array(source, KernelParameterAccess::ReadOnly).unwrap(),
                KernelParameter::whole_array(
                    ArrayType::new_static(DataType::F32, [2]),
                    KernelParameterAccess::WriteOnly,
                )
                .unwrap(),
            ],
        )
        .unwrap();

        let load = |builder: &mut ProgramBuilder<ArrayIrValue<Array>, KernelOperation>, source| {
            let start = builder.add_constant(ArrayIrValue::Dimension(DimensionValue::constant(3).unwrap()));
            let other = builder.add_constant(ArrayIrValue::Array(Array::scalar(-1f32).unwrap()));
            let operation = TileLoadOperation::new(vec![2], BoundaryPolicy::InBounds).unwrap();
            builder.add_instruction(operation, vec![], vec![source, start, other], None).unwrap()[0]
        };

        let mut builder = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
        let inputs = empty_grid
            .body_input_types()
            .into_iter()
            .map(|r#type| builder.add_input(r#type))
            .collect::<Vec<_>>();
        let tile = load(&mut builder, inputs[0]);
        builder
            .add_instruction(ReferenceWriteOperation::new(), vec![], vec![inputs[1], tile], None)
            .unwrap();
        let empty_grid =
            KernelDefinition::new(empty_grid, builder.build(vec![], vec![Placeholder; 3], vec![]).unwrap()).unwrap();
        assert_eq!(rejection(&empty_grid), (TILE_LOAD_OPERATION_NAME, IN_BOUNDS_REASON.to_owned()));

        let mut taken = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
        let reference = taken.add_input(untaken_branch.parameters()[0].body_type());
        let tile = load(&mut taken, reference);
        let taken = taken
            .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(
                vec![tile],
                vec![Placeholder],
                vec![Placeholder],
            )
            .unwrap();

        let mut padding = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
        padding.add_input(untaken_branch.parameters()[0].body_type());
        let fill = padding.add_constant(ArrayIrValue::Array(Array::vector(vec![-1f32, -1.0]).unwrap()));
        let padding = padding
            .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(
                vec![fill],
                vec![Placeholder],
                vec![Placeholder],
            )
            .unwrap();

        let mut builder = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
        let inputs = untaken_branch
            .body_input_types()
            .into_iter()
            .map(|r#type| builder.add_input(r#type))
            .collect::<Vec<_>>();

        let predicate = builder.add_constant(ArrayIrValue::Array(Array::scalar(false).unwrap()));
        let taken = builder.import_region(taken.entry_region_ref());
        let padding = builder.import_region(padding.entry_region_ref());
        let tile = builder
            .add_instruction(
                ArrayIrOperation::Condition(ConditionOperation::new()),
                vec![taken, padding],
                vec![predicate, inputs[0]],
                None,
            )
            .unwrap()[0];
        builder
            .add_instruction(ReferenceWriteOperation::new(), vec![], vec![inputs[1], tile], None)
            .unwrap();

        let untaken_branch =
            KernelDefinition::new(untaken_branch, builder.build(vec![], vec![Placeholder; 2], vec![]).unwrap())
                .unwrap();

        assert_eq!(rejection(&untaken_branch), (TILE_LOAD_OPERATION_NAME, IN_BOUNDS_REASON.to_owned()));
    }

    #[test]
    fn test_lower_tile_store() {
        let in_bounds_reason =
            "in-bounds tile stores require start bounds that prove the window lies inside the destination view";
        assert_eq!(
            lowered(&tile_store_definition(BoundaryPolicy::Masked, 3, vec![])).text(),
            indoc! {"
                cuda_tile.module @ryft {
                  entry @ryft_cutile_kernel(%0: tile<ptr<i32>>, %1: tile<i32>, %2: tile<i32>) {
                    %3 = make_token : token
                    %4 = assume div_by<4>, %1 : tile<i32>
                    %5 = assume bounded<0, ?>, %4 : tile<i32>
                    %6 = assume div_by<4>, %5 : tile<i32>
                    %7 = assume div_by<16>, %0 : tile<ptr<i32>>
                    %8 = constant <i32: 7> : tile<i32>
                    %9 = reshape %8 : tile<i32> -> tile<1xi32>
                    %10 = broadcast %9 : tile<1xi32> -> tile<2xi32>
                    %11 = iota : tile<2xi64>
                    %12 = constant <i64: 0> : tile<i64>
                    %13 = constant <i64: 3> : tile<i64>
                    %14 = addi %12, %13 : tile<i64>
                    %15 = reshape %14 : tile<i64> -> tile<1xi64>
                    %16 = broadcast %15 : tile<1xi64> -> tile<2xi64>
                    %17 = addi %16, %11 : tile<2xi64>
                    %18 = constant <i64: 2> : tile<i64>
                    %19 = reshape %18 : tile<i64> -> tile<1xi64>
                    %20 = broadcast %19 : tile<1xi64> -> tile<2xi64>
                    %21 = cmpi less_than %11, %20, signed : tile<2xi64> -> tile<2xi1>
                    %22 = constant <i64: 0> : tile<i64>
                    %23 = constant <i64: 4> : tile<i64>
                    %24 = addi %22, %23 : tile<i64>
                    %25 = reshape %24 : tile<i64> -> tile<1xi64>
                    %26 = broadcast %25 : tile<1xi64> -> tile<2xi64>
                    %27 = cmpi less_than %17, %26, signed : tile<2xi64> -> tile<2xi1>
                    %28 = andi %21, %27 : tile<2xi1>
                    %29 = exti %6 signed : tile<i32> -> tile<i64>
                    %30 = reshape %29 : tile<i64> -> tile<1xi64>
                    %31 = broadcast %30 : tile<1xi64> -> tile<2xi64>
                    %32 = cmpi less_than %17, %31, unsigned : tile<2xi64> -> tile<2xi1>
                    %33 = reshape %7 : tile<ptr<i32>> -> tile<1xptr<i32>>
                    %34 = broadcast %33 : tile<1xptr<i32>> -> tile<2xptr<i32>>
                    %35 = offset %34, %17 : tile<2xptr<i32>>, tile<2xi64> -> tile<2xptr<i32>>
                    %36 = andi %32, %28 : tile<2xi1>
                    %37 = store_ptr_tko weak %35, %10, %36 token=%3 : tile<2xptr<i32>>, tile<2xi32>, tile<2xi1> -> token
                    return
                  }
                }
            "},
        );
        assert_eq!(
            lowered(&tile_store_definition(BoundaryPolicy::InBounds, 2, vec![])).text(),
            lowered(&tile_store_definition(BoundaryPolicy::Masked, 2, vec![])).text(),
        );

        // A store covering `2..4` fits the destination but crosses the boundary of the slice `1..3`.
        let slice = vec![ArrayReferenceTransform::Slice { axes: vec![ArraySliceAxis::new(1, 2, 1)] }];
        assert_eq!(
            lowered(&tile_store_definition(BoundaryPolicy::InBounds, 0, slice.clone())).text(),
            lowered(&tile_store_definition(BoundaryPolicy::Masked, 0, slice.clone())).text(),
        );
        assert_eq!(
            rejection(&tile_store_definition(BoundaryPolicy::InBounds, 3, vec![])),
            (TILE_STORE_OPERATION_NAME, in_bounds_reason.to_owned()),
        );
        assert_eq!(
            rejection(&tile_store_definition(BoundaryPolicy::InBounds, 1, slice)),
            (TILE_STORE_OPERATION_NAME, in_bounds_reason.to_owned()),
        );
        assert_eq!(
            rejection(&tile_store_definition(BoundaryPolicy::Masked, MAX_DIMENSION_EXTENT - 1, vec![])),
            (
                TILE_STORE_OPERATION_NAME,
                "tile store start bounds must prove that the window limit fits the canonical dimension width"
                    .to_owned(),
            ),
        );
    }

    #[test]
    fn test_lower_atomic_tile_store() {
        #[kernel(crate = "ryft_kernels", grid(i = 2))]
        fn update(
            #[inout(data_type = F32, rank = 2)] state: &mut Array,
            #[inout(data_type = F32, rank = 2)] totals: &mut Array,
        ) {
            let tiles = state.tiles([2, 4]);
            let sums = totals.tiles([2, 4]);
            let values = ones::<f32>([2, 4]);
            tiles.atomic_accumulate([0, 0], values);
            sums.reduce_sum([0, 0], values);
            sums.reduce_sum([i, 0], values);
            tiles.atomic_accumulate([i, 0], values);
        }

        // Both programs contribute to the first tile. The last tile has one valid row.
        let array = ArrayType::new_static(DataType::F32, [3, 4]);
        let definition = update::definition(&array, &array).unwrap();
        let module = lowered(&definition);
        let text = module.text();
        assert_eq!(text.matches("atomic_cas_tko acq_rel device").count(), 2);
        assert_eq!(text.matches("atomic_red_view_tko").count(), 1);
        assert_eq!(text.matches("atomic_rmw_tko relaxed device").count(), 1);
        assert!(!text.contains("store_"));
    }

    #[test]
    fn test_lower_masked_load() {
        // The masked window limits clip to the array, so the padding element of the second window and the physical
        // padding of every tile take the value `other`.
        let operation = tiled_call(vec![
            (ArrayType::new_static(DataType::F32, [5]), KernelParameterAccess::ReadOnly, BoundaryPolicy::Masked),
            (ArrayType::new_static(DataType::F32, [6]), KernelParameterAccess::WriteOnly, BoundaryPolicy::InBounds),
        ]);
        let definition: KernelDefinition = KernelDefinition::trace(operation, |(references, _)| {
            references[1].write(&references[0].context().masked_load_or(&references[0], -1f32)?)
        })
        .unwrap();
        assert_eq!(
            lowered(&definition).text(),
            indoc! {"
                cuda_tile.module @ryft {
                  entry @ryft_cutile_kernel(%0: tile<ptr<f32>>, %1: tile<i32>, %2: tile<i32>, %3: tile<ptr<f32>>, \
                      %4: tile<i32>, %5: tile<i32>) {
                    %6 = make_token : token
                    %7 = assume div_by<2>, %4 : tile<i32>
                    %8 = assume bounded<0, ?>, %1 : tile<i32>
                    %9 = assume div_by<16>, %0 : tile<ptr<f32>>
                    %10 = assume bounded<0, ?>, %7 : tile<i32>
                    %11 = assume div_by<2>, %10 : tile<i32>
                    %12 = assume div_by<16>, %3 : tile<ptr<f32>>
                    %13, %14, %15 = get_tile_block_id : tile<i32>
                    %16 = exti %13 signed : tile<i32> -> tile<i64>
                    %17 = constant <i64: 2> : tile<i64>
                    %18 = remi %16, %17 signed : tile<i64>
                    %19 = constant <i64: 0> : tile<i64>
                    %20 = cmpi less_than %18, %19, signed : tile<i64> -> tile<i1>
                    %21 = constant <i1: 0> : tile<i1>
                    %22 = xori %20, %21 : tile<i1>
                    %23 = cmpi not_equal %18, %19, signed : tile<i64> -> tile<i1>
                    %24 = andi %22, %23 : tile<i1>
                    %25 = addi %18, %17 : tile<i64>
                    %26 = select %24, %25, %18 : tile<i1>, tile<i64>
                    %27 = constant <i64: 3> : tile<i64>
                    %28 = muli %26, %27 : tile<i64>
                    %29 = constant <i64: 3> : tile<i64>
                    %30 = muli %26, %29 : tile<i64>
                    %31 = constant <i1: 1> : tile<i1>
                    %32 = reshape %31 : tile<i1> -> tile<1xi1>
                    %33 = broadcast %32 : tile<1xi1> -> tile<4xi1>
                    %34 = constant <i32: -1082130432> : tile<i32>
                    %35 = bitcast %34 : tile<i32> -> tile<f32>
                    %36 = reshape %35 : tile<f32> -> tile<1xf32>
                    %37 = broadcast %36 : tile<1xf32> -> tile<4xf32>
                    %38 = iota : tile<4xi64>
                    %39 = reshape %28 : tile<i64> -> tile<1xi64>
                    %40 = broadcast %39 : tile<1xi64> -> tile<4xi64>
                    %41 = addi %40, %38 : tile<4xi64>
                    %42 = constant <i64: 3> : tile<i64>
                    %43 = reshape %42 : tile<i64> -> tile<1xi64>
                    %44 = broadcast %43 : tile<1xi64> -> tile<4xi64>
                    %45 = cmpi less_than %38, %44, signed : tile<4xi64> -> tile<4xi1>
                    %46 = constant <i64: 3> : tile<i64>
                    %47 = addi %28, %46 : tile<i64>
                    %48 = constant <i64: 5> : tile<i64>
                    %49 = mini %47, %48 signed : tile<i64>
                    %50 = reshape %49 : tile<i64> -> tile<1xi64>
                    %51 = broadcast %50 : tile<1xi64> -> tile<4xi64>
                    %52 = cmpi less_than %41, %51, signed : tile<4xi64> -> tile<4xi1>
                    %53 = andi %45, %52 : tile<4xi1>
                    %54 = andi %53, %33 : tile<4xi1>
                    %55 = exti %8 signed : tile<i32> -> tile<i64>
                    %56 = reshape %55 : tile<i64> -> tile<1xi64>
                    %57 = broadcast %56 : tile<1xi64> -> tile<4xi64>
                    %58 = cmpi less_than %41, %57, unsigned : tile<4xi64> -> tile<4xi1>
                    %59 = reshape %9 : tile<ptr<f32>> -> tile<1xptr<f32>>
                    %60 = broadcast %59 : tile<1xptr<f32>> -> tile<4xptr<f32>>
                    %61 = offset %60, %41 : tile<4xptr<f32>>, tile<4xi64> -> tile<4xptr<f32>>
                    %62 = andi %58, %54 : tile<4xi1>
                    %63 = constant <f32: 0.0> : tile<f32>
                    %64 = reshape %63 : tile<f32> -> tile<1xf32>
                    %65 = broadcast %64 : tile<1xf32> -> tile<4xf32>
                    %66, %67 = load_ptr_tko weak %61, %62, %65 token=%6 : \
                        tile<4xptr<f32>>, tile<4xi1>, tile<4xf32> -> tile<4xf32>, token
                    %68 = join_tokens %6, %67 : token
                    %69 = select %54, %66, %37 : tile<4xi1>, tile<4xf32>
                    %70 = iota : tile<4xi64>
                    %71 = reshape %30 : tile<i64> -> tile<1xi64>
                    %72 = broadcast %71 : tile<1xi64> -> tile<4xi64>
                    %73 = addi %72, %70 : tile<4xi64>
                    %74 = constant <i64: 3> : tile<i64>
                    %75 = reshape %74 : tile<i64> -> tile<1xi64>
                    %76 = broadcast %75 : tile<1xi64> -> tile<4xi64>
                    %77 = cmpi less_than %70, %76, signed : tile<4xi64> -> tile<4xi1>
                    %78 = constant <i64: 3> : tile<i64>
                    %79 = addi %30, %78 : tile<i64>
                    %80 = reshape %79 : tile<i64> -> tile<1xi64>
                    %81 = broadcast %80 : tile<1xi64> -> tile<4xi64>
                    %82 = cmpi less_than %73, %81, signed : tile<4xi64> -> tile<4xi1>
                    %83 = andi %77, %82 : tile<4xi1>
                    %84 = exti %11 signed : tile<i32> -> tile<i64>
                    %85 = reshape %84 : tile<i64> -> tile<1xi64>
                    %86 = broadcast %85 : tile<1xi64> -> tile<4xi64>
                    %87 = cmpi less_than %73, %86, unsigned : tile<4xi64> -> tile<4xi1>
                    %88 = reshape %12 : tile<ptr<f32>> -> tile<1xptr<f32>>
                    %89 = broadcast %88 : tile<1xptr<f32>> -> tile<4xptr<f32>>
                    %90 = offset %89, %73 : tile<4xptr<f32>>, tile<4xi64> -> tile<4xptr<f32>>
                    %91 = andi %87, %83 : tile<4xi1>
                    %92 = store_ptr_tko weak %90, %69, %91 token=%68 : \
                        tile<4xptr<f32>>, tile<4xf32>, tile<4xi1> -> token
                    return
                  }
                }
            "},
        );
    }

    #[test]
    fn test_lower_masked_store() {
        let operation = tiled_call(vec![(
            ArrayType::new_static(DataType::F32, [5]),
            KernelParameterAccess::WriteOnly,
            BoundaryPolicy::Masked,
        )]);
        let definition: KernelDefinition = KernelDefinition::trace(operation, |(references, _)| {
            let context = references[0].context();
            let value = context.lift(ArrayIrValue::Array(Array::vector(vec![5f32; 3])?))?;
            let mask = context.window_mask(&references[0])?;
            context.masked_store(&references[0], &value, &mask)
        })
        .unwrap();

        assert_eq!(
            lowered(&definition).text(),
            indoc! {"
                cuda_tile.module @ryft {
                  entry @ryft_cutile_kernel(%0: tile<ptr<f32>>, %1: tile<i32>, %2: tile<i32>) {
                    %3 = make_token : token
                    %4 = assume bounded<0, ?>, %1 : tile<i32>
                    %5 = assume div_by<16>, %0 : tile<ptr<f32>>
                    %6, %7, %8 = get_tile_block_id : tile<i32>
                    %9 = exti %6 signed : tile<i32> -> tile<i64>
                    %10 = constant <i64: 2> : tile<i64>
                    %11 = remi %9, %10 signed : tile<i64>
                    %12 = constant <i64: 0> : tile<i64>
                    %13 = cmpi less_than %11, %12, signed : tile<i64> -> tile<i1>
                    %14 = constant <i1: 0> : tile<i1>
                    %15 = xori %13, %14 : tile<i1>
                    %16 = cmpi not_equal %11, %12, signed : tile<i64> -> tile<i1>
                    %17 = andi %15, %16 : tile<i1>
                    %18 = addi %11, %10 : tile<i64>
                    %19 = select %17, %18, %11 : tile<i1>, tile<i64>
                    %20 = constant <i64: 3> : tile<i64>
                    %21 = muli %19, %20 : tile<i64>
                    %22 = constant <i32: 1084227584> : tile<i32>
                    %23 = bitcast %22 : tile<i32> -> tile<f32>
                    %24 = reshape %23 : tile<f32> -> tile<1xf32>
                    %25 = broadcast %24 : tile<1xf32> -> tile<4xf32>
                    %26 = iota : tile<4xi64>
                    %27 = reshape %21 : tile<i64> -> tile<1xi64>
                    %28 = broadcast %27 : tile<1xi64> -> tile<4xi64>
                    %29 = addi %28, %26 : tile<4xi64>
                    %30 = constant <i64: 3> : tile<i64>
                    %31 = reshape %30 : tile<i64> -> tile<1xi64>
                    %32 = broadcast %31 : tile<1xi64> -> tile<4xi64>
                    %33 = cmpi less_than %26, %32, signed : tile<4xi64> -> tile<4xi1>
                    %34 = constant <i64: 3> : tile<i64>
                    %35 = addi %21, %34 : tile<i64>
                    %36 = constant <i64: 5> : tile<i64>
                    %37 = mini %35, %36 signed : tile<i64>
                    %38 = reshape %37 : tile<i64> -> tile<1xi64>
                    %39 = broadcast %38 : tile<1xi64> -> tile<4xi64>
                    %40 = cmpi less_than %29, %39, signed : tile<4xi64> -> tile<4xi1>
                    %41 = andi %33, %40 : tile<4xi1>
                    %42 = iota : tile<4xi64>
                    %43 = reshape %21 : tile<i64> -> tile<1xi64>
                    %44 = broadcast %43 : tile<1xi64> -> tile<4xi64>
                    %45 = addi %44, %42 : tile<4xi64>
                    %46 = constant <i64: 3> : tile<i64>
                    %47 = reshape %46 : tile<i64> -> tile<1xi64>
                    %48 = broadcast %47 : tile<1xi64> -> tile<4xi64>
                    %49 = cmpi less_than %42, %48, signed : tile<4xi64> -> tile<4xi1>
                    %50 = constant <i64: 3> : tile<i64>
                    %51 = addi %21, %50 : tile<i64>
                    %52 = constant <i64: 5> : tile<i64>
                    %53 = mini %51, %52 signed : tile<i64>
                    %54 = reshape %53 : tile<i64> -> tile<1xi64>
                    %55 = broadcast %54 : tile<1xi64> -> tile<4xi64>
                    %56 = cmpi less_than %45, %55, signed : tile<4xi64> -> tile<4xi1>
                    %57 = andi %49, %56 : tile<4xi1>
                    %58 = andi %57, %41 : tile<4xi1>
                    %59 = exti %4 signed : tile<i32> -> tile<i64>
                    %60 = reshape %59 : tile<i64> -> tile<1xi64>
                    %61 = broadcast %60 : tile<1xi64> -> tile<4xi64>
                    %62 = cmpi less_than %45, %61, unsigned : tile<4xi64> -> tile<4xi1>
                    %63 = reshape %5 : tile<ptr<f32>> -> tile<1xptr<f32>>
                    %64 = broadcast %63 : tile<1xptr<f32>> -> tile<4xptr<f32>>
                    %65 = offset %64, %45 : tile<4xptr<f32>>, tile<4xi64> -> tile<4xptr<f32>>
                    %66 = andi %62, %58 : tile<4xi1>
                    %67 = store_ptr_tko weak %65, %25, %66 token=%3 : tile<4xptr<f32>>, tile<4xf32>, tile<4xi1> -> token
                    return
                  }
                }
            "},
        );
    }

    #[test]
    fn test_lower_masked_swap() {
        let operation = tiled_call(vec![
            (ArrayType::new_static(DataType::F32, [5]), KernelParameterAccess::ReadWrite, BoundaryPolicy::Masked),
            (ArrayType::new_static(DataType::F32, [6]), KernelParameterAccess::WriteOnly, BoundaryPolicy::InBounds),
        ]);
        let definition: KernelDefinition = KernelDefinition::trace(operation, |(references, _)| {
            let context = references[0].context();
            let mask = context.lift(ArrayIrValue::Array(Array::vector(vec![true; 3])?))?;
            let replacement = context.lift(ArrayIrValue::Array(Array::vector(vec![9f32; 3])?))?;
            references[1].write(&context.masked_swap(&references[0], &replacement, &mask, -1f32)?)
        })
        .unwrap();

        assert_eq!(
            lowered(&definition).text(),
            indoc! {"
                cuda_tile.module @ryft {
                  entry @ryft_cutile_kernel(%0: tile<ptr<f32>>, %1: tile<i32>, %2: tile<i32>, %3: tile<ptr<f32>>, \
                      %4: tile<i32>, %5: tile<i32>) {
                    %6 = make_token : token
                    %7 = assume div_by<2>, %4 : tile<i32>
                    %8 = assume bounded<0, ?>, %1 : tile<i32>
                    %9 = assume div_by<16>, %0 : tile<ptr<f32>>
                    %10 = assume bounded<0, ?>, %7 : tile<i32>
                    %11 = assume div_by<2>, %10 : tile<i32>
                    %12 = assume div_by<16>, %3 : tile<ptr<f32>>
                    %13, %14, %15 = get_tile_block_id : tile<i32>
                    %16 = exti %13 signed : tile<i32> -> tile<i64>
                    %17 = constant <i64: 2> : tile<i64>
                    %18 = remi %16, %17 signed : tile<i64>
                    %19 = constant <i64: 0> : tile<i64>
                    %20 = cmpi less_than %18, %19, signed : tile<i64> -> tile<i1>
                    %21 = constant <i1: 0> : tile<i1>
                    %22 = xori %20, %21 : tile<i1>
                    %23 = cmpi not_equal %18, %19, signed : tile<i64> -> tile<i1>
                    %24 = andi %22, %23 : tile<i1>
                    %25 = addi %18, %17 : tile<i64>
                    %26 = select %24, %25, %18 : tile<i1>, tile<i64>
                    %27 = constant <i64: 3> : tile<i64>
                    %28 = muli %26, %27 : tile<i64>
                    %29 = constant <i64: 3> : tile<i64>
                    %30 = muli %26, %29 : tile<i64>
                    %31 = constant <i32: 1091567616> : tile<i32>
                    %32 = bitcast %31 : tile<i32> -> tile<f32>
                    %33 = reshape %32 : tile<f32> -> tile<1xf32>
                    %34 = broadcast %33 : tile<1xf32> -> tile<4xf32>
                    %35 = constant <i1: 1> : tile<i1>
                    %36 = reshape %35 : tile<i1> -> tile<1xi1>
                    %37 = broadcast %36 : tile<1xi1> -> tile<4xi1>
                    %38 = constant <i32: -1082130432> : tile<i32>
                    %39 = bitcast %38 : tile<i32> -> tile<f32>
                    %40 = reshape %39 : tile<f32> -> tile<1xf32>
                    %41 = broadcast %40 : tile<1xf32> -> tile<4xf32>
                    %42 = iota : tile<4xi64>
                    %43 = reshape %28 : tile<i64> -> tile<1xi64>
                    %44 = broadcast %43 : tile<1xi64> -> tile<4xi64>
                    %45 = addi %44, %42 : tile<4xi64>
                    %46 = constant <i64: 3> : tile<i64>
                    %47 = reshape %46 : tile<i64> -> tile<1xi64>
                    %48 = broadcast %47 : tile<1xi64> -> tile<4xi64>
                    %49 = cmpi less_than %42, %48, signed : tile<4xi64> -> tile<4xi1>
                    %50 = constant <i64: 3> : tile<i64>
                    %51 = addi %28, %50 : tile<i64>
                    %52 = constant <i64: 5> : tile<i64>
                    %53 = mini %51, %52 signed : tile<i64>
                    %54 = reshape %53 : tile<i64> -> tile<1xi64>
                    %55 = broadcast %54 : tile<1xi64> -> tile<4xi64>
                    %56 = cmpi less_than %45, %55, signed : tile<4xi64> -> tile<4xi1>
                    %57 = andi %49, %56 : tile<4xi1>
                    %58 = andi %57, %37 : tile<4xi1>
                    %59 = exti %8 signed : tile<i32> -> tile<i64>
                    %60 = reshape %59 : tile<i64> -> tile<1xi64>
                    %61 = broadcast %60 : tile<1xi64> -> tile<4xi64>
                    %62 = cmpi less_than %45, %61, unsigned : tile<4xi64> -> tile<4xi1>
                    %63 = reshape %9 : tile<ptr<f32>> -> tile<1xptr<f32>>
                    %64 = broadcast %63 : tile<1xptr<f32>> -> tile<4xptr<f32>>
                    %65 = offset %64, %45 : tile<4xptr<f32>>, tile<4xi64> -> tile<4xptr<f32>>
                    %66 = andi %62, %58 : tile<4xi1>
                    %67 = constant <f32: 0.0> : tile<f32>
                    %68 = reshape %67 : tile<f32> -> tile<1xf32>
                    %69 = broadcast %68 : tile<1xf32> -> tile<4xf32>
                    %70, %71 = load_ptr_tko weak %65, %66, %69 token=%6 : \
                        tile<4xptr<f32>>, tile<4xi1>, tile<4xf32> -> tile<4xf32>, token
                    %72 = join_tokens %6, %71 : token
                    %73 = select %58, %70, %41 : tile<4xi1>, tile<4xf32>
                    %74 = store_ptr_tko weak %65, %34, %66 token=%72 : \
                        tile<4xptr<f32>>, tile<4xf32>, tile<4xi1> -> token
                    %75 = iota : tile<4xi64>
                    %76 = reshape %30 : tile<i64> -> tile<1xi64>
                    %77 = broadcast %76 : tile<1xi64> -> tile<4xi64>
                    %78 = addi %77, %75 : tile<4xi64>
                    %79 = constant <i64: 3> : tile<i64>
                    %80 = reshape %79 : tile<i64> -> tile<1xi64>
                    %81 = broadcast %80 : tile<1xi64> -> tile<4xi64>
                    %82 = cmpi less_than %75, %81, signed : tile<4xi64> -> tile<4xi1>
                    %83 = constant <i64: 3> : tile<i64>
                    %84 = addi %30, %83 : tile<i64>
                    %85 = reshape %84 : tile<i64> -> tile<1xi64>
                    %86 = broadcast %85 : tile<1xi64> -> tile<4xi64>
                    %87 = cmpi less_than %78, %86, signed : tile<4xi64> -> tile<4xi1>
                    %88 = andi %82, %87 : tile<4xi1>
                    %89 = exti %11 signed : tile<i32> -> tile<i64>
                    %90 = reshape %89 : tile<i64> -> tile<1xi64>
                    %91 = broadcast %90 : tile<1xi64> -> tile<4xi64>
                    %92 = cmpi less_than %78, %91, unsigned : tile<4xi64> -> tile<4xi1>
                    %93 = reshape %12 : tile<ptr<f32>> -> tile<1xptr<f32>>
                    %94 = broadcast %93 : tile<1xptr<f32>> -> tile<4xptr<f32>>
                    %95 = offset %94, %78 : tile<4xptr<f32>>, tile<4xi64> -> tile<4xptr<f32>>
                    %96 = andi %92, %88 : tile<4xi1>
                    %97 = store_ptr_tko weak %95, %73, %96 token=%74 : \
                        tile<4xptr<f32>>, tile<4xf32>, tile<4xi1> -> token
                    return
                  }
                }
            "},
        );
    }

    #[test]
    fn test_lower_dead_masked_swap() {
        let call = KernelCallOperation::new(
            Grid::new(vec![]).unwrap(),
            vec![
                KernelParameter::whole_array(
                    ArrayType::new_static(DataType::I32, [3]),
                    KernelParameterAccess::ReadWrite,
                )
                .unwrap(),
                KernelParameter::whole_array(
                    ArrayType::new_static(DataType::Boolean, [3]),
                    KernelParameterAccess::ReadOnly,
                )
                .unwrap(),
            ],
        )
        .unwrap();
        let definition: KernelDefinition = KernelDefinition::trace(call, |(references, _)| {
            let context = references[0].context();
            let mask = references[1].read()?;
            let replacement = context.lift(ArrayIrValue::Array(Array::vector(vec![9i32; 3])?))?;
            context.masked_swap(&references[0], &replacement, &mask, -1i32)?;
            Ok(())
        })
        .unwrap();

        assert_eq!(
            lowered(&definition).text(),
            indoc! {"
                cuda_tile.module @ryft {
                  entry @ryft_cutile_kernel(%0: tile<ptr<i32>>, %1: tile<i32>, %2: tile<i32>, %3: tile<ptr<i1>>, \
                      %4: tile<i32>, %5: tile<i32>) {
                    %6 = make_token : token
                    %7 = assume bounded<0, ?>, %1 : tile<i32>
                    %8 = assume div_by<16>, %0 : tile<ptr<i32>>
                    %9 = assume bounded<0, ?>, %4 : tile<i32>
                    %10 = assume div_by<16>, %3 : tile<ptr<i1>>
                    %11 = constant <i32: 9> : tile<i32>
                    %12 = reshape %11 : tile<i32> -> tile<1xi32>
                    %13 = broadcast %12 : tile<1xi32> -> tile<4xi32>
                    %14 = iota : tile<4xi64>
                    %15 = constant <i64: 0> : tile<i64>
                    %16 = reshape %15 : tile<i64> -> tile<1xi64>
                    %17 = broadcast %16 : tile<1xi64> -> tile<4xi64>
                    %18 = addi %17, %14 : tile<4xi64>
                    %19 = constant <i64: 3> : tile<i64>
                    %20 = reshape %19 : tile<i64> -> tile<1xi64>
                    %21 = broadcast %20 : tile<1xi64> -> tile<4xi64>
                    %22 = cmpi less_than %14, %21, signed : tile<4xi64> -> tile<4xi1>
                    %23 = constant <i64: 0> : tile<i64>
                    %24 = constant <i64: 3> : tile<i64>
                    %25 = addi %23, %24 : tile<i64>
                    %26 = reshape %25 : tile<i64> -> tile<1xi64>
                    %27 = broadcast %26 : tile<1xi64> -> tile<4xi64>
                    %28 = cmpi less_than %18, %27, signed : tile<4xi64> -> tile<4xi1>
                    %29 = andi %22, %28 : tile<4xi1>
                    %30 = exti %9 signed : tile<i32> -> tile<i64>
                    %31 = reshape %30 : tile<i64> -> tile<1xi64>
                    %32 = broadcast %31 : tile<1xi64> -> tile<4xi64>
                    %33 = cmpi less_than %18, %32, unsigned : tile<4xi64> -> tile<4xi1>
                    %34 = reshape %10 : tile<ptr<i1>> -> tile<1xptr<i1>>
                    %35 = broadcast %34 : tile<1xptr<i1>> -> tile<4xptr<i1>>
                    %36 = offset %35, %18 : tile<4xptr<i1>>, tile<4xi64> -> tile<4xptr<i1>>
                    %37 = andi %33, %29 : tile<4xi1>
                    %38 = constant <i1: 0> : tile<i1>
                    %39 = reshape %38 : tile<i1> -> tile<1xi1>
                    %40 = broadcast %39 : tile<1xi1> -> tile<4xi1>
                    %41, %42 = load_ptr_tko weak %36, %37, %40 token=%6 : \
                        tile<4xptr<i1>>, tile<4xi1>, tile<4xi1> -> tile<4xi1>, token
                    %43 = join_tokens %6, %42 : token
                    %44 = iota : tile<4xi64>
                    %45 = constant <i64: 0> : tile<i64>
                    %46 = reshape %45 : tile<i64> -> tile<1xi64>
                    %47 = broadcast %46 : tile<1xi64> -> tile<4xi64>
                    %48 = addi %47, %44 : tile<4xi64>
                    %49 = constant <i64: 3> : tile<i64>
                    %50 = reshape %49 : tile<i64> -> tile<1xi64>
                    %51 = broadcast %50 : tile<1xi64> -> tile<4xi64>
                    %52 = cmpi less_than %44, %51, signed : tile<4xi64> -> tile<4xi1>
                    %53 = constant <i64: 0> : tile<i64>
                    %54 = constant <i64: 3> : tile<i64>
                    %55 = addi %53, %54 : tile<i64>
                    %56 = reshape %55 : tile<i64> -> tile<1xi64>
                    %57 = broadcast %56 : tile<1xi64> -> tile<4xi64>
                    %58 = cmpi less_than %48, %57, signed : tile<4xi64> -> tile<4xi1>
                    %59 = andi %52, %58 : tile<4xi1>
                    %60 = andi %59, %41 : tile<4xi1>
                    %61 = exti %7 signed : tile<i32> -> tile<i64>
                    %62 = reshape %61 : tile<i64> -> tile<1xi64>
                    %63 = broadcast %62 : tile<1xi64> -> tile<4xi64>
                    %64 = cmpi less_than %48, %63, unsigned : tile<4xi64> -> tile<4xi1>
                    %65 = reshape %8 : tile<ptr<i32>> -> tile<1xptr<i32>>
                    %66 = broadcast %65 : tile<1xptr<i32>> -> tile<4xptr<i32>>
                    %67 = offset %66, %48 : tile<4xptr<i32>>, tile<4xi64> -> tile<4xptr<i32>>
                    %68 = andi %64, %60 : tile<4xi1>
                    %69 = store_ptr_tko weak %67, %13, %68 token=%43 : \
                        tile<4xptr<i32>>, tile<4xi32>, tile<4xi1> -> token
                    return
                  }
                }
            "},
        );
    }

    #[test]
    fn test_lower_instruction_location() {
        let parameter =
            KernelParameter::whole_array(ArrayType::scalar(DataType::BF16), KernelParameterAccess::ReadWrite).unwrap();
        let call = KernelCallOperation::new(Grid::empty(), vec![parameter]).unwrap();

        let mut builder = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
        let destination = builder.add_input(call.body_input_types()[0].clone());
        let update = builder.add_constant(ArrayIrValue::Array(Array::scalar(bf16::from_f32(1.0)).unwrap()));
        let origin = Provenance::scope(ProvenanceScope::new("helper.rs:7:3"), Provenance::unknown());
        let provenance = Provenance::scope(ProvenanceScope::new("kernel.rs:11:5"), origin);
        builder
            .add_instruction(
                ReferenceAtomicAddUpdateOperation::new(),
                vec![],
                vec![destination, update],
                Some(provenance.clone()),
            )
            .unwrap();

        let definition =
            KernelDefinition::new(call, builder.build(vec![], vec![Placeholder], vec![]).unwrap()).unwrap();
        let kernel = definition.verify().unwrap();
        let target = Target::new(8, 0).unwrap();
        let error = lower(&kernel, target, &Options::default(), &KernelSchedule::default()).err().unwrap();

        let Error::Instruction { location, source } = &error else { panic!("{error:?}") };
        assert_eq!(location.instruction(), InstructionId::new(definition.body().entry_region_ref().id(), 0));
        assert_eq!(location.provenance(), &provenance);
        assert_eq!(location.to_string(), r#"^0[0] ("kernel.rs:11:5"::"helper.rs:7:3")"#);
        assert!(matches!(
            source.as_ref(),
            Error::Unsupported { operation: "reference_atomic_add_update", reason }
                if reason == "`bf16` atomic addition requires CUDA target `sm_90` or newer",
        ));

        let expected = location.clone();
        let error = KernelCompilationError::from(error);
        assert!(matches!(
            error,
            KernelCompilationError::Unsupported {
                owner,
                operation: "reference_atomic_add_update",
                capability,
                requested,
                location: Some(location),
                source: Some(source),
            } if owner == "ryft_cuda::kernels::cutile"
                && capability == "cuTile lowering"
                && requested == "`bf16` atomic addition requires CUDA target `sm_90` or newer"
                && *location == expected
                && matches!(*source, Error::Unsupported { .. }),
        ));
    }

    #[test]
    fn test_lower_atomic_add_updates() {
        // `ReferenceAtomicAddUpdateOperation` promotes a scalar `u32` update to `i64` and emits a masked device-scoped
        // acquire-release `atomic_rmw_tko` with `AtomicRMWMode::Add` (i.e., `mode = 3`).
        let atomic_call = KernelCallOperation::new(
            Grid::new(vec![]).unwrap(),
            vec![
                KernelParameter::whole_array(
                    ArrayType::new_static(DataType::I64, [2]),
                    KernelParameterAccess::ReadWrite,
                )
                .unwrap(),
            ],
        )
        .unwrap();

        let mut builder = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
        let destination = builder.add_input(atomic_call.body_input_types()[0].clone());
        let update = builder.add_constant(ArrayIrValue::Array(Array::scalar(5u32).unwrap()));
        builder
            .add_instruction(ReferenceAtomicAddUpdateOperation::new(), vec![], vec![destination, update], None)
            .unwrap();

        let atomic_definition =
            KernelDefinition::new(atomic_call, builder.build(vec![], vec![Placeholder], vec![]).unwrap()).unwrap();
        assert_eq!(
            lowered(&atomic_definition).text(),
            indoc! {"
                cuda_tile.module @ryft {
                  entry @ryft_cutile_kernel(%0: tile<ptr<i64>>, %1: tile<i32>, %2: tile<i32>) {
                    %3 = make_token : token
                    %4 = assume div_by<2>, %1 : tile<i32>
                    %5 = assume bounded<0, ?>, %4 : tile<i32>
                    %6 = assume div_by<2>, %5 : tile<i32>
                    %7 = assume div_by<16>, %0 : tile<ptr<i64>>
                    %8 = constant <i32: 5> : tile<i32>
                    %9 = iota : tile<2xi64>
                    %10 = constant <i64: 0> : tile<i64>
                    %11 = reshape %10 : tile<i64> -> tile<1xi64>
                    %12 = broadcast %11 : tile<1xi64> -> tile<2xi64>
                    %13 = addi %12, %9 : tile<2xi64>
                    %14 = constant <i64: 2> : tile<i64>
                    %15 = reshape %14 : tile<i64> -> tile<1xi64>
                    %16 = broadcast %15 : tile<1xi64> -> tile<2xi64>
                    %17 = cmpi less_than %9, %16, signed : tile<2xi64> -> tile<2xi1>
                    %18 = constant <i64: 0> : tile<i64>
                    %19 = constant <i64: 2> : tile<i64>
                    %20 = addi %18, %19 : tile<i64>
                    %21 = reshape %20 : tile<i64> -> tile<1xi64>
                    %22 = broadcast %21 : tile<1xi64> -> tile<2xi64>
                    %23 = cmpi less_than %13, %22, signed : tile<2xi64> -> tile<2xi1>
                    %24 = andi %17, %23 : tile<2xi1>
                    %25 = exti %6 signed : tile<i32> -> tile<i64>
                    %26 = reshape %25 : tile<i64> -> tile<1xi64>
                    %27 = broadcast %26 : tile<1xi64> -> tile<2xi64>
                    %28 = cmpi less_than %13, %27, unsigned : tile<2xi64> -> tile<2xi1>
                    %29 = reshape %7 : tile<ptr<i64>> -> tile<1xptr<i64>>
                    %30 = broadcast %29 : tile<1xptr<i64>> -> tile<2xptr<i64>>
                    %31 = offset %30, %13 : tile<2xptr<i64>>, tile<2xi64> -> tile<2xptr<i64>>
                    %32 = andi %28, %24 : tile<2xi1>
                    %33 = exti %8 unsigned : tile<i32> -> tile<i64>
                    %34 = reshape %33 : tile<i64> -> tile<1xi64>
                    %35 = broadcast %34 : tile<1xi64> -> tile<2xi64>
                    %36, %37 = atomic_rmw_tko acq_rel device %31, %35, %32, %3 {mode = 3} : \
                        tile<2xptr<i64>>, tile<2xi64>, tile<2xi1>, token -> tile<2xi64>, token
                    return
                  }
                }
            "},
        );

        // Intersect the explicit mask with the window bounds before entering the compare-and-swap loop.
        let masked_call = KernelCallOperation::new(
            Grid::new(vec![]).unwrap(),
            vec![
                KernelParameter::whole_array(
                    ArrayType::new_static(DataType::F32, [2]),
                    KernelParameterAccess::ReadWrite,
                )
                .unwrap(),
            ],
        )
        .unwrap();

        let mut builder = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
        let destination = builder.add_input(masked_call.body_input_types()[0].clone());
        let value = builder.add_constant(ArrayIrValue::Array(Array::vector(vec![5f32, 5.0]).unwrap()));
        let mask = builder.add_constant(ArrayIrValue::Array(Array::vector(vec![true, true]).unwrap()));
        builder
            .add_instruction(MaskedAtomicAddUpdateOperation::new(), vec![], vec![destination, value, mask], None)
            .unwrap();

        let masked_definition =
            KernelDefinition::new(masked_call, builder.build(vec![], vec![Placeholder], vec![]).unwrap()).unwrap();
        assert_eq!(
            lowered(&masked_definition).text(),
            indoc! {"
                cuda_tile.module @ryft {
                  entry @ryft_cutile_kernel(%0: tile<ptr<f32>>, %1: tile<i32>, %2: tile<i32>) {
                    %3 = make_token : token
                    %4 = assume div_by<2>, %1 : tile<i32>
                    %5 = assume bounded<0, ?>, %4 : tile<i32>
                    %6 = assume div_by<2>, %5 : tile<i32>
                    %7 = assume div_by<16>, %0 : tile<ptr<f32>>
                    %8 = constant <i32: 1084227584> : tile<i32>
                    %9 = bitcast %8 : tile<i32> -> tile<f32>
                    %10 = reshape %9 : tile<f32> -> tile<1xf32>
                    %11 = broadcast %10 : tile<1xf32> -> tile<2xf32>
                    %12 = constant <i1: 1> : tile<i1>
                    %13 = reshape %12 : tile<i1> -> tile<1xi1>
                    %14 = broadcast %13 : tile<1xi1> -> tile<2xi1>
                    %15 = iota : tile<2xi64>
                    %16 = constant <i64: 0> : tile<i64>
                    %17 = reshape %16 : tile<i64> -> tile<1xi64>
                    %18 = broadcast %17 : tile<1xi64> -> tile<2xi64>
                    %19 = addi %18, %15 : tile<2xi64>
                    %20 = constant <i64: 2> : tile<i64>
                    %21 = reshape %20 : tile<i64> -> tile<1xi64>
                    %22 = broadcast %21 : tile<1xi64> -> tile<2xi64>
                    %23 = cmpi less_than %15, %22, signed : tile<2xi64> -> tile<2xi1>
                    %24 = constant <i64: 0> : tile<i64>
                    %25 = constant <i64: 2> : tile<i64>
                    %26 = addi %24, %25 : tile<i64>
                    %27 = reshape %26 : tile<i64> -> tile<1xi64>
                    %28 = broadcast %27 : tile<1xi64> -> tile<2xi64>
                    %29 = cmpi less_than %19, %28, signed : tile<2xi64> -> tile<2xi1>
                    %30 = andi %23, %29 : tile<2xi1>
                    %31 = andi %30, %14 : tile<2xi1>
                    %32 = exti %6 signed : tile<i32> -> tile<i64>
                    %33 = reshape %32 : tile<i64> -> tile<1xi64>
                    %34 = broadcast %33 : tile<1xi64> -> tile<2xi64>
                    %35 = cmpi less_than %19, %34, unsigned : tile<2xi64> -> tile<2xi1>
                    %36 = reshape %7 : tile<ptr<f32>> -> tile<1xptr<f32>>
                    %37 = broadcast %36 : tile<1xptr<f32>> -> tile<2xptr<f32>>
                    %38 = offset %37, %19 : tile<2xptr<f32>>, tile<2xi64> -> tile<2xptr<f32>>
                    %39 = andi %35, %31 : tile<2xi1>
                    %40 = constant <f32: 0.0> : tile<2xf32>
                    %41, %42 = load_ptr_tko relaxed device %38, %39, %40 token=%3 : \
                        tile<2xptr<f32>>, tile<2xi1>, tile<2xf32> -> tile<2xf32>, token
                    %57 = cuda_tile.loop iter_values(%43 = %41, %44 = %39, %45 = %42) : \
                        tile<2xf32>, tile<2xi1>, token -> token {
                      %46 = addf %43, %11 : tile<2xf32>
                      %47, %48 = atomic_cas_tko relaxed device %38, %43, %46, %44 token=%45 : \
                          tile<2xptr<f32>>, tile<2xf32>, tile<2xf32>, tile<2xi1>, token -> tile<2xf32>, token
                      %49 = select %44, %47, %43 : tile<2xi1>, tile<2xf32>
                      %50 = bitcast %49 : tile<2xf32> -> tile<2xi32>
                      %51 = bitcast %43 : tile<2xf32> -> tile<2xi32>
                      %52 = cmpi not_equal %50, %51, unsigned : tile<2xi32> -> tile<2xi1>
                      %56 = reduce %52 dim=0 identities=[0] : tile<2xi1> -> tile<i1> {
                      ^bb0(%53: tile<i1>, %54: tile<i1>):
                        %55 = ori %53, %54 : tile<i1>
                        yield %55 : tile<i1>
                      }
                      if %56 {
                        continue %49, %52, %48 : tile<2xf32>, tile<2xi1>, token
                      }
                      break %48 : token
                    }
                    return
                  }
                }
            "},
        );

        // `bf16` atomic addition passes module validation on `sm_90`+ and is rejected on `sm_80`.
        let bf16_call = KernelCallOperation::new(
            Grid::new(vec![]).unwrap(),
            vec![
                KernelParameter::whole_array(ArrayType::scalar(DataType::BF16), KernelParameterAccess::ReadWrite)
                    .unwrap(),
            ],
        )
        .unwrap();

        let mut builder = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
        let destination = builder.add_input(bf16_call.body_input_types()[0].clone());
        let update = builder.add_constant(ArrayIrValue::Array(Array::scalar(bf16::from_f32(1.0)).unwrap()));
        builder
            .add_instruction(ReferenceAtomicAddUpdateOperation::new(), vec![], vec![destination, update], None)
            .unwrap();

        let bf16_definition =
            KernelDefinition::new(bf16_call, builder.build(vec![], vec![Placeholder], vec![]).unwrap()).unwrap();
        let bf16_kernel = bf16_definition.verify().unwrap();
        assert_eq!(
            lower(&bf16_kernel, Target::new(9, 0).unwrap(), &Options::default(), &KernelSchedule::default())
                .unwrap()
                .text(),
            indoc! {"
                cuda_tile.module @ryft {
                  entry @ryft_cutile_kernel(%0: tile<ptr<bf16>>, %1: tile<i32>, %2: tile<i32>) {
                    %3 = make_token : token
                    %4 = assume bounded<0, ?>, %1 : tile<i32>
                    %5 = assume div_by<16>, %0 : tile<ptr<bf16>>
                    %6 = constant <i16: 16256> : tile<i16>
                    %7 = bitcast %6 : tile<i16> -> tile<bf16>
                    %8 = constant <i64: 0> : tile<i64>
                    %9 = constant <i1: 1> : tile<i1>
                    %10 = exti %4 signed : tile<i32> -> tile<i64>
                    %11 = cmpi less_than %8, %10, unsigned : tile<i64> -> tile<i1>
                    %12 = offset %5, %8 : tile<ptr<bf16>>, tile<i64> -> tile<ptr<bf16>>
                    %13 = andi %11, %9 : tile<i1>
                    %14, %15 = atomic_rmw_tko acq_rel device %12, %7, %13, %3 {mode = 4} : \
                        tile<ptr<bf16>>, tile<bf16>, tile<i1>, token -> tile<bf16>, token
                    return
                  }
                }
            "},
        );
        assert!(matches!(
            lower(&bf16_kernel, Target::new(8, 0).unwrap(), &Options::default(), &KernelSchedule::default())
                .map_err(Error::into_cause),
            Err(Error::Unsupported { operation: "reference_atomic_add_update", reason })
                if reason == "`bf16` atomic addition requires CUDA target `sm_90` or newer",
        ));

        let bf16_masked_call = KernelCallOperation::new(
            Grid::new(vec![]).unwrap(),
            vec![
                KernelParameter::whole_array(ArrayType::scalar(DataType::BF16), KernelParameterAccess::ReadWrite)
                    .unwrap(),
            ],
        )
        .unwrap();

        let mut builder = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
        let destination = builder.add_input(bf16_masked_call.body_input_types()[0].clone());
        let update = builder.add_constant(ArrayIrValue::Array(Array::scalar(bf16::from_f32(1.0)).unwrap()));
        let mask = builder.add_constant(ArrayIrValue::Array(Array::scalar(true).unwrap()));
        builder
            .add_instruction(MaskedAtomicAddUpdateOperation::new(), vec![], vec![destination, update, mask], None)
            .unwrap();

        let bf16_masked_definition =
            KernelDefinition::new(bf16_masked_call, builder.build(vec![], vec![Placeholder], vec![]).unwrap()).unwrap();
        let bf16_masked_kernel = bf16_masked_definition.verify().unwrap();
        assert!(matches!(
            lower(&bf16_masked_kernel, Target::new(8, 0).unwrap(), &Options::default(), &KernelSchedule::default())
                .map_err(Error::into_cause),
            Err(Error::Unsupported { operation: "masked_atomic_add_update", reason })
                if reason == "`bf16` atomic addition requires CUDA target `sm_90` or newer",
        ));

        // Narrow integer and `FP8` element types are rejected by both atomic addition carriers.
        let atomic_reason =
            "atomic addition requires 32/64-bit integer or `f16`, `bf16`, `f32`, or `f64` elements".to_owned();
        for (data_type, scalar) in [
            (DataType::I8, Array::scalar(1i8).unwrap()),
            (DataType::U16, Array::scalar(1u16).unwrap()),
            (DataType::F8E4M3FN, Array::scalar(f8e4m3fn::from_f32(1.0).unwrap()).unwrap()),
        ] {
            let call = KernelCallOperation::new(
                Grid::new(vec![]).unwrap(),
                vec![
                    KernelParameter::whole_array(ArrayType::scalar(data_type), KernelParameterAccess::ReadWrite)
                        .unwrap(),
                ],
            )
            .unwrap();

            let mut builder = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
            let destination = builder.add_input(call.body_input_types()[0].clone());
            let update = builder.add_constant(ArrayIrValue::Array(scalar.clone()));
            builder
                .add_instruction(ReferenceAtomicAddUpdateOperation::new(), vec![], vec![destination, update], None)
                .unwrap();

            let unmasked =
                KernelDefinition::new(call.clone(), builder.build(vec![], vec![Placeholder], vec![]).unwrap()).unwrap();
            assert_eq!(rejection(&unmasked), ("reference_atomic_add_update", atomic_reason.clone()));

            let mut builder = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
            let destination = builder.add_input(call.body_input_types()[0].clone());
            let update = builder.add_constant(ArrayIrValue::Array(scalar));
            let mask = builder.add_constant(ArrayIrValue::Array(Array::scalar(true).unwrap()));
            builder
                .add_instruction(MaskedAtomicAddUpdateOperation::new(), vec![], vec![destination, update, mask], None)
                .unwrap();
            let masked =
                KernelDefinition::new(call, builder.build(vec![], vec![Placeholder], vec![]).unwrap()).unwrap();
            assert_eq!(rejection(&masked), ("masked_atomic_add_update", atomic_reason.clone()));
        }
    }

    #[test]
    fn test_lower_window_mask() {
        // The mask is false at the padding element of the second window and at the physical padding of every tile.
        let operation = tiled_call(vec![
            (ArrayType::new_static(DataType::F32, [5]), KernelParameterAccess::ReadOnly, BoundaryPolicy::Masked),
            (ArrayType::new_static(DataType::Boolean, [6]), KernelParameterAccess::WriteOnly, BoundaryPolicy::InBounds),
        ]);
        let definition: KernelDefinition = KernelDefinition::trace(operation, |(references, _)| {
            references[1].write(&references[0].context().window_mask(&references[0])?)
        })
        .unwrap();
        assert_eq!(
            lowered(&definition).text(),
            indoc! {"
                cuda_tile.module @ryft {
                  entry @ryft_cutile_kernel(%0: tile<ptr<f32>>, %1: tile<i32>, %2: tile<i32>, %3: tile<ptr<i1>>, \
                      %4: tile<i32>, %5: tile<i32>) {
                    %6 = make_token : token
                    %7 = assume div_by<2>, %4 : tile<i32>
                    %8 = assume bounded<0, ?>, %7 : tile<i32>
                    %9 = assume div_by<2>, %8 : tile<i32>
                    %10 = assume div_by<16>, %3 : tile<ptr<i1>>
                    %11, %12, %13 = get_tile_block_id : tile<i32>
                    %14 = exti %11 signed : tile<i32> -> tile<i64>
                    %15 = constant <i64: 2> : tile<i64>
                    %16 = remi %14, %15 signed : tile<i64>
                    %17 = constant <i64: 0> : tile<i64>
                    %18 = cmpi less_than %16, %17, signed : tile<i64> -> tile<i1>
                    %19 = constant <i1: 0> : tile<i1>
                    %20 = xori %18, %19 : tile<i1>
                    %21 = cmpi not_equal %16, %17, signed : tile<i64> -> tile<i1>
                    %22 = andi %20, %21 : tile<i1>
                    %23 = addi %16, %15 : tile<i64>
                    %24 = select %22, %23, %16 : tile<i1>, tile<i64>
                    %25 = constant <i64: 3> : tile<i64>
                    %26 = muli %24, %25 : tile<i64>
                    %27 = constant <i64: 3> : tile<i64>
                    %28 = muli %24, %27 : tile<i64>
                    %29 = iota : tile<4xi64>
                    %30 = reshape %26 : tile<i64> -> tile<1xi64>
                    %31 = broadcast %30 : tile<1xi64> -> tile<4xi64>
                    %32 = addi %31, %29 : tile<4xi64>
                    %33 = constant <i64: 3> : tile<i64>
                    %34 = reshape %33 : tile<i64> -> tile<1xi64>
                    %35 = broadcast %34 : tile<1xi64> -> tile<4xi64>
                    %36 = cmpi less_than %29, %35, signed : tile<4xi64> -> tile<4xi1>
                    %37 = constant <i64: 3> : tile<i64>
                    %38 = addi %26, %37 : tile<i64>
                    %39 = constant <i64: 5> : tile<i64>
                    %40 = mini %38, %39 signed : tile<i64>
                    %41 = reshape %40 : tile<i64> -> tile<1xi64>
                    %42 = broadcast %41 : tile<1xi64> -> tile<4xi64>
                    %43 = cmpi less_than %32, %42, signed : tile<4xi64> -> tile<4xi1>
                    %44 = andi %36, %43 : tile<4xi1>
                    %45 = iota : tile<4xi64>
                    %46 = reshape %28 : tile<i64> -> tile<1xi64>
                    %47 = broadcast %46 : tile<1xi64> -> tile<4xi64>
                    %48 = addi %47, %45 : tile<4xi64>
                    %49 = constant <i64: 3> : tile<i64>
                    %50 = reshape %49 : tile<i64> -> tile<1xi64>
                    %51 = broadcast %50 : tile<1xi64> -> tile<4xi64>
                    %52 = cmpi less_than %45, %51, signed : tile<4xi64> -> tile<4xi1>
                    %53 = constant <i64: 3> : tile<i64>
                    %54 = addi %28, %53 : tile<i64>
                    %55 = reshape %54 : tile<i64> -> tile<1xi64>
                    %56 = broadcast %55 : tile<1xi64> -> tile<4xi64>
                    %57 = cmpi less_than %48, %56, signed : tile<4xi64> -> tile<4xi1>
                    %58 = andi %52, %57 : tile<4xi1>
                    %59 = exti %9 signed : tile<i32> -> tile<i64>
                    %60 = reshape %59 : tile<i64> -> tile<1xi64>
                    %61 = broadcast %60 : tile<1xi64> -> tile<4xi64>
                    %62 = cmpi less_than %48, %61, unsigned : tile<4xi64> -> tile<4xi1>
                    %63 = reshape %10 : tile<ptr<i1>> -> tile<1xptr<i1>>
                    %64 = broadcast %63 : tile<1xptr<i1>> -> tile<4xptr<i1>>
                    %65 = offset %64, %48 : tile<4xptr<i1>>, tile<4xi64> -> tile<4xptr<i1>>
                    %66 = andi %62, %58 : tile<4xi1>
                    %67 = store_ptr_tko weak %65, %44, %66 token=%6 : tile<4xptr<i1>>, tile<4xi1>, tile<4xi1> -> token
                    return
                  }
                }
            "},
        );

        // `WindowMaskOperation` applies its own static `Index` and `Slice` reference transforms before computing the
        // window validity mask, and folds unconditionally valid rank-0 windows to `true`.
        let build_mask = |source: ArrayType, output: ArrayType, transforms: Vec<ArrayReferenceTransform>| {
            let call = KernelCallOperation::new(
                Grid::new(vec![]).unwrap(),
                vec![
                    KernelParameter::whole_array(source, KernelParameterAccess::ReadOnly).unwrap(),
                    KernelParameter::whole_array(output, KernelParameterAccess::WriteOnly).unwrap(),
                ],
            )
            .unwrap();

            let mut builder = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
            let inputs =
                call.body_input_types().into_iter().map(|r#type| builder.add_input(r#type)).collect::<Vec<_>>();
            let mask = builder
                .add_instruction(WindowMaskOperation::new().with_transforms(transforms), vec![], vec![inputs[0]], None)
                .unwrap()[0];
            builder
                .add_instruction(ReferenceWriteOperation::new(), vec![], vec![inputs[1], mask], None)
                .unwrap();
            KernelDefinition::new(call, builder.build(vec![], vec![Placeholder; 2], vec![]).unwrap()).unwrap()
        };

        let scalar_mask = build_mask(ArrayType::scalar(DataType::F32), ArrayType::scalar(DataType::Boolean), vec![]);
        assert_eq!(slice_body(lowered(&scalar_mask).text(), 0), "%0 = constant <i1: 1> : tile<i1>\n");

        let indexed_mask = build_mask(
            ArrayType::new_static(DataType::F32, [4]),
            ArrayType::scalar(DataType::Boolean),
            vec![ArrayReferenceTransform::Index { axis: 0, index: ArrayReferenceTransformIndex::Static(2) }],
        );
        assert_eq!(
            slice_body(lowered(&indexed_mask).text(), 0),
            indoc! {"
                %0 = constant <i64: 0> : tile<i64>
                %1 = constant <i64: 2> : tile<i64>
                %2 = addi %0, %1 : tile<i64>
                %3 = constant <i64: 0> : tile<i64>
                %4 = constant <i64: 4> : tile<i64>
                %5 = addi %3, %4 : tile<i64>
                %6 = cmpi less_than %2, %5, signed : tile<i64> -> tile<i1>
            "},
        );

        let sliced_mask = build_mask(
            ArrayType::new_static(DataType::F32, [4]),
            ArrayType::new_static(DataType::Boolean, [2]),
            vec![ArrayReferenceTransform::Slice { axes: vec![ArraySliceAxis::new(1, 2, 1)] }],
        );
        assert_eq!(
            slice_body(lowered(&sliced_mask).text(), 1),
            indoc! {"
                %0 = constant <i64: 0> : tile<i64>
                %1 = constant <i64: 1> : tile<i64>
                %2 = addi %0, %1 : tile<i64>
                %3 = constant <i64: 0> : tile<i64>
                %4 = constant <i64: 4> : tile<i64>
                %5 = addi %3, %4 : tile<i64>
                %6 = constant <i64: 2> : tile<i64>
                %7 = addi %2, %6 : tile<i64>
                %8 = mini %5, %7 signed : tile<i64>
                %9 = iota : tile<2xi64>
                %10 = reshape %2 : tile<i64> -> tile<1xi64>
                %11 = broadcast %10 : tile<1xi64> -> tile<2xi64>
                %12 = addi %11, %9 : tile<2xi64>
                %13 = constant <i64: 2> : tile<i64>
                %14 = reshape %13 : tile<i64> -> tile<1xi64>
                %15 = broadcast %14 : tile<1xi64> -> tile<2xi64>
                %16 = cmpi less_than %9, %15, signed : tile<2xi64> -> tile<2xi1>
                %17 = reshape %8 : tile<i64> -> tile<1xi64>
                %18 = broadcast %17 : tile<1xi64> -> tile<2xi64>
                %19 = cmpi less_than %12, %18, signed : tile<2xi64> -> tile<2xi1>
                %20 = andi %16, %19 : tile<2xi1>
            "},
        );

        let sliced_then_indexed_mask = build_mask(
            ArrayType::new_static(DataType::F32, [4]),
            ArrayType::scalar(DataType::Boolean),
            vec![
                ArrayReferenceTransform::Slice { axes: vec![ArraySliceAxis::new(1, 2, 1)] },
                ArrayReferenceTransform::Index { axis: 0, index: ArrayReferenceTransformIndex::Static(1) },
            ],
        );
        assert_eq!(
            slice_body(lowered(&sliced_then_indexed_mask).text(), 0),
            indoc! {"
                %0 = constant <i64: 0> : tile<i64>
                %1 = constant <i64: 1> : tile<i64>
                %2 = addi %0, %1 : tile<i64>
                %3 = constant <i64: 0> : tile<i64>
                %4 = constant <i64: 4> : tile<i64>
                %5 = addi %3, %4 : tile<i64>
                %6 = constant <i64: 2> : tile<i64>
                %7 = addi %2, %6 : tile<i64>
                %8 = mini %5, %7 signed : tile<i64>
                %9 = constant <i64: 1> : tile<i64>
                %10 = addi %2, %9 : tile<i64>
                %11 = cmpi less_than %10, %8, signed : tile<i64> -> tile<i1>
            "},
        );
    }

    #[test]
    fn test_lowering_charge() {
        let mut lowering = empty_lowering(1);
        lowering.charge(1).unwrap();
        assert_eq!(lowering.remaining, 0);
        assert!(matches!(
            lowering.charge(1),
            Err(Error::Invalid { message }) if message == "source construction exceeds the instruction budget",
        ));
    }

    #[test]
    fn test_lowering_arithmetic_dimensions() {
        let left = DimensionType::from(Dimension::Static(7));
        let right = DimensionType::from(Dimension::Static(3));
        assert_eq!(
            dimension_body(DimensionOperation::Constant(ConstantOperation::new(DimensionValue::constant(42).unwrap())))
                .unwrap(),
            "%0 = constant <i64: 42> : tile<i64>\n",
        );

        for (operation, expected) in [
            (
                DimensionOperation::Max(DimensionMaxOperation::new(&left, &right).unwrap()),
                indoc! {"
                    %0 = constant <i64: 7> : tile<i64>
                    %1 = constant <i64: 3> : tile<i64>
                    %2 = maxi %0, %1 signed : tile<i64>
                "},
            ),
            (
                DimensionOperation::Min(DimensionMinOperation::new(&left, &right).unwrap()),
                indoc! {"
                    %0 = constant <i64: 7> : tile<i64>
                    %1 = constant <i64: 3> : tile<i64>
                    %2 = mini %0, %1 signed : tile<i64>
                "},
            ),
            (
                DimensionOperation::Add(DimensionAddOperation::new(&left, &right).unwrap()),
                indoc! {"
                    %0 = constant <i64: 7> : tile<i64>
                    %1 = constant <i64: 3> : tile<i64>
                    %2 = addi %0, %1 : tile<i64>
                "},
            ),
            (
                DimensionOperation::Sub(DimensionSubOperation::new(&left, &right).unwrap()),
                indoc! {"
                    %0 = constant <i64: 7> : tile<i64>
                    %1 = constant <i64: 3> : tile<i64>
                    %2 = subi %0, %1 : tile<i64>
                "},
            ),
            (
                DimensionOperation::SaturatingSub(SaturatingSubOperation::new()),
                indoc! {"
                    %0 = constant <i64: 7> : tile<i64>
                    %1 = constant <i64: 3> : tile<i64>
                    %2 = subi %0, %1 : tile<i64>
                    %3 = constant <i64: 0> : tile<i64>
                    %4 = maxi %2, %3 signed : tile<i64>
                "},
            ),
            (
                DimensionOperation::Mul(DimensionMulOperation::new(&left, &right).unwrap()),
                indoc! {"
                    %0 = constant <i64: 7> : tile<i64>
                    %1 = constant <i64: 3> : tile<i64>
                    %2 = muli %0, %1 : tile<i64>
                "},
            ),
            (
                DimensionOperation::Div(DimensionDivOperation::new(&left, &right).unwrap()),
                indoc! {"
                    %0 = constant <i64: 7> : tile<i64>
                    %1 = constant <i64: 3> : tile<i64>
                    %2 = divi %0, %1 signed rounding negative_inf : tile<i64>
                "},
            ),
            (
                DimensionOperation::Rem(DimensionRemOperation::new(&left, &right).unwrap()),
                indoc! {"
                    %0 = constant <i64: 7> : tile<i64>
                    %1 = constant <i64: 3> : tile<i64>
                    %2 = remi %0, %1 signed : tile<i64>
                "},
            ),
        ] {
            assert_eq!(dimension_body(operation).unwrap(), expected);
        }

        let pow = DimensionOperation::Pow(DimensionPowOperation::new(&left, &right).unwrap());
        assert!(matches!(
            dimension_body(pow),
            Err(Error::Unsupported { operation: "dimension_pow", reason })
                if reason == "dimension operation is outside the arithmetic subset",
        ));
    }

    #[test]
    fn test_lowering_constant_tile_and_budget() {
        let mut lowering = empty_lowering(2);
        let oversized = Array::vector(vec![1i32, 2, 3]).unwrap();
        assert!(matches!(
            lowering.constant("constant", &oversized),
            Err(Error::Invalid { message }) if message == "source construction exceeds the instruction budget",
        ));

        // An empty literal still has one physical element.
        let empty = Array::vector(Vec::<i32>::new()).unwrap();
        let value = lowering.constant("constant", &empty).unwrap();
        assert_eq!(lowering.function.r#type(value), &tile(&[1], ScalarType::I32));
        assert_eq!(lowering.remaining, 2);

        let five = ArrayType::new_static(DataType::I32, [1, 1, 1, 1, 1]);
        let call = KernelCallOperation::new(
            Grid::new(vec![]).unwrap(),
            vec![
                KernelParameter::whole_array(
                    ArrayType::new_static(DataType::I32, [1, 1, 1, 1]),
                    KernelParameterAccess::WriteOnly,
                )
                .unwrap(),
            ],
        )
        .unwrap();

        let constant_definition: KernelDefinition = KernelDefinition::trace(call.clone(), |(references, _)| {
            let context = references[0].context();
            let literal = context.lift(ArrayIrValue::Array(Array::from_fn_elements(five.clone(), |_| Ok(1i32))?))?;
            let reduced = context
                .bind(ArrayOperation::Reduce(ReduceOperation::new(vec![0], ReductionKind::Sum)), vec![], &[literal])?
                .remove(0);
            references[0].write(&reduced)
        })
        .unwrap();

        assert_eq!(
            rejection(&constant_definition),
            ("constant", "tile exceeds rank 4 or 1048576 physical elements".to_owned()),
        );

        let broadcast_definition: KernelDefinition = KernelDefinition::trace(call, |(references, _)| {
            let context = references[0].context();
            let scalar = context.lift(ArrayIrValue::Array(Array::scalar(1i32)?))?;
            let expanded = context
                .bind(ArrayOperation::Broadcast(BroadcastOperation::new(five, vec![])), vec![], &[scalar])?
                .remove(0);
            let reduced = context
                .bind(ArrayOperation::Reduce(ReduceOperation::new(vec![0], ReductionKind::Sum)), vec![], &[expanded])?
                .remove(0);
            references[0].write(&reduced)
        })
        .unwrap();

        assert_eq!(
            rejection(&broadcast_definition),
            ("broadcast", "tile exceeds rank 4 or 1048576 physical elements".to_owned()),
        );
    }

    #[test]
    fn test_lowering_array_promotes_inputs() {
        let scalar = ArrayType::scalar;
        let add = ArrayOperation::Add(AddOperation::new());
        for (types, expected) in [
            (
                [DataType::I64, DataType::U64],
                indoc! {"
                    %2 = itof %0 signed : tile<i64> -> tile<f64>
                    %3 = itof %1 unsigned : tile<i64> -> tile<f64>
                    %4 = addf %2, %3 : tile<f64>
                "},
            ),
            (
                [DataType::I32, DataType::U32],
                indoc! {"
                    %2 = exti %0 signed : tile<i32> -> tile<i64>
                    %3 = exti %1 unsigned : tile<i32> -> tile<i64>
                    %4 = addi %2, %3 : tile<i64>
                "},
            ),
            (
                [DataType::I64, DataType::F16],
                indoc! {"
                    %2 = itof %0 signed : tile<i64> -> tile<f16>
                    %3 = addf %2, %1 : tile<f16>
                "},
            ),
        ] {
            assert_eq!(array_body(add.clone(), &types.map(scalar)).unwrap(), expected);
        }

        let vector_add =
            array_body(add, &[ArrayType::new_static(DataType::I32, [2]), ArrayType::new_static(DataType::U32, [2])])
                .unwrap();
        assert_eq!(
            vector_add,
            indoc! {"
                %2 = exti %0 signed : tile<2xi32> -> tile<2xi64>
                %3 = exti %1 unsigned : tile<2xi32> -> tile<2xi64>
                %4 = addi %2, %3 : tile<2xi64>
            "},
        );

        let compare = ArrayOperation::Compare(CompareOperation::new(ComparisonDirection::LessThan));
        assert_eq!(
            array_body(compare, &[scalar(DataType::I64), scalar(DataType::U64)]).unwrap(),
            indoc! {"
                %2 = itof %0 signed : tile<i64> -> tile<f64>
                %3 = itof %1 unsigned : tile<i64> -> tile<f64>
                %4 = cmpf less_than ordered %2, %3 : tile<f64> -> tile<i1>
            "},
        );

        let select = ArrayOperation::Select(SelectOperation::new());
        assert_eq!(
            array_body(select, &[scalar(DataType::Boolean), scalar(DataType::U32), scalar(DataType::I64)]).unwrap(),
            indoc! {"
                %3 = exti %1 unsigned : tile<i32> -> tile<i64>
                %4 = select %0, %3, %2 : tile<i1>, tile<i64>
            "},
        );

        let clamp = ArrayOperation::Clamp(ClampOperation::new());
        assert_eq!(
            array_body(clamp, &[scalar(DataType::I16), scalar(DataType::U16), scalar(DataType::I32)]).unwrap(),
            indoc! {"
                %3 = exti %0 signed : tile<i16> -> tile<i32>
                %4 = exti %1 unsigned : tile<i16> -> tile<i32>
                %5 = maxi %4, %3 signed : tile<i32>
                %6 = mini %5, %2 signed : tile<i32>
            "},
        );

        let pow = ArrayOperation::Pow(PowOperation::new());
        assert_eq!(
            array_body(pow, &[scalar(DataType::F16), scalar(DataType::F32)]).unwrap(),
            indoc! {"
                %2 = ftof %0 : tile<f16> -> tile<f32>
                %3 = pow %2, %1 : tile<f32>
            "},
        );
    }

    #[test]
    fn test_lowering_array_zero_and_one() {
        let f32_tile = ArrayType::new_static(DataType::F32, [3]);
        for (operation, input_types, expected) in [
            (
                ArrayOperation::Zero(ZeroOperation::new(f32_tile.clone())),
                vec![],
                "%0 = constant <f32: 0.0> : tile<4xf32>\n",
            ),
            (
                ArrayOperation::ZeroLike(ZeroLikeOperation::new()),
                vec![ArrayType::new_static(DataType::I8, [3])],
                "%0 = constant <i8: 0> : tile<4xi8>\n",
            ),
            (ArrayOperation::One(OneOperation::new(f32_tile)), vec![], "%0 = constant <f32: 1.0> : tile<4xf32>\n"),
            (
                ArrayOperation::OneLike(OneLikeOperation::new()),
                vec![ArrayType::new_static(DataType::U16, [3])],
                "%0 = constant <i16: 1> : tile<4xi16>\n",
            ),
            (
                ArrayOperation::One(OneOperation::new(ArrayType::new_static(DataType::F8E4M3FN, [3]))),
                vec![],
                "%0 = constant <f8e4m3fn: 56> : tile<4xf8e4m3fn>\n",
            ),
            (
                ArrayOperation::One(OneOperation::new(ArrayType::new_static(DataType::F8E5M2, [3]))),
                vec![],
                "%0 = constant <f8e5m2: 60> : tile<4xf8e5m2>\n",
            ),
        ] {
            assert_eq!(array_body(operation, &input_types).unwrap(), expected);
        }

        let fp4_type = ArrayType::new_static(DataType::F4E2M1FN, [4]);
        let fp4_zero = ArrayOperation::Zero(ZeroOperation::new(fp4_type));
        assert!(matches!(
            lower_array(&fp4_zero, &[]),
            Err(Error::Unsupported { operation: "zero", reason })
                if reason
                    == "canonical FP4 uses byte-per-value storage whereas packed cuTile FP4 requires an explicit \
                        storage and rounding contract",
        ));

        let complex_type = ArrayType::new_static(DataType::C64, [4]);
        let complex_zero = ArrayOperation::Zero(ZeroOperation::new(complex_type));
        assert!(matches!(
            lower_array(&complex_zero, &[]),
            Err(Error::Unsupported { operation: "zero", reason })
                if reason == "element data type is outside the qualified cuTile subset",
        ));

        let explicit_mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Explicit).unwrap()]).unwrap();
        let explicit_sharding = Sharding::new(explicit_mesh, vec![ShardingDimension::sharded(["x"])]).unwrap();
        let explicit_type = ArrayType::new_static(DataType::F32, [4]).with_sharding(explicit_sharding).unwrap();
        let explicit_zero = ArrayOperation::Zero(ZeroOperation::new(explicit_type));
        assert!(matches!(
            lower_array(&explicit_zero, &[]),
            Err(Error::Unsupported { operation: "zero", reason }) if reason == "requires local manual-only sharding",
        ));
    }

    #[test]
    fn test_lowering_array_boolean_splats() {
        // Both a partial byte and a multi-byte tile take a single splat byte. Only that byte changes between the two
        // otherwise identical modules, including the live store into the output parameter.
        for lanes in [4, 16] {
            let output = ArrayType::new_static(DataType::Boolean, [lanes]);
            let zero = ArrayOperation::Zero(ZeroOperation::new(output.clone()));
            let one = ArrayOperation::One(OneOperation::new(output.clone()));
            let zeros = lowered(&fragment_definition(&zero, &[], &output));
            let ones = lowered(&fragment_definition(&one, &[], &output));
            assert_eq!(zeros.bytecode().len(), ones.bytecode().len());

            let changed = zeros
                .bytecode()
                .iter()
                .copied()
                .zip(ones.bytecode().iter().copied())
                .filter(|(left, right)| left != right)
                .collect::<Vec<_>>();
            assert_eq!(changed, vec![(0, 0xff)]);
        }
    }

    #[test]
    fn test_lowering_array_large_zero() {
        // The parameter and store survive optimization, but the zero must never cost eight MiB of bytecode.
        let output = ArrayType::new_static(DataType::F64, [1024, 1024]);
        let zero = ArrayOperation::Zero(ZeroOperation::new(output.clone()));
        let definition = fragment_definition(&zero, &[], &output);
        let options = Options::default().with_maximum_instructions(16).unwrap();
        let module =
            lower(&definition.verify().unwrap(), default_target(), &options, &KernelSchedule::default()).unwrap();
        assert!(module.bytecode().len() < 4096);
    }

    #[test]
    fn test_lowering_array_constant_and_fill_like() {
        let uniform = ArrayOperation::Constant(ConstantOperation::new(Array::vector(vec![7i32, 7]).unwrap()));
        assert_eq!(
            array_body(uniform, &[]).unwrap(),
            indoc! {"
                %0 = constant <i32: 7> : tile<i32>
                %1 = reshape %0 : tile<i32> -> tile<1xi32>
                %2 = broadcast %1 : tile<1xi32> -> tile<2xi32>
            "},
        );
        let non_uniform = ArrayOperation::Constant(ConstantOperation::new(Array::vector(vec![1i32, 2]).unwrap()));
        assert!(matches!(
            array_body(non_uniform, &[]),
            Err(Error::Unsupported { operation: "constant", reason })
                if reason == "non-uniform array literals are not yet supported",
        ));

        // Floating-point fill values bitcast exact integer bits so signed zeros, NaN payloads, and `FP8` bytes are
        // preserved verbatim.
        for (value, shape, expected) in [
            (
                Array::scalar(2.5f32).unwrap(),
                vec![2, 3],
                indoc! {"
                    %0 = constant <i32: 1075838976> : tile<i32>
                    %1 = bitcast %0 : tile<i32> -> tile<f32>
                    %2 = reshape %1 : tile<f32> -> tile<1x1xf32>
                    %3 = broadcast %2 : tile<1x1xf32> -> tile<2x4xf32>
                "},
            ),
            (
                Array::scalar(-0.0f32).unwrap(),
                vec![],
                indoc! {"
                    %0 = constant <i32: -2147483648> : tile<i32>
                    %1 = bitcast %0 : tile<i32> -> tile<f32>
                "},
            ),
            (
                Array::scalar(f32::from_bits(0xffc0_0001)).unwrap(),
                vec![2, 3],
                indoc! {"
                    %0 = constant <i32: -4194303> : tile<i32>
                    %1 = bitcast %0 : tile<i32> -> tile<f32>
                    %2 = reshape %1 : tile<f32> -> tile<1x1xf32>
                    %3 = broadcast %2 : tile<1x1xf32> -> tile<2x4xf32>
                "},
            ),
            (
                Array::scalar(-7i64).unwrap(),
                vec![3],
                indoc! {"
                    %0 = constant <i64: -7> : tile<i64>
                    %1 = reshape %0 : tile<i64> -> tile<1xi64>
                    %2 = broadcast %1 : tile<1xi64> -> tile<4xi64>
                "},
            ),
            (Array::scalar(true).unwrap(), vec![], "%0 = constant <i1: 1> : tile<i1>\n"),
            (
                Array::scalar(f8e4m3fn::from_f32(1.0).unwrap()).unwrap(),
                vec![2],
                indoc! {"
                    %0 = constant <i8: 56> : tile<i8>
                    %1 = bitcast %0 : tile<i8> -> tile<f8e4m3fn>
                    %2 = reshape %1 : tile<f8e4m3fn> -> tile<1xf8e4m3fn>
                    %3 = broadcast %2 : tile<1xf8e4m3fn> -> tile<2xf8e4m3fn>
                "},
            ),
        ] {
            let exemplar = ArrayType::new_static(value.r#type().data_type(), shape);
            let operation = ArrayOperation::FillLike(FillLikeOperation::new(value).unwrap());
            assert_eq!(array_body(operation, &[exemplar]).unwrap(), expected);
        }
    }

    #[test]
    fn test_lowering_array_iota() {
        let iota_i32 =
            ArrayOperation::Iota(IotaOperation::new(ArrayType::new_static(DataType::I32, [2, 3]), 1).unwrap());
        assert_eq!(
            array_body(iota_i32, &[]).unwrap(),
            indoc! {"
                %0 = iota : tile<4xi64>
                %1 = reshape %0 : tile<4xi64> -> tile<1x4xi64>
                %2 = broadcast %1 : tile<1x4xi64> -> tile<2x4xi64>
                %3 = trunci %2 : tile<2x4xi64> -> tile<2x4xi32>
            "},
        );

        let iota_u16 = ArrayOperation::Iota(IotaOperation::new(ArrayType::new_static(DataType::U16, [3]), 0).unwrap());
        assert_eq!(
            array_body(iota_u16, &[]).unwrap(),
            indoc! {"
                %0 = iota : tile<4xi64>
                %1 = trunci %0 : tile<4xi64> -> tile<4xi16>
            "},
        );

        let exemplar = ArrayType::new_static(DataType::Boolean, [2, 3, 5]);
        let iota_like = ArrayOperation::IotaLike(IotaLikeOperation::new(1, DataType::F32).unwrap());
        assert_eq!(
            array_body(iota_like, &[exemplar]).unwrap(),
            indoc! {"
                %0 = iota : tile<4xi64>
                %1 = reshape %0 : tile<4xi64> -> tile<1x4x1xi64>
                %2 = broadcast %1 : tile<1x4x1xi64> -> tile<2x4x8xi64>
                %3 = itof %2 signed : tile<2x4x8xi64> -> tile<2x4x8xf32>
            "},
        );

        let iota_fp8 =
            ArrayOperation::Iota(IotaOperation::new(ArrayType::new_static(DataType::F8E4M3FN, [4]), 0).unwrap());
        assert!(matches!(
            array_body(iota_fp8, &[]),
            Err(Error::Unsupported { operation: "iota", reason })
                if reason == "FP8 conversions require `f16`, `bf16`, or `f32` counterparts",
        ));

        let iota_fp4 = ArrayOperation::IotaLike(IotaLikeOperation::new(0, DataType::F4E2M1FN).unwrap());
        let fp4_exemplar = ArrayType::new_static(DataType::F32, [4]);
        assert!(matches!(
            lower_array(&iota_fp4, &[fp4_exemplar]),
            Err(Error::Unsupported { operation: "iota_like", reason })
                if reason
                    == "canonical FP4 uses byte-per-value storage whereas packed cuTile FP4 requires an explicit \
                        storage and rounding contract",
        ));
    }

    #[test]
    fn test_lowering_array_extrema_and_clamp() {
        let f32_five = ArrayType::new_static(DataType::F32, [5]);
        assert_eq!(
            array_body(ArrayOperation::Min(MinOperation::new()), &[f32_five.clone(), f32_five.clone()]).unwrap(),
            indoc! {"
                %2 = cmpf not_equal unordered %0, %0 : tile<8xf32> -> tile<8xi1>
                %3 = cmpf not_equal unordered %1, %1 : tile<8xf32> -> tile<8xi1>
                %4 = minf %0, %1 : tile<8xf32>
                %5 = select %3, %1, %4 : tile<8xi1>, tile<8xf32>
                %6 = select %2, %0, %5 : tile<8xi1>, tile<8xf32>
            "},
        );
        assert_eq!(
            array_body(ArrayOperation::Max(MaxOperation::new()), &[f32_five.clone(), f32_five]).unwrap(),
            indoc! {"
                %2 = cmpf not_equal unordered %0, %0 : tile<8xf32> -> tile<8xi1>
                %3 = cmpf not_equal unordered %1, %1 : tile<8xf32> -> tile<8xi1>
                %4 = maxf %0, %1 : tile<8xf32>
                %5 = select %3, %1, %4 : tile<8xi1>, tile<8xf32>
                %6 = select %2, %0, %5 : tile<8xi1>, tile<8xf32>
            "},
        );

        // NaN-propagating floating-point extrema evaluate each input expression once instead of re-emitting it.
        let scalar_f32 = ArrayType::scalar(DataType::F32);
        let call = KernelCallOperation::new(
            Grid::new(vec![]).unwrap(),
            vec![
                KernelParameter::whole_array(scalar_f32.clone(), KernelParameterAccess::ReadOnly).unwrap(),
                KernelParameter::whole_array(scalar_f32.clone(), KernelParameterAccess::ReadOnly).unwrap(),
                KernelParameter::whole_array(scalar_f32, KernelParameterAccess::WriteOnly).unwrap(),
            ],
        )
        .unwrap();

        let single_emission: KernelDefinition = KernelDefinition::trace(call, |(references, _)| {
            let context = references[0].context();
            let left = references[0].read()?;
            let right = references[1].read()?;
            let sum = context.bind(ArrayOperation::Add(AddOperation::new()), vec![], &[left, right.clone()])?.remove(0);
            let minimum = context.bind(ArrayOperation::Min(MinOperation::new()), vec![], &[sum, right])?.remove(0);
            references[2].write(&minimum)
        })
        .unwrap();

        assert_eq!(
            slice_body(lowered(&single_emission).text(), 0),
            indoc! {"
                %2 = addf %0, %1 : tile<f32>
                %3 = cmpf not_equal unordered %2, %2 : tile<f32> -> tile<i1>
                %4 = cmpf not_equal unordered %1, %1 : tile<f32> -> tile<i1>
                %5 = minf %2, %1 : tile<f32>
                %6 = select %4, %1, %5 : tile<i1>, tile<f32>
                %7 = select %3, %2, %6 : tile<i1>, tile<f32>
            "},
        );

        let boolean_four = ArrayType::new_static(DataType::Boolean, [4]);
        assert_eq!(
            array_body(ArrayOperation::Min(MinOperation::new()), &[boolean_four.clone(), boolean_four.clone()])
                .unwrap(),
            "%2 = andi %0, %1 : tile<4xi1>\n",
        );
        assert_eq!(
            array_body(ArrayOperation::Max(MaxOperation::new()), &[boolean_four.clone(), boolean_four]).unwrap(),
            "%2 = ori %0, %1 : tile<4xi1>\n",
        );
        assert_eq!(
            array_body(
                ArrayOperation::Min(MinOperation::new()),
                &[ArrayType::scalar(DataType::I32), ArrayType::scalar(DataType::I32)],
            )
            .unwrap(),
            "%2 = mini %0, %1 signed : tile<i32>\n",
        );
        assert_eq!(
            array_body(
                ArrayOperation::Max(MaxOperation::new()),
                &[ArrayType::scalar(DataType::U16), ArrayType::scalar(DataType::U16)],
            )
            .unwrap(),
            "%2 = maxi %0, %1 unsigned : tile<i16>\n",
        );

        let clamp = ArrayOperation::Clamp(ClampOperation::new());
        let i32_scalar = ArrayType::scalar(DataType::I32);
        assert_eq!(
            array_body(clamp.clone(), &[i32_scalar.clone(), i32_scalar.clone(), i32_scalar]).unwrap(),
            indoc! {"
                %3 = maxi %1, %0 signed : tile<i32>
                %4 = mini %3, %2 signed : tile<i32>
            "},
        );

        let u32_scalar = ArrayType::scalar(DataType::U32);
        assert_eq!(
            array_body(clamp.clone(), &[u32_scalar.clone(), u32_scalar.clone(), u32_scalar]).unwrap(),
            indoc! {"
                %3 = maxi %1, %0 unsigned : tile<i32>
                %4 = mini %3, %2 unsigned : tile<i32>
            "},
        );

        let f32_scalar = ArrayType::scalar(DataType::F32);
        assert_eq!(
            array_body(clamp.clone(), &[f32_scalar.clone(), f32_scalar.clone(), f32_scalar]).unwrap(),
            indoc! {"
                %3 = cmpf not_equal unordered %1, %1 : tile<f32> -> tile<i1>
                %4 = cmpf not_equal unordered %0, %0 : tile<f32> -> tile<i1>
                %5 = maxf %1, %0 : tile<f32>
                %6 = select %4, %0, %5 : tile<i1>, tile<f32>
                %7 = select %3, %1, %6 : tile<i1>, tile<f32>
                %8 = cmpf not_equal unordered %7, %7 : tile<f32> -> tile<i1>
                %9 = cmpf not_equal unordered %2, %2 : tile<f32> -> tile<i1>
                %10 = minf %7, %2 : tile<f32>
                %11 = select %9, %2, %10 : tile<i1>, tile<f32>
                %12 = select %8, %7, %11 : tile<i1>, tile<f32>
            "},
        );

        let fp8_scalar = ArrayType::scalar(DataType::F8E4M3FN);
        assert!(matches!(
            array_body(clamp, &[fp8_scalar.clone(), fp8_scalar.clone(), fp8_scalar]),
            Err(Error::Unsupported { operation: "clamp", reason })
                if reason == "array operation or shape is outside the cuTile subset",
        ));
    }

    #[test]
    fn test_lowering_array_sign_neg_abs() {
        let f32_scalar = ArrayType::scalar(DataType::F32);
        let i32_scalar = ArrayType::scalar(DataType::I32);
        let u16_scalar = ArrayType::scalar(DataType::U16);
        assert_eq!(
            array_body(ArrayOperation::Sign(SignOperation::new()), std::slice::from_ref(&f32_scalar)).unwrap(),
            indoc! {"
                %1 = constant <f32: 0.0> : tile<f32>
                %2 = constant <f32: 1.0> : tile<f32>
                %3 = negf %2 : tile<f32>
                %4 = cmpf greater_than ordered %0, %1 : tile<f32> -> tile<i1>
                %5 = cmpf less_than ordered %0, %1 : tile<f32> -> tile<i1>
                %6 = select %4, %2, %0 : tile<i1>, tile<f32>
                %7 = select %5, %3, %6 : tile<i1>, tile<f32>
            "},
        );
        assert_eq!(
            array_body(ArrayOperation::Sign(SignOperation::new()), std::slice::from_ref(&i32_scalar)).unwrap(),
            indoc! {"
                %1 = constant <i32: 0> : tile<i32>
                %2 = constant <i32: 1> : tile<i32>
                %3 = constant <i32: -1> : tile<i32>
                %4 = cmpi greater_than %0, %1, signed : tile<i32> -> tile<i1>
                %5 = cmpi less_than %0, %1, signed : tile<i32> -> tile<i1>
                %6 = select %4, %2, %1 : tile<i1>, tile<i32>
                %7 = select %5, %3, %6 : tile<i1>, tile<i32>
            "},
        );
        assert_eq!(
            array_body(ArrayOperation::Sign(SignOperation::new()), &[u16_scalar]).unwrap(),
            indoc! {"
                %1 = constant <i16: 0> : tile<i16>
                %2 = constant <i16: 1> : tile<i16>
                %3 = cmpi not_equal %0, %1, unsigned : tile<i16> -> tile<i1>
                %4 = select %3, %2, %1 : tile<i1>, tile<i16>
            "},
        );

        assert_eq!(
            array_body(ArrayOperation::Neg(NegOperation::new()), std::slice::from_ref(&f32_scalar)).unwrap(),
            "%1 = negf %0 : tile<f32>\n",
        );
        assert_eq!(
            array_body(ArrayOperation::Neg(NegOperation::new()), std::slice::from_ref(&i32_scalar)).unwrap(),
            "%1 = negi %0 {overflow = 0} : tile<i32>\n",
        );
        assert_eq!(
            array_body(ArrayOperation::Abs(AbsOperation::new()), &[f32_scalar]).unwrap(),
            "%1 = absf %0 : tile<f32>\n",
        );
        assert_eq!(
            array_body(ArrayOperation::Abs(AbsOperation::new()), &[i32_scalar]).unwrap(),
            "%1 = absi %0 : tile<i32>\n",
        );
    }

    #[test]
    fn test_lowering_array_arithmetic() {
        let f32_scalar = ArrayType::scalar(DataType::F32);
        for (operation, expected) in [
            (ArrayOperation::Add(AddOperation::new()), "%2 = addf %0, %1 : tile<f32>\n"),
            (ArrayOperation::Sub(SubOperation::new()), "%2 = subf %0, %1 : tile<f32>\n"),
            (ArrayOperation::Mul(MulOperation::new()), "%2 = mulf %0, %1 : tile<f32>\n"),
            (ArrayOperation::Div(DivOperation::new()), "%2 = divf %0, %1 : tile<f32>\n"),
            (ArrayOperation::Rem(RemOperation::new()), "%2 = remf %0, %1 : tile<f32>\n"),
        ] {
            assert_eq!(array_body(operation, &[f32_scalar.clone(), f32_scalar.clone()]).unwrap(), expected);
        }

        let i32_scalar = ArrayType::scalar(DataType::I32);
        let u32_scalar = ArrayType::scalar(DataType::U32);
        assert_eq!(
            array_body(
                ArrayOperation::SaturatingSub(SaturatingSubOperation::new()),
                &[i32_scalar.clone(), i32_scalar.clone()],
            )
            .unwrap(),
            indoc! {"
                %2 = subi %0, %1 : tile<i32>
                %3 = constant <i32: 0> : tile<i32>
                %4 = xori %0, %1 : tile<i32>
                %5 = xori %0, %2 : tile<i32>
                %6 = andi %4, %5 : tile<i32>
                %7 = cmpi less_than %6, %3, signed : tile<i32> -> tile<i1>
                %8 = cmpi less_than %0, %3, signed : tile<i32> -> tile<i1>
                %9 = constant <i32: -2147483648> : tile<i32>
                %10 = constant <i32: 2147483647> : tile<i32>
                %11 = select %8, %9, %10 : tile<i1>, tile<i32>
                %12 = select %7, %11, %2 : tile<i1>, tile<i32>
            "},
        );
        assert_eq!(
            array_body(
                ArrayOperation::SaturatingSub(SaturatingSubOperation::new()),
                &[u32_scalar.clone(), u32_scalar.clone()],
            )
            .unwrap(),
            indoc! {"
                %2 = subi %0, %1 : tile<i32>
                %3 = constant <i32: 0> : tile<i32>
                %4 = cmpi greater_than %0, %1, unsigned : tile<i32> -> tile<i1>
                %5 = select %4, %2, %3 : tile<i1>, tile<i32>
            "},
        );

        // Integer `Div` and `Rem` guard zero divisors and signed `MIN / -1` before the hardware division op.
        assert_eq!(
            array_body(ArrayOperation::Div(DivOperation::new()), &[i32_scalar.clone(), i32_scalar.clone()]).unwrap(),
            indoc! {"
                %2 = constant <i32: 0> : tile<i32>
                %3 = constant <i32: 1> : tile<i32>
                %4 = cmpi equal %1, %2, signed : tile<i32> -> tile<i1>
                %5 = constant <i32: -2147483648> : tile<i32>
                %6 = constant <i32: -1> : tile<i32>
                %7 = cmpi equal %0, %5, signed : tile<i32> -> tile<i1>
                %8 = cmpi equal %1, %6, signed : tile<i32> -> tile<i1>
                %9 = andi %7, %8 : tile<i1>
                %10 = ori %4, %9 : tile<i1>
                %11 = select %10, %3, %1 : tile<i1>, tile<i32>
                %12 = divi %0, %11 signed : tile<i32>
                %13 = constant <i32: -1> : tile<i32>
                %14 = select %4, %13, %12 : tile<i1>, tile<i32>
            "},
        );
        assert_eq!(
            array_body(ArrayOperation::Div(DivOperation::new()), &[u32_scalar.clone(), u32_scalar.clone()]).unwrap(),
            indoc! {"
                %2 = constant <i32: 0> : tile<i32>
                %3 = constant <i32: 1> : tile<i32>
                %4 = cmpi equal %1, %2, unsigned : tile<i32> -> tile<i1>
                %5 = select %4, %3, %1 : tile<i1>, tile<i32>
                %6 = divi %0, %5 unsigned : tile<i32>
                %7 = constant <i32: -1> : tile<i32>
                %8 = select %4, %7, %6 : tile<i1>, tile<i32>
            "},
        );
        assert_eq!(
            array_body(ArrayOperation::Rem(RemOperation::new()), &[i32_scalar.clone(), i32_scalar]).unwrap(),
            indoc! {"
                %2 = constant <i32: 0> : tile<i32>
                %3 = constant <i32: 1> : tile<i32>
                %4 = cmpi equal %1, %2, signed : tile<i32> -> tile<i1>
                %5 = constant <i32: -2147483648> : tile<i32>
                %6 = constant <i32: -1> : tile<i32>
                %7 = cmpi equal %0, %5, signed : tile<i32> -> tile<i1>
                %8 = cmpi equal %1, %6, signed : tile<i32> -> tile<i1>
                %9 = andi %7, %8 : tile<i1>
                %10 = ori %4, %9 : tile<i1>
                %11 = select %10, %3, %1 : tile<i1>, tile<i32>
                %12 = remi %0, %11 signed : tile<i32>
                %13 = select %4, %0, %12 : tile<i1>, tile<i32>
            "},
        );
        assert_eq!(
            array_body(ArrayOperation::Rem(RemOperation::new()), &[u32_scalar.clone(), u32_scalar]).unwrap(),
            indoc! {"
                %2 = constant <i32: 0> : tile<i32>
                %3 = constant <i32: 1> : tile<i32>
                %4 = cmpi equal %1, %2, unsigned : tile<i32> -> tile<i1>
                %5 = select %4, %3, %1 : tile<i1>, tile<i32>
                %6 = remi %0, %5 unsigned : tile<i32>
                %7 = select %4, %0, %6 : tile<i1>, tile<i32>
            "},
        );

        let i8_scalar = ArrayType::scalar(DataType::I8);
        let u8_scalar = ArrayType::scalar(DataType::U8);
        assert_eq!(
            array_body(
                ArrayOperation::SaturatingSub(SaturatingSubOperation::new()),
                &[i8_scalar.clone(), i8_scalar.clone()],
            )
            .unwrap(),
            indoc! {"
                %2 = subi %0, %1 : tile<i8>
                %3 = constant <i8: 0> : tile<i8>
                %4 = xori %0, %1 : tile<i8>
                %5 = xori %0, %2 : tile<i8>
                %6 = andi %4, %5 : tile<i8>
                %7 = cmpi less_than %6, %3, signed : tile<i8> -> tile<i1>
                %8 = cmpi less_than %0, %3, signed : tile<i8> -> tile<i1>
                %9 = constant <i8: -128> : tile<i8>
                %10 = constant <i8: 127> : tile<i8>
                %11 = select %8, %9, %10 : tile<i1>, tile<i8>
                %12 = select %7, %11, %2 : tile<i1>, tile<i8>
            "},
        );
        assert_eq!(
            array_body(
                ArrayOperation::SaturatingSub(SaturatingSubOperation::new()),
                &[u8_scalar.clone(), u8_scalar.clone()],
            )
            .unwrap(),
            indoc! {"
                %2 = subi %0, %1 : tile<i8>
                %3 = constant <i8: 0> : tile<i8>
                %4 = cmpi greater_than %0, %1, unsigned : tile<i8> -> tile<i1>
                %5 = select %4, %2, %3 : tile<i1>, tile<i8>
            "},
        );
        assert_eq!(
            array_body(ArrayOperation::Div(DivOperation::new()), &[i8_scalar.clone(), i8_scalar.clone()]).unwrap(),
            indoc! {"
                %2 = constant <i8: 0> : tile<i8>
                %3 = constant <i8: 1> : tile<i8>
                %4 = cmpi equal %1, %2, signed : tile<i8> -> tile<i1>
                %5 = constant <i8: -128> : tile<i8>
                %6 = constant <i8: -1> : tile<i8>
                %7 = cmpi equal %0, %5, signed : tile<i8> -> tile<i1>
                %8 = cmpi equal %1, %6, signed : tile<i8> -> tile<i1>
                %9 = andi %7, %8 : tile<i1>
                %10 = ori %4, %9 : tile<i1>
                %11 = select %10, %3, %1 : tile<i1>, tile<i8>
                %12 = divi %0, %11 signed : tile<i8>
                %13 = constant <i8: -1> : tile<i8>
                %14 = select %4, %13, %12 : tile<i1>, tile<i8>
            "},
        );
        assert_eq!(
            array_body(ArrayOperation::Div(DivOperation::new()), &[u8_scalar.clone(), u8_scalar.clone()]).unwrap(),
            indoc! {"
                %2 = constant <i8: 0> : tile<i8>
                %3 = constant <i8: 1> : tile<i8>
                %4 = cmpi equal %1, %2, unsigned : tile<i8> -> tile<i1>
                %5 = select %4, %3, %1 : tile<i1>, tile<i8>
                %6 = divi %0, %5 unsigned : tile<i8>
                %7 = constant <i8: -1> : tile<i8>
                %8 = select %4, %7, %6 : tile<i1>, tile<i8>
            "},
        );
        assert_eq!(
            array_body(ArrayOperation::Rem(RemOperation::new()), &[i8_scalar.clone(), i8_scalar]).unwrap(),
            indoc! {"
                %2 = constant <i8: 0> : tile<i8>
                %3 = constant <i8: 1> : tile<i8>
                %4 = cmpi equal %1, %2, signed : tile<i8> -> tile<i1>
                %5 = constant <i8: -128> : tile<i8>
                %6 = constant <i8: -1> : tile<i8>
                %7 = cmpi equal %0, %5, signed : tile<i8> -> tile<i1>
                %8 = cmpi equal %1, %6, signed : tile<i8> -> tile<i1>
                %9 = andi %7, %8 : tile<i1>
                %10 = ori %4, %9 : tile<i1>
                %11 = select %10, %3, %1 : tile<i1>, tile<i8>
                %12 = remi %0, %11 signed : tile<i8>
                %13 = select %4, %0, %12 : tile<i1>, tile<i8>
            "},
        );
        assert_eq!(
            array_body(ArrayOperation::Rem(RemOperation::new()), &[u8_scalar.clone(), u8_scalar]).unwrap(),
            indoc! {"
                %2 = constant <i8: 0> : tile<i8>
                %3 = constant <i8: 1> : tile<i8>
                %4 = cmpi equal %1, %2, unsigned : tile<i8> -> tile<i1>
                %5 = select %4, %3, %1 : tile<i1>, tile<i8>
                %6 = remi %0, %5 unsigned : tile<i8>
                %7 = select %4, %0, %6 : tile<i1>, tile<i8>
            "},
        );
    }

    #[test]
    fn test_lowering_array_elementary_functions() {
        let f32_scalar = ArrayType::scalar(DataType::F32);
        assert_eq!(
            array_body(ArrayOperation::Pow(PowOperation::new()), &[f32_scalar.clone(), f32_scalar.clone()]).unwrap(),
            "%2 = pow %0, %1 : tile<f32>\n",
        );
        assert_eq!(
            array_body(ArrayOperation::Atan2(Atan2Operation::new()), &[f32_scalar.clone(), f32_scalar.clone()])
                .unwrap(),
            "%2 = atan2 %0, %1 : tile<f32>\n",
        );

        for (operation, expected) in [
            (ArrayOperation::Sqrt(SqrtOperation::new()), "%1 = sqrt %0 : tile<f32>\n"),
            (ArrayOperation::Rsqrt(RsqrtOperation::new()), "%1 = rsqrt %0 : tile<f32>\n"),
            (ArrayOperation::Sin(SinOperation::new()), "%1 = sin %0 : tile<f32>\n"),
            (ArrayOperation::Cos(CosOperation::new()), "%1 = cos %0 : tile<f32>\n"),
            (ArrayOperation::Tan(TanOperation::new()), "%1 = tan %0 : tile<f32>\n"),
            (ArrayOperation::Tanh(TanhOperation::new()), "%1 = tanh %0 {rounding_mode = 5} : tile<f32>\n"),
            (ArrayOperation::Exp(ExpOperation::new()), "%1 = exp %0 {rounding_mode = 5} : tile<f32>\n"),
            (
                ArrayOperation::Exp(ExpOperation::new().with_accuracy(Accuracy::Highest)),
                "%1 = exp %0 {rounding_mode = 5} : tile<f32>\n",
            ),
            (ArrayOperation::Log(LogOperation::new()), "%1 = log %0 : tile<f32>\n"),
            (ArrayOperation::Floor(FloorOperation::new()), "%1 = floor %0 : tile<f32>\n"),
            (ArrayOperation::Ceil(CeilOperation::new()), "%1 = ceil %0 : tile<f32>\n"),
        ] {
            assert_eq!(array_body(operation, std::slice::from_ref(&f32_scalar)).unwrap(), expected);
        }

        assert_eq!(
            array_body(ArrayOperation::ExpM1(ExpM1Operation::new()), std::slice::from_ref(&f32_scalar)).unwrap(),
            indoc! {"
                %1 = constant <f32: 1.0> : tile<f32>
                %2 = constant <f32: 0.5> : tile<f32>
                %3 = constant <f32: 2.0> : tile<f32>
                %4 = exp %0 {rounding_mode = 5} : tile<f32>
                %5 = subf %4, %1 : tile<f32>
                %6 = cmpf equal ordered %4, %1 : tile<f32> -> tile<i1>
                %7 = cmpf greater_than ordered %4, %2 : tile<f32> -> tile<i1>
                %8 = cmpf less_than ordered %4, %3 : tile<f32> -> tile<i1>
                %9 = andi %7, %8 : tile<i1>
                %10 = log %4 : tile<f32>
                %11 = divf %0, %10 : tile<f32>
                %12 = mulf %5, %11 : tile<f32>
                %13 = select %9, %12, %5 : tile<i1>, tile<f32>
                %14 = select %6, %0, %13 : tile<i1>, tile<f32>
            "},
        );
        assert_eq!(
            array_body(ArrayOperation::Ln1p(Ln1pOperation::new()), &[ArrayType::scalar(DataType::F16)]).unwrap(),
            indoc! {"
                %1 = ftof %0 : tile<f16> -> tile<f32>
                %2 = constant <f32: 1.0> : tile<f32>
                %3 = constant <f32: inf> : tile<f32>
                %4 = addf %2, %1 : tile<f32>
                %5 = subf %4, %2 : tile<f32>
                %6 = log %4 : tile<f32>
                %7 = divf %1, %5 : tile<f32>
                %8 = mulf %6, %7 : tile<f32>
                %9 = cmpf equal ordered %4, %3 : tile<f32> -> tile<i1>
                %10 = cmpf equal ordered %4, %2 : tile<f32> -> tile<i1>
                %11 = select %9, %6, %8 : tile<i1>, tile<f32>
                %12 = select %10, %1, %11 : tile<i1>, tile<f32>
                %13 = ftof %12 : tile<f32> -> tile<f16>
            "},
        );
        assert_eq!(
            array_body(ArrayOperation::Logistic(LogisticOperation::new()), std::slice::from_ref(&f32_scalar)).unwrap(),
            indoc! {"
                %1 = absf %0 : tile<f32>
                %2 = negf %1 : tile<f32>
                %3 = exp %2 {rounding_mode = 5} : tile<f32>
                %4 = constant <f32: 0.0> : tile<f32>
                %5 = constant <f32: 1.0> : tile<f32>
                %6 = cmpf greater_than_or_equal ordered %0, %4 : tile<f32> -> tile<i1>
                %7 = select %6, %5, %3 : tile<i1>, tile<f32>
                %8 = addf %5, %3 : tile<f32>
                %9 = divf %7, %8 : tile<f32>
            "},
        );
        assert_eq!(
            array_body(ArrayOperation::Logistic(LogisticOperation::new()), &[ArrayType::scalar(DataType::F16)])
                .unwrap(),
            indoc! {"
                %1 = ftof %0 : tile<f16> -> tile<f32>
                %2 = absf %1 : tile<f32>
                %3 = negf %2 : tile<f32>
                %4 = exp %3 {rounding_mode = 5} : tile<f32>
                %5 = constant <f32: 0.0> : tile<f32>
                %6 = constant <f32: 1.0> : tile<f32>
                %7 = cmpf greater_than_or_equal ordered %1, %5 : tile<f32> -> tile<i1>
                %8 = select %7, %6, %4 : tile<i1>, tile<f32>
                %9 = addf %6, %4 : tile<f32>
                %10 = divf %8, %9 : tile<f32>
                %11 = ftof %10 : tile<f32> -> tile<f16>
            "},
        );

        // The common type of the inputs is also the type of the computation.
        let f16_scalar = ArrayType::scalar(DataType::F16);
        let log_add_exp = ArrayOperation::LogAddExp(LogAddExpOperation::new());
        assert_eq!(
            array_body(log_add_exp.clone(), &[f16_scalar.clone(), f32_scalar.clone()]).unwrap(),
            indoc! {"
                %2 = ftof %0 : tile<f16> -> tile<f32>
                %3 = subf %2, %1 : tile<f32>
                %4 = absf %3 : tile<f32>
                %5 = negf %4 : tile<f32>
                %6 = exp %5 {rounding_mode = 5} : tile<f32>
                %7 = constant <f32: 1.0> : tile<f32>
                %8 = constant <f32: inf> : tile<f32>
                %9 = addf %7, %6 : tile<f32>
                %10 = subf %9, %7 : tile<f32>
                %11 = log %9 : tile<f32>
                %12 = divf %6, %10 : tile<f32>
                %13 = mulf %11, %12 : tile<f32>
                %14 = cmpf equal ordered %9, %8 : tile<f32> -> tile<i1>
                %15 = cmpf equal ordered %9, %7 : tile<f32> -> tile<i1>
                %16 = select %14, %11, %13 : tile<i1>, tile<f32>
                %17 = select %15, %6, %16 : tile<i1>, tile<f32>
                %18 = maxf %2, %1 : tile<f32>
                %19 = addf %18, %17 : tile<f32>
                %20 = cmpf not_equal unordered %3, %3 : tile<f32> -> tile<i1>
                %21 = addf %2, %1 : tile<f32>
                %22 = select %20, %21, %19 : tile<i1>, tile<f32>
            "},
        );
        let narrow = array_body(log_add_exp, &[f16_scalar.clone(), f16_scalar]).unwrap();
        assert!(narrow.ends_with("%24 = ftof %23 : tile<f32> -> tile<f16>\n"));

        let round = ArrayOperation::Round(RoundOperation::new());
        assert_eq!(
            array_body(round.clone(), std::slice::from_ref(&f32_scalar)).unwrap(),
            indoc! {"
                %1 = absf %0 : tile<f32>
                %2 = constant <f32: 8388608.0> : tile<f32>
                %3 = addf %1, %2 : tile<f32>
                %4 = subf %3, %2 : tile<f32>
                %5 = cmpf less_than ordered %1, %2 : tile<f32> -> tile<i1>
                %6 = select %5, %4, %1 : tile<i1>, tile<f32>
                %7 = constant <i32: -2147483648> : tile<i32>
                %8 = bitcast %0 : tile<f32> -> tile<i32>
                %9 = andi %8, %7 : tile<i32>
                %10 = bitcast %6 : tile<f32> -> tile<i32>
                %11 = ori %10, %9 : tile<i32>
                %12 = bitcast %11 : tile<i32> -> tile<f32>
            "},
        );
        for (data_type, limit) in [
            (DataType::F16, "<f16: 1024.0>"),
            (DataType::BF16, "<bf16: 128.0>"),
            (DataType::F64, "<f64: 4503599627370496.0>"),
        ] {
            assert!(array_body(round.clone(), &[ArrayType::scalar(data_type)]).unwrap().contains(limit));
        }
        let away = RoundOperation::new().with_rounding_method(RoundingMethod::AwayFromZero);
        assert_eq!(
            array_body(ArrayOperation::Round(away), &[ArrayType::scalar(DataType::BF16)]).unwrap(),
            indoc! {"
                %1 = absf %0 : tile<bf16>
                %2 = constant <bf16: 0.5> : tile<bf16>
                %3 = constant <bf16: 1.0> : tile<bf16>
                %4 = floor %1 : tile<bf16>
                %5 = subf %1, %4 : tile<bf16>
                %6 = cmpf greater_than_or_equal ordered %5, %2 : tile<bf16> -> tile<i1>
                %7 = addf %4, %3 : tile<bf16>
                %8 = select %6, %7, %4 : tile<i1>, tile<bf16>
                %9 = constant <i16: -32768> : tile<i16>
                %10 = bitcast %0 : tile<bf16> -> tile<i16>
                %11 = andi %10, %9 : tile<i16>
                %12 = bitcast %8 : tile<bf16> -> tile<i16>
                %13 = ori %12, %11 : tile<i16>
                %14 = bitcast %13 : tile<i16> -> tile<bf16>
            "},
        );

        let tolerance = Accuracy::Tolerance(Tolerance::new(0.0, 1e-8, 0).unwrap());
        for (name, operation) in [
            ("sqrt", ArrayOperation::Sqrt(SqrtOperation::new().with_accuracy(tolerance))),
            ("rsqrt", ArrayOperation::Rsqrt(RsqrtOperation::new().with_accuracy(tolerance))),
            ("sin", ArrayOperation::Sin(SinOperation::new().with_accuracy(tolerance))),
            ("cos", ArrayOperation::Cos(CosOperation::new().with_accuracy(tolerance))),
            ("tan", ArrayOperation::Tan(TanOperation::new().with_accuracy(tolerance))),
            ("tanh", ArrayOperation::Tanh(TanhOperation::new().with_accuracy(tolerance))),
            ("exp", ArrayOperation::Exp(ExpOperation::new().with_accuracy(tolerance))),
            ("exp_m1", ArrayOperation::ExpM1(ExpM1Operation::new().with_accuracy(tolerance))),
            ("log", ArrayOperation::Log(LogOperation::new().with_accuracy(tolerance))),
            ("ln_1p", ArrayOperation::Ln1p(Ln1pOperation::new().with_accuracy(tolerance))),
            ("logistic", ArrayOperation::Logistic(LogisticOperation::new().with_accuracy(tolerance))),
        ] {
            assert!(matches!(
                array_body(operation, std::slice::from_ref(&f32_scalar)),
                Err(Error::Unsupported { operation: actual, reason })
                    if actual == name && reason == "cuTile has no qualified error tolerance",
            ));
        }
    }

    #[test]
    fn test_lowering_array_bitwise() {
        assert_eq!(
            array_body(ArrayOperation::Not(NotOperation::new()), &[ArrayType::new_static(DataType::Boolean, [3])])
                .unwrap(),
            indoc! {"
                %1 = constant <i1: 1> : tile<i1>
                %2 = reshape %1 : tile<i1> -> tile<1xi1>
                %3 = broadcast %2 : tile<1xi1> -> tile<4xi1>
                %4 = xori %0, %3 : tile<4xi1>
            "},
        );
        assert_eq!(
            array_body(ArrayOperation::Not(NotOperation::new()), &[ArrayType::new_static(DataType::I32, [3])]).unwrap(),
            indoc! {"
                %1 = constant <i32: -1> : tile<i32>
                %2 = reshape %1 : tile<i32> -> tile<1xi32>
                %3 = broadcast %2 : tile<1xi32> -> tile<4xi32>
                %4 = xori %0, %3 : tile<4xi32>
            "},
        );

        // The largest admitted map uses one block per row and keeps its scalar mask compact.
        let large = ArrayType::new_static(DataType::I64, [1024, 1024]);
        let operation = ArrayOperation::Not(NotOperation::new());
        let definition = fragment_definition(&operation, std::slice::from_ref(&large), &large);
        let options = Options::default().with_maximum_instructions(16).unwrap();
        let module =
            lower(&definition.verify().unwrap(), default_target(), &options, &KernelSchedule::default()).unwrap();
        assert_eq!(module.grid(), [1024, 1, 1]);
        assert!(module.bytecode().len() < 4096);
        assert_eq!(
            slice_body(module.text(), 2),
            indoc! {"
                %1 = constant <i64: -1> : tile<i64>
                %2 = reshape %1 : tile<i64> -> tile<1x1xi64>
                %3 = broadcast %2 : tile<1x1xi64> -> tile<1x1024xi64>
                %4 = xori %0, %3 : tile<1x1024xi64>
            "},
        );

        let boolean_scalar = ArrayType::scalar(DataType::Boolean);
        let u16_scalar = ArrayType::scalar(DataType::U16);
        for (operation, boolean_expected, integer_expected) in [
            (
                ArrayOperation::And(AndOperation::new()),
                "%2 = andi %0, %1 : tile<i1>\n",
                "%2 = andi %0, %1 : tile<i16>\n",
            ),
            (ArrayOperation::Or(OrOperation::new()), "%2 = ori %0, %1 : tile<i1>\n", "%2 = ori %0, %1 : tile<i16>\n"),
            (
                ArrayOperation::Xor(XorOperation::new()),
                "%2 = xori %0, %1 : tile<i1>\n",
                "%2 = xori %0, %1 : tile<i16>\n",
            ),
        ] {
            assert_eq!(
                array_body(operation.clone(), &[boolean_scalar.clone(), boolean_scalar.clone()]).unwrap(),
                boolean_expected,
            );
            assert_eq!(array_body(operation, &[u16_scalar.clone(), u16_scalar.clone()]).unwrap(), integer_expected);
        }

        let i32_scalar = ArrayType::scalar(DataType::I32);
        for (kind, expected) in [
            (
                ShiftKind::Left,
                indoc! {"
                    %2 = constant <i32: 31> : tile<i32>
                    %3 = mini %1, %2 unsigned : tile<i32>
                    %4 = shli %0, %3 : tile<i32>
                    %5 = cmpi less_than_or_equal %1, %2, unsigned : tile<i32> -> tile<i1>
                    %6 = constant <i32: 0> : tile<i32>
                    %7 = select %5, %4, %6 : tile<i1>, tile<i32>
                "},
            ),
            (
                ShiftKind::RightLogical,
                indoc! {"
                    %2 = constant <i32: 31> : tile<i32>
                    %3 = mini %1, %2 unsigned : tile<i32>
                    %4 = shri %0, %3 unsigned : tile<i32>
                    %5 = cmpi less_than_or_equal %1, %2, unsigned : tile<i32> -> tile<i1>
                    %6 = constant <i32: 0> : tile<i32>
                    %7 = select %5, %4, %6 : tile<i1>, tile<i32>
                "},
            ),
            (
                ShiftKind::RightArithmetic,
                indoc! {"
                    %2 = constant <i32: 31> : tile<i32>
                    %3 = mini %1, %2 unsigned : tile<i32>
                    %4 = shri %0, %3 signed : tile<i32>
                "},
            ),
        ] {
            let shift = ArrayOperation::Shift(ShiftOperation::new(kind));
            assert_eq!(array_body(shift, &[i32_scalar.clone(), i32_scalar.clone()]).unwrap(), expected);
        }

        let leading_zeros = ArrayOperation::CountLeadingZeros(CountLeadingZerosOperation::new());
        assert_eq!(
            array_body(leading_zeros.clone(), &[ArrayType::scalar(DataType::U8)]).unwrap(),
            indoc! {"
                %1 = constant <i8: 1> : tile<i8>
                %2 = constant <i8: -1> : tile<i8>
                %3 = shri %0, %1 unsigned : tile<i8>
                %4 = xori %3, %2 : tile<i8>
                %5 = andi %0, %4 : tile<i8>
                %6 = itof %5 unsigned : tile<i8> -> tile<f32>
                %7 = bitcast %6 : tile<f32> -> tile<i32>
                %8 = constant <i32: 23> : tile<i32>
                %9 = shri %7, %8 unsigned : tile<i32>
                %10 = constant <i32: 134> : tile<i32>
                %11 = subi %10, %9 : tile<i32>
                %12 = constant <i32: 8> : tile<i32>
                %13 = mini %11, %12 signed : tile<i32>
                %14 = trunci %13 : tile<i32> -> tile<i8>
            "},
        );
        let wide = array_body(leading_zeros, &[ArrayType::scalar(DataType::I64)]).unwrap();
        assert!(wide.contains("%10 = constant <i32: 190> : tile<i32>\n"));
        assert!(wide.ends_with("%14 = exti %13 signed : tile<i32> -> tile<i64>\n"));
    }

    #[test]
    fn test_lowering_array_dot() {
        assert_eq!(
            array_body(
                ArrayOperation::Dot(DotOperation::matmul()),
                &[ArrayType::new_static(DataType::F16, [1, 2]), ArrayType::new_static(DataType::F16, [2, 1])],
            )
            .unwrap(),
            indoc! {"
                %2 = constant <f32: 0.0> : tile<1x1xf32>
                %3 = mmaf %0, %1, %2 : tile<1x2xf16>, tile<2x1xf16>, tile<1x1xf32>
                %4 = ftof %3 : tile<1x1xf32> -> tile<1x1xf16>
            "},
        );
    }

    #[test]
    fn test_lowering_array_dot_padding() {
        // Both physical vectors have a fourth lane. Preserve the zero fill on the contraction axis.
        let vector = ArrayType::new_static(DataType::F32, [3]);
        let inner = DotOperation::new(DotDimensionNumbers::inner_product());
        assert_eq!(
            array_body(ArrayOperation::Dot(inner), &[vector.clone(), vector]).unwrap(),
            indoc! {"
                %2 = iota : tile<4xi32>
                %3 = constant <i32: 3> : tile<i32>
                %4 = reshape %3 : tile<i32> -> tile<1xi32>
                %5 = broadcast %4 : tile<1xi32> -> tile<4xi32>
                %6 = cmpi less_than %2, %5, signed : tile<4xi32> -> tile<4xi1>
                %7 = constant <f32: 0.0> : tile<f32>
                %8 = reshape %7 : tile<f32> -> tile<1xf32>
                %9 = broadcast %8 : tile<1xf32> -> tile<4xf32>
                %10 = select %6, %0, %9 : tile<4xi1>, tile<4xf32>
                %11 = iota : tile<4xi32>
                %12 = constant <i32: 3> : tile<i32>
                %13 = reshape %12 : tile<i32> -> tile<1xi32>
                %14 = broadcast %13 : tile<1xi32> -> tile<4xi32>
                %15 = cmpi less_than %11, %14, signed : tile<4xi32> -> tile<4xi1>
                %16 = constant <f32: 0.0> : tile<f32>
                %17 = reshape %16 : tile<f32> -> tile<1xf32>
                %18 = broadcast %17 : tile<1xf32> -> tile<4xf32>
                %19 = select %15, %1, %18 : tile<4xi1>, tile<4xf32>
                %20 = reshape %10 : tile<4xf32> -> tile<1x4xf32>
                %21 = reshape %19 : tile<4xf32> -> tile<4x1xf32>
                %22 = constant <f32: 0.0> : tile<1x1xf32>
                %23 = mmaf %20, %21, %22 : tile<1x4xf32>, tile<4x1xf32>, tile<1x1xf32>
                %24 = reshape %23 : tile<1x1xf32> -> tile<f32>
            "},
        );
    }

    #[test]
    fn test_lowering_array_dot_precision() {
        let matrix = ArrayType::new_static(DataType::F32, [1, 1]);
        assert_eq!(
            array_body(
                ArrayOperation::Dot(DotOperation::matmul().with_precision(DotAlgorithmPreset::TF32_TF32_F32)),
                &[matrix.clone(), matrix.clone()],
            )
            .unwrap(),
            indoc! {"
                %2 = ftof %0 : tile<1x1xf32> -> tile<1x1xtf32>
                %3 = ftof %1 : tile<1x1xf32> -> tile<1x1xtf32>
                %4 = constant <f32: 0.0> : tile<1x1xf32>
                %5 = mmaf %2, %3, %4 : tile<1x1xtf32>, tile<1x1xtf32>, tile<1x1xf32>
            "},
        );

        for (precision, element) in [
            (DotPrecision::from(DotAlgorithmPreset::BF16_BF16_F32), "bf16"),
            (DotPrecision::from(DotAlgorithmPreset::F16_F16_F32), "f16"),
            (DotPrecision::from(DotAlgorithm::new(DataType::F16, DataType::F16, DataType::F32)), "f16"),
        ] {
            let dot = ArrayOperation::Dot(DotOperation::matmul().with_precision(precision));
            let expected = format!(
                indoc! {"
                    %2 = ftof %0 : tile<1x1xf32> -> tile<1x1x{element}>
                    %3 = ftof %1 : tile<1x1xf32> -> tile<1x1x{element}>
                    %4 = constant <f32: 0.0> : tile<1x1xf32>
                    %5 = mmaf %2, %3, %4 : tile<1x1x{element}>, tile<1x1x{element}>, tile<1x1xf32>
                "},
                element = element,
            );
            assert_eq!(array_body(dot, &[matrix.clone(), matrix.clone()]).unwrap(), expected);
        }

        // `BF16_BF16_BF16` accumulates in `f32` on tensor cores and rounds once to `bf16` after accumulation.
        let bfloat_matrix = ArrayType::new_static(DataType::BF16, [1, 1]);
        assert_eq!(
            array_body(
                ArrayOperation::Dot(DotOperation::matmul().with_precision(DotAlgorithmPreset::BF16_BF16_BF16)),
                &[bfloat_matrix.clone(), bfloat_matrix],
            )
            .unwrap(),
            indoc! {"
                %2 = constant <f32: 0.0> : tile<1x1xf32>
                %3 = mmaf %0, %1, %2 : tile<1x1xbf16>, tile<1x1xbf16>, tile<1x1xf32>
                %4 = ftof %3 : tile<1x1xf32> -> tile<1x1xbf16>
            "},
        );
    }

    #[test]
    fn test_lowering_array_dot_dimension_numbers() {
        let batched = DotDimensionNumbers::new(vec![2], vec![1], vec![0], vec![0]);
        let bf16_batched = ArrayType::new_static(DataType::BF16, [2, 2, 2]);
        assert_eq!(
            array_body(ArrayOperation::Dot(DotOperation::new(batched)), &[bf16_batched.clone(), bf16_batched]).unwrap(),
            indoc! {"
                %2 = constant <f32: 0.0> : tile<2x2x2xf32>
                %3 = mmaf %0, %1, %2 : tile<2x2x2xbf16>, tile<2x2x2xbf16>, tile<2x2x2xf32>
                %4 = ftof %3 : tile<2x2x2xf32> -> tile<2x2x2xbf16>
            "},
        );

        let transposed = DotDimensionNumbers::new(vec![0], vec![1], vec![], vec![]);
        assert_eq!(
            array_body(
                ArrayOperation::Dot(DotOperation::new(transposed)),
                &[ArrayType::new_static(DataType::F32, [2, 1]), ArrayType::new_static(DataType::F32, [1, 2])],
            )
            .unwrap(),
            indoc! {"
                %2 = permute %0 [1, 0] : tile<2x1xf32> -> tile<1x2xf32>
                %3 = permute %1 [1, 0] : tile<1x2xf32> -> tile<2x1xf32>
                %4 = constant <f32: 0.0> : tile<1x1xf32>
                %5 = mmaf %2, %3, %4 : tile<1x2xf32>, tile<2x1xf32>, tile<1x1xf32>
            "},
        );

        let inner = DotDimensionNumbers::inner_product();
        let f32_vector = ArrayType::new_static(DataType::F32, [4]);
        assert_eq!(
            array_body(ArrayOperation::Dot(DotOperation::new(inner)), &[f32_vector.clone(), f32_vector]).unwrap(),
            indoc! {"
                %2 = reshape %0 : tile<4xf32> -> tile<1x4xf32>
                %3 = reshape %1 : tile<4xf32> -> tile<4x1xf32>
                %4 = constant <f32: 0.0> : tile<1x1xf32>
                %5 = mmaf %2, %3, %4 : tile<1x4xf32>, tile<4x1xf32>, tile<1x1xf32>
                %6 = reshape %5 : tile<1x1xf32> -> tile<f32>
            "},
        );

        let flattened = DotDimensionNumbers::new(vec![1, 2], vec![0, 1], vec![], vec![]);
        let f32_cube = ArrayType::new_static(DataType::F32, [2, 2, 2]);
        assert_eq!(
            array_body(ArrayOperation::Dot(DotOperation::new(flattened)), &[f32_cube.clone(), f32_cube]).unwrap(),
            indoc! {"
                %2 = reshape %0 : tile<2x2x2xf32> -> tile<2x4xf32>
                %3 = reshape %1 : tile<2x2x2xf32> -> tile<4x2xf32>
                %4 = constant <f32: 0.0> : tile<2x2xf32>
                %5 = mmaf %2, %3, %4 : tile<2x4xf32>, tile<4x2xf32>, tile<2x2xf32>
            "},
        );
    }

    #[test]
    fn test_lowering_array_dot_fp8() {
        let matrix = ArrayType::new_static(DataType::F8E4M3FN, [2, 2]);
        let inputs = [matrix.clone(), matrix];
        let hopper = Target::new(9, 0).unwrap();
        let product = indoc! {"
            %2 = constant <f32: 0.0> : tile<2x2xf32>
            %3 = mmaf %0, %1, %2 : tile<2x2xf8e4m3fn>, tile<2x2xf8e4m3fn>, tile<2x2xf32>
        "};
        let widened = ArrayOperation::Dot(DotOperation::matmul().with_accumulation_type(DataType::F32));
        assert_eq!(array_body_on(widened.clone(), &inputs, hopper).unwrap(), product);

        // Default precision rounds the same product back to `FP8` and preserves the sign on overflow.
        let rounding = indoc! {"
            %4 = ftof %3 : tile<2x2xf32> -> tile<2x2xf8e4m3fn>
            %5 = bitcast %4 : tile<2x2xf8e4m3fn> -> tile<2x2xi8>
            %6 = bitcast %3 : tile<2x2xf32> -> tile<2x2xi32>
            %7 = constant <i32: -2147483648> : tile<i32>
            %8 = reshape %7 : tile<i32> -> tile<1x1xi32>
            %9 = broadcast %8 : tile<1x1xi32> -> tile<2x2xi32>
            %10 = andi %6, %9 : tile<2x2xi32>
            %11 = constant <i32: 0> : tile<i32>
            %12 = reshape %11 : tile<i32> -> tile<1x1xi32>
            %13 = broadcast %12 : tile<1x1xi32> -> tile<2x2xi32>
            %14 = cmpi not_equal %10, %13, unsigned : tile<2x2xi32> -> tile<2x2xi1>
            %15 = cmpf not_equal unordered %3, %3 : tile<2x2xf32> -> tile<2x2xi1>
            %16 = absf %3 : tile<2x2xf32>
            %17 = constant <f32: 464.0> : tile<f32>
            %18 = reshape %17 : tile<f32> -> tile<1x1xf32>
            %19 = broadcast %18 : tile<1x1xf32> -> tile<2x2xf32>
            %20 = cmpf greater_than ordered %16, %19 : tile<2x2xf32> -> tile<2x2xi1>
            %21 = ori %20, %15 : tile<2x2xi1>
            %22 = constant <i8: 127> : tile<i8>
            %23 = constant <i8: -1> : tile<i8>
            %24 = reshape %23 : tile<i8> -> tile<1x1xi8>
            %25 = broadcast %24 : tile<1x1xi8> -> tile<2x2xi8>
            %26 = reshape %22 : tile<i8> -> tile<1x1xi8>
            %27 = broadcast %26 : tile<1x1xi8> -> tile<2x2xi8>
            %28 = select %14, %25, %27 : tile<2x2xi1>, tile<2x2xi8>
            %29 = select %21, %28, %5 : tile<2x2xi1>, tile<2x2xi8>
            %30 = bitcast %29 : tile<2x2xi8> -> tile<2x2xf8e4m3fn>
        "};
        let default = ArrayOperation::Dot(DotOperation::matmul());
        assert_eq!(array_body_on(default, &inputs, hopper).unwrap(), format!("{product}{rounding}"));

        // The Tile IR verifier supplies the target-specific diagnostic.
        assert!(matches!(
            array_body_on(widened, &inputs, Target::new(8, 0).unwrap()),
            Err(Error::Unsupported { operation: "kernel_call", reason }) if reason.contains("sm_90"),
        ));
    }

    #[test]
    fn test_lowering_array_dot_unsupported() {
        let matrix = ArrayType::new_static(DataType::F32, [2, 2]);
        let scaled = ScaledDotOperation::new(DotDimensionNumbers::matmul(), DataType::F32, false, false);
        assert!(matches!(
            array_body(ArrayOperation::ScaledDot(scaled), &[matrix.clone(), matrix.clone()]),
            Err(Error::Unsupported { operation: "scaled_dot", reason })
                if reason
                    == "canonical low-precision byte storage and scaled-dot rounding are not interchangeable with \
                        packed cuTile `mmaf_scaled`",
        ));

        assert!(matches!(
            array_body(
                ArrayOperation::Dot(DotOperation::matmul().with_accumulation_type(DataType::F64)),
                &[matrix.clone(), matrix.clone()],
            ),
            Err(Error::Unsupported { operation: "dot", reason })
                if reason == "unsupported cuTile MMA accumulation type",
        ));

        let i8_matrix = ArrayType::new_static(DataType::I8, [2, 2]);
        assert!(matches!(
            array_body(ArrayOperation::Dot(DotOperation::matmul()), &[i8_matrix.clone(), i8_matrix]),
            Err(Error::Unsupported { operation: "dot", reason })
                if reason == "unsupported cuTile MMA accumulation type",
        ));

        for precision in [
            DotPrecision::from(DotInputPrecision::High),
            DotPrecision::from(DotInputPrecision::Highest),
            DotPrecision::from((DotInputPrecision::Default, DotInputPrecision::Highest)),
            DotPrecision::from(DotAlgorithmPreset::F32_F32_F32),
            DotPrecision::from(DotAlgorithmPreset::BF16_BF16_F32_X3),
            DotPrecision::from(DotAlgorithm::new(DataType::F32, DataType::F32, DataType::F64)),
        ] {
            let expected = format!("precision `{precision}` has no qualified cuTile MMA conversion");
            let dot = ArrayOperation::Dot(DotOperation::matmul().with_precision(precision));
            assert!(matches!(
                array_body(dot, &[matrix.clone(), matrix.clone()]),
                Err(Error::Unsupported { operation: "dot", reason }) if reason == expected,
            ));
        }

        let mesh = LogicalMesh::new(vec![]).unwrap();
        let placement = Sharding::replicated(mesh, 2);
        let sharded = matrix.with_sharding(placement.clone()).unwrap();
        let requested = ArrayOperation::Dot(DotOperation::matmul().with_output_sharding(placement));
        assert!(matches!(
            lower_array(&requested, &[sharded.clone(), sharded]),
            Err(Error::Unsupported { operation: "dot", reason }) if reason == "output shardings are unsupported",
        ));

        let ragged_cube = ArrayType::new_static(DataType::F32, [2, 3, 2]);
        let bad_flatten = DotDimensionNumbers::new(vec![1, 2], vec![0, 1], vec![], vec![]);
        assert!(matches!(
            array_body(
                ArrayOperation::Dot(DotOperation::new(bad_flatten)),
                &[ragged_cube, ArrayType::new_static(DataType::F32, [3, 2, 2])],
            ),
            Err(Error::Unsupported { operation: "dot", reason })
                if reason == "array operation or shape is outside the cuTile subset",
        ));
    }

    #[test]
    fn test_lowering_array_dot_paged_decode() {
        // A group of four query heads shares one key/value page. Both the score product and the weighted value product
        // use `BF16` operands, and neither product may narrow its `F32` accumulator.
        for page in [16, 32, 64] {
            for (contract, columns) in [(128, page), (page, 128)] {
                let left = ArrayType::new_static(DataType::BF16, [4, contract]);
                let right = ArrayType::new_static(DataType::BF16, [contract, columns]);
                let dot = ArrayOperation::Dot(DotOperation::matmul().with_accumulation_type(DataType::F32));
                let body = array_body(dot, &[left, right]).unwrap();
                assert_eq!(body.matches(" = mmaf ").count(), 1);
                assert_eq!(body.matches(" = ftof ").count(), 0);
                assert_eq!(
                    body.lines().last().unwrap().split_once(" : ").unwrap().1,
                    format!("tile<4x{contract}xbf16>, tile<{contract}x{columns}xbf16>, tile<4x{columns}xf32>"),
                );
            }
        }
    }

    #[test]
    fn test_lowering_array_compare_and_select() {
        let f32_scalar = ArrayType::scalar(DataType::F32);
        for (direction, expected) in [
            (ComparisonDirection::Equal, "%2 = cmpf equal ordered %0, %1 : tile<f32> -> tile<i1>\n"),
            (ComparisonDirection::NotEqual, "%2 = cmpf not_equal unordered %0, %1 : tile<f32> -> tile<i1>\n"),
            (ComparisonDirection::LessThan, "%2 = cmpf less_than ordered %0, %1 : tile<f32> -> tile<i1>\n"),
            (
                ComparisonDirection::LessThanOrEqual,
                "%2 = cmpf less_than_or_equal ordered %0, %1 : tile<f32> -> tile<i1>\n",
            ),
            (ComparisonDirection::GreaterThan, "%2 = cmpf greater_than ordered %0, %1 : tile<f32> -> tile<i1>\n"),
            (
                ComparisonDirection::GreaterThanOrEqual,
                "%2 = cmpf greater_than_or_equal ordered %0, %1 : tile<f32> -> tile<i1>\n",
            ),
        ] {
            let operation = ArrayOperation::Compare(CompareOperation::new(direction));
            assert_eq!(array_body(operation, &[f32_scalar.clone(), f32_scalar.clone()]).unwrap(), expected);
        }

        let less = ArrayOperation::Compare(CompareOperation::new(ComparisonDirection::LessThan));
        assert_eq!(
            array_body(less.clone(), &[ArrayType::scalar(DataType::I32), ArrayType::scalar(DataType::I32)]).unwrap(),
            "%2 = cmpi less_than %0, %1, signed : tile<i32> -> tile<i1>\n",
        );
        assert_eq!(
            array_body(less.clone(), &[ArrayType::scalar(DataType::U8), ArrayType::scalar(DataType::U8)]).unwrap(),
            "%2 = cmpi less_than %0, %1, unsigned : tile<i8> -> tile<i1>\n",
        );
        assert_eq!(
            array_body(less.clone(), &[ArrayType::scalar(DataType::Boolean), ArrayType::scalar(DataType::Boolean)])
                .unwrap(),
            "%2 = cmpi less_than %0, %1, unsigned : tile<i1> -> tile<i1>\n",
        );

        let fp8 = ArrayType::scalar(DataType::F8E4M3FN);
        assert!(matches!(
            array_body(less, &[fp8.clone(), fp8]),
            Err(Error::Unsupported { operation: "compare", reason })
                if reason == "array operation or shape is outside the cuTile subset",
        ));

        let f32_three = ArrayType::new_static(DataType::F32, [3]);
        assert_eq!(
            array_body(
                ArrayOperation::Select(SelectOperation::new()),
                &[ArrayType::new_static(DataType::Boolean, [3]), f32_three.clone(), f32_three],
            )
            .unwrap(),
            "%3 = select %0, %1, %2 : tile<4xi1>, tile<4xf32>\n",
        );
    }

    #[test]
    fn test_lowering_array_shape_operations() {
        let matrix = ArrayType::new_static(DataType::F32, [2, 2]);
        let flat = ArrayType::new_static(DataType::F32, [4]);
        let call = KernelCallOperation::new(
            Grid::new(vec![]).unwrap(),
            vec![
                KernelParameter::whole_array(matrix.clone(), KernelParameterAccess::ReadOnly).unwrap(),
                KernelParameter::whole_array(flat.clone(), KernelParameterAccess::WriteOnly).unwrap(),
            ],
        )
        .unwrap();

        let transpose_then_reshape: KernelDefinition = KernelDefinition::trace(call, |(references, _)| {
            let context = references[0].context();
            let input = references[0].read()?;
            let transposed = context
                .bind(ArrayOperation::Transpose(TransposeOperation::new(vec![1, 0])), vec![], &[input])?
                .remove(0);

            let reshape = ArrayOperation::Reshape(ReshapeOperation::new(matrix.shape().clone(), flat.shape().clone()));
            let reshaped = context.bind(reshape, vec![], &[transposed])?.remove(0);
            references[1].write(&reshaped)
        })
        .unwrap();
        assert_eq!(
            slice_body(lowered(&transpose_then_reshape).text(), 1),
            indoc! {"
                %1 = permute %0 [1, 0] : tile<2x2xf32> -> tile<2x2xf32>
                %2 = reshape %1 : tile<2x2xf32> -> tile<4xf32>
            "},
        );

        let squeezed_source = ArrayType::new_static(DataType::F32, [1, 3, 1]);
        let squeezed_target = ArrayType::new_static(DataType::F32, [3, 1]);
        assert_eq!(
            array_body(
                ArrayOperation::Reshape(ReshapeOperation::new(
                    squeezed_source.shape().clone(),
                    squeezed_target.shape().clone(),
                )),
                &[squeezed_source],
            )
            .unwrap(),
            "%1 = reshape %0 : tile<1x4x1xf32> -> tile<4x1xf32>\n",
        );

        let ragged_matrix = ArrayType::new_static(DataType::F32, [2, 3]);
        let ragged_flat = ArrayType::new_static(DataType::F32, [6]);
        assert!(matches!(
            array_body(
                ArrayOperation::Reshape(ReshapeOperation::new(
                    ragged_matrix.shape().clone(),
                    ragged_flat.shape().clone(),
                )),
                &[ragged_matrix],
            ),
            Err(Error::Unsupported { operation: "reshape", reason })
                if reason == "array operation or shape is outside the cuTile subset",
        ));

        let mesh = LogicalMesh::new(vec![]).unwrap();
        let sharded_matrix = matrix.clone().with_sharding(Sharding::replicated(mesh.clone(), 2)).unwrap();
        let requested = ArrayOperation::Reshape(
            ReshapeOperation::new(matrix.shape().clone(), flat.shape().clone())
                .with_output_sharding(Sharding::replicated(mesh, 1)),
        );
        assert!(matches!(
            lower_array(&requested, &[sharded_matrix]),
            Err(Error::Unsupported { operation: "reshape", reason }) if reason == "output shardings are unsupported",
        ));

        let broadcast =
            ArrayOperation::Broadcast(BroadcastOperation::new(ArrayType::new_static(DataType::F32, [2, 3]), vec![1]));
        assert_eq!(
            array_body(broadcast, &[ArrayType::new_static(DataType::F32, [3])]).unwrap(),
            indoc! {"
                %1 = reshape %0 : tile<4xf32> -> tile<1x4xf32>
                %2 = broadcast %1 : tile<1x4xf32> -> tile<2x4xf32>
            "},
        );
        let permuted_broadcast = ArrayOperation::Broadcast(BroadcastOperation::new(
            ArrayType::new_static(DataType::F32, [3, 2, 4]),
            vec![2, 0],
        ));
        assert_eq!(
            array_body(permuted_broadcast, &[ArrayType::new_static(DataType::F32, [4, 3])]).unwrap(),
            indoc! {"
                %1 = permute %0 [1, 0] : tile<4x4xf32> -> tile<4x4xf32>
                %2 = reshape %1 : tile<4x4xf32> -> tile<4x1x4xf32>
                %3 = broadcast %2 : tile<4x1x4xf32> -> tile<4x2x4xf32>
            "},
        );

        let exemplar = ArrayType::new_static(DataType::F16, [2, 3]);
        assert_eq!(
            array_body(
                ArrayOperation::BroadcastLike(BroadcastLikeOperation::new(vec![1])),
                &[ArrayType::new_static(DataType::F32, [3]), exemplar.clone()],
            )
            .unwrap(),
            indoc! {"
                %1 = reshape %0 : tile<4xf32> -> tile<1x4xf32>
                %2 = broadcast %1 : tile<1x4xf32> -> tile<2x4xf32>
            "},
        );
        assert_eq!(
            array_body(
                ArrayOperation::BroadcastLike(BroadcastLikeOperation::new(vec![0, 1])),
                &[ArrayType::new_static(DataType::F32, [1, 3]), exemplar],
            )
            .unwrap(),
            "%1 = broadcast %0 : tile<1x4xf32> -> tile<2x4xf32>\n",
        );
        assert_eq!(
            array_body(
                ArrayOperation::BroadcastLike(BroadcastLikeOperation::new(vec![1, 0])),
                &[ArrayType::new_static(DataType::F32, [4, 2]), ArrayType::new_static(DataType::F32, [2, 4])],
            )
            .unwrap(),
            "%1 = permute %0 [1, 0] : tile<4x2xf32> -> tile<2x4xf32>\n",
        );
    }

    #[test]
    fn test_lowering_array_slice() {
        let slice = |starts: Vec<usize>, limits: Vec<usize>| ArrayOperation::Slice(SliceOperation::new(starts, limits));
        let vector = |extent: usize| ArrayType::new_static(DataType::F32, [extent]);

        // An aligned range is one block per axis, and a prefix with the same physical extent is the tile itself.
        assert_eq!(array_body(slice(vec![0], vec![3]), &[vector(4)]).unwrap(), "");
        assert_eq!(
            array_body(slice(vec![2, 4], vec![4, 7]), &[ArrayType::new_static(DataType::F32, [4, 8])]).unwrap(),
            indoc! {"
                %1 = constant <i32: 1> : tile<i32>
                %2 = constant <i32: 0> : tile<i32>
                %3 = extract %0[%1, %2] : tile<4x8xf32> -> tile<2x8xf32>
                %4 = constant <i32: 0> : tile<i32>
                %5 = constant <i32: 1> : tile<i32>
                %6 = extract %3[%4, %5] : tile<2x8xf32> -> tile<2x4xf32>
            "},
        );

        // Other ranges join smaller blocks. The last block repeats as padding.
        assert_eq!(
            array_body(slice(vec![0, 1], vec![2, 4]), &[ArrayType::new_static(DataType::F32, [2, 4])]).unwrap(),
            indoc! {"
                %1 = constant <i32: 0> : tile<i32>
                %2 = constant <i32: 1> : tile<i32>
                %3 = extract %0[%1, %2] : tile<2x4xf32> -> tile<2x1xf32>
                %4 = constant <i32: 0> : tile<i32>
                %5 = constant <i32: 2> : tile<i32>
                %6 = extract %0[%4, %5] : tile<2x4xf32> -> tile<2x1xf32>
                %7 = cat %3, %6 dim = 1 : tile<2x1xf32>, tile<2x1xf32> -> tile<2x2xf32>
                %8 = constant <i32: 0> : tile<i32>
                %9 = constant <i32: 3> : tile<i32>
                %10 = extract %0[%8, %9] : tile<2x4xf32> -> tile<2x1xf32>
                %11 = cat %10, %10 dim = 1 : tile<2x1xf32>, tile<2x1xf32> -> tile<2x2xf32>
                %12 = cat %7, %11 dim = 1 : tile<2x2xf32>, tile<2x2xf32> -> tile<2x4xf32>
            "},
        );
        let strided = SliceOperation::new(vec![1], vec![7]).with_strides(vec![3]).unwrap();
        assert_eq!(
            array_body(ArrayOperation::Slice(strided), &[ArrayType::new_static(DataType::I8, [8])]).unwrap(),
            indoc! {"
                %1 = constant <i32: 1> : tile<i32>
                %2 = extract %0[%1] : tile<8xi8> -> tile<1xi8>
                %3 = constant <i32: 4> : tile<i32>
                %4 = extract %0[%3] : tile<8xi8> -> tile<1xi8>
                %5 = cat %2, %4 dim = 0 : tile<1xi8>, tile<1xi8> -> tile<2xi8>
            "},
        );

        assert!(array_body(slice(vec![1], vec![17]), &[vector(32)]).is_ok());
        assert!(matches!(
            array_body(slice(vec![1], vec![18]), &[vector(32)]),
            Err(Error::Unsupported { operation: "slice", reason })
                if reason == "one axis of the result joins more than 16 aligned blocks",
        ));

        // An empty range may start past the last block.
        assert!(lower_array(&slice(vec![4], vec![4]), &[vector(4)]).is_ok());
    }

    #[test]
    fn test_lowering_array_concatenate() {
        let concatenate = |axis: usize, rank: usize| {
            ArrayOperation::Concatenate(ConcatenateOperation::<ArrayType>::new(axis, rank).unwrap())
        };
        let vector = |extent: usize| ArrayType::new_static(DataType::F32, [extent]);
        assert_eq!(
            array_body(
                concatenate(1, 2),
                &[ArrayType::new_static(DataType::F32, [2, 4]), ArrayType::new_static(DataType::F32, [2, 3])],
            )
            .unwrap(),
            "%2 = cat %0, %1 dim = 1 : tile<2x4xf32>, tile<2x4xf32> -> tile<2x8xf32>\n",
        );

        // The padding of the first input must not reach the result.
        assert_eq!(
            array_body(concatenate(0, 1), &[vector(3), vector(1)]).unwrap(),
            indoc! {"
                %2 = constant <i32: 0> : tile<i32>
                %3 = extract %0[%2] : tile<4xf32> -> tile<2xf32>
                %4 = constant <i32: 2> : tile<i32>
                %5 = extract %0[%4] : tile<4xf32> -> tile<1xf32>
                %6 = cat %5, %1 dim = 0 : tile<1xf32>, tile<1xf32> -> tile<2xf32>
                %7 = cat %3, %6 dim = 0 : tile<2xf32>, tile<2xf32> -> tile<4xf32>
            "},
        );

        assert!(array_body(concatenate(0, 1), &vec![vector(1); 16]).is_ok());
        assert!(matches!(
            array_body(concatenate(0, 1), &vec![vector(1); 17]),
            Err(Error::Unsupported { operation: "concatenate", reason })
                if reason == "one axis of the result joins more than 16 aligned blocks",
        ));

        // Empty inputs contribute no blocks.
        for extents in [[0, 3], [3, 0], [0, 0]] {
            assert!(lower_array(&concatenate(0, 1), &extents.map(vector)).is_ok());
        }
    }

    /// Compiles `definition` for the device of `context`, runs it with `inputs` followed by zero-filled `outputs` and
    /// copies the results into `outputs`.
    fn launch(
        context: &TestContext,
        launcher: &mut CudaKernelLauncher,
        definition: &KernelDefinition,
        inputs: &[Array],
        outputs: &mut [Array],
    ) {
        let target = Target::new(context.capability() / 10, context.capability() % 10).unwrap();
        let kernel = definition.verify().unwrap();
        let kernel = kernel
            .compile(&Compiler::from_env(), &target, &Options::default(), &KernelSchedule::default())
            .unwrap();

        // SAFETY: Every type matches the CUDA Driver API declaration, and the context outlives every use.
        let (allocate, upload, download, wait) = unsafe {
            (
                context.load::<unsafe extern "C" fn(*mut u64, usize) -> i32>(c"cuMemAlloc_v2"),
                context.load::<unsafe extern "C" fn(u64, *const c_void, usize) -> i32>(c"cuMemcpyHtoD_v2"),
                context.load::<unsafe extern "C" fn(*mut c_void, u64, usize) -> i32>(c"cuMemcpyDtoH_v2"),
                context.load::<unsafe extern "C" fn(*mut c_void) -> i32>(c"cuStreamSynchronize"),
            )
        };

        for output in outputs.iter_mut() {
            output.storage_bytes_mut().fill(0);
        }

        // Destroying the context frees the allocations.
        let mut addresses = Vec::new();
        for array in inputs.iter().chain(&*outputs) {
            let bytes = array.storage_bytes();
            let mut address = 0;
            assert_eq!(unsafe { allocate(&mut address, bytes.len()) }, 0);
            assert_eq!(unsafe { upload(address, bytes.as_ptr().cast(), bytes.len()) }, 0);
            addresses.push(address);
        }
        assert_eq!(unsafe { wait(std::ptr::null_mut()) }, 0);

        // SAFETY: The allocations match the verified parameters and outlive the completed launch.
        unsafe {
            let pointers = addresses
                .iter()
                .map(|&address| CudaDevicePointer::from_c_api(address as usize as *mut c_void).unwrap())
                .collect::<Vec<_>>();
            assert_eq!(launcher.launch(kernel.artifact(), &context.frame(&kernel, &pointers)), Ok(()));
            assert_eq!(wait(context.stream().to_c_api()), 0);
            for (output, &address) in outputs.iter_mut().zip(&addresses[inputs.len()..]) {
                let bytes = output.storage_bytes_mut();
                assert_eq!(download(bytes.as_mut_ptr().cast(), address, bytes.len()), 0);
            }
        }
    }

    // Compares composed lowerings with the host interpreter on special values, ties and out-of-range shift amounts.
    #[test]
    #[ignore = "requires a CUDA device and tileiras"]
    fn test_lowering_array_gpu() {
        let context = TestContext::new().expect("CUDA device required for the array operation test");
        let mut launcher = CudaKernelLauncher::new(CudaVersion::CUDA_12_0).unwrap();

        let convert = |array: &Array, data_type| array.convert_element_type(data_type).unwrap();
        let below_half = 0.5f64.next_down();
        let floats = Array::vector(vec![
            0.0,
            -0.0,
            0.25,
            -0.25,
            0.5,
            -0.5,
            below_half,
            -below_half,
            1.5,
            -1.5,
            2.5,
            -2.5,
            63.5,
            8_388_607.5,
            4_503_599_627_370_495.5,
            1e300,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NAN,
        ])
        .unwrap();
        let integers =
            Array::vector(vec![0i64, 1, 2, 3, 0x5a, 0x7f, 0x80, 0xffff, i64::MAX, i64::MIN, -1, -2]).unwrap();

        let mut cases = Vec::new();

        for data_type in [DataType::BF16, DataType::F16, DataType::F32, DataType::F64] {
            let values = convert(&floats, data_type);
            for method in [RoundingMethod::ToNearestEven, RoundingMethod::AwayFromZero] {
                let round = RoundOperation::new().with_rounding_method(method);
                cases.push((ArrayOperation::Round(round), vec![values.clone()]));
            }

            for other in [f64::NEG_INFINITY, -1.0, 0.0, f64::INFINITY] {
                let other = convert(&Array::scalar(other).unwrap(), data_type);
                cases.push((ArrayOperation::LogAddExp(LogAddExpOperation::new()), vec![values.clone(), other]));
            }
        }

        for data_type in [
            DataType::I8,
            DataType::U8,
            DataType::I16,
            DataType::U16,
            DataType::I32,
            DataType::U32,
            DataType::I64,
            DataType::U64,
        ] {
            let values = convert(&integers, data_type);
            let width = data_type.bit_width() as i64;
            for amount in [0, 1, width - 1, width, -1] {
                let amount = convert(&Array::scalar(amount).unwrap(), data_type);
                for kind in [ShiftKind::Left, ShiftKind::RightLogical, ShiftKind::RightArithmetic] {
                    cases
                        .push((ArrayOperation::Shift(ShiftOperation::new(kind)), vec![values.clone(), amount.clone()]));
                }
            }
            cases.push((ArrayOperation::CountLeadingZeros(CountLeadingZerosOperation::new()), vec![values]));
        }

        let values = convert(&floats, DataType::F32);
        cases.push((ArrayOperation::ArgMin(ArgMinOperation::new(0, DataType::I32)), vec![values.clone()]));
        cases.push((ArrayOperation::Slice(SliceOperation::new(vec![3], vec![14])), vec![values.clone()]));
        let strided = SliceOperation::new(vec![1], vec![19]).with_strides(vec![4]).unwrap();
        cases.push((ArrayOperation::Slice(strided), vec![values]));
        let concatenate = ConcatenateOperation::<ArrayType>::new(1, 2).unwrap();
        let left = Array::matrix(2, 3, (0i32..6).collect()).unwrap();
        let right = Array::matrix(2, 6, (6i32..18).collect()).unwrap();
        cases.push((ArrayOperation::Concatenate(concatenate), vec![left, right]));

        for (operation, inputs) in cases {
            let types = inputs.iter().map(|input| input.r#type().into_owned()).collect::<Vec<_>>();
            let output = operation.infer_output_types(&types, &[]).unwrap().remove(0);
            let definition = fragment_definition(&operation, &types, &output);
            let expected = definition.interpret(inputs.clone(), 1).unwrap().remove(0);
            let mut actual = expected.clone();
            launch(&context, &mut launcher, &definition, &inputs, std::slice::from_mut(&mut actual));

            if !output.data_type().is_floating_point() {
                assert_eq!(actual, expected, "{operation} over {types:?}");
                continue;
            }

            // NaN payloads are unspecified. Only the logarithm may differ in its last bits.
            let tolerance = match (&operation, output.data_type()) {
                (ArrayOperation::LogAddExp(_), DataType::BF16) => 1e-2,
                (ArrayOperation::LogAddExp(_), DataType::F16) => 2e-3,
                (ArrayOperation::LogAddExp(_), DataType::F32) => 1e-6,
                (ArrayOperation::LogAddExp(_), _) => 1e-14,
                _ => 0.0,
            };
            let [actual, expected] =
                [actual, expected].map(|array| convert(&array, DataType::F64).elements::<f64>().unwrap());
            for (index, (actual, expected)) in actual.into_iter().zip(expected).enumerate() {
                let close = (actual - expected).abs() <= tolerance * expected.abs().max(1.0) && tolerance > 0.0;
                assert!(
                    actual.to_bits() == expected.to_bits() || (actual.is_nan() && expected.is_nan()) || close,
                    "{operation} over {types:?} returned {actual} instead of {expected} at index {index}",
                );
            }
        }
        assert_eq!(unsafe { launcher.shutdown() }, Ok(()));
    }

    // Each step loads what the preceding step stored, either through element pointers under a mask that depends on the
    // data or through views of single columns. Both loads read stale elements after a TMA store.
    #[test]
    #[ignore = "requires a CUDA device and tileiras"]
    fn test_lowering_stored_tiles_gpu() {
        #[kernel(crate = "ryft_kernels", grid(
            i = left.shape()[0].div_ceil(16),
            j = right.shape()[1].div_ceil(16),
            k = sequential(left.shape()[1].div_ceil(16)),
        ))]
        fn product(
            #[input(data_type = F32, rank = 2, block = [16, 16], index = [i, k], boundary = in_bounds)] left: &Array,
            #[input(data_type = F32, rank = 2, block = [16, 16], index = [k, j], boundary = in_bounds)] right: &Array,
            #[output(
                data_type = F32,
                shape = [left.shape()[0], right.shape()[1]],
                block = [16, 16],
                index = [i, j],
                boundary = in_bounds,
            )]
            output: &mut Array,
        ) {
            if k == 0 {
                output.store(zeros::<f32>([16, 16]));
            }
            let product = left.load().dot(right.load());
            let selected = product >= product;
            output.store(output.load_where(selected, 0.0) + product);
        }

        #[kernel(crate = "ryft_kernels", grid(
            i = left.shape()[0].div_ceil(16),
            j = right.shape()[1].div_ceil(16),
            k = sequential(left.shape()[1].div_ceil(16)),
        ))]
        fn row_sums(
            #[input(data_type = F32, rank = 2, block = [16, 16], index = [i, k], boundary = in_bounds)] left: &Array,
            #[input(data_type = F32, rank = 2, block = [16, 16], index = [k, j], boundary = in_bounds)] right: &Array,
            #[output(
                data_type = F32,
                shape = [left.shape()[0], right.shape()[1]],
                block = [16, 16],
                index = [i, j],
                boundary = in_bounds,
            )]
            terms: &mut Array,
            #[output(
                data_type = F32,
                shape = [left.shape()[0], right.shape()[1].div_ceil(16)],
                block = [16, 1],
                index = [i, j],
                boundary = in_bounds,
            )]
            sums: &mut Array,
        ) {
            if k == 0 {
                sums.store(zeros::<f32>([16, 1]));
            }
            terms.store(left.load().dot(right.load()));
            let columns = terms.tiles([16, 1]);
            let mut total = sums.load();
            for column in 0..16 {
                total += columns.load([0, column]);
            }
            sums.store(total);
        }

        const SIDE: usize = 256;

        // Small integers keep every sum exact.
        let left = (0..SIDE * SIDE).map(|index| ((index * 7 + index / 13) % 9) as f32 - 4.0).collect::<Vec<_>>();
        let right = (0..SIDE * SIDE).map(|index| ((index * 5 + index / 11) % 7) as f32 - 3.0).collect::<Vec<_>>();
        let mut products = vec![0f32; SIDE * SIDE];
        let mut last_terms = vec![0f32; SIDE * SIDE];
        let mut sums = vec![0f32; SIDE * SIDE / 16];
        for (index, product) in products.iter_mut().enumerate() {
            let (row, column) = (index / SIDE, index % SIDE);
            let term = |step: usize| left[row * SIDE + step] * right[step * SIDE + column];
            *product = (0..SIDE).map(term).sum();
            last_terms[index] = (SIDE - 16..SIDE).map(term).sum();
            sums[index / 16] += *product;
        }

        let matrix = |columns, values| Array::matrix(SIDE, columns, values).unwrap();
        let inputs = [matrix(SIDE, left), matrix(SIDE, right)];
        let r#type = inputs[0].r#type().into_owned();
        let context = TestContext::new().expect("CUDA device required for the stored tile test");
        let mut launcher = CudaKernelLauncher::new(CudaVersion::CUDA_12_0).unwrap();
        for (name, definition, expected) in [
            ("product", product::definition(&r#type, &r#type).unwrap(), vec![matrix(SIDE, products)]),
            (
                "row_sums",
                row_sums::definition(&r#type, &r#type).unwrap(),
                vec![matrix(SIDE, last_terms), matrix(SIDE / 16, sums)],
            ),
        ] {
            let mut actual = expected.clone();
            launch(&context, &mut launcher, &definition, &inputs, &mut actual);
            let wrong = actual.iter().zip(&expected).map(|(actual, expected)| {
                let [actual, expected] = [actual, expected].map(|array| array.elements::<f32>().unwrap());
                actual.iter().zip(&expected).filter(|(actual, expected)| actual != expected).count()
            });
            assert_eq!(wrong.sum::<usize>(), 0, "wrong elements in `{name}`");
        }
        assert_eq!(unsafe { launcher.shutdown() }, Ok(()));
    }

    // Each step loads a tile of the output, updates it and stores it back. With element pointers, `tileiras` 13.3 omits
    // the barrier between the load and the store in the first three kernels. The inputs of the first two kernels also
    // use element pointers because a load through a view would add a barrier to the same loop.
    // Loading the input first and repeating the step makes it likely that one thread overtakes another.
    #[test]
    #[ignore = "requires a CUDA device and tileiras"]
    fn test_lowering_rearranged_windows_gpu() {
        #[kernel(crate = "ryft_kernels", grid(i = 16, j = 16, k = sequential(8)))]
        fn sliced(
            #[input(data_type = F32, rank = 2, block = [16, 16], index = [i, j], boundary = in_bounds)] input: &Array,
            #[output(
                data_type = F32,
                shape = [256, 256],
                block = [16, 16],
                index = [i, j],
                boundary = in_bounds,
            )]
            output: &mut Array,
        ) {
            if k == 0 {
                output.store(zeros::<f32>([16, 16]));
            }
            let values = input.slice([4..12, 4..12]).load();
            let window = output.slice([4..12, 4..12]);
            window.store((window.load() + values).transpose([1, 0]));
        }

        #[kernel(crate = "ryft_kernels", grid(i = 16, j = 64, k = sequential(4)))]
        fn regrouped(
            #[input(data_type = F32, rank = 2, block = [16, 4], index = [i, j], boundary = masked)] input: &Array,
            #[output(data_type = F32, shape = [256, 256], block = [16, 4], index = [i, j], boundary = masked)]
            output: &mut Array,
        ) {
            if k == 0 {
                output.store(zeros::<f32>([16, 4]));
            }
            let sum = output.load_or(0.0) + input.load_or(0.0);
            output.store(sum.transpose([1, 0]).reshape([16, 4]));
        }

        // No element moves here, but the threads load the output in the layout of the column sums.
        #[kernel(crate = "ryft_kernels", grid(i = 16, j = 128, k = sequential(16)))]
        fn shifted(
            #[input(data_type = F32, rank = 2, block = [16, 2], index = [i, j], boundary = masked)] input: &Array,
            #[output(data_type = F32, shape = [256, 256], block = [16, 2], index = [i, j], boundary = masked)]
            output: &mut Array,
        ) {
            if k == 0 {
                output.store(zeros::<f32>([16, 2]));
            }
            let sums = input.load_or(0.0).sum([0]);
            output.store(output.load_or(0.0) + sums.broadcast([16, 2], [1]));
        }

        // The last row and column of blocks end outside of the array. The view has to end there as well, and the
        // missing elements take the fallback value.
        #[kernel(crate = "ryft_kernels", grid(i = 32, j = 32, k = sequential(4)))]
        fn clipped(
            #[input(data_type = F32, rank = 2, block = [8, 8], index = [i, j], boundary = masked)] input: &Array,
            #[output(data_type = F32, shape = [251, 251], block = [8, 8], index = [i, j], boundary = masked)]
            output: &mut Array,
        ) {
            if k == 0 {
                output.store(zeros::<f32>([8, 8]));
            }
            let sum = output.load_or(2.0) + input.load_or(0.0);
            output.store(sum.transpose([1, 0]));
        }

        const SIDE: usize = 256;

        let values = (0..SIDE * SIDE).map(|index| (index % 251) as f32).collect::<Vec<_>>();
        let input = Array::matrix(SIDE, SIDE, values).unwrap();
        let context = TestContext::new().expect("CUDA device required for the rearranged window test");
        let mut launcher = CudaKernelLauncher::new(CudaVersion::CUDA_12_0).unwrap();
        let mut wrong = Vec::new();
        for (name, definition) in [
            ("sliced", sliced::definition(&input.r#type()).unwrap()),
            ("regrouped", regrouped::definition(&input.r#type()).unwrap()),
            ("shifted", shifted::definition(&input.r#type()).unwrap()),
            ("clipped", clipped::definition(&input.r#type()).unwrap()),
        ] {
            let expected = definition.interpret(vec![input.clone()], 1 << 16).unwrap();
            let mut actual = expected.clone();
            launch(&context, &mut launcher, &definition, std::slice::from_ref(&input), &mut actual);
            let [actual, expected] = [&actual, &expected].map(|arrays| arrays[0].elements::<f32>().unwrap());
            wrong.push((name, actual.iter().zip(&expected).filter(|(actual, expected)| actual != expected).count()));
        }
        assert_eq!(wrong, [("sliced", 0), ("regrouped", 0), ("shifted", 0), ("clipped", 0)]);
        assert_eq!(unsafe { launcher.shutdown() }, Ok(()));
    }

    #[test]
    fn test_lowering_array_convert_element_type() {
        for bitcast in [true, false] {
            let identity =
                ArrayOperation::ConvertElementType(ConvertElementTypeOperation::new(DataType::Boolean, bitcast));
            assert_eq!(array_body(identity, &[ArrayType::scalar(DataType::Boolean)]).unwrap(), "");
        }
        for identity in [
            ArrayOperation::StopGradient(StopGradientOperation::new()),
            ArrayOperation::Tag(TagOperation::new("residual")),
        ] {
            assert_eq!(array_body(identity, &[ArrayType::scalar(DataType::F32)]).unwrap(), "");
        }

        assert_eq!(
            array_body(
                ArrayOperation::ConvertElementType(ConvertElementTypeOperation::new(DataType::U32, true)),
                &[ArrayType::scalar(DataType::F32)],
            )
            .unwrap(),
            "%1 = bitcast %0 : tile<f32> -> tile<i32>\n",
        );
        assert_eq!(
            array_body(
                ArrayOperation::ConvertElementType(ConvertElementTypeOperation::new(DataType::U8, true)),
                &[ArrayType::scalar(DataType::F8E4M3FN)],
            )
            .unwrap(),
            "%1 = bitcast %0 : tile<f8e4m3fn> -> tile<i8>\n",
        );

        // Widening consumes a trailing axis of size two and narrowing introduces one.
        for (source, target) in [
            (ArrayType::new_static(DataType::I16, [2]), DataType::I32),
            (ArrayType::scalar(DataType::I32), DataType::I16),
        ] {
            let bitcast = ArrayOperation::ConvertElementType(ConvertElementTypeOperation::new(target, true));
            assert!(matches!(
                array_body(bitcast, &[source]),
                Err(Error::Unsupported { operation: "convert_element_type", reason })
                    if reason == "bitcasts require equal-width non-Boolean element types",
            ));
        }

        assert_eq!(
            array_body(
                ArrayOperation::ConvertElementType(ConvertElementTypeOperation::new(DataType::Boolean, false)),
                &[ArrayType::new_static(DataType::F32, [6])],
            )
            .unwrap(),
            indoc! {"
                %1 = constant <f32: 0.0> : tile<f32>
                %2 = reshape %1 : tile<f32> -> tile<1xf32>
                %3 = broadcast %2 : tile<1xf32> -> tile<8xf32>
                %4 = cmpf not_equal unordered %0, %3 : tile<8xf32> -> tile<8xi1>
            "},
        );
        assert_eq!(
            array_body(
                ArrayOperation::ConvertElementType(ConvertElementTypeOperation::new(DataType::Boolean, false)),
                &[ArrayType::new_static(DataType::I32, [3])],
            )
            .unwrap(),
            indoc! {"
                %1 = constant <i32: 0> : tile<i32>
                %2 = reshape %1 : tile<i32> -> tile<1xi32>
                %3 = broadcast %2 : tile<1xi32> -> tile<4xi32>
                %4 = cmpi not_equal %0, %3, signed : tile<4xi32> -> tile<4xi1>
            "},
        );

        for (source, target, expected) in [
            (DataType::I16, DataType::I64, "%1 = exti %0 signed : tile<i16> -> tile<i64>\n"),
            (DataType::U8, DataType::I32, "%1 = exti %0 unsigned : tile<i8> -> tile<i32>\n"),
            (DataType::I64, DataType::U16, "%1 = trunci %0 : tile<i64> -> tile<i16>\n"),
            (DataType::I32, DataType::U32, ""),
            (DataType::F8E4M3FN, DataType::BF16, "%1 = ftof %0 : tile<f8e4m3fn> -> tile<bf16>\n"),
            (DataType::U16, DataType::F32, "%1 = itof %0 unsigned : tile<i16> -> tile<f32>\n"),
        ] {
            let operation = ArrayOperation::ConvertElementType(ConvertElementTypeOperation::new(target, false));
            assert_eq!(array_body(operation, &[ArrayType::scalar(source)]).unwrap(), expected);
        }

        // Narrowing to `f8e4m3fn` and `f8e5m2` overrides PTX's saturating `ftof` on overflow and preserves signed NaN.
        assert_eq!(
            array_body(
                ArrayOperation::ConvertElementType(ConvertElementTypeOperation::new(DataType::F8E4M3FN, false)),
                &[ArrayType::scalar(DataType::F32)],
            )
            .unwrap(),
            indoc! {"
                %1 = ftof %0 : tile<f32> -> tile<f8e4m3fn>
                %2 = bitcast %1 : tile<f8e4m3fn> -> tile<i8>
                %3 = bitcast %0 : tile<f32> -> tile<i32>
                %4 = constant <i32: -2147483648> : tile<i32>
                %5 = andi %3, %4 : tile<i32>
                %6 = constant <i32: 0> : tile<i32>
                %7 = cmpi not_equal %5, %6, unsigned : tile<i32> -> tile<i1>
                %8 = cmpf not_equal unordered %0, %0 : tile<f32> -> tile<i1>
                %9 = absf %0 : tile<f32>
                %10 = constant <f32: 464.0> : tile<f32>
                %11 = cmpf greater_than ordered %9, %10 : tile<f32> -> tile<i1>
                %12 = ori %11, %8 : tile<i1>
                %13 = constant <i8: 127> : tile<i8>
                %14 = constant <i8: -1> : tile<i8>
                %15 = select %7, %14, %13 : tile<i1>, tile<i8>
                %16 = select %12, %15, %2 : tile<i1>, tile<i8>
                %17 = bitcast %16 : tile<i8> -> tile<f8e4m3fn>
            "},
        );
        assert_eq!(
            array_body(
                ArrayOperation::ConvertElementType(ConvertElementTypeOperation::new(DataType::F8E5M2, false)),
                &[ArrayType::scalar(DataType::F32)],
            )
            .unwrap(),
            indoc! {"
                %1 = ftof %0 : tile<f32> -> tile<f8e5m2>
                %2 = bitcast %1 : tile<f8e5m2> -> tile<i8>
                %3 = bitcast %0 : tile<f32> -> tile<i32>
                %4 = constant <i32: -2147483648> : tile<i32>
                %5 = andi %3, %4 : tile<i32>
                %6 = constant <i32: 0> : tile<i32>
                %7 = cmpi not_equal %5, %6, unsigned : tile<i32> -> tile<i1>
                %8 = cmpf not_equal unordered %0, %0 : tile<f32> -> tile<i1>
                %9 = constant <f32: 61440.0> : tile<f32>
                %10 = constant <f32: -61440.0> : tile<f32>
                %11 = cmpf greater_than_or_equal ordered %0, %9 : tile<f32> -> tile<i1>
                %12 = cmpf less_than_or_equal ordered %0, %10 : tile<f32> -> tile<i1>
                %13 = constant <i8: 124> : tile<i8>
                %14 = constant <i8: -4> : tile<i8>
                %15 = constant <i8: 126> : tile<i8>
                %16 = constant <i8: -2> : tile<i8>
                %17 = select %7, %16, %15 : tile<i1>, tile<i8>
                %18 = select %11, %13, %2 : tile<i1>, tile<i8>
                %19 = select %12, %14, %18 : tile<i1>, tile<i8>
                %20 = select %8, %17, %19 : tile<i1>, tile<i8>
                %21 = bitcast %20 : tile<i8> -> tile<f8e5m2>
            "},
        );
        assert_eq!(
            array_body(
                ArrayOperation::ConvertElementType(ConvertElementTypeOperation::new(DataType::F8E4M3FN, false)),
                &[ArrayType::scalar(DataType::F16)],
            )
            .unwrap(),
            indoc! {"
                %1 = ftof %0 : tile<f16> -> tile<f8e4m3fn>
                %2 = bitcast %1 : tile<f8e4m3fn> -> tile<i8>
                %3 = bitcast %0 : tile<f16> -> tile<i16>
                %4 = constant <i16: -32768> : tile<i16>
                %5 = andi %3, %4 : tile<i16>
                %6 = constant <i16: 0> : tile<i16>
                %7 = cmpi not_equal %5, %6, unsigned : tile<i16> -> tile<i1>
                %8 = cmpf not_equal unordered %0, %0 : tile<f16> -> tile<i1>
                %9 = absf %0 : tile<f16>
                %10 = constant <f16: 464.0> : tile<f16>
                %11 = cmpf greater_than ordered %9, %10 : tile<f16> -> tile<i1>
                %12 = ori %11, %8 : tile<i1>
                %13 = constant <i8: 127> : tile<i8>
                %14 = constant <i8: -1> : tile<i8>
                %15 = select %7, %14, %13 : tile<i1>, tile<i8>
                %16 = select %12, %15, %2 : tile<i1>, tile<i8>
                %17 = bitcast %16 : tile<i8> -> tile<f8e4m3fn>
            "},
        );
        assert_eq!(
            array_body(
                ArrayOperation::ConvertElementType(ConvertElementTypeOperation::new(DataType::F8E5M2, false)),
                &[ArrayType::scalar(DataType::BF16)],
            )
            .unwrap(),
            indoc! {"
                %1 = ftof %0 : tile<bf16> -> tile<f8e5m2>
                %2 = bitcast %1 : tile<f8e5m2> -> tile<i8>
                %3 = bitcast %0 : tile<bf16> -> tile<i16>
                %4 = constant <i16: -32768> : tile<i16>
                %5 = andi %3, %4 : tile<i16>
                %6 = constant <i16: 0> : tile<i16>
                %7 = cmpi not_equal %5, %6, unsigned : tile<i16> -> tile<i1>
                %8 = cmpf not_equal unordered %0, %0 : tile<bf16> -> tile<i1>
                %9 = constant <bf16: 61440.0> : tile<bf16>
                %10 = constant <bf16: -61440.0> : tile<bf16>
                %11 = cmpf greater_than_or_equal ordered %0, %9 : tile<bf16> -> tile<i1>
                %12 = cmpf less_than_or_equal ordered %0, %10 : tile<bf16> -> tile<i1>
                %13 = constant <i8: 124> : tile<i8>
                %14 = constant <i8: -4> : tile<i8>
                %15 = constant <i8: 126> : tile<i8>
                %16 = constant <i8: -2> : tile<i8>
                %17 = select %7, %16, %15 : tile<i1>, tile<i8>
                %18 = select %11, %13, %2 : tile<i1>, tile<i8>
                %19 = select %12, %14, %18 : tile<i1>, tile<i8>
                %20 = select %8, %17, %19 : tile<i1>, tile<i8>
                %21 = bitcast %20 : tile<i8> -> tile<f8e5m2>
            "},
        );

        for (source, target) in [(DataType::F8E4M3FN, DataType::F64), (DataType::F8E4M3FN, DataType::I32)] {
            let operation = ArrayOperation::ConvertElementType(ConvertElementTypeOperation::new(target, false));
            assert!(matches!(
                array_body(operation, &[ArrayType::scalar(source)]),
                Err(Error::Unsupported { operation: "convert_element_type", reason })
                    if reason == "FP8 conversions require `f16`, `bf16`, or `f32` counterparts",
            ));
        }

        // Floating-point to integer conversions saturate to the destination bounds and map NaN to zero without exposing
        // out-of-range lanes to `ftoi`.
        assert_eq!(
            array_body(
                ArrayOperation::ConvertElementType(ConvertElementTypeOperation::new(DataType::I32, false)),
                &[ArrayType::scalar(DataType::F32)],
            )
            .unwrap(),
            indoc! {"
                %1 = constant <f32: -2147483648.0> : tile<f32>
                %2 = constant <f32: 2147483648.0> : tile<f32>
                %3 = constant <f32: 0.0> : tile<f32>
                %4 = cmpf less_than_or_equal ordered %0, %1 : tile<f32> -> tile<i1>
                %5 = cmpf greater_than_or_equal ordered %0, %2 : tile<f32> -> tile<i1>
                %6 = cmpf not_equal unordered %0, %0 : tile<f32> -> tile<i1>
                %7 = ori %4, %5 : tile<i1>
                %8 = ori %7, %6 : tile<i1>
                %9 = select %8, %3, %0 : tile<i1>, tile<f32>
                %10 = ftoi %9 signed : tile<f32> -> tile<i32>
                %11 = constant <i32: -2147483648> : tile<i32>
                %12 = constant <i32: 2147483647> : tile<i32>
                %13 = select %4, %11, %10 : tile<i1>, tile<i32>
                %14 = select %5, %12, %13 : tile<i1>, tile<i32>
            "},
        );
        assert_eq!(
            array_body(
                ArrayOperation::ConvertElementType(ConvertElementTypeOperation::new(DataType::U8, false)),
                &[ArrayType::scalar(DataType::F32)],
            )
            .unwrap(),
            indoc! {"
                %1 = constant <f32: 0.0> : tile<f32>
                %2 = constant <f32: 256.0> : tile<f32>
                %3 = constant <f32: 0.0> : tile<f32>
                %4 = cmpf less_than_or_equal ordered %0, %1 : tile<f32> -> tile<i1>
                %5 = cmpf greater_than_or_equal ordered %0, %2 : tile<f32> -> tile<i1>
                %6 = cmpf not_equal unordered %0, %0 : tile<f32> -> tile<i1>
                %7 = ori %4, %5 : tile<i1>
                %8 = ori %7, %6 : tile<i1>
                %9 = select %8, %3, %0 : tile<i1>, tile<f32>
                %10 = ftoi %9 unsigned : tile<f32> -> tile<i8>
                %11 = constant <i8: -1> : tile<i8>
                %12 = select %5, %11, %10 : tile<i1>, tile<i8>
            "},
        );
        assert_eq!(
            array_body(
                ArrayOperation::ConvertElementType(ConvertElementTypeOperation::new(DataType::I16, false)),
                &[ArrayType::scalar(DataType::F16)],
            )
            .unwrap(),
            indoc! {"
                %1 = ftof %0 : tile<f16> -> tile<f32>
                %2 = constant <f32: -32768.0> : tile<f32>
                %3 = constant <f32: 32768.0> : tile<f32>
                %4 = constant <f32: 0.0> : tile<f32>
                %5 = cmpf less_than_or_equal ordered %1, %2 : tile<f32> -> tile<i1>
                %6 = cmpf greater_than_or_equal ordered %1, %3 : tile<f32> -> tile<i1>
                %7 = cmpf not_equal unordered %1, %1 : tile<f32> -> tile<i1>
                %8 = ori %5, %6 : tile<i1>
                %9 = ori %8, %7 : tile<i1>
                %10 = select %9, %4, %1 : tile<i1>, tile<f32>
                %11 = ftoi %10 signed : tile<f32> -> tile<i16>
                %12 = constant <i16: -32768> : tile<i16>
                %13 = constant <i16: 32767> : tile<i16>
                %14 = select %5, %12, %11 : tile<i1>, tile<i16>
                %15 = select %6, %13, %14 : tile<i1>, tile<i16>
            "},
        );
        assert_eq!(
            array_body(
                ArrayOperation::ConvertElementType(ConvertElementTypeOperation::new(DataType::U64, false)),
                &[ArrayType::scalar(DataType::F64)],
            )
            .unwrap(),
            indoc! {"
                %1 = constant <f64: 0.0> : tile<f64>
                %2 = constant <f64: 18446744073709552000.0> : tile<f64>
                %3 = constant <f64: 0.0> : tile<f64>
                %4 = cmpf less_than_or_equal ordered %0, %1 : tile<f64> -> tile<i1>
                %5 = cmpf greater_than_or_equal ordered %0, %2 : tile<f64> -> tile<i1>
                %6 = cmpf not_equal unordered %0, %0 : tile<f64> -> tile<i1>
                %7 = ori %4, %5 : tile<i1>
                %8 = ori %7, %6 : tile<i1>
                %9 = select %8, %3, %0 : tile<i1>, tile<f64>
                %10 = ftoi %9 unsigned : tile<f64> -> tile<i64>
                %11 = constant <i64: -1> : tile<i64>
                %12 = select %5, %11, %10 : tile<i1>, tile<i64>
            "},
        );
    }

    #[test]
    fn test_signedness() {
        for data_type in [DataType::Boolean, DataType::U8, DataType::U16, DataType::U32, DataType::U64] {
            assert_eq!(signedness(data_type), Signedness::Unsigned);
        }

        for data_type in [
            DataType::I8,
            DataType::I16,
            DataType::I32,
            DataType::I64,
            DataType::F8E4M3FN,
            DataType::F8E5M2,
            DataType::BF16,
            DataType::F16,
            DataType::F32,
            DataType::F64,
        ] {
            assert_eq!(signedness(data_type), Signedness::Signed);
        }
    }

    #[test]
    fn test_validate_tile() {
        assert_eq!(validate_tile("reshape", &[0, 3, 5]).unwrap(), 32);
        assert_eq!(physical_shape(&[0, 3, 5]), vec![1, 4, 8]);
        assert!(matches!(
            validate_tile("reshape", &[1024, 2048]),
            Err(Error::Unsupported { operation: "reshape", reason })
                if reason == "tile exceeds rank 4 or 1048576 physical elements",
        ));
    }

    #[test]
    fn test_validate_shape_sharding() {
        let explicit_mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Explicit).unwrap()]).unwrap();
        let explicit_sharding = Sharding::new(explicit_mesh, vec![ShardingDimension::sharded(["x"])]).unwrap();
        let explicit_type = ArrayType::new_static(DataType::F32, [4]).with_sharding(explicit_sharding).unwrap();
        assert!(matches!(
            validate_shape("reshape", &explicit_type),
            Err(Error::Unsupported { operation: "reshape", reason }) if reason == "requires local manual-only sharding",
        ));
    }
}
