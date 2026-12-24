//! Typed TTIR construction from the verified portable kernel arena.
//!
//! Every parameter is a typed global pointer, and each access of a window in global memory loads or stores a pointer
//! tensor under the validity mask of that window, which excludes its physical tile padding, its elements beyond the
//! enclosing window, and its elements beyond the array. Reference reads and tile loads lower to `tt.load` with that
//! mask and an explicit `other` value. Reference writes and replacement stores use `tt.store` under the same mask.
//! Admission checks that tile starts rule out overflow and that in-bounds accesses stay in their view. A dynamic
//! reference index is relative to its enclosing view and clamps to its extent after wrapping a negative index once.
//! Tile coordinates are checked separately. Repeated replacement stores must target disjoint intervals on a common
//! axis of the same view, with no other accesses to that mutable parameter. Atomic additions may overlap.
//!
//! [`MaskedLoadOperation`](ryft_kernels::MaskedLoadOperation) and
//! [`MaskedStoreOperation`](ryft_kernels::MaskedStoreOperation) intersect the window validity mask with their explicit
//! mask, so they never touch padding, and a masked load takes the corresponding element of its `other` input for every
//! element outside that intersection. A [`WindowMaskOperation`](ryft_kernels::WindowMaskOperation) returns the validity
//! mask itself, which is false on the physical padding. A [`MaskedSwapOperation`](ryft_kernels::MaskedSwapOperation) or
//! a reference swap through global memory on an active grid requires a dead old value and lowers as a
//! [store](ryft_kernels::KernelSwapLowering::Store). Promoted windows can yield a live old value. A reference add
//! update loads its window under the validity mask, adds the update, and stores the sum under the same mask. Atomic
//! additions use a masked `tt.atomic_rmw` at GPU scope. To preserve subnormals in strict `F32` additions, ROCm uses
//! `tt.atomic_cas` and CUDA lowers the scalar additions after Triton selects the participating threads. A scalar
//! reference update is broadcast to the window.
//!
//! Sequential grid axes become `scf.for` loops inside each program, nested in declared axis order, so every program
//! visits its steps in the lexicographic order of the grid. The launch grid covers only the parallel axes. A flat block
//! index such as `worker + workers * step` tiles both axes when [`BlockMapping::has_mixed_radix_tiling`] proves that
//! every grid point addresses a distinct window. The last step can leave some or all lanes of a worker masked.
//!
//! When [loop bounds](VerifiedKernel::loop_bounds) determine the trip count on entry, the loop becomes an `scf.for`.
//! Only an explicit pipeline hint sets `tt.num_stages`. Even when the requested count matches the kernel default, this
//! attribute lets Triton pipeline additional loads. Other scalar loop predicates keep `scf.while` and conditions become
//! `scf.if`.
//!
//! Dot products accumulate in `F32`. The arithmetic lowering checks both input precision and the requested algorithm.
//! The exponential takes and produces `F32`. Explicit conversions can widen an `F32` tile for an `F64` sum and narrow
//! the result again. A reduction masks physical padding with its identity even when the computation maps a zero padding
//! element to a non-zero value (e.g., `exp(0)`). An `F32` argmax reduces values paired with `I32` indices. It selects
//! the first NaN, or the first maximum when there are no NaNs.
//!
//! A private scratch window proved by [`VerifiedKernel::private_scratch`] lives in a local SSA value. A whole write
//! replaces the value and a whole read takes its current value. A copy from a read-only parameter, including one
//! projected through static singleton axes, captures a masked load at issue and publishes it to the slot at the
//! matching wait. This gives no guarantee of hardware overlap.
//!
//! # Promoted Windows
//!
//! Some windows of mutable parameters live in SSA values instead of global memory, like the accumulator tile of a
//! handwritten Triton kernel. Admission promotes a window when accessing it through global memory would need ordering
//! that Triton does not provide (refer to the next section) and every access of it uses its whole window (i.e., it is a
//! reference read, write, swap, or add update, or a masked load, store, or swap, without reference transforms). The SSA
//! value is one tile of the physical window shape that holds the current contents of the window, and every access
//! becomes a pure operation on it.
//!
//!   - A write replaces the value, and an add update adds the update to it.
//!   - A masked store selects the stored value where its mask and the window validity both hold, and it keeps the
//!     current value elsewhere.
//!   - A read returns the value, and a masked load selects the value under the same intersection and its `other` input
//!     elsewhere. A window mask is the validity mask, as for windows in global memory.
//!   - A swap returns the previous value, which a masked swap selects like a masked load, and then acts like the
//!     corresponding store.
//!
//! A read returns padding and invalid elements unmasked, which is unobservable, because the verifier rejects unmasked
//! reads of invalid elements and the lowering never lets physical padding reach memory, reductions, or dots.
//!
//! The scope of the value begins at the grid axis that follows the last sequential axis that the window tiles, so every
//! later sequential axis leaves the window unchanged. A window that a sequential axis tiles inside the loop of an axis
//! along which it repeats changes inside that loop and is not promoted.
//!
//! At the beginning of its scope, a read-write window is loaded once under its validity mask, and a write-only window
//! starts from zeros. No read observes those zeros, because the verifier proves that every read follows a definite
//! write (including through the first step rule of a carry axis), so they stand for the uninitialized storage of a
//! write-only parameter.
//!
//! Every `scf.for` loop, `while` loop, and condition inside the scope carries the value. The loops carry it after their
//! ordinary carries and before the iteration counter of a `while` loop, the bounded condition of a `while` loop yields
//! it next to its predicate, and both branches of a condition yield it after their ordinary outputs.
//!
//! The scope ends with one store of the value under the validity mask, so no padding element and no element beyond
//! the array is ever stored, and the verifier proves that a write-only window is completely written whenever its scope
//! ends. When a grid extent is zero, admission promotes nothing (refer to the next section), so the initial zeros of
//! a write-only window can never be stored.
//!
//! # Memory Ordering
//!
//! The original NVIDIA analysis used Triton `67860883`. At the current [Triton revision](super::TRITON_VERSION),
//! `5155a9a3`, both targets use the global memory effects of `tt.load` and `tt.store`. Triton's loop-invariant code
//! motion can hoist a load only when the loop has no effects other than reads. NVIDIA lowers ordinary global accesses
//! to side-effecting inline PTX. AMD uses predicated loads and stores. Admission relies on preservation of dependent
//! accesses within a thread and makes no assumption about the relative progress of different threads.
//!
//! Different operations can distribute the same tensor over different threads. Several threads can load a copy of an
//! element. The NVIDIA and AMD store lowerings suppress redundant writers using the layout's free-variable masks. For a
//! scalar all lane and warp bits are free, so only lane zero of warp zero stores it. A subsequent read can run on
//! another thread before that store, and two stores by different threads can land in either order.
//!
//! A CTA-scoped `ttg.barrier` with both global read and write address spaces orders those accesses across the program.
//! Triton's common conversion lowers it to `gpu.barrier`. A barrier orders a whole write before a sliced read of the
//! same write-only window or the loads of a masked exchange before its stores. Both cases require a straight-line
//! parallel grid without assertions. Strict atomic additions can also require barriers in uniform control flow.
//! Admission rejects runtime assertions that could terminate a thread before a barrier.
//!
//! Software pipelining can move eligible loads, including those feeding dots, into earlier iterations of an inner
//! `scf.for`. Triton's loop scheduler excludes loops containing barriers or assertions and does not schedule
//! `scf.while` this way. The rules below keep the memory of different iterations independent even if a load moves.
//!
//! Admission requires that promotion, program order or an explicit barrier orders each dependent pair of accesses.
//!
//!   - A parameter without a mutation stays in memory regardless of its declared access. The verifier allows
//!     overlapping windows for such parameters, so promotion must never introduce an exit store.
//!   - A write-only window stays in global memory when it is never read and, unless it is a scalar, which only the
//!     first thread of a program ever stores, it is written by at most one access of the entry region, outside control
//!     flow. A mutated read-write window stays in global memory when only the entry region accesses it, all reads
//!     precede its only write, and no swap uses its old value. Each such non-scalar window changes at every step of
//!     each sequential axis with more than one step (i.e., its mapping tiles that axis).
//!   - A parameter used exclusively by direct tile stores also stays in global memory when every pair of stores targets
//!     disjoint intervals on a common axis of one view and every grid axis is parallel.
//!   - Every other mutable window that is not accumulated atomically is promoted. A window that cannot be promoted
//!     (i.e., one with a partial access, or one that a sequential axis tiles inside the loop of an axis along which it
//!     repeats) is rejected with the reason why global memory would need ordering.
//!   - A promoted write-only window is never loaded, so nothing can observe its store out of order, and one thread
//!     stores each of its elements once per scope. The scopes of one program store distinct windows, because the axes
//!     outside a scope tile the window and the verifier proves that the windows of parallel programs are disjoint. The
//!     old value of a swap of such a window is an SSA value, so it may flow anywhere.
//!   - Apart from those tile stores, a mutated read-write parameter is accessed only through its whole window. Every
//!     value read from it normally reaches memory only through elementwise updates of that parameter. The values read
//!     from it include the old values of its swaps, and they may neither enter nor leave a region, which also keeps
//!     them out of every predicate. The thread that stores an element then computes it from a load of the same element,
//!     whose value the store depends on (in its own program order or through a layout conversion), so that load cannot
//!     observe the store, and every other load of that element feeds no memory. For a promoted window, that load is its
//!     entry load, that store is its exit store, and every update of the SSA value between them is elementwise, so the
//!     argument is unchanged.
//!   - The old value of a promoted masked swap may also be stored directly to a whole, distinct write-only output. A
//!     workgroup barrier before the swap orders the entry load of every thread before the exit store. Without it, the
//!     thread computing the output could load the element after a different thread had overwritten it.
//!   - A parameter used for atomic additions has no other accesses and is never promoted. A workgroup barrier
//!     orders successive strict additions even when different threads perform them. Each atomic update reads the
//!     preceding value in its element's modification order. When a program executes at most one strict addition,
//!     those orders admit a total order without inter-instruction fences. A parameter used only for tile reductions
//!     can use relaxed additions without barriers.
//!   - No non-atomic load in a sequential loop reads memory that another iteration of that loop stores. A mutated
//!     window read through global memory changes at every step. A promoted window is loaded and stored outside the
//!     loops of the axes along which it repeats and at a different window for every step of the axes that tile it.
//!     Moving a load into an earlier iteration therefore never moves it past a store of the same memory. Within a step,
//!     the entry load of a promoted read-write window precedes its exit store.
//!
//! The verifier proves that different programs mutate disjoint windows or use only atomic accumulation. When a grid
//! extent is zero, no body invocation is active. Admission still validates the body but skips ordering and promotion.
//! Swaps can yield unobservable placeholders so that nested regions still have well-typed outputs.

use std::collections::{HashMap, HashSet};
use std::num::NonZeroUsize;
use std::ops::Range;

use ryft_core::{
    Array, ArrayAddressing, ArrayIrOperation, ArrayIrType, ArrayIrValue, ArrayOperation, ArrayReferenceTransform,
    ArrayReferenceTransformIndex, ArrayType, Atom, AtomId, CONDITION_OPERATION_NAME, ComparisonDirection,
    DIMENSION_SIZE_OPERATION_NAME, DataType, Dimension, DimensionOperation, DimensionType, DimensionValue, EffectClass,
    InstructionId, Operation as CoreOperation, ReferenceAccessOperation, RegionRef, Typed, WHILE_OPERATION_NAME,
    WhileType, validated_reference_access_descriptors,
};
use ryft_kernels::{BlockMapping, GridExecution, KernelOperation, KernelSchedule, TileLoadWindowError, VerifiedKernel};
use ryft_mlir::dialects::triton::{tt, ttg};
use ryft_mlir::dialects::{arith, scf};
use ryft_mlir::{
    Block, Context, DetachedBlock, DetachedOp, DialectHandle, Module, Operation, Size, Type, TypeRef,
    UnknownLocationRef, Value, ValueRef,
};

use crate::kernels::{Error, Options, Target};

use self::arrays::integer_comparison;
use self::memory::{device_shape, known_scalars, validate_memory_ordering};

pub mod arrays;
pub mod memory;

/// Verified native module with one global pointer per declared kernel parameter.
pub(super) struct Lowered<'c, 't> {
    /// Typed module owned for the duration of native compilation.
    module: Module<'c, 't>,

    /// Physical parallel launch dimensions.
    grid: [u32; 3],

    /// Full array types in parameter declaration order.
    parameter_types: Vec<ArrayType>,

    /// Whether workgroup barriers may order successive strict additions within a program.
    ordered_atomics: bool,
}

impl<'c, 't> Lowered<'c, 't> {
    /// Transfers the module, launch signature and ordering requirements together to the native compiler.
    pub(super) fn into_parts(self) -> (Module<'c, 't>, [u32; 3], Vec<ArrayType>, bool) {
        (self.module, self.grid, self.parameter_types, self.ordered_atomics)
    }
}

/// Native values remain owned by the caller-provided lowering context.
type Native<'c, 't> = ValueRef<'c, 'c, 't>;

/// Global window preserving physical coordinates when logical axes are indexed away.
#[derive(Clone, PartialEq)]
struct Reference<'c, 't> {
    /// Physical element type of the global pointer and every view derived from it.
    data_type: DataType,

    /// Global scalar pointer.
    pointer: Native<'c, 't>,

    /// Full original allocation shape.
    allocation: Vec<usize>,

    /// Surviving original axes.
    axes: Vec<usize>,

    /// Coordinates fixed by reference indexing.
    fixed: Vec<Option<Native<'c, 't>>>,

    /// Logical window origins.
    starts: Vec<Native<'c, 't>>,

    /// Enclosing window exclusive limits.
    limits: Vec<Native<'c, 't>>,

    /// Current logical tile shape.
    shape: Vec<usize>,

    /// Validity of indexed-away coordinates.
    valid: Native<'c, 't>,
}

/// Canonical values keep references distinct from immutable scalar and tile values.
#[derive(Clone)]
enum LoweringValue<'c, 't> {
    /// An immutable scalar or tile represented by a single MLIR SSA value.
    Native(Native<'c, 't>),

    /// A window into global memory that retains the original coordinates and bounds after indexing.
    Reference(Reference<'c, 't>),
}

impl<'c, 't> LoweringValue<'c, 't> {
    /// Extracts an immutable value after canonical verification.
    fn native(&self) -> Result<Native<'c, 't>, Error> {
        match self {
            Self::Native(value) => Ok(*value),
            Self::Reference(_) => Err(Error::Unsupported {
                operation: "reference",
                reason: "reference cannot escape as an ordinary value".into(),
            }),
        }
    }

    /// Extracts a global window after canonical verification.
    fn reference(&self) -> Result<&Reference<'c, 't>, Error> {
        match self {
            Self::Reference(value) => Ok(value),
            Self::Native(_) => {
                Err(Error::Unsupported { operation: "reference", reason: "expected a global reference".into() })
            }
        }
    }
}

/// Whole window of a mutable parameter that the lowering keeps in an SSA value instead of global memory, which the
/// module documentation describes.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
struct Promotion {
    /// Position of the promoted parameter.
    parameter: usize,

    /// Grid axis at which the scope of the SSA value begins. Every sequential axis from this one onward leaves the
    /// window unchanged, so the window is loaded or initialized before the loops of those axes and stored after them.
    axis: usize,
}

/// Memory-ordering decisions for one verified kernel body.
#[derive(Default)]
struct MemoryOrdering {
    /// Windows that live in SSA values.
    promotions: Vec<Promotion>,

    /// Reads, masked exchanges and strict atomic updates that must follow a workgroup barrier.
    barriers_before: HashSet<InstructionId>,

    /// Dimension conversions that can reach a workgroup barrier and therefore cannot assert at runtime.
    checks_before_barriers: HashSet<InstructionId>,
}

/// Current SSA value of the window of a promoted parameter.
#[derive(Copy, Clone)]
struct PromotedWindow<'c, 't> {
    /// Global scalar pointer of the parameter, which identifies the references to its window.
    pointer: Native<'c, 't>,

    /// Value of the whole physical window at the current point of construction.
    value: Native<'c, 't>,
}

/// A loop whose predicate and semantic bound can be replaced by a single trip count.
#[derive(Clone)]
pub(super) struct CountedLoop {
    /// Position of the induction variable in the portable loop state.
    counter: usize,

    /// Range after applying the semantic bound, before clamping to any runtime limit.
    range: Range<usize>,

    /// Position of an invariant runtime limit, if any.
    limit: Option<usize>,

    /// Explicit stage count, even when it matches the kernel default.
    stages: Option<NonZeroUsize>,
}

impl CountedLoop {
    /// Checks the requested depth only when the loop can use it. Other loops keep their predicate and ignore the hint.
    pub(super) fn new(
        kernel: &VerifiedKernel<'_>,
        id: InstructionId,
        stages: Option<NonZeroUsize>,
    ) -> Option<Result<Self, &'static str>> {
        let (counter, range, limit) = kernel.loop_bounds(id)?;
        if stages.is_some_and(|stages| stages.get() > 8) {
            return Some(Err("Triton supports at most eight pipeline stages"));
        }
        Some(Ok(Self { counter, range, limit, stages }))
    }
}

/// Bounded construction state. It owns no runtime buffers or compiler resources.
struct Lowering<'c, 't> {
    /// Context owning the complete generated module.
    context: &'c Context<'t>,

    /// Generated operation location.
    location: UnknownLocationRef<'c, 't>,

    /// Remaining canonical instruction and literal expansion allowance.
    remaining: usize,

    /// Maximum physical elements in one tile.
    maximum_tile_elements: usize,

    /// CUDA compute capability, or `None` when lowering for ROCm.
    cuda_capability: Option<(u32, u32)>,

    /// Memory-ordering decisions for the verified body.
    ordering: MemoryOrdering,

    /// Counted loops indexed by the instruction that binds their initial state.
    counted_loops: HashMap<InstructionId, CountedLoop>,

    /// Promoted windows whose scope encloses the current point of construction, in the order in which they started.
    windows: Vec<PromotedWindow<'c, 't>>,
}

impl<'c, 't> Lowering<'c, 't> {
    /// Charges work before growing native construction state.
    fn charge(&mut self, count: usize) -> Result<(), Error> {
        self.remaining = self.remaining.checked_sub(count).ok_or_else(|| Error::Unsupported {
            operation: "kernel_call",
            reason: "construction exceeds the instruction budget".into(),
        })?;
        Ok(())
    }

    /// Computes a bounded physical tile shape without overflowing padding arithmetic.
    fn physical(&self, shape: &[usize]) -> Result<Vec<usize>, Error> {
        if shape.len() > 4 {
            return Err(Error::Unsupported { operation: "array", reason: "tile rank exceeds four".into() });
        }

        let mut count = 1usize;
        let mut physical = Vec::new();
        for extent in shape {
            let extent = extent.max(&1).checked_next_power_of_two().ok_or_else(|| Error::Unsupported {
                operation: "array",
                reason: "physical tile extent overflows".into(),
            })?;
            count =
                count.checked_mul(extent).filter(|count| *count <= self.maximum_tile_elements).ok_or_else(|| {
                    Error::Unsupported { operation: "array", reason: "physical tile exceeds the element budget".into() }
                })?;
            physical.push(extent);
        }

        Ok(physical)
    }

    /// Constructs the native scalar or tensor type for one canonical shape.
    fn r#type(&self, data_type: DataType, shape: &[usize]) -> Result<TypeRef<'c, 't>, Error> {
        let element = match data_type {
            DataType::F16 => self.context.float16_type().as_ref(),
            DataType::BF16 => self.context.bfloat16_type().as_ref(),
            DataType::F32 => self.context.float32_type().as_ref(),
            DataType::F64 => self.context.float64_type().as_ref(),
            DataType::I32 | DataType::U32 => self.context.signless_integer_type(32).as_ref(),
            DataType::I64 => self.context.signless_integer_type(64).as_ref(),
            DataType::Boolean => self.context.signless_integer_type(1).as_ref(),
            _ => return Err(Error::Unsupported { operation: "array", reason: "unsupported tile element type".into() }),
        };

        if shape.is_empty() {
            return Ok(element);
        }

        let dimensions = self.physical(shape)?.into_iter().map(Size::Static).collect::<Vec<_>>();

        Ok(self.context.tensor_type(element, &dimensions, None, self.location)?.as_ref())
    }

    /// Emits an exact signed indexing constant.
    fn integer(&self, block: &mut DetachedBlock<'c, 't>, value: i64) -> Result<Native<'c, 't>, Error> {
        append(
            block,
            arith::constant(
                self.context.integer_attribute(self.context.signless_integer_type(64), value),
                self.location,
            )?,
        )
    }

    /// Emits a scalar predicate.
    fn boolean(&self, block: &mut DetachedBlock<'c, 't>, value: bool) -> Result<Native<'c, 't>, Error> {
        append(
            block,
            arith::constant(
                self.context.integer_attribute(self.context.signless_integer_type(1), i64::from(value)),
                self.location,
            )?,
        )
    }

    /// Broadcasts a scalar to a physical tile, preserving scalar representation at rank zero.
    fn splat(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        value: Native<'c, 't>,
        data_type: DataType,
        shape: &[usize],
    ) -> Result<Native<'c, 't>, Error> {
        if shape.is_empty() {
            return Ok(value);
        }
        append(block, tt::splat(value, self.r#type(data_type, shape)?, self.location)?)
    }

    /// Emits exact uniform literal storage, rejecting non-uniform payloads before expansion.
    fn constant(&mut self, block: &mut DetachedBlock<'c, 't>, value: &Array) -> Result<Native<'c, 't>, Error> {
        let r#type = value.r#type();
        let shape = shape(&r#type)?;

        self.physical(&shape)?;

        let bytes = value.logical_bytes();
        let size = match r#type.data_type() {
            DataType::F16 | DataType::BF16 => 2,
            DataType::F32 | DataType::I32 | DataType::U32 => 4,
            DataType::I64 => 8,
            DataType::Boolean => 1,
            _ => {
                return Err(Error::Unsupported {
                    operation: "constant",
                    reason: "unsupported constant element type".into(),
                });
            }
        };

        self.charge(bytes.len() / size)?;

        if bytes.chunks_exact(size).any(|chunk| chunk != &bytes[..size]) {
            return Err(Error::Unsupported {
                operation: "constant",
                reason: "non-uniform array constants are not yet supported".into(),
            });
        }

        // Bitcast floating literals from integers to preserve signed zeros and NaN payloads.
        let mut bits = [0u8; 8];
        if !bytes.is_empty() {
            bits[..size].copy_from_slice(&bytes[..size]);
        }

        let value = match r#type.data_type() {
            DataType::F16 | DataType::BF16 | DataType::F32 | DataType::I32 | DataType::U32 => {
                let integer = append(
                    block,
                    arith::constant(
                        self.context.integer_attribute(
                            self.context.signless_integer_type(8 * size),
                            i64::from(u32::from_le_bytes(bits[..4].try_into().unwrap())),
                        ),
                        self.location,
                    )?,
                )?;
                if matches!(r#type.data_type(), DataType::I32 | DataType::U32) {
                    integer
                } else {
                    let target = self.r#type(r#type.data_type(), &[])?;
                    append(block, arith::bitcast(integer, target, self.location)?)?
                }
            }
            DataType::I64 => self.integer(block, i64::from_le_bytes(bits))?,
            _ => self.boolean(block, bits[0] != 0)?,
        };

        self.splat(block, value, r#type.data_type(), &shape)
    }

    /// Lowers canonical dimension-only mapping programs without evaluating symbolic values on the host.
    fn mapping(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        mapping: &BlockMapping,
        inputs: &[Native<'c, 't>],
    ) -> Result<Vec<Native<'c, 't>>, Error> {
        let program = mapping.program();
        self.charge(program.atoms().len())?;
        for atom in program.atoms() {
            if let ArrayIrType::Dimension(r#type) = atom.r#type().as_ref() {
                validate_dimension(r#type)?;
            }
        }

        let mut values = vec![None; program.atoms().len()];
        for (id, value) in program.input_ids().iter().zip(inputs) {
            values[id.index()] = Some(*value);
        }

        for (index, atom) in program.atoms().iter().enumerate() {
            if let Atom::Constant(ArrayIrValue::Dimension(value)) = atom {
                values[index] = Some(self.integer(block, value.extent() as i64)?);
            }
        }

        for instruction in program.instructions() {
            self.charge(1)?;
            let ArrayIrOperation::Dimension(operation) = instruction.operation() else { unreachable!() };
            let inputs = instruction.inputs().iter().map(|id| values[id.index()].unwrap()).collect::<Vec<_>>();
            values[instruction.outputs()[0].index()] = Some(self.dimension(block, operation, &inputs)?);
        }

        Ok(program.output_ids().iter().map(|id| values[id.index()].unwrap()).collect())
    }

    /// Emits total checked dimension arithmetic. Reports effectful operations as unsupported.
    fn dimension(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        operation: &DimensionOperation<DimensionValue>,
        inputs: &[Native<'c, 't>],
    ) -> Result<Native<'c, 't>, Error> {
        if operation.effects().has_execution_effects() {
            return Err(Error::Unsupported {
                operation: operation.name(),
                reason: "dimension arithmetic must be proven total".into(),
            });
        }

        let location = self.location;
        Ok(match operation {
            DimensionOperation::Constant(operation) => self.integer(block, operation.value().extent() as i64)?,
            DimensionOperation::Add(_) => append(block, arith::addi(inputs[0], inputs[1], location)?)?,
            DimensionOperation::Sub(_) => append(block, arith::subi(inputs[0], inputs[1], location)?)?,
            DimensionOperation::Mul(_) => append(block, arith::muli(inputs[0], inputs[1], location)?)?,
            DimensionOperation::Div(_) => append(block, arith::divsi(inputs[0], inputs[1], location)?)?,
            DimensionOperation::Rem(_) => append(block, arith::remsi(inputs[0], inputs[1], location)?)?,
            DimensionOperation::Min(_) => append(block, arith::minsi(inputs[0], inputs[1], location)?)?,
            DimensionOperation::Max(_) => append(block, arith::maxsi(inputs[0], inputs[1], location)?)?,
            DimensionOperation::SaturatingSub(_) => {
                let difference = append(block, arith::subi(inputs[0], inputs[1], location)?)?;
                let zero = self.integer(block, 0)?;
                append(block, arith::maxsi(difference, zero, location)?)?
            }
            _ => {
                return Err(Error::Unsupported {
                    operation: operation.name(),
                    reason: "dimension operation is outside the supported arithmetic subset".into(),
                });
            }
        })
    }

    /// Broadcasts the coordinates of one axis to the physical tile, including its padding lanes.
    fn axis_indices(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        shape: &[usize],
        axis: usize,
    ) -> Result<Native<'c, 't>, Error> {
        let extent = self.physical(shape)?[axis];
        let range_type = self.r#type(DataType::I32, &[extent])?;
        let range = append(block, tt::make_range(0, extent as i64, range_type, self.location)?)?;
        let mut expanded = vec![1; shape.len()];
        expanded[axis] = extent;
        let expanded_type = self.r#type(DataType::I32, &expanded)?;
        let range = append(block, tt::reshape(range, false, false, expanded_type, self.location)?)?;
        let range = append(block, arith::extsi(range, self.r#type(DataType::I64, &expanded)?, self.location)?)?;
        append(block, tt::broadcast(range, self.r#type(DataType::I64, shape)?, self.location)?)
    }

    /// Constructs per-axis tensor coordinates and a logical-padding mask.
    fn indices(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        shape: &[usize],
    ) -> Result<(Vec<Native<'c, 't>>, Native<'c, 't>), Error> {
        let truth = self.boolean(block, true)?;
        let mut mask = self.splat(block, truth, DataType::Boolean, shape)?;
        let mut indices = Vec::with_capacity(shape.len());
        for axis in 0..shape.len() {
            let range = self.axis_indices(block, shape, axis)?;
            let limit = self.integer(block, shape[axis] as i64)?;
            let limit = self.splat(block, limit, DataType::I64, shape)?;
            let valid = append(
                block,
                arith::cmpi(range, limit, arith::IntegerComparisonPredicate::SignedLessThan, self.location)?,
            )?;
            mask = append(block, arith::andi(mask, valid, self.location)?)?;
            indices.push(range);
        }
        Ok((indices, mask))
    }

    /// Nests the sequential grid axes from `axis` onward as `scf.for` loops in declared axis order, and lowers the body
    /// once at the innermost step over windows evaluated at `coordinates`. Parallel coordinates are already bound. The
    /// promoted windows whose scope begins at `axis` start before those loops and are stored after them, and every loop
    /// carries the values of all promoted windows whose scope encloses it.
    fn grid(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        kernel: &VerifiedKernel<'_>,
        pointers: &[Native<'c, 't>],
        coordinates: &mut [Native<'c, 't>],
        active: Native<'c, 't>,
        axis: usize,
    ) -> Result<(), Error> {
        let call = kernel.definition().operation();
        let opened = self.open_windows(block, call, pointers, coordinates, active, axis)?;

        if let Some(grid_axis) = call.grid().axes().get(axis) {
            if grid_axis.execution() == GridExecution::Parallel {
                self.grid(block, kernel, pointers, coordinates, active, axis + 1)?;
            } else {
                let Dimension::Static(extent) = grid_axis.extent() else { unreachable!() };
                let lower = self.integer(block, 0)?;
                let upper = self.integer(block, *extent as i64)?;
                let step = self.integer(block, 1)?;
                let carried = self.windows.iter().map(|window| window.value).collect::<Vec<_>>();
                let mut arguments = vec![(self.context.signless_integer_type(64).as_ref(), self.location)];
                for value in &carried {
                    arguments.push((value.r#type()?, self.location));
                }

                let mut body = self.context.block(&arguments);
                coordinates[axis] = body.argument(0)?.as_ref();
                for (index, window) in self.windows.iter_mut().enumerate() {
                    window.value = body.argument(index + 1)?.as_ref();
                }

                self.grid(&mut body, kernel, pointers, coordinates, active, axis + 1)?;
                let yielded = self.windows.iter().map(|window| window.value).collect::<Vec<_>>();
                body.append_operation(scf::r#yield(&yielded, self.location)?)?;

                let operation = block.append_operation(scf::r#for(
                    lower,
                    upper,
                    step,
                    &carried,
                    false,
                    body.try_into()?,
                    self.location,
                )?)?;
                for (index, window) in self.windows.iter_mut().enumerate() {
                    window.value = operation.result(index)?.as_ref();
                }
            }
        } else {
            let mut inputs = Vec::new();
            for (parameter, pointer) in call.parameters().iter().zip(pointers) {
                inputs.push(LoweringValue::Reference(self.window(block, parameter, *pointer, coordinates, active)?));
            }
            inputs.extend(coordinates.iter().copied().map(LoweringValue::Native));
            let empty_grid = call.grid().axes().iter().any(|axis| matches!(axis.extent(), Dimension::Static(0)));
            self.region(block, kernel.definition().body().entry_region_ref(), &inputs, empty_grid)?;
        }

        // Each scope ends in the block where it began, after every scope that began inside it has ended.
        let windows = self.windows.split_off(self.windows.len() - opened.len());
        for (window, reference) in windows.iter().zip(&opened) {
            self.write(block, reference, window.value, None)?;
        }

        Ok(())
    }

    /// Replays canonical regions into typed SSA without changing portable operation semantics.
    fn region(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        region: RegionRef<'_, ArrayIrValue<Array>, KernelOperation>,
        inputs: &[LoweringValue<'c, 't>],
        empty_grid: bool,
    ) -> Result<Vec<LoweringValue<'c, 't>>, Error> {
        self.charge(region.atoms().len())?;
        let mut values = vec![None; region.atoms().len()];
        for (id, value) in region.input_ids().iter().zip(inputs) {
            values[id.index()] = Some(value.clone());
        }

        for (index, atom) in region.atoms().iter().enumerate() {
            if let ArrayIrType::Dimension(r#type) = atom.r#type().as_ref() {
                validate_dimension(r#type)?;
            }

            if let Atom::Constant(value) = atom {
                values[index] = Some(LoweringValue::Native(match value {
                    ArrayIrValue::Array(value) => self.constant(block, value)?,
                    ArrayIrValue::Dimension(value) => self.integer(block, value.extent() as i64)?,
                    ArrayIrValue::Reference(_) => {
                        return Err(Error::Unsupported {
                            operation: "constant",
                            reason: "captured references are unsupported".into(),
                        });
                    }
                }));
            }
        }

        // A folded path may be repeated by many accesses. Cache only its immutable address calculations, never the
        // loaded value or memory effect. Atom and binding identities are local to this region, and the complete ordered
        // path is part of the key. Each region invocation constructs its own cache and native SSA values.
        let mut views = HashMap::<_, Reference<'c, 't>>::new();

        // Only whole, direct uses survive scratch validation. A copy loads its source now but leaves the slot
        // unavailable until its token is consumed. Intervening operations cannot change the saved SSA value.
        let mut scratch = HashMap::<AtomId, Option<Native<'c, 't>>>::new();
        let mut pending = HashMap::new();
        let mut scalar_values = None;

        let mut lower = |index: usize| {
            let instruction = &region.instructions()[index];
            self.charge(1)?;
            if self.ordering.barriers_before.contains(&InstructionId::new(region.id(), index)) {
                self.charge(1)?;
                block.append_operation(ttg::barrier(
                    ttg::BarrierAddressSpaces::GLOBAL_READ | ttg::BarrierAddressSpaces::GLOBAL_WRITE,
                    ttg::BarrierScope::Cta,
                    self.location,
                )?)?;
            }

            let operation = instruction.operation();
            let input_ids = instruction.inputs();
            let output_ids = instruction.outputs();

            match operation {
                KernelOperation::Scratch(_) => {
                    scratch.insert(output_ids[0], None);
                    return Ok(());
                }
                KernelOperation::Portable(ArrayIrOperation::ReferenceWrite(_))
                    if let Some(slot) = scratch.get_mut(&input_ids[0]) =>
                {
                    let value = values[input_ids[1].index()].as_ref().ok_or_else(|| Error::Unsupported {
                        operation: operation.name(),
                        reason: "expected a bound input".into(),
                    })?;
                    *slot = Some(value.native()?);
                    return Ok(());
                }
                KernelOperation::Portable(ArrayIrOperation::ReferenceRead(_))
                    if let Some(slot) = scratch.get(&input_ids[0]) =>
                {
                    let value = slot.ok_or_else(|| Error::Unsupported {
                        operation: operation.name(),
                        reason: "uninitialized scratch".into(),
                    })?;
                    values[output_ids[0].index()] = Some(LoweringValue::Native(value));
                    return Ok(());
                }
                KernelOperation::AsyncCopy(copy) if let Some(slot) = scratch.get_mut(&input_ids[1]) => {
                    let mut source = values[input_ids[0].index()]
                        .as_ref()
                        .ok_or_else(|| Error::Unsupported {
                            operation: operation.name(),
                            reason: "expected a bound input".into(),
                        })?
                        .reference()?
                        .clone();
                    for transform in copy.source_transforms() {
                        self.apply_transform(block, &mut source, transform, None, operation.name())?;
                    }
                    let snapshot = self.read_whole(block, &source)?;
                    *slot = None;
                    pending.insert(output_ids[0], (input_ids[1], snapshot));
                    return Ok(());
                }
                KernelOperation::Wait(_) if let Some((slot, snapshot)) = pending.remove(&input_ids[0]) => {
                    scratch.insert(slot, Some(snapshot));
                    return Ok(());
                }
                _ => {}
            }

            let mut inputs = input_ids
                .iter()
                .map(|id| {
                    values[id.index()].clone().ok_or_else(|| Error::Unsupported {
                        operation: operation.name(),
                        reason: "expected a bound input".into(),
                    })
                })
                .collect::<Result<Vec<_>, _>>()?;
            let descriptors = validated_reference_access_descriptors(operation, input_ids.len())?;
            for (input_index, descriptor) in descriptors.iter().enumerate() {
                let Some(descriptor) = descriptor else { continue };
                if descriptor.transforms().is_empty() {
                    continue;
                }

                let key = (input_ids[input_index], descriptor.transforms(), &input_ids[descriptor.bindings()]);

                let reference = if let Some(reference) = views.get(&key) {
                    reference.clone()
                } else {
                    let mut reference = inputs[input_index].reference()?.clone();
                    let mut bindings = descriptor.bindings();
                    for transform in descriptor.transforms() {
                        let binding = if matches!(
                            transform,
                            ArrayReferenceTransform::Index { index: ArrayReferenceTransformIndex::Dynamic, .. }
                        ) {
                            let position = bindings.next().unwrap();
                            let r#type = region.atoms()[input_ids[position].index()].r#type();
                            let ArrayIrType::Array(r#type) = r#type.as_ref() else { unreachable!() };
                            Some((inputs[position].native()?, r#type.data_type()))
                        } else {
                            None
                        };
                        self.apply_transform(block, &mut reference, transform, binding, operation.name())?;
                    }
                    views.insert(key, reference.clone());
                    reference
                };

                inputs[input_index] = LoweringValue::Reference(reference);
            }

            // The transformed views now include the dynamic indices. Only the base inputs remain.
            if descriptors.iter().any(Option::is_some) {
                inputs.truncate(operation.base_input_count());
            }

            let input_types =
                input_ids.iter().map(|id| region.atoms()[id.index()].r#type().into_owned()).collect::<Vec<_>>();
            let output_types =
                output_ids.iter().map(|id| region.atoms()[id.index()].r#type().into_owned()).collect::<Vec<_>>();

            let location = self.location;
            let outputs = match operation {
                KernelOperation::Portable(ArrayIrOperation::Assert(_))
                | KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::Assert(_))) => {
                    return Err(Error::Unsupported {
                        operation: "assert",
                        reason: "runtime assertions require native failure propagation".into(),
                    });
                }
                KernelOperation::Portable(ArrayIrOperation::Array(operation)) => {
                    let array_types = input_types
                        .iter()
                        .map(|r#type| match r#type {
                            ArrayIrType::Array(value) => Ok(value.clone()),
                            _ => Err(Error::Unsupported {
                                operation: operation.name(),
                                reason: "expected ordinary array inputs".into(),
                            }),
                        })
                        .collect::<Result<Vec<_>, _>>()?;
                    let [ArrayIrType::Array(output)] = output_types.as_slice() else {
                        return Err(Error::Unsupported {
                            operation: operation.name(),
                            reason: "expected a single array output".into(),
                        });
                    };
                    let values = inputs.iter().map(LoweringValue::native).collect::<Result<Vec<_>, _>>()?;
                    vec![LoweringValue::Native(self.array(block, operation, &values, &array_types, output)?)]
                }
                KernelOperation::Portable(ArrayIrOperation::Dimension(operation)) => {
                    let values = inputs.iter().map(LoweringValue::native).collect::<Result<Vec<_>, _>>()?;
                    vec![LoweringValue::Native(self.dimension(block, operation, &values)?)]
                }
                KernelOperation::Portable(ArrayIrOperation::Compare(operation)) => vec![LoweringValue::Native(append(
                    block,
                    arith::cmpi(
                        inputs[0].native()?,
                        inputs[1].native()?,
                        integer_comparison(operation.direction(), false),
                        location,
                    )?,
                )?)],
                KernelOperation::Portable(ArrayIrOperation::DimensionToScalar(_)) => vec![inputs[0].clone()],
                KernelOperation::Portable(ArrayIrOperation::DimensionFromScalar(operation)) => {
                    let ArrayIrType::Array(input_type) = &input_types[0] else { unreachable!() };
                    let data_type = input_type.data_type();
                    let range = operation.input_extent_range(data_type).ok_or_else(|| Error::Unsupported {
                        operation: operation.name(),
                        reason: "no input scalar satisfies the declared dimension bounds".into(),
                    })?;
                    let mut value = inputs[0].native()?;
                    let unsigned = data_type.is_unsigned();
                    if data_type.bit_width() < 64 {
                        let wide = self.context.signless_integer_type(64);
                        value = if unsigned {
                            append(block, arith::extui(value, wide, location)?)?
                        } else {
                            append(block, arith::extsi(value, wide, location)?)?
                        };
                    }

                    if !operation.is_infallible_for(data_type)
                        && scalar_values.get_or_insert_with(|| known_scalars(region))[output_ids[0].index()].is_none()
                    {
                        // An assertion can terminate a thread before it reaches the next workgroup barrier.
                        if self.ordering.checks_before_barriers.contains(&InstructionId::new(region.id(), index)) {
                            return Err(Error::Unsupported {
                                operation: operation.name(),
                                reason: "a runtime dimension check can prevent threads from reaching a CTA barrier"
                                    .into(),
                            });
                        }

                        let minimum = self.integer(block, *range.start() as i64)?;
                        let maximum = self.integer(block, *range.end() as i64)?;

                        let above = append(
                            block,
                            arith::cmpi(
                                value,
                                minimum,
                                integer_comparison(ComparisonDirection::GreaterThanOrEqual, unsigned),
                                location,
                            )?,
                        )?;

                        let below = append(
                            block,
                            arith::cmpi(
                                value,
                                maximum,
                                integer_comparison(ComparisonDirection::LessThanOrEqual, unsigned),
                                location,
                            )?,
                        )?;

                        let valid = append(block, arith::andi(above, below, location)?)?;

                        // A zero-sized parallel grid still launches one inactive program. Keep validating the region,
                        // but that program must neither touch memory nor report a bounds failure.
                        if !empty_grid {
                            block.append_operation(tt::assert(valid, "dimension bounds", location)?)?;
                        }

                        value = append(block, arith::select(valid, value, minimum, location)?)?;
                    }
                    vec![LoweringValue::Native(value)]
                }
                KernelOperation::Portable(ArrayIrOperation::DimensionSize(_)) => {
                    // The verified input can refine a symbolic dimension in the original declaration.
                    let ArrayIrType::Dimension(output) = &output_types[0] else { unreachable!() };
                    let extent = output.extent().ok_or_else(|| Error::Unsupported {
                        operation: DIMENSION_SIZE_OPERATION_NAME,
                        reason: "dynamic dimensions require specialization".into(),
                    })?;
                    vec![LoweringValue::Native(self.integer(block, extent as i64)?)]
                }
                KernelOperation::Portable(ArrayIrOperation::ReferenceRead(_))
                    if let Some(window) = self.promoted(inputs[0].reference()?) =>
                {
                    // The verifier rejects unmasked reads of invalid elements, and the physical padding never reaches
                    // memory, so the whole value is the read.
                    vec![LoweringValue::Native(self.windows[window].value)]
                }
                KernelOperation::Portable(ArrayIrOperation::ReferenceRead(_)) => {
                    vec![LoweringValue::Native(self.read_whole(block, inputs[0].reference()?)?)]
                }
                KernelOperation::Portable(ArrayIrOperation::ReferenceWrite(_))
                | KernelOperation::Portable(ArrayIrOperation::ReferenceSwap(_))
                    if let Some(window) = self.promoted(inputs[0].reference()?) =>
                {
                    // A write has no outputs, so the previous value binds only the old value of a swap.
                    vec![LoweringValue::Native(std::mem::replace(&mut self.windows[window].value, inputs[1].native()?))]
                }
                KernelOperation::Portable(ArrayIrOperation::ReferenceSwap(_)) if empty_grid => {
                    // Empty grids skip promotion. A nested region can still yield a swap result, so bind an
                    // unobservable value of the right type without issuing a load or store.
                    vec![inputs[1].clone()]
                }
                KernelOperation::MaskedSwap(_) if empty_grid => vec![inputs[3].clone()],
                KernelOperation::Portable(ArrayIrOperation::ReferenceWrite(_))
                | KernelOperation::Portable(ArrayIrOperation::ReferenceSwap(_)) => {
                    // Admission promotes or rejects every window whose swap has a used old value, so a swap through
                    // memory is a store whose dead old value is never bound.
                    self.write(block, inputs[0].reference()?, inputs[1].native()?, None)?;
                    vec![]
                }
                KernelOperation::Portable(ArrayIrOperation::ReferenceAddUpdate(_))
                    if let Some(window) = self.promoted(inputs[0].reference()?) =>
                {
                    let reference = inputs[0].reference()?;
                    let update = self.update(block, operation, reference, inputs[1].native()?, &input_types[1])?;
                    let sum = append(block, arith::addf(self.windows[window].value, update, location)?)?;
                    self.windows[window].value = sum;
                    vec![]
                }
                KernelOperation::Portable(ArrayIrOperation::ReferenceAddUpdate(_)) => {
                    let reference = inputs[0].reference()?;
                    let update = self.update(block, operation, reference, inputs[1].native()?, &input_types[1])?;
                    let (pointer, valid) = self.pointers(block, reference, None, true)?;
                    let zero = append(
                        block,
                        arith::constant(self.context.float_attribute(self.context.float32_type(), 0.0), location)?,
                    )?;
                    let zero = self.splat(block, zero, DataType::F32, &reference.shape)?;
                    let r#type = self.r#type(DataType::F32, &reference.shape)?;

                    let old =
                        append(block, tt::load(pointer, Some(valid), Some(zero), None, false, r#type, location)?)?;
                    let sum = append(block, arith::addf(old, update, location)?)?;
                    block.append_operation(tt::store(pointer, sum, Some(valid), None, false, location)?)?;
                    vec![]
                }
                KernelOperation::Portable(ArrayIrOperation::ReferenceAtomicAddUpdate(_))
                | KernelOperation::MaskedAtomicAddUpdate(_) => {
                    let reference = inputs[0].reference()?;
                    let update = self.update(block, operation, reference, inputs[1].native()?, &input_types[1])?;
                    let mask = inputs.get(2).map(LoweringValue::native).transpose()?;
                    self.atomic_add(block, operation, reference, update, mask)?;
                    vec![]
                }
                KernelOperation::TileLoad(_) | KernelOperation::TileStore(_) => {
                    let (shape, proof) = match operation {
                        KernelOperation::TileLoad(load) => {
                            (load.block_shape(), load.validate_total_windows(&input_types))
                        }
                        KernelOperation::TileStore(store) => {
                            (store.block_shape(), store.validate_total_windows(&input_types))
                        }
                        _ => unreachable!(),
                    };

                    proof.map_err(|error| match error {
                        TileLoadWindowError::Type(error) => Error::Type(error),
                        TileLoadWindowError::Unproven { reason } => {
                            Error::Unsupported { operation: operation.name(), reason: reason.into() }
                        }
                    })?;

                    let mut reference = inputs[0].reference()?.clone();
                    reference.shape = shape.to_vec();
                    for (axis, start) in reference.starts.iter_mut().enumerate() {
                        *start = append(block, arith::addi(*start, inputs[axis + 1].native()?, location)?)?;
                    }

                    let value = inputs[inputs.len() - 1].native()?;
                    if let KernelOperation::TileStore(store) = operation {
                        if store.is_atomic() {
                            self.atomic_add(block, operation, &reference, value, None)?;
                        } else {
                            self.write(block, &reference, value, None)?;
                        }
                        vec![]
                    } else {
                        let other = self.splat(block, value, reference.data_type, &reference.shape)?;
                        vec![LoweringValue::Native(self.read(block, &reference, None, other)?)]
                    }
                }
                KernelOperation::MaskedLoad(_) if let Some(window) = self.promoted(inputs[0].reference()?) => {
                    let mask = self.intersect_mask(block, inputs[0].reference()?, inputs[1].native()?)?;
                    let value = self.windows[window].value;
                    vec![LoweringValue::Native(append(
                        block,
                        arith::select(mask, value, inputs[2].native()?, location)?,
                    )?)]
                }
                KernelOperation::MaskedLoad(_) => {
                    vec![LoweringValue::Native(self.read(
                        block,
                        inputs[0].reference()?,
                        Some(inputs[1].native()?),
                        inputs[2].native()?,
                    )?)]
                }
                KernelOperation::MaskedStore(_) | KernelOperation::MaskedSwap(_)
                    if let Some(window) = self.promoted(inputs[0].reference()?) =>
                {
                    // The old value of a masked swap takes `other` outside the mask, like a masked load.
                    let mask = self.intersect_mask(block, inputs[0].reference()?, inputs[2].native()?)?;
                    let previous = self.windows[window].value;
                    let old = match operation {
                        KernelOperation::MaskedSwap(_) => vec![LoweringValue::Native(append(
                            block,
                            arith::select(mask, previous, inputs[3].native()?, location)?,
                        )?)],
                        _ => vec![],
                    };
                    self.windows[window].value =
                        append(block, arith::select(mask, inputs[1].native()?, previous, location)?)?;
                    old
                }
                KernelOperation::MaskedStore(_) => {
                    self.write(block, inputs[0].reference()?, inputs[1].native()?, Some(inputs[2].native()?))?;
                    vec![]
                }
                KernelOperation::MaskedSwap(_) => {
                    // Admission promotes or rejects every window whose swap has a used old value, so a masked swap
                    // through memory is a masked store whose dead old value is never bound.
                    self.write(block, inputs[0].reference()?, inputs[1].native()?, Some(inputs[2].native()?))?;
                    vec![]
                }
                KernelOperation::WindowMask(operation) => {
                    if !operation.transforms().is_empty() {
                        return Err(Error::Unsupported {
                            operation: instruction.operation().name(),
                            reason: "window masks do not yet support reference transforms".to_owned(),
                        });
                    }
                    vec![LoweringValue::Native(self.validity(block, inputs[0].reference()?)?.1)]
                }
                KernelOperation::Portable(ArrayIrOperation::Condition(_)) => {
                    let branches =
                        [region.with_id(instruction.regions()[0])?, region.with_id(instruction.regions()[1])?];
                    self.condition(block, branches, &inputs, empty_grid)?
                }
                KernelOperation::Portable(ArrayIrOperation::While(operation)) => {
                    let bound =
                        operation.iteration_bound().filter(|bound| *bound <= i64::MAX as usize).ok_or_else(|| {
                            Error::Unsupported {
                                operation: WHILE_OPERATION_NAME,
                                reason: "requires a finite signed 64-bit iteration bound".into(),
                            }
                        })?;
                    let condition = region.with_id(instruction.regions()[0])?;
                    let body = region.with_id(instruction.regions()[1])?;
                    let counted = self.counted_loops.get(&InstructionId::new(region.id(), index)).cloned();
                    self.bounded_while(block, [condition, body], &inputs, bound as i64, counted, empty_grid)?
                }
                operation => {
                    return Err(Error::Unsupported {
                        operation: operation.name(),
                        reason: "operation is outside the portable Triton subset".into(),
                    });
                }
            };

            for (id, output) in output_ids.iter().zip(outputs) {
                values[id.index()] = Some(output);
            }

            Ok(())
        };

        for (index, instruction) in region.instructions().iter().enumerate() {
            let id = InstructionId::new(region.id(), index);
            lower(index).map_err(|error| error.at_instruction(id, instruction.provenance()))?;
        }

        region
            .output_ids()
            .iter()
            .map(|id| {
                values[id.index()].clone().ok_or_else(|| Error::Unsupported {
                    operation: "kernel_call",
                    reason: "expected a bound region output".into(),
                })
            })
            .collect()
    }

    /// Joins ordinary outputs and promoted windows, keeping reference outputs bound to the same windows.
    fn condition(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        regions: [RegionRef<'_, ArrayIrValue<Array>, KernelOperation>; 2],
        inputs: &[LoweringValue<'c, 't>],
        empty_grid: bool,
    ) -> Result<Vec<LoweringValue<'c, 't>>, Error> {
        let location = self.location;

        // Both branches start from the values of the promoted windows before the condition and yield their ordinary
        // outputs followed by the values of those windows.
        let carried = self.windows.iter().map(|window| window.value).collect::<Vec<_>>();
        let mut lower_branch = |branch_region| -> Result<_, Error> {
            for (window, value) in self.windows.iter_mut().zip(&carried) {
                window.value = *value;
            }

            let mut branch = self.context.block_with_no_arguments();
            let outputs = self.region(&mut branch, branch_region, &inputs[1..], empty_grid)?;
            let mut yielded = outputs
                .iter()
                .filter_map(|output| match output {
                    LoweringValue::Native(value) => Some(*value),
                    LoweringValue::Reference(_) => None,
                })
                .collect::<Vec<_>>();
            yielded.extend(self.windows.iter().map(|window| window.value));
            branch.append_operation(scf::r#yield(&yielded, location)?)?;
            Ok((branch, outputs, yielded))
        };

        let [then_region, else_region] = regions;
        let (then_branch, then_outputs, yielded) = lower_branch(then_region)?;
        let (else_branch, else_outputs, _) = lower_branch(else_region)?;

        let types = yielded.iter().map(|value| value.r#type()).collect::<Result<Vec<_>, _>>()?;
        let operation = block.append_operation(scf::r#if(
            inputs[0].native()?,
            &types,
            then_branch.try_into()?,
            Some(else_branch.try_into()?),
            location,
        )?)?;

        // A reference shared by both branches keeps its binding and consumes no `scf.if` result.
        let mut position = 0;
        let mut outputs = Vec::new();
        for (then_output, else_output) in then_outputs.iter().zip(&else_outputs) {
            match (then_output, else_output) {
                (LoweringValue::Native(_), LoweringValue::Native(_)) => {
                    outputs.push(LoweringValue::Native(operation.result(position)?.as_ref()));
                    position += 1;
                }
                (LoweringValue::Reference(left), LoweringValue::Reference(right)) if left == right => {
                    outputs.push(then_output.clone());
                }
                _ => {
                    return Err(Error::Unsupported {
                        operation: CONDITION_OPERATION_NAME,
                        reason: "branch reference outputs must denote the same window".into(),
                    });
                }
            }
        }

        for window in &mut self.windows {
            window.value = operation.result(position)?.as_ref();
            position += 1;
        }

        Ok(outputs)
    }

    /// Carries the loop state through at most `bound` iterations. Only a proven counted loop can skip its predicate.
    fn bounded_while(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        [condition_region, body_region]: [RegionRef<'_, ArrayIrValue<Array>, KernelOperation>; 2],
        inputs: &[LoweringValue<'c, 't>],
        bound: i64,
        counted: Option<CountedLoop>,
        empty_grid: bool,
    ) -> Result<Vec<LoweringValue<'c, 't>>, Error> {
        let predicate = &condition_region.atoms()[condition_region.output_ids()[0].index()];
        if predicate.r#type().is_batched_while_predicate() {
            return Err(Error::Unsupported {
                operation: WHILE_OPERATION_NAME,
                reason: "batched loop predicates require per-item state masking".into(),
            });
        }
        let location = self.location;

        // A counted loop takes its counter from the induction variable. The other loop carries and promoted windows
        // have the same order in both forms. Only the general loop needs a separate iteration counter.
        let counter = counted.as_ref().map(|counted| counted.counter);
        let mut initial = inputs
            .iter()
            .enumerate()
            .filter_map(|(index, input)| match input {
                LoweringValue::Native(value) if Some(index) != counter => Some(*value),
                _ => None,
            })
            .collect::<Vec<_>>();
        let count = initial.len();
        initial.extend(self.windows.iter().map(|window| window.value));
        let mut arguments =
            initial.iter().map(|value| Ok((value.r#type()?, location))).collect::<Result<Vec<_>, Error>>()?;
        let wide = self.context.signless_integer_type(64);

        let (operation, final_counter) = if let Some(CountedLoop { counter, range, limit, stages }) = counted {
            let lower = self.integer(block, range.start as i64)?;
            let mut upper = self.integer(block, range.end as i64)?;
            let step = self.integer(block, 1)?;
            let counter_type = inputs[counter].native()?.r#type()?;
            let narrow = counter_type != wide.as_ref();

            // Use signed I64 bounds even for U32 counters so limits above i32::MAX remain positive. Clamping a
            // negative I64 limit to zero also gives the correct final counter when the body never executes.
            if let Some(limit) = limit {
                let value = inputs[limit].native()?;
                let limit = if narrow {
                    append(block, arith::extui(value, wide, location)?)?
                } else {
                    append(block, arith::maxsi(value, lower, location)?)?
                };
                upper = append(block, arith::minsi(upper, limit, location)?)?;
            }

            arguments.insert(0, (wide.as_ref(), location));
            let mut body = self.context.block(&arguments);
            let mut induction = body.argument(0)?.as_ref();
            let mut end = upper;
            if narrow {
                induction = append(&mut body, arith::trunci(induction, counter_type, location)?)?;
                end = append(block, arith::trunci(upper, counter_type, location)?)?;
            }

            let yielded =
                self.loop_body(&mut body, body_region, inputs, Some((counter, induction)), count, empty_grid)?;
            body.append_operation(scf::r#yield(&yielded, location)?)?;
            let mut operation = scf::r#for(lower, upper, step, &initial, false, body.try_into()?, location)?;
            if let Some(stages) = stages {
                let stages =
                    self.context.integer_attribute(self.context.signless_integer_type(32), stages.get() as i64);
                operation.set_discardable_attribute("tt.num_stages", stages);
            }

            (block.append_operation(operation)?, Some((counter, end)))
        } else {
            initial.push(self.integer(block, 0)?);
            arguments.push((wide.as_ref(), location));
            let types = arguments.iter().map(|(r#type, _)| *r#type).collect::<Vec<_>>();
            let mut before = self.context.block(&arguments);
            self.while_condition(&mut before, condition_region, inputs, &types, bound, empty_grid)?;

            let mut after = self.context.block(&arguments);
            let mut yielded = self.loop_body(&mut after, body_region, inputs, None, count, empty_grid)?;
            let counter = after.argument(types.len() - 1)?.as_ref();
            let one = self.integer(&mut after, 1)?;
            yielded.push(append(&mut after, arith::addi(counter, one, location)?)?);
            after.append_operation(scf::r#yield(&yielded, location)?)?;

            let operation = scf::r#while(&initial, &types, before.try_into()?, after.try_into()?, location)?;
            (block.append_operation(operation)?, None)
        };

        for (index, window) in self.windows.iter_mut().enumerate() {
            window.value = operation.result(count + index)?.as_ref();
        }

        carried_values(inputs, final_counter, |index| Ok(operation.result(index)?.as_ref()))
    }

    /// Checks the semantic bound before evaluating a general predicate, including any effects in that predicate.
    fn while_condition(
        &mut self,
        before: &mut DetachedBlock<'c, 't>,
        condition_region: RegionRef<'_, ArrayIrValue<Array>, KernelOperation>,
        inputs: &[LoweringValue<'c, 't>],
        types: &[TypeRef<'c, 't>],
        bound: i64,
        empty_grid: bool,
    ) -> Result<(), Error> {
        let location = self.location;
        let count = types.len() - self.windows.len() - 1;
        let before_values = carried_values(inputs, None, |index| Ok(before.argument(index)?.as_ref()))?;
        let entering = (count..types.len() - 1)
            .map(|index| before.argument(index).map(|value| value.as_ref()))
            .collect::<Result<Vec<_>, _>>()?;
        let counter = before.argument(types.len() - 1)?.as_ref();
        let limit = self.integer(before, bound)?;
        let within =
            append(before, arith::cmpi(counter, limit, arith::IntegerComparisonPredicate::SignedLessThan, location)?)?;

        // The semantic bound is checked before the condition, including reference writes or assertions in that
        // condition. A Boolean conjunction would evaluate the condition once too often.
        for (window, value) in self.windows.iter_mut().zip(&entering) {
            window.value = *value;
        }

        let mut condition = self.context.block_with_no_arguments();
        let predicate = self.region(&mut condition, condition_region, &before_values, empty_grid)?;
        let mut yielded = vec![predicate[0].native()?];
        yielded.extend(self.windows.iter().map(|window| window.value));
        condition.append_operation(scf::r#yield(&yielded, location)?)?;

        let mut exhausted = self.context.block_with_no_arguments();
        let mut stopped = vec![self.boolean(&mut exhausted, false)?];
        stopped.extend(&entering);
        exhausted.append_operation(scf::r#yield(&stopped, location)?)?;

        let mut predicate_types = vec![self.context.signless_integer_type(1).as_ref()];
        predicate_types.extend(&types[count..types.len() - 1]);
        let predicate = before.append_operation(scf::r#if(
            within,
            &predicate_types,
            condition.try_into()?,
            Some(exhausted.try_into()?),
            location,
        )?)?;

        let mut forwarded = (0..count)
            .map(|index| before.argument(index).map(|value| value.as_ref()))
            .collect::<Result<Vec<_>, _>>()?;
        for index in 0..entering.len() {
            forwarded.push(predicate.result(index + 1)?.as_ref());
        }

        forwarded.push(counter);
        before.append_operation(scf::condition(predicate.result(0)?.as_ref(), &forwarded, location)?)?;

        Ok(())
    }

    /// Lowers one iteration with the current state and returns the native carries and promoted windows.
    fn loop_body(
        &mut self,
        after: &mut DetachedBlock<'c, 't>,
        body_region: RegionRef<'_, ArrayIrValue<Array>, KernelOperation>,
        inputs: &[LoweringValue<'c, 't>],
        induction: Option<(usize, Native<'c, 't>)>,
        count: usize,
        empty_grid: bool,
    ) -> Result<Vec<Native<'c, 't>>, Error> {
        let offset = usize::from(induction.is_some());
        let after_values = carried_values(inputs, induction, |index| Ok(after.argument(offset + index)?.as_ref()))?;
        for (index, window) in self.windows.iter_mut().enumerate() {
            window.value = after.argument(offset + count + index)?.as_ref();
        }

        let next = self.region(after, body_region, &after_values, empty_grid)?;
        let mut yielded = Vec::new();
        for (index, (input, value)) in inputs.iter().zip(&next).enumerate() {
            if induction.is_some_and(|(counter, _)| index == counter) {
                continue;
            }

            match (input, value) {
                (LoweringValue::Native(_), LoweringValue::Native(value)) => yielded.push(*value),
                (LoweringValue::Reference(left), LoweringValue::Reference(right)) if left == right => {}
                _ => {
                    return Err(Error::Unsupported {
                        operation: WHILE_OPERATION_NAME,
                        reason: "loop-carried reference windows must remain unchanged".into(),
                    });
                }
            }
        }

        yielded.extend(self.windows.iter().map(|window| window.value));

        Ok(yielded)
    }
}

/// Admits and constructs a complete native module without invoking a target compiler.
pub(super) fn lower_for_target<'c, 't>(
    context: &'c Context<'t>,
    kernel: &VerifiedKernel<'_>,
    target: &Target,
    options: &Options,
    schedule: &KernelSchedule,
) -> Result<Lowered<'c, 't>, Error> {
    let call = kernel.definition().operation();
    if !call.prefetch_types().is_empty() {
        return Err(Error::Unsupported {
            operation: "kernel_call",
            reason: "scalar prefetch must be specialized before Triton compilation".into(),
        });
    }
    if kernel.call_effect_classes().contains(EffectClass::OrderedAssertion) {
        return Err(Error::Unsupported {
            operation: "kernel_call",
            reason: "runtime checks in grid or block mappings require native failure propagation".into(),
        });
    }

    let ordering = validate_memory_ordering(kernel)?;
    let ordered_atomics = !ordering.barriers_before.is_empty();

    context.load_dialect(DialectHandle::triton_tt()?)?;

    if let Some(first) = ordering.barriers_before.iter().min() {
        let instruction = kernel.definition().body().instruction(*first)?;
        let barriers = DialectHandle::triton_ttg().map_err(|_| {
            Error::Unsupported {
                operation: instruction.operation().name(),
                reason: "the linked native archive lacks TritonGPU barriers".into(),
            }
            .at_instruction(*first, instruction.provenance())
        })?;
        context.load_dialect(barriers)?;
    }

    context.load_dialect(DialectHandle::arith()?)?;
    context.load_dialect(DialectHandle::scf()?)?;

    let mut counted_loops = HashMap::new();
    for (id, instruction) in kernel.definition().body().entry_region_ref().instructions_in_closure() {
        if let KernelOperation::Portable(ArrayIrOperation::While(operation)) = instruction.operation()
            && let Some(counted) = CountedLoop::new(kernel, id, operation.pipeline_stages())
        {
            let counted = counted.map_err(|reason| {
                Error::Unsupported { operation: WHILE_OPERATION_NAME, reason: reason.into() }
                    .at_instruction(id, instruction.provenance())
            })?;
            counted_loops.insert(id, counted);
        }
    }

    let location = context.unknown_location();
    let module = context.module(location)?;
    let mut lowering = Lowering {
        context,
        location,
        remaining: options.maximum_instructions(),
        maximum_tile_elements: options.maximum_tile_elements(),
        cuda_capability: match target {
            Target::Cuda { major, minor } => Some((*major, *minor)),
            Target::Rocm { .. } => None,
        },
        ordering,
        counted_loops,
        windows: Vec::new(),
    };

    lowering.charge(call.parameters().len() + call.grid().rank())?;
    lowering.validate_scratch(kernel, schedule)?;

    let mut parameter_types = Vec::new();
    for parameter in call.parameters() {
        let r#type = parameter.r#type().into_owned();
        device_shape(&r#type, "parameter")?;
        parameter_types.push(r#type);
    }

    let pointer_types = parameter_types
        .iter()
        .map(|parameter| {
            let element = lowering.r#type(parameter.data_type(), &[])?;
            Ok(context.triton_tt_pointer_type(element, 1)?)
        })
        .collect::<Result<Vec<_>, Error>>()?;
    let arguments = pointer_types.iter().map(|pointer| (*pointer, location)).collect::<Vec<_>>();
    let mut block = context.block(&arguments);

    let count = call
        .grid()
        .parallel_count()
        .ok_or_else(|| Error::Unsupported { operation: "kernel_call", reason: "grid extents must be static".into() })?;
    if count > i32::MAX as usize {
        return Err(Error::Unsupported {
            operation: "kernel_call",
            reason: "parallel grid exceeds signed 32-bit launch bounds".into(),
        });
    }

    let mut coordinate = append(
        &mut block,
        tt::get_program_id(tt::ProgramIdDim::X, context.signless_integer_type(32).as_ref(), location)?,
    )?;
    coordinate = append(&mut block, arith::extsi(coordinate, context.signless_integer_type(64), location)?)?;

    // Sequential coordinates are placeholders until `Lowering::grid` binds them to loop induction variables.
    let mut coordinates = vec![coordinate; call.grid().rank()];
    for (index, axis) in call.grid().axes().iter().enumerate().rev() {
        let Dimension::Static(extent) = axis.extent() else { unreachable!() };
        if axis.execution() == GridExecution::Parallel {
            let extent = lowering.integer(&mut block, (*extent).max(1) as i64)?;
            coordinates[index] = append(&mut block, arith::remsi(coordinate, extent, location)?)?;
            coordinate = append(&mut block, arith::divsi(coordinate, extent, location)?)?;
        }
    }

    let active = lowering.boolean(&mut block, count != 0)?;
    let pointers = (0..parameter_types.len())
        .map(|index| block.argument(index).map(|argument| argument.as_ref()))
        .collect::<Result<Vec<_>, _>>()?;
    lowering.grid(&mut block, kernel, &pointers, &mut coordinates, active, 0)?;
    block.append_operation(tt::r#return(&[], location)?)?;

    let signature = context.function_type(&pointer_types, &[] as &[TypeRef<'_, '_>]);
    module.body()?.append_operation(tt::func(
        "ryft_kernel",
        signature.as_ref(),
        Some("public"),
        None,
        None,
        block.try_into()?,
        location,
    )?)?;

    if !module.verify()? {
        return Err(Error::Unsupported {
            operation: "kernel_call",
            reason: "constructed Triton module failed native verification".into(),
        });
    }

    Ok(Lowered { module, grid: [count.max(1) as u32, 1, 1], parameter_types, ordered_atomics })
}

/// Appends one-result operations while preserving context-owned native lifetimes.
fn append<'c, 't, O: DetachedOp<'c, 'c, 't>>(
    block: &mut DetachedBlock<'c, 't>,
    operation: O,
) -> Result<Native<'c, 't>, Error> {
    Ok(block.append_operation(operation)?.result(0)?.as_ref())
}

/// Rebinds the portable loop state from block arguments or loop results, inserting any separate induction variable
/// at its original position. Reference windows remain unchanged.
fn carried_values<'c, 't>(
    inputs: &[LoweringValue<'c, 't>],
    induction: Option<(usize, Native<'c, 't>)>,
    mut value: impl FnMut(usize) -> Result<Native<'c, 't>, Error>,
) -> Result<Vec<LoweringValue<'c, 't>>, Error> {
    let mut position = 0;
    inputs
        .iter()
        .enumerate()
        .map(|(index, input)| {
            if let Some((counter, value)) = induction
                && index == counter
            {
                return Ok(LoweringValue::Native(value));
            }

            match input {
                LoweringValue::Native(_) => {
                    let native = value(position)?;
                    position += 1;
                    Ok(LoweringValue::Native(native))
                }
                LoweringValue::Reference(_) => Ok(input.clone()),
            }
        })
        .collect()
}

/// Checks logical shape and byte-offset bounds without applying tile limits to full global arrays.
fn shape(r#type: &ArrayType) -> Result<Vec<usize>, Error> {
    let shape = r#type
        .static_shape()
        .ok_or_else(|| Error::Unsupported { operation: "array", reason: "static shapes are required".into() })?;
    let bytes = ArrayAddressing::element_byte_width_for_data_type(r#type.data_type()).max(1);
    let mut count = 1usize;
    for extent in shape.dimensions() {
        if *extent > i32::MAX as usize {
            return Err(Error::Unsupported {
                operation: "array",
                reason: "array extents exceed signed 32-bit indexing".into(),
            });
        }
        count = count.checked_mul(*extent).filter(|count| *count <= i64::MAX as usize / bytes).ok_or_else(|| {
            Error::Unsupported { operation: "array", reason: "array byte offsets exceed signed 64-bit indexing".into() }
        })?;
    }
    Ok(shape.dimensions().to_vec())
}

/// Bounds symbolic indexing so window-origin additions remain representable before masking.
fn validate_dimension(r#type: &DimensionType) -> Result<(), Error> {
    // Indirect tile indices can use the full `U32` range before clipping. All offsets and products are `I64`. Validate
    // each dimension output before using it as an input to another instruction.
    if r#type.bounds().upper().is_none_or(|upper| upper as u64 > u64::from(u32::MAX) + 1) {
        return Err(Error::Unsupported {
            operation: "dimension",
            reason: "dimension bounds must fit the unsigned 32-bit indexing domain".into(),
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    #[cfg(any(feature = "cuda", feature = "rocm"))]
    use std::env::var;
    #[cfg(feature = "cuda")]
    use std::str::from_utf8;

    use indoc::indoc;
    use pretty_assertions::assert_eq;

    use ryft_core::{
        Add, ArraySliceAxis, AssertOperation, Compare, ConditionOperation, Context as CoreContext, DimensionBounds,
        DimensionFromScalarOperation, DimensionSizeOperation, DimensionType, DimensionVariable, DotAlgorithm,
        DotAlgorithmPreset, DotInputPrecision, DotOperation, DotPrecision, EffectClasses, MAX_DIMENSION_EXTENT,
        Placeholder, ProgramBuilder, ProgramError, ReferenceRead, ReferenceReadOperation, ReferenceSwapOperation,
        ReferenceWrite, ReferenceWriteOperation, Shape, TypeError, WhileOperation,
    };
    use ryft_kernels::{
        BlockMappingError, BoundaryPolicy, Grid, GridAxis, KernelCallOperation, KernelContextExtension,
        KernelDefinition, KernelParameter, KernelParameterAccess, KernelReferenceTarget, MappingExpression,
        MaskedSwapOperation, ParameterWindow, TILE_LOAD_OPERATION_NAME, TileLoadOperation,
    };
    use ryft_macros::kernel;
    use ryft_mlir::dialects::arith::{CmpiOperation, CmpiOperationRef, IntegerComparisonPredicate};
    use ryft_mlir::dialects::triton::tt::{
        AtomicCasOperation, AtomicCasOperationRef, AtomicRmwOperation, AtomicRmwOperationRef,
        DotOperation as TritonDotOperation, DotOperationRef, InputPrecision, MemSemantic, MemSyncScope, RmwOp,
        StoreOperation, StoreOperationRef,
    };
    use ryft_mlir::{OpRef, OperationRef, OperationResultRef, Region, WalkOrder, WalkResult};

    #[cfg(any(feature = "cuda", feature = "rocm"))]
    use ryft_kernels::KernelCompiler;

    #[cfg(any(feature = "cuda", feature = "rocm"))]
    use crate::kernels::tests::native_targets;
    #[cfg(any(feature = "cuda", feature = "rocm"))]
    use crate::kernels::{Artifact, Compiler};

    use super::*;

    /// Builds a call over one parallel program whose parameters have the given types, accesses, and boundary policies.
    /// Every window has three elements, so the window of a two element array has one padding element, and its physical
    /// tile has four elements.
    fn tiled_call(parameters: Vec<(ArrayType, KernelParameterAccess, BoundaryPolicy)>) -> KernelCallOperation {
        KernelCallOperation::from_windows(
            Grid::new(vec![GridAxis::parallel(1usize)]).unwrap(),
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

    /// Uses the ordinary SM121 path for tests that do not request a target-specific lowering.
    pub(super) fn lower<'c, 't>(
        context: &'c Context<'t>,
        kernel: &VerifiedKernel<'_>,
        options: &Options,
        schedule: &KernelSchedule,
    ) -> Result<Lowered<'c, 't>, Error> {
        lower_for_target(context, kernel, &Target::Cuda { major: 12, minor: 1 }, options, schedule)
    }

    /// Lowers `definition` and returns its complete native module.
    pub(super) fn lowered_module(definition: &KernelDefinition) -> String {
        let context = Context::new();
        let verified = definition.verify().unwrap();
        lower(&context, &verified, &Options::default(), &KernelSchedule::default())
            .unwrap()
            .module
            .to_string()
    }

    /// Collects matching operations in program order, including operations in nested blocks.
    fn operations<'m, 'c, 't>(module: &'m Module<'c, 't>, name: &str) -> Vec<OperationRef<'m, 'c, 't>> {
        let mut matches = Vec::new();
        module.as_operation().unwrap().walk(WalkOrder::PreOrder, |operation| {
            if operation.name().as_str() == Ok(name) {
                matches.push(operation);
            }
            WalkResult::Advance
        });
        matches
    }

    /// Builds a lowering with default construction limits and no active windows or barriers.
    pub(super) fn lowering<'c, 't>(context: &'c Context<'t>) -> Lowering<'c, 't> {
        let options = Options::default();
        Lowering {
            context,
            location: context.unknown_location(),
            remaining: options.maximum_instructions(),
            maximum_tile_elements: options.maximum_tile_elements(),
            cuda_capability: Some((12, 1)),
            ordering: MemoryOrdering::default(),
            counted_loops: HashMap::new(),
            windows: Vec::new(),
        }
    }

    /// Covers global windows and the partially populated final tile through the public macro.
    #[kernel(crate = "ryft_kernels", requires = left.shape()[0] == right.shape()[0])]
    fn vector(
        #[input(data_type = F32, rank = 1)] left: &Array,
        #[input(data_type = F32, rank = 1)] right: &Array,
        #[output(data_type = F32, shape = [left.shape()[0]], tile = [256], boundary = masked)] output: &mut Array,
    ) {
        let [block] = output.tile_index();
        let left_tiles = left.tiles([256]).pad(0.0);
        let right_tiles = right.tiles([256]).pad(0.0);
        output.store(left_tiles.load([block]) + right_tiles.load([block]));
    }

    /// Covers physical padding in an odd-length reduction.
    #[kernel(crate = "ryft_kernels")]
    fn sum(
        #[input(data_type = F32, rank = 1)] input: &Array,
        #[output(data_type = F32, shape = [])] output: &mut Array,
    ) {
        output.store(input.load().sum([0]));
    }

    /// Covers invariant global references and an ordinary tile accumulator in a bounded loop.
    #[kernel(crate = "ryft_kernels", requires = left.shape()[1] == right.shape()[0])]
    fn matrix(
        #[input(data_type = F32, rank = 2)] left: &Array,
        #[input(data_type = F32, rank = 2)] right: &Array,
        #[output(data_type = F32, shape = [left.shape()[0], right.shape()[1]], tile = [32, 32], boundary = masked)]
        output: &mut Array,
    ) {
        let [row, column] = output.tile_index();
        let left_tiles = left.tiles([32, 32]).pad(0.0);
        let right_tiles = right.tiles([32, 32]).pad(0.0);
        let mut accumulator = zeros::<f32>([32, 32]);
        for depth in 0..left.shape()[1].div_ceil(32) {
            accumulator += left_tiles.load([row, depth]).dot(right_tiles.load([depth, column]));
        }
        output.store(accumulator);
    }

    /// Doubles every row on a sequential axis whose last window has one padding element.
    #[kernel(crate = "ryft_kernels", grid(i = input.shape()[0], k = sequential(input.shape()[1].div_ceil(2))))]
    fn double_rows(
        #[input(data_type = F32, rank = 2, block = [1, 2], index = [i, k], boundary = masked)] input: &Array,
        #[output(
            data_type = F32,
            shape = [input.shape()[0], input.shape()[1]],
            block = [1, 2],
            index = [i, k],
            boundary = masked,
        )]
        output: &mut Array,
    ) {
        let value = input.load_or(0.0);
        output.store(value + value);
    }

    /// Adds `input` into `accumulator` in place, reading the accumulator before its only write.
    #[kernel(crate = "ryft_kernels", requires = input.shape()[0] == accumulator.shape()[0])]
    fn add_in_place(
        #[input(data_type = F32, rank = 1)] input: &Array,
        #[inout(data_type = F32, rank = 1)] accumulator: &mut Array,
    ) {
        accumulator.store(accumulator.load() + input.load());
    }

    /// Adds `input` into `accumulator` through one add update.
    #[kernel(crate = "ryft_kernels", requires = input.shape()[0] == accumulator.shape()[0])]
    fn accumulate_in_place(
        #[input(data_type = F32, rank = 1)] input: &Array,
        #[inout(data_type = F32, rank = 1)] accumulator: &mut Array,
    ) {
        accumulator.accumulate(input.load());
    }

    /// Adds the sum of every window of `input` to `total` atomically.
    #[kernel(crate = "ryft_kernels", grid(i = input.shape()[0].div_ceil(2)))]
    fn parallel_sum(
        #[input(data_type = F32, rank = 1, block = [2], index = [i])] input: &Array,
        #[inout(data_type = F32, rank = 0)] total: &mut Array,
    ) {
        total.atomic_accumulate(input.load().sum([0]));
    }

    /// Orders whole, masked and tiled additions across parameters and loop iterations.
    #[kernel(crate = "ryft_kernels")]
    fn ordered_additions(
        #[inout(data_type = F32, rank = 1)] state: &mut Array,
        #[inout(data_type = F32, rank = 1)] other: &mut Array,
    ) {
        let values = ones::<f32>([4]);
        state.atomic_accumulate(values);
        other.atomic_accumulate_where(values, iota::<u32>(4) < 3u32);
        let tiles = state.tiles([2]);
        let mut i = 0u32;

        #[bound(2)]
        while i < 2u32 {
            tiles.atomic_accumulate([i], ones::<f32>([2]));
            i += 1u32;
        }
    }

    /// Zeroes the output at the first step of a sequential axis and accumulates every masked input window into it.
    #[kernel(crate = "ryft_kernels", grid(k = sequential(input.shape()[0].div_ceil(2))))]
    fn carried_sum(
        #[input(data_type = F32, rank = 1, block = [2], index = [k], boundary = masked)] input: &Array,
        #[output(data_type = F32, shape = [2])] output: &mut Array,
    ) {
        if k == 0 {
            output.store(zeros::<f32>([2]));
        }
        output.accumulate(input.load_or(0.0));
    }

    /// Sums the rows of a matrix into masked output blocks of two rows, zeroing each block at the first step of the
    /// sequential axis that walks the masked column blocks of the input.
    #[kernel(
        crate = "ryft_kernels",
        grid(i = input.shape()[0].div_ceil(2), k = sequential(input.shape()[1].div_ceil(2))),
    )]
    fn row_sums(
        #[input(data_type = F32, rank = 2, block = [2, 2], index = [i, k], boundary = masked)] input: &Array,
        #[output(data_type = F32, shape = [input.shape()[0]], block = [2], index = [i], boundary = masked)]
        output: &mut Array,
    ) {
        if k == 0 {
            output.store(zeros::<f32>([2]));
        }
        output.accumulate(input.load_or(0.0).sum([1]));
    }

    /// Stores every input window of two elements into the same output window on one sequential axis, but tiles the
    /// output along a second sequential axis that the first one encloses.
    #[kernel(
        crate = "ryft_kernels",
        grid(repeat = sequential(2), k = sequential(input.shape()[0].div_ceil(2))),
    )]
    fn repeated_copy(
        #[input(data_type = F32, rank = 1, block = [2], index = [k])] input: &Array,
        #[output(data_type = F32, shape = [input.shape()[0]], block = [2], index = [k])] output: &mut Array,
    ) {
        output.store(input.load());
    }

    /// Copies `input` into `output` and then doubles `output` by reading it back.
    #[kernel(crate = "ryft_kernels")]
    fn copy_and_double(
        #[input(data_type = F32, rank = 1)] input: &Array,
        #[output(data_type = F32, shape = [input.shape()[0]])] output: &mut Array,
    ) {
        output.store(input.load());
        output.store(output.load() + output.load());
    }

    /// Copies every window of two elements of `input` and then zeroes the window of the first program.
    #[kernel(crate = "ryft_kernels", grid(i = input.shape()[0].div_ceil(2)))]
    fn zero_first(
        #[input(data_type = F32, rank = 1, block = [2], index = [i])] input: &Array,
        #[output(data_type = F32, shape = [input.shape()[0]], block = [2], index = [i])] output: &mut Array,
    ) {
        output.store(input.load());
        if i == 0 {
            output.store(zeros::<f32>([2]));
        }
    }

    /// Adds every window of two elements of `input` into `total` in place on a sequential axis.
    #[kernel(
        crate = "ryft_kernels",
        grid(k = sequential(input.shape()[0].div_ceil(2))),
        requires = total.shape()[0] == 2,
    )]
    fn accumulate_windows(
        #[input(data_type = F32, rank = 1, block = [2], index = [k])] input: &Array,
        #[inout(data_type = F32, rank = 1)] total: &mut Array,
    ) {
        total.accumulate(input.load());
    }

    /// Reads `values` back after writing it.
    #[kernel(crate = "ryft_kernels")]
    fn read_after_write(
        #[inout(data_type = F32, rank = 1)] values: &mut Array,
        #[output(data_type = F32, shape = [values.shape()[0]])] output: &mut Array,
    ) {
        values.store(values.load() + values.load());
        output.store(values.load());
    }

    /// Writes the same output window twice.
    #[kernel(crate = "ryft_kernels")]
    fn write_twice(
        #[input(data_type = F32, rank = 1)] input: &Array,
        #[output(data_type = F32, shape = [input.shape()[0]])] output: &mut Array,
    ) {
        output.store(input.load());
        output.store(input.load() + input.load());
    }

    /// Writes the output window and then overwrites its first element through a slice.
    #[kernel(crate = "ryft_kernels", requires = input.shape()[0] >= 1)]
    fn overwrite_first(
        #[input(data_type = F32, rank = 1)] input: &Array,
        #[output(data_type = F32, shape = [input.shape()[0]])] output: &mut Array,
    ) {
        output.store(input.load());
        output.slice([0..1]).store(input.slice([0..1]).load() + input.slice([0..1]).load());
    }

    /// Reads half of a write-only window after initializing the whole window.
    #[kernel(crate = "ryft_kernels", requires = input.shape()[0] == 256)]
    fn read_written_slice(
        #[input(data_type = F32, rank = 1)] input: &Array,
        #[output(data_type = F32, shape = [256])] intermediate: &mut Array,
        #[output(data_type = F32, shape = [128])] output: &mut Array,
    ) {
        intermediate.store(input.load());
        output.store(intermediate.slice([64..192]).load());
    }

    /// Returns the negative elements of each block and replaces them with zeros in place.
    #[kernel(crate = "ryft_kernels", grid(i = values.shape()[0].div_ceil(128)))]
    fn extract_negatives(
        #[inout(data_type = F32, rank = 1, block = [128], index = [i])] values: &mut Array,
        #[output(data_type = F32, shape = [values.shape()[0]], block = [128], index = [i])] negatives: &mut Array,
    ) {
        let value = values.load();
        negatives.store(values.swap_where(zeros::<f32>([128]), value < 0.0f32, 0.0));
    }

    /// Rounds each exponential to `F32` before accumulation in `F64`.
    #[kernel(crate = "ryft_kernels")]
    fn non_positive_exp_sum(
        #[input(data_type = F32, rank = 1)] input: &Array,
        #[output(data_type = F32, shape = [])] output: &mut Array,
    ) {
        let value = input.load();
        let exponentials = select(value <= 0.0f32, value.exp(), zeros::<f32>([input.shape()[0]]));
        output.store((exponentials as f64).reduce_sum([0]) as f32);
    }

    /// Reads a whole private `F32` window after an ordinary write.
    #[kernel(crate = "ryft_kernels")]
    fn scratch_copy(
        #[input(data_type = F32, rank = 1)] input: &Array,
        #[output(data_type = F32, shape = [input.shape()[0]])] output: &mut Array,
    ) {
        let staging = scratch::<f32>([input.shape()[0]]);
        staging.store(input.load());
        output.store(staging.load());
    }

    /// Reads the same window after waiting for a copy from an input.
    #[kernel(crate = "ryft_kernels")]
    fn async_copy(
        #[input(data_type = F32, rank = 1)] input: &Array,
        #[output(data_type = F32, shape = [input.shape()[0]])] output: &mut Array,
    ) {
        let staging = scratch_aligned::<f32>([input.shape()[0]], 16);
        let token = input.copy_to(staging);
        token.wait();
        output.store(staging.load());
    }

    /// Reads `values` before a loop that stores twice that value into `values` in every iteration.
    #[kernel(crate = "ryft_kernels")]
    fn double_before_loop(#[inout(data_type = F32, rank = 1)] values: &mut Array) {
        let value = values.load();
        for step in 0..values.shape()[0] {
            values.store(value + value);
        }
    }

    /// Updates the first element of `values` in place through a slice of its window.
    #[kernel(crate = "ryft_kernels", requires = values.shape()[0] >= 1)]
    fn update_first(#[inout(data_type = F32, rank = 1)] values: &mut Array) {
        values.slice([0..1]).store(values.slice([0..1]).load());
    }

    /// Copies `values` into `output` before updating it in place.
    #[kernel(crate = "ryft_kernels")]
    fn copy_then_update(
        #[inout(data_type = F32, rank = 1)] values: &mut Array,
        #[output(data_type = F32, shape = [values.shape()[0]])] output: &mut Array,
    ) {
        let value = values.load();
        output.store(value);
        values.store(value + value);
    }

    /// Doubles `values` in place in every iteration of a loop.
    #[kernel(crate = "ryft_kernels")]
    fn double_repeatedly(#[inout(data_type = F32, rank = 1)] values: &mut Array) {
        for step in 0..values.shape()[0] {
            values.store(values.load() + values.load());
        }
    }

    /// Accumulates `input` into `total` atomically and then reads `total`.
    #[kernel(crate = "ryft_kernels")]
    fn read_atomic_total(
        #[input(data_type = F32, rank = 1)] input: &Array,
        #[inout(data_type = F32, rank = 0)] total: &mut Array,
        #[output(data_type = F32, shape = [])] output: &mut Array,
    ) {
        total.atomic_accumulate(input.load().sum([0]));
        output.store(total.load());
    }

    /// Returns the operation and reason of the admission failure of `definition`.
    pub(super) fn rejection(definition: &KernelDefinition) -> (&'static str, String) {
        let context = Context::new();
        let verified = definition.verify().unwrap();
        let result = lower(&context, &verified, &Options::default(), &KernelSchedule::default());
        match result.map_err(Error::into_cause) {
            Err(Error::Unsupported { operation, reason }) => (operation, reason),
            Err(error) => panic!("expected an admission failure, got {error:?}"),
            Ok(_) => panic!("expected an admission failure"),
        }
    }

    /// The condition writes one and the body writes two. A bound of one must leave two in the output.
    fn condition_write_definition() -> KernelDefinition {
        let call = KernelCallOperation::new(
            Grid::new(vec![]).unwrap(),
            vec![
                KernelParameter::whole_array(ArrayType::scalar(DataType::F32), KernelParameterAccess::WriteOnly)
                    .unwrap(),
            ],
        )
        .unwrap();

        let mut condition = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
        let reference = condition.add_input(call.parameters()[0].body_type());
        let one = condition.add_constant(ArrayIrValue::Array(Array::scalar(1.0f32).unwrap()));
        condition
            .add_instruction(ReferenceWriteOperation::new(), vec![], vec![reference, one], None)
            .unwrap();
        let predicate = condition.add_constant(ArrayIrValue::Array(Array::scalar(true).unwrap()));
        let condition = condition
            .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(
                vec![predicate],
                vec![Placeholder],
                vec![Placeholder],
            )
            .unwrap();

        let mut body = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
        let reference = body.add_input(call.parameters()[0].body_type());
        let two = body.add_constant(ArrayIrValue::Array(Array::scalar(2.0f32).unwrap()));
        body.add_instruction(ReferenceWriteOperation::new(), vec![], vec![reference, two], None).unwrap();
        let body = body
            .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(
                vec![reference],
                vec![Placeholder],
                vec![Placeholder],
            )
            .unwrap();

        let mut entry = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
        let reference = entry.add_input(call.parameters()[0].body_type());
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
        let body = entry
            .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(vec![], vec![Placeholder], vec![])
            .unwrap();
        KernelDefinition::new(call, body).unwrap()
    }

    /// Reason for which admission rejects an in-bounds tile load whose window it cannot prove valid.
    const IN_BOUNDS_REASON: &str =
        "in-bounds tile loads require start bounds that prove the window lies inside the source view";

    /// Builds a tile load that reads two elements with the padding value −1 at the constant element start `start` of
    /// the view that `transforms` select from the four element input, and stores them in the two element output.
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

    /// Builds two definitions that contain the in-bounds tile load of [`tile_load_definition`] at the start 3, which
    /// the host never executes. The first runs it over an empty grid, which leaves its read-write output unchanged, and
    /// the second runs it in the untaken branch of a condition whose other branch returns the padding value.
    fn unreachable_tile_load_definitions() -> Vec<KernelDefinition> {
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
                KernelParameter::whole_array(source.clone(), KernelParameterAccess::ReadOnly).unwrap(),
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
        vec![empty_grid, untaken_branch]
    }

    /// Builds the dot precision fixture, which multiplies its two 32×32 inputs with `operation`, and returns it
    /// together with the inputs `1.0009765625 · I` and `I`, where `1.0009765625 = 1 + 2⁻¹⁰` is exact in `F32` and
    /// `TensorFloat-32` and rounds to 1 in `BF16`.
    fn dot_definition(operation: DotOperation) -> (KernelDefinition, Vec<Array>) {
        let r#type = ArrayType::new_static(DataType::F32, [32, 32]);
        let call = KernelCallOperation::new(
            Grid::new(vec![]).unwrap(),
            vec![
                KernelParameter::whole_array(r#type.clone(), KernelParameterAccess::ReadOnly).unwrap(),
                KernelParameter::whole_array(r#type.clone(), KernelParameterAccess::ReadOnly).unwrap(),
                KernelParameter::whole_array(r#type.clone(), KernelParameterAccess::WriteOnly).unwrap(),
            ],
        )
        .unwrap();
        let definition = KernelDefinition::trace(call, |(references, _)| {
            let inputs = [references[0].read()?, references[1].read()?];
            let operation = ArrayIrOperation::from(ArrayOperation::Dot(operation));
            references[2].write(&inputs[0].context().bind(operation, vec![], &inputs)?.remove(0))
        })
        .unwrap();

        let diagonal = |value: f32| {
            let elements = (0..32 * 32).map(|index| if index % 33 == 0 { value } else { 0.0 }).collect::<Vec<_>>();
            Array::from_elements(r#type.clone(), &elements).unwrap()
        };
        (definition, vec![diagonal(1.0 + 1.0 / 1024.0), diagonal(1.0)])
    }

    #[test]
    fn test_lower_for_target() {
        let context = Context::new();
        let r#type = ArrayType::new_static(DataType::F32, [1003]);
        let definition = vector::definition(&r#type, &r#type).unwrap();
        let verified = definition.verify().unwrap();
        let first = lower(&context, &verified, &Options::default(), &KernelSchedule::default()).unwrap();
        let second = lower(&context, &verified, &Options::default(), &KernelSchedule::default()).unwrap();
        assert_eq!(first.grid, [4, 1, 1]);
        assert_eq!(first.parameter_types, vec![r#type; 3]);
        assert_eq!(first.module.to_string(), second.module.to_string());
    }

    #[test]
    fn test_lower_for_target_empty_and_batched_windows() {
        let context = Context::new();
        let r#type = ArrayType::new_static(DataType::F32, [0]);
        let definition = vector::definition(&r#type, &r#type).unwrap();
        let lowered =
            lower(&context, &definition.verify().unwrap(), &Options::default(), &KernelSchedule::default()).unwrap();
        assert_eq!(lowered.grid, [1, 1, 1]);

        let r#type = ArrayType::new_static(DataType::F32, [1003]);
        let definition = vector::definition(&r#type, &r#type)
            .unwrap()
            .batched(2, &[Some(0), Some(0), Some(0)], 1024)
            .unwrap();
        let lowered =
            lower(&context, &definition.verify().unwrap(), &Options::default(), &KernelSchedule::default()).unwrap();
        assert_eq!(lowered.grid, [8, 1, 1]);
        assert_eq!(lowered.parameter_types, vec![ArrayType::new_static(DataType::F32, [2, 1003]); 3]);
    }

    #[test]
    fn test_lower_for_target_large_global_window() {
        let context = Context::new();
        let r#type = ArrayType::new_static(DataType::F32, [70_000]);
        let definition = vector::definition(&r#type, &r#type).unwrap();
        let lowered =
            lower(&context, &definition.verify().unwrap(), &Options::default(), &KernelSchedule::default()).unwrap();
        assert_eq!(lowered.grid, [274, 1, 1]);
        assert_eq!(lowered.parameter_types, vec![r#type; 3]);
    }

    #[test]
    fn test_lower_reduction_and_matrix() {
        let context = Context::new();
        let definition = sum::definition(&ArrayType::new_static(DataType::F32, [257])).unwrap();
        let lowered =
            lower(&context, &definition.verify().unwrap(), &Options::default(), &KernelSchedule::default()).unwrap();
        assert_eq!(lowered.grid, [1, 1, 1]);
        let definition = matrix::definition(
            &ArrayType::new_static(DataType::F32, [33, 35]),
            &ArrayType::new_static(DataType::F32, [35, 34]),
        )
        .unwrap();
        let lowered =
            lower(&context, &definition.verify().unwrap(), &Options::default(), &KernelSchedule::default()).unwrap();
        assert_eq!(lowered.grid, [4, 1, 1]);
    }

    #[test]
    fn test_lower_private_scratch() {
        let input = Array::vector((0..67).map(|index| index as f32 - 20.0).collect::<Vec<_>>()).unwrap();
        let r#type = input.r#type();
        let synchronous = scratch_copy::definition(&r#type).unwrap();
        let asynchronous = async_copy::definition(&r#type).unwrap();
        let context = Context::new();

        // The 67 `F32` elements occupy 268 bytes. Aligning the copy destination to 16 bytes rounds this up to 272.
        for (definition, bytes) in [(&synchronous, 268), (&asynchronous, 272)] {
            assert_eq!(definition.interpret(vec![input.clone()], 1), Ok(vec![input.clone()]));
            let module = lowered_module(definition);
            assert_eq!(module.matches("tt.load").count(), 1);
            assert_eq!(module.matches("tt.store").count(), 1);
            assert!(module.contains("tensor<128xf32>"));

            let kernel = definition.verify().unwrap();
            let options = Options::default();
            let schedule = KernelSchedule::new().with_maximum_scratch_bytes(bytes);
            lower(&context, &kernel, &options, &schedule).unwrap();
            let limited = schedule.with_maximum_scratch_bytes(bytes - 1);
            assert!(matches!(lower(&context, &kernel, &options, &limited).map_err(Error::into_cause),
                Err(Error::Unsupported { operation: "scratch", reason })
                if reason == "aligned allocations exceed the scratch budget"));

            let small = options.with_construction_limits(1024, 127).unwrap();
            assert!(matches!(lower(&context, &kernel, &small, &schedule).map_err(Error::into_cause),
                Err(Error::Unsupported { operation: "array", reason })
                if reason == "physical tile exceeds the element budget"));
        }

        assert_eq!(lowered_module(&synchronous), lowered_module(&asynchronous));
    }

    #[test]
    fn test_lower_batched_async_copy() {
        let vector = ArrayType::new_static(DataType::F32, [67]);
        let copy = async_copy::definition(&vector).unwrap();
        let leading = copy.batched(2, &[Some(0), Some(0)], 10).unwrap();
        let interior = copy.batched(2, &[Some(1), Some(1)], 10).unwrap();
        let nested = leading.batched(3, &[Some(1), Some(1)], 10).unwrap();
        let shared = copy.batched(2, &[None, Some(0)], 10).unwrap();
        let empty = copy.batched(0, &[Some(0), Some(0)], 10).unwrap();
        let context = Context::new();

        for (definition, shape, batches, shared_input) in [
            (&leading, vec![2, 67], 2, false),
            (&interior, vec![67, 2], 2, false),
            (&nested, vec![2, 3, 67], 6, false),
            (&empty, vec![0, 67], 0, false),
            (&shared, vec![2, 67], 2, true),
        ] {
            let output_type = ArrayType::new_static(DataType::F32, shape);
            let input_type = if shared_input { vector.clone() } else { output_type.clone() };
            let values = (0..67 * batches).map(|index| index as f32 - 32.0).collect::<Vec<_>>();
            let input_values = if shared_input { &values[..67] } else { values.as_slice() };
            let input = Array::from_elements(input_type.clone(), input_values).unwrap();
            let expected = if shared_input { input_values.repeat(2) } else { values };
            let expected = Array::from_elements(output_type.clone(), &expected).unwrap();
            assert_eq!(definition.interpret(vec![input], 10), Ok(vec![expected]));

            let kernel = definition.verify().unwrap();
            let schedule = KernelSchedule::new().with_maximum_scratch_bytes(272);
            let lowered = lower(&context, &kernel, &Options::default(), &schedule).unwrap();
            assert_eq!(lowered.grid, [batches.max(1), 1, 1]);
            assert_eq!(lowered.parameter_types, vec![input_type, output_type]);
            let module = lowered.module.to_string();
            assert_eq!(module.matches("tt.load").count(), 1);
            assert_eq!(module.matches("tt.store").count(), 1);
            assert!(module.contains("tensor<128xf32>"));
        }
    }

    #[test]
    fn test_lower_private_scratch_snapshot() {
        let vector = ArrayType::new_static(DataType::F32, [3]);
        let operation = tiled_call(vec![
            (vector.clone(), KernelParameterAccess::ReadOnly, BoundaryPolicy::InBounds),
            (vector.clone(), KernelParameterAccess::ReadOnly, BoundaryPolicy::InBounds),
            (vector, KernelParameterAccess::WriteOnly, BoundaryPolicy::InBounds),
        ]);
        let definition: KernelDefinition = KernelDefinition::trace(operation, |(references, _)| {
            let context = references[0].context();
            let first = context.scratch::<f32>([3], 16)?;
            let second = context.scratch::<f32>([3], 4)?;
            let a = context.async_copy(&references[0], &first)?;
            let b = context.async_copy(&references[1], &second)?;
            context.wait(&b)?;
            context.wait(&a)?;

            // Overwriting the first slot after the read must leave the saved value intact.
            let snapshot = first.read()?;
            first.write(&second.read()?)?;
            references[2].write(&snapshot)
        })
        .unwrap();

        let input = Array::vector(vec![1f32, 2.0, 3.0]).unwrap();
        let other = Array::vector(vec![4f32, 5.0, 6.0]).unwrap();
        assert_eq!(definition.interpret(vec![input.clone(), other], 1), Ok(vec![input]));

        let context = Context::new();
        let kernel = definition.verify().unwrap();
        let lowered = lower(&context, &kernel, &Options::default(), &KernelSchedule::default()).unwrap();

        let mut loads = Vec::new();
        let mut stores = Vec::new();
        lowered.module.as_operation().unwrap().walk(WalkOrder::PreOrder, |operation| {
            match operation.name().as_str() {
                Ok("tt.load") => loads.push(operation.result(0).unwrap().as_ref()),
                Ok("tt.store") => stores.push(operation.operand_value(1).unwrap()),
                _ => {}
            }
            WalkResult::Advance
        });
        assert_eq!(loads.len(), 2);
        assert_eq!(stores, [loads[0]]);

        let schedule = KernelSchedule::new().with_maximum_scratch_bytes(27);
        assert!(matches!(lower(&context, &kernel, &Options::default(), &schedule).map_err(Error::into_cause),
            Err(Error::Unsupported { operation: "scratch", reason })
            if reason == "aligned allocations exceed the scratch budget"));
    }

    #[test]
    fn test_lower_private_scratch_rejections() {
        let vector = ArrayType::new_static(DataType::F32, [3]);
        let operation = tiled_call(vec![
            (vector.clone(), KernelParameterAccess::ReadOnly, BoundaryPolicy::InBounds),
            (vector, KernelParameterAccess::WriteOnly, BoundaryPolicy::InBounds),
        ]);
        let aligned = KernelDefinition::trace(operation.clone(), |(references, _)| {
            let scratch = references[0].context().scratch::<f32>([3], 32)?;
            scratch.write(&references[0].read()?)?;
            references[1].write(&scratch.read()?)
        })
        .unwrap();
        assert_eq!(rejection(&aligned), ("scratch", "alignment exceeds 16 bytes".to_owned()));

        let integer = KernelDefinition::trace(operation.clone(), |(references, _)| {
            let context = references[0].context();
            let scratch = context.scratch::<i32>([3], 4)?;
            scratch.write(&context.lift(ArrayIrValue::Array(Array::vector(vec![1i32; 3])?))?)?;
            references[1].write(&references[0].read()?)
        })
        .unwrap();
        assert_eq!(rejection(&integer), ("scratch", "requires unsharded dense row-major F32 device arrays".to_owned()));

        let slice = KernelDefinition::trace(operation, |(references, _)| {
            let scratch = references[0].context().scratch::<f32>([4], 4)?;
            let tail = scratch.slice_ranges(&[Some(1..4)])?;
            tail.write(&references[0].read()?)?;
            references[1].write(&tail.read()?)
        })
        .unwrap();
        assert_eq!(
            rejection(&slice),
            ("scratch", "requires private, initialized whole windows in the entry region".to_owned()),
        );
    }

    #[test]
    fn test_lower_non_positive_exp_sum() {
        let context = Context::new();
        let r#type = ArrayType::new_static(DataType::F32, [5]);
        let definition = non_positive_exp_sum::definition(&r#type).unwrap();
        let lowered =
            lower(&context, &definition.verify().unwrap(), &Options::default(), &KernelSchedule::default()).unwrap();
        assert_eq!(lowered.parameter_types, vec![r#type, ArrayType::scalar(DataType::F32)]);

        let mut operations = Vec::new();
        lowered.module.as_operation().unwrap().walk(WalkOrder::PreOrder, |operation| {
            let name = operation.name();
            let name = name.as_str().unwrap();
            if matches!(name, "math.exp" | "arith.extf" | "arith.select" | "tt.reduce" | "arith.addf" | "arith.truncf")
            {
                let output = operation.result(0).unwrap().r#type().unwrap().to_string();
                if name != "arith.select" || output.ends_with("xf32>") || output.ends_with("xf64>") {
                    operations.push(format!("{name} -> {output}"));
                }
            }
            WalkResult::Advance
        });

        // The second select zeros physical padding even though each padded input compares equal to zero.
        assert_eq!(
            operations,
            [
                "math.exp -> tensor<8xf32>",
                "arith.select -> tensor<8xf32>",
                "arith.extf -> tensor<8xf64>",
                "arith.select -> tensor<8xf64>",
                "tt.reduce -> f64",
                "arith.addf -> f64",
                "arith.addf -> f64",
                "arith.truncf -> f32",
            ],
        );

        for values in [
            vec![0.0f32, -17.0, -17.0],
            vec![-0.0, 0.0, f32::NEG_INFINITY, f32::INFINITY, f32::NAN],
            vec![-1.0, -10.0, -100.0, 1e10],
        ] {
            let expected = values.iter().copied().filter(|x| *x <= 0.0).map(|x| f64::from(x.exp())).sum::<f64>() as f32;
            if values.len() == 3 {
                // Both contributions are too small to change 1.0 individually when accumulated in `F32`.
                assert_eq!(values.iter().map(|x| x.exp()).sum::<f32>(), 1.0);
                assert_eq!(expected, 1.0 + f32::EPSILON);
            }
            let input = Array::vector(values).unwrap();
            assert_eq!(non_positive_exp_sum(&input), Ok(Array::scalar(expected).unwrap()));
        }
    }

    #[test]
    fn test_lower_extract_negatives() {
        let mut values = vec![-2.0f32; 128];
        values.extend([3.0; 128]);
        values.extend((0..128).map(|index| index as f32 - 64.0));
        let retained = Array::vector(values.iter().map(|x| x.max(0.0)).collect::<Vec<_>>()).unwrap();
        let negatives = Array::vector(values.iter().map(|x| x.min(0.0)).collect::<Vec<_>>()).unwrap();
        let input = Array::vector(values).unwrap();
        assert_eq!(extract_negatives(&input), Ok((retained, negatives)));

        let definition = extract_negatives::definition(&input.r#type()).unwrap();
        let verified = definition.verify().unwrap();
        let ordering = validate_memory_ordering(&verified).unwrap();
        assert_eq!(ordering.promotions, [Promotion { parameter: 0, axis: 0 }]);
        assert_eq!(ordering.barriers_before.len(), 1);

        let context = Context::new();
        let lowered = lower(&context, &verified, &Options::default(), &KernelSchedule::default());
        if DialectHandle::triton_ttg().is_err() {
            assert!(matches!(lowered.map_err(Error::into_cause),
                Err(Error::Unsupported { operation: "masked_swap", reason })
                if reason == "the linked native archive lacks TritonGPU barriers"));
            return;
        }
        let lowered = lowered.unwrap();
        assert_eq!(lowered.grid, [3, 1, 1]);

        let mut operations = Vec::new();
        lowered.module.as_operation().unwrap().walk(WalkOrder::PreOrder, |operation| {
            let name = operation.name();
            let name = name.as_str().unwrap();
            if matches!(name, "tt.load" | "ttg.barrier" | "tt.store")
                || (name == "arith.select"
                    && operation.result(0).unwrap().r#type().unwrap().to_string() == "tensor<128xf32>")
            {
                operations.push(name.to_owned());
            }
            WalkResult::Advance
        });
        assert_eq!(operations, ["tt.load", "ttg.barrier", "arith.select", "arith.select", "tt.store", "tt.store"]);
    }

    #[test]
    fn test_lower_extract_negatives_rejections() {
        let definition = extract_negatives::definition(&ArrayType::new_static(DataType::F32, [384])).unwrap();
        let parallel = definition.operation();
        let grid = Grid::new(vec![GridAxis::sequential(3usize)]).unwrap();
        let sequential = KernelCallOperation::new(grid, parallel.parameters().to_vec()).unwrap();
        let mutable = definition.with_parameter_access(1, KernelParameterAccess::ReadWrite).unwrap();

        for (call, computed, checked) in [
            (&sequential, false, false),
            (parallel, true, false),
            (parallel, false, true),
            (mutable.operation(), false, false),
        ] {
            let rejected = KernelDefinition::trace(call.clone(), |(references, _)| {
                let context = references[0].context();

                // An unrelated checked conversion can stop a thread before it reaches the barrier.
                if checked {
                    let scalar = context.lift(ArrayIrValue::Array(Array::scalar(1i32)?))?;
                    context.bind(
                        ArrayIrOperation::DimensionFromScalar(DimensionFromScalarOperation::new(DimensionType::new(
                            "extent",
                            DimensionBounds::new(0, Some(4))?,
                        ))),
                        vec![],
                        &[scalar],
                    )?;
                }

                let value = references[0].read()?;
                let mask = context.window_mask(&references[0])?;
                let previous = context.masked_swap(&references[0], &value, &mask, 0.0f32)?;
                let output = if computed { previous.add(&previous)? } else { previous };
                references[1].write(&output)
            })
            .unwrap();

            assert_eq!(rejected.body().effects().classes().contains(EffectClass::OrderedAssertion), checked);
            assert_eq!(
                rejection(&rejected),
                (
                    "reference_write",
                    "values read from a read-write parameter may reach memory only elementwise through its own write"
                        .to_owned(),
                ),
            );
        }
    }

    #[cfg(any(feature = "cuda", feature = "rocm"))]
    #[test]
    fn test_lower_private_scratch_and_arithmetic_native() {
        if var("RYFT_RUN_TRITON_COMPILER_TESTS").ok().as_deref() != Some("1") {
            return;
        }

        let compiler = Compiler::new();
        let vector = ArrayType::new_static(DataType::F32, [67]);
        let state = ArrayType::new_static(DataType::F32, [4]);
        let options = Options::default();
        let schedule = KernelSchedule::default();

        for definition in [
            scratch_copy::definition(&vector).unwrap(),
            async_copy::definition(&vector).unwrap(),
            async_copy::definition(&vector).unwrap().batched(2, &[Some(1), Some(1)], 10).unwrap(),
            non_positive_exp_sum::definition(&ArrayType::new_static(DataType::F32, [5])).unwrap(),
            extract_negatives::definition(&ArrayType::new_static(DataType::F32, [256])).unwrap(),
            ordered_additions::definition(&state, &state).unwrap(),
        ] {
            // The native bridge rejects unresolved device functions, including any external math dependencies.
            let kernel = definition.verify().unwrap();
            for target in native_targets() {
                let compiled = compiler.compile(&kernel, &target, &options, &schedule).unwrap();
                assert_eq!(compiled.parameter_types().len(), 2);
                match compiled.artifact() {
                    #[cfg(feature = "cuda")]
                    Artifact::Cuda(artifact) => {
                        let ptx = from_utf8(artifact.bytes()).unwrap();
                        assert!(!ptx.contains(".extern .func"));
                        if !validate_memory_ordering(&kernel).unwrap().barriers_before.is_empty() {
                            assert!(ptx.contains("bar.sync") || ptx.contains("barrier.sync"));
                        }
                    }
                    #[cfg(feature = "rocm")]
                    Artifact::Rocm(artifact) => assert_eq!(artifact.parameter_count(), 2),
                }
            }
        }
    }

    #[test]
    fn test_lower_dot_precision() {
        // The host default preserves the diagonal value, and Triton emits one IEEE `F32` dot without converting its
        // operands, which accumulates into an `F32` tile.
        let (definition, inputs) = dot_definition(DotOperation::matmul());
        assert_eq!(definition.interpret(inputs.clone(), 1), Ok(vec![inputs[0].clone()]));
        let context = Context::new();
        let verified = definition.verify().unwrap();
        let lowered = lower(&context, &verified, &Options::default(), &KernelSchedule::default()).unwrap();

        let dots = operations(&lowered.module, "tt.dot");
        assert_eq!(dots.len(), 1);
        let dot = unsafe { dots[0].cast::<DotOperationRef>() }.unwrap();
        assert_eq!(dot.input_precision().unwrap().value().unwrap(), InputPrecision::Ieee);
        assert_eq!(dot.max_num_imprecise_acc().unwrap().signless_value(), 0);
        let tile = lowering(&context).r#type(DataType::F32, &[32, 32]).unwrap();
        for value in [dot.a().unwrap(), dot.b().unwrap(), dot.c().unwrap(), dot.d().unwrap().as_ref()] {
            assert_eq!(value.r#type().unwrap(), tile);
        }
        assert!(operations(&lowered.module, "arith.truncf").is_empty());
        assert!(operations(&lowered.module, "tt.fp_to_fp").is_empty());

        // Every request of full `F32` precision computes that same dot.
        let module = lowered.module.to_string();
        for precision in [
            DotPrecision::from(DotInputPrecision::Highest),
            DotPrecision::from((DotInputPrecision::Default, DotInputPrecision::Highest)),
            DotPrecision::from(DotAlgorithmPreset::F32_F32_F32),
            DotPrecision::from(DotAlgorithm::new(DataType::F32, DataType::F32, DataType::F32)),
        ] {
            let (definition, _) = dot_definition(DotOperation::matmul().with_precision(precision));
            assert_eq!(lowered_module(&definition), module);
        }

        // Rounding the inputs to `BF16` rounds the diagonal value to 1 on the host, which the IEEE dot would not.
        let (definition, inputs) =
            dot_definition(DotOperation::matmul().with_precision(DotAlgorithmPreset::BF16_BF16_F32));
        assert_eq!(definition.interpret(inputs.clone(), 1), Ok(vec![inputs[1].clone()]));
        assert_eq!(
            rejection(&definition),
            (
                "dot",
                "precision `bf16_bf16_f32` requires conversions or accumulation other than an IEEE F32 dot".to_owned(),
            ),
        );
    }

    #[test]
    fn test_lower_loop_pipeline_stages() {
        // The first loop carries a promoted window and returns its final counter. The second uses a literal limit
        // greater than its semantic bound.
        #[kernel(crate = "ryft_kernels")]
        fn count(
            #[input(data_type = U32, rank = 0)] length: &Array,
            #[inout(data_type = U32, rank = 0)] total: &mut Array,
        ) {
            let limit = length.load();
            let mut i = 0u32;
            #[bound(7)]
            #[pipeline(stages = 3)]
            while i < limit {
                total.store(total.load() + i);
                i += 1u32;
            }

            let mut j = 0u32;
            #[bound(4)]
            #[pipeline(stages = 1)]
            while j < 9u32 {
                total.store(total.load() + i);
                j += 1u32;
            }

            let mut k = 0u32;
            #[bound(3)]
            while k < limit {
                total.store(total.load() + j);
                k += 1u32;
            }
        }

        let scalar = ArrayType::scalar(DataType::U32);
        let definition = count::definition(&scalar, &scalar).unwrap();
        let kernel = definition.verify().unwrap();
        let context = Context::new();
        let schedule = KernelSchedule::new().with_pipeline_stages(NonZeroUsize::new(3).unwrap());
        let lowered = lower(&context, &kernel, &Options::default(), &schedule).unwrap();

        // The first and last loops use the same depth. Only the explicit request sets the attribute.
        let loops = operations(&lowered.module, "scf.for");
        assert_eq!(loops.len(), 3);
        assert_eq!(loops[0].integer_attribute("tt.num_stages").unwrap().signless_value(), 3);
        assert_eq!(loops[1].integer_attribute("tt.num_stages").unwrap().signless_value(), 1);
        assert!(!loops[2].has_attribute("tt.num_stages"));

        // The runtime upper bound widens the unsigned limit before clipping it. The literal bound clips exactly.
        let upper = loops[0].operand_value(1).unwrap().cast::<OperationResultRef>().unwrap().operation().unwrap();
        assert_eq!(upper.name().as_str().unwrap(), "arith.minsi");
        let value = upper.operand_value(1).unwrap().cast::<OperationResultRef>().unwrap().operation().unwrap();
        assert_eq!(value.name().as_str().unwrap(), "arith.extui");
        let upper = loops[1].operand_value(1).unwrap().cast::<OperationResultRef>().unwrap().operation().unwrap();
        assert_eq!(upper.integer_attribute("value").unwrap().signless_value(), 4);

        // Each following loop consumes the clipped upper bound converted back to the U32 counter type.
        for (source, consumer, position) in [(loops[0], loops[1], 3), (loops[1], loops[2], 4)] {
            let input = consumer.operand_value(position).unwrap().cast::<OperationResultRef>().unwrap();
            let counter = input.operation().unwrap();
            assert_eq!(counter.name().as_str().unwrap(), "arith.trunci");
            assert_eq!(counter.operand_value(0).unwrap(), source.operand_value(1).unwrap());
        }

        assert_eq!(loops[1].operand_value(4).unwrap(), loops[0].result(1).unwrap().as_ref());
        assert_eq!(operations(&lowered.module, "tt.store").len(), 1);
    }

    #[test]
    fn test_lower_loop_pipeline_signed_limit() {
        // The inner limit ranges from -2 to 2. Its final counter must be zero on the first three iterations and
        // must stop at the bound on the last one.
        #[kernel(crate = "ryft_kernels")]
        fn count(#[output(data_type = U32, shape = [])] output: &mut Array) {
            let mut total = 0i64;
            let mut i = 2i64;
            #[bound(5)]
            #[pipeline(stages = 2)]
            while i < 12i64 {
                let limit = i + (-4i64);
                let mut j = 0i64;
                #[bound(1)]
                #[pipeline(stages = 3)]
                while j < limit {
                    j += 1i64;
                }

                total += j;
                i += 1i64;
            }

            output.store(total as u32);
        }

        let definition = count::definition().unwrap();
        let context = Context::new();
        let kernel = definition.verify().unwrap();
        let lowered = lower(&context, &kernel, &Options::default(), &KernelSchedule::default()).unwrap();
        let loops = operations(&lowered.module, "scf.for");
        assert_eq!(loops.len(), 2);

        let upper = loops[1].operand_value(1).unwrap().cast::<OperationResultRef>().unwrap().operation().unwrap();
        assert_eq!(upper.name().as_str().unwrap(), "arith.minsi");
        let limit = upper.operand_value(1).unwrap().cast::<OperationResultRef>().unwrap().operation().unwrap();
        assert_eq!(limit.name().as_str().unwrap(), "arith.maxsi");
        assert_eq!(limit.operand_value(1).unwrap(), loops[1].operand_value(0).unwrap());

        // The outer loop adds the inner loop's final counter even when the inner loop executes zero times.
        let body = loops[0].region(0).unwrap().blocks().unwrap().next().unwrap().unwrap();
        let total = body.terminator().unwrap().unwrap().operand_value(0).unwrap();
        let add = total.cast::<OperationResultRef>().unwrap().operation().unwrap();
        assert_eq!(add.name().as_str().unwrap(), "arith.addi");
        assert_eq!(add.operand_value(1).unwrap(), loops[1].operand_value(1).unwrap());
    }

    #[test]
    fn test_lower_condition_write_bound() {
        let context = Context::new();
        let definition = condition_write_definition();
        let lowered =
            lower(&context, &definition.verify().unwrap(), &Options::default(), &KernelSchedule::default()).unwrap();
        assert_eq!(lowered.parameter_types, vec![ArrayType::scalar(DataType::F32)]);
        let function = lowered.module.body().unwrap().operations().unwrap().next().unwrap().unwrap();
        let body = function.region(0).unwrap().blocks().unwrap().next().unwrap().unwrap();
        let loop_operation = body
            .operations()
            .unwrap()
            .map(Result::unwrap)
            .find(|operation| operation.name().as_str() == Ok("scf.while"))
            .unwrap();
        let condition = loop_operation.region(0).unwrap().blocks().unwrap().next().unwrap().unwrap();
        let names = condition
            .operations()
            .unwrap()
            .map(|operation| operation.unwrap().name().as_str().unwrap().to_owned())
            .collect::<Vec<_>>();
        assert_eq!(names, vec!["arith.constant", "arith.cmpi", "scf.if", "scf.condition"]);
    }

    #[test]
    fn test_lower_for_target_batched_while_predicate() {
        let state = ArrayType::new_static(DataType::F32, [2]);
        let mut condition = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
        condition.add_input(state.clone().into());
        let predicate = condition.add_constant(ArrayIrValue::Array(Array::vector(vec![true; 2]).unwrap()));
        let condition = condition
            .build::<ArrayIrValue<Array>, ArrayIrValue<Array>>(vec![predicate], Placeholder, Placeholder)
            .unwrap();

        let mut body = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
        let value = body.add_input(state.clone().into());
        let body = body
            .build::<ArrayIrValue<Array>, ArrayIrValue<Array>>(vec![value], Placeholder, Placeholder)
            .unwrap();

        let parameter = KernelParameter::whole_array(state, KernelParameterAccess::WriteOnly).unwrap();
        let call = KernelCallOperation::new(Grid::empty(), vec![parameter]).unwrap();
        let mut entry = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
        let output = entry.add_input(call.parameters()[0].body_type());
        let value = entry.add_constant(ArrayIrValue::Array(Array::vector(vec![0f32; 2]).unwrap()));
        let regions =
            vec![entry.import_region(condition.entry_region_ref()), entry.import_region(body.entry_region_ref())];
        let operation = ArrayIrOperation::While(WhileOperation::new().with_iteration_bound(2).unwrap());
        let result = entry.add_instruction(operation, regions, vec![value], None).unwrap()[0];
        entry.add_instruction(ReferenceWriteOperation::new(), vec![], vec![output, result], None).unwrap();
        let definition = KernelDefinition::new(call, entry.build(vec![], vec![Placeholder], vec![]).unwrap()).unwrap();

        assert_eq!(
            rejection(&definition),
            ("while", "batched loop predicates require per-item state masking".to_owned())
        );
    }

    #[test]
    fn test_lower_for_target_empty_grid_swap_results() {
        let call = KernelCallOperation::from_windows(
            Grid::new(vec![GridAxis::parallel(0usize)]).unwrap(),
            vec![(ArrayType::scalar(DataType::F32), KernelParameterAccess::ReadWrite, ParameterWindow::WholeArray)],
            vec![],
        )
        .unwrap();
        let mut entry = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
        let inputs = call.body_input_types().into_iter().map(|r#type| entry.add_input(r#type)).collect::<Vec<_>>();
        let predicate = entry.add_constant(ArrayIrValue::Array(Array::scalar(false).unwrap()));

        // Both branches must yield the previous value even though the grid has no active programs.
        let mut branches = Vec::new();
        for masked in [false, true] {
            let mut branch = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
            let reference = branch.add_input(call.parameters()[0].body_type());
            let value = branch.add_constant(ArrayIrValue::Array(Array::scalar(1f32).unwrap()));
            let previous = if masked {
                let mask = branch.add_constant(ArrayIrValue::Array(Array::scalar(true).unwrap()));
                let other = branch.add_constant(ArrayIrValue::Array(Array::scalar(0f32).unwrap()));
                branch.add_instruction(MaskedSwapOperation::new(), vec![], vec![reference, value, mask, other], None)
            } else {
                branch.add_instruction(ReferenceSwapOperation::new(), vec![], vec![reference, value], None)
            }
            .unwrap()[0];
            let branch = branch
                .build::<ArrayIrValue<Array>, ArrayIrValue<Array>>(vec![previous], Placeholder, Placeholder)
                .unwrap();
            branches.push(entry.import_region(branch.entry_region_ref()));
        }

        let operation = ArrayIrOperation::Condition(ConditionOperation::new());
        let previous = entry.add_instruction(operation, branches, vec![predicate, inputs[0]], None).unwrap()[0];
        entry
            .add_instruction(ReferenceWriteOperation::new(), vec![], vec![inputs[0], previous], None)
            .unwrap();
        let definition =
            KernelDefinition::new(call, entry.build(vec![], vec![Placeholder; 2], vec![]).unwrap()).unwrap();
        let context = Context::new();
        let kernel = definition.verify().unwrap();
        let lowered = lower(&context, &kernel, &Options::default(), &KernelSchedule::default()).unwrap();
        assert_eq!(operations(&lowered.module, "scf.yield").len(), 2);
        assert!(operations(&lowered.module, "tt.load").is_empty());

        // Only the final write remains. Its scalar mask includes the false grid activity flag.
        let stores = operations(&lowered.module, "tt.store");
        assert_eq!(stores.len(), 1);
        let store = unsafe { stores[0].cast::<StoreOperationRef>() }.unwrap();
        let mask = store.mask().unwrap().unwrap().cast::<OperationResultRef>().unwrap().operation().unwrap();
        assert_eq!(mask.name().as_str().unwrap(), "arith.andi");
        let active = mask.operand_value(1).unwrap().cast::<OperationResultRef>().unwrap();
        assert_eq!(active.operation().unwrap().integer_attribute("value").unwrap().signless_value(), 0);
    }

    #[test]
    fn test_lower_sequential_grid() {
        // The sequential axis becomes a loop inside each program of the parallel axis, and the launch grid covers only
        // the two rows. The second window of every row has one padding element.
        let definition = double_rows::definition(&ArrayType::new_static(DataType::F32, [2, 3])).unwrap();
        assert_eq!(
            definition.interpret(vec![Array::matrix(2, 3, vec![1f32, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap()], 1),
            Ok(vec![Array::matrix(2, 3, vec![2f32, 4.0, 6.0, 8.0, 10.0, 12.0]).unwrap()]),
        );

        assert_eq!(
            lowered_module(&definition),
            indoc! {"
            module {
              tt.func public @ryft_kernel(%arg0: !tt.ptr<f32>, %arg1: !tt.ptr<f32>) {
                %0 = tt.get_program_id x : i32
                %1 = arith.extsi %0 : i32 to i64
                %c2_i64 = arith.constant 2 : i64
                %2 = arith.remsi %1, %c2_i64 : i64
                %3 = arith.divsi %1, %c2_i64 : i64
                %true = arith.constant true
                %c0_i64 = arith.constant 0 : i64
                %c2_i64_0 = arith.constant 2 : i64
                %c1_i64 = arith.constant 1 : i64
                scf.for %arg2 = %c0_i64 to %c2_i64_0 step %c1_i64  : i64 {
                  %c1_i64_1 = arith.constant 1 : i64
                  %c2_i64_2 = arith.constant 2 : i64
                  %4 = arith.muli %2, %c1_i64_1 : i64
                  %5 = arith.muli %arg2, %c2_i64_2 : i64
                  %c1_i64_3 = arith.constant 1 : i64
                  %6 = arith.addi %4, %c1_i64_3 : i64
                  %c2_i64_4 = arith.constant 2 : i64
                  %7 = arith.addi %5, %c2_i64_4 : i64
                  %c1_i64_5 = arith.constant 1 : i64
                  %c2_i64_6 = arith.constant 2 : i64
                  %8 = arith.muli %2, %c1_i64_5 : i64
                  %9 = arith.muli %arg2, %c2_i64_6 : i64
                  %c1_i64_7 = arith.constant 1 : i64
                  %10 = arith.addi %8, %c1_i64_7 : i64
                  %c2_i64_8 = arith.constant 2 : i64
                  %11 = arith.addi %9, %c2_i64_8 : i64
                  %true_9 = arith.constant true
                  %12 = tt.splat %true_9 : i1 -> tensor<1x2xi1>
                  %c0_i32 = arith.constant 0 : i32
                  %13 = arith.bitcast %c0_i32 : i32 to f32
                  %14 = tt.splat %13 : f32 -> tensor<1x2xf32>
                  %true_10 = arith.constant true
                  %15 = tt.splat %true_10 : i1 -> tensor<1x2xi1>
                  %16 = tt.make_range {end = 1 : i32, start = 0 : i32} : tensor<1xi32>
                  %17 = tt.reshape %16 : tensor<1xi32> -> tensor<1x1xi32>
                  %18 = arith.extsi %17 : tensor<1x1xi32> to tensor<1x1xi64>
                  %19 = tt.broadcast %18 : tensor<1x1xi64> -> tensor<1x2xi64>
                  %c1_i64_11 = arith.constant 1 : i64
                  %20 = tt.splat %c1_i64_11 : i64 -> tensor<1x2xi64>
                  %21 = arith.cmpi slt, %19, %20 : tensor<1x2xi64>
                  %22 = arith.andi %15, %21 : tensor<1x2xi1>
                  %23 = tt.make_range {end = 2 : i32, start = 0 : i32} : tensor<2xi32>
                  %24 = tt.reshape %23 : tensor<2xi32> -> tensor<1x2xi32>
                  %25 = arith.extsi %24 : tensor<1x2xi32> to tensor<1x2xi64>
                  %26 = tt.broadcast %25 : tensor<1x2xi64> -> tensor<1x2xi64>
                  %c2_i64_12 = arith.constant 2 : i64
                  %27 = tt.splat %c2_i64_12 : i64 -> tensor<1x2xi64>
                  %28 = arith.cmpi slt, %26, %27 : tensor<1x2xi64>
                  %29 = arith.andi %22, %28 : tensor<1x2xi1>
                  %30 = tt.splat %true : i1 -> tensor<1x2xi1>
                  %31 = arith.andi %29, %30 : tensor<1x2xi1>
                  %c0_i64_13 = arith.constant 0 : i64
                  %32 = tt.splat %c0_i64_13 : i64 -> tensor<1x2xi64>
                  %33 = tt.splat %4 : i64 -> tensor<1x2xi64>
                  %34 = arith.addi %33, %19 : tensor<1x2xi64>
                  %35 = tt.splat %6 : i64 -> tensor<1x2xi64>
                  %36 = arith.cmpi slt, %34, %35 : tensor<1x2xi64>
                  %37 = arith.andi %31, %36 : tensor<1x2xi1>
                  %c2_i64_14 = arith.constant 2 : i64
                  %38 = tt.splat %c2_i64_14 : i64 -> tensor<1x2xi64>
                  %39 = arith.cmpi sge, %34, %32 : tensor<1x2xi64>
                  %40 = arith.cmpi slt, %34, %38 : tensor<1x2xi64>
                  %41 = arith.andi %39, %40 : tensor<1x2xi1>
                  %42 = arith.andi %37, %41 : tensor<1x2xi1>
                  %43 = tt.splat %5 : i64 -> tensor<1x2xi64>
                  %44 = arith.addi %43, %26 : tensor<1x2xi64>
                  %45 = tt.splat %7 : i64 -> tensor<1x2xi64>
                  %46 = arith.cmpi slt, %44, %45 : tensor<1x2xi64>
                  %47 = arith.andi %42, %46 : tensor<1x2xi1>
                  %c3_i64 = arith.constant 3 : i64
                  %48 = tt.splat %c3_i64 : i64 -> tensor<1x2xi64>
                  %49 = arith.cmpi sge, %44, %32 : tensor<1x2xi64>
                  %50 = arith.cmpi slt, %44, %48 : tensor<1x2xi64>
                  %51 = arith.andi %49, %50 : tensor<1x2xi1>
                  %52 = arith.andi %47, %51 : tensor<1x2xi1>
                  %c0_i64_15 = arith.constant 0 : i64
                  %53 = tt.splat %c0_i64_15 : i64 -> tensor<1x2xi64>
                  %54 = arith.select %51, %44, %53 : tensor<1x2xi1>, tensor<1x2xi64>
                  %c1_i64_16 = arith.constant 1 : i64
                  %55 = tt.splat %c1_i64_16 : i64 -> tensor<1x2xi64>
                  %56 = arith.muli %54, %55 : tensor<1x2xi64>
                  %57 = arith.addi %53, %56 : tensor<1x2xi64>
                  %58 = arith.select %41, %34, %53 : tensor<1x2xi1>, tensor<1x2xi64>
                  %c3_i64_17 = arith.constant 3 : i64
                  %59 = tt.splat %c3_i64_17 : i64 -> tensor<1x2xi64>
                  %60 = arith.muli %58, %59 : tensor<1x2xi64>
                  %61 = arith.addi %57, %60 : tensor<1x2xi64>
                  %62 = arith.select %52, %61, %53 : tensor<1x2xi1>, tensor<1x2xi64>
                  %63 = tt.splat %arg0 : !tt.ptr<f32> -> tensor<1x2x!tt.ptr<f32>>
                  %64 = tt.addptr %63, %62 : tensor<1x2x!tt.ptr<f32>>, tensor<1x2xi64>
                  %65 = arith.andi %52, %12 : tensor<1x2xi1>
                  %66 = tt.load %64, %65, %14 : tensor<1x2x!tt.ptr<f32>>
                  %67 = arith.addf %66, %66 : tensor<1x2xf32>
                  %true_18 = arith.constant true
                  %68 = tt.splat %true_18 : i1 -> tensor<1x2xi1>
                  %69 = tt.make_range {end = 1 : i32, start = 0 : i32} : tensor<1xi32>
                  %70 = tt.reshape %69 : tensor<1xi32> -> tensor<1x1xi32>
                  %71 = arith.extsi %70 : tensor<1x1xi32> to tensor<1x1xi64>
                  %72 = tt.broadcast %71 : tensor<1x1xi64> -> tensor<1x2xi64>
                  %c1_i64_19 = arith.constant 1 : i64
                  %73 = tt.splat %c1_i64_19 : i64 -> tensor<1x2xi64>
                  %74 = arith.cmpi slt, %72, %73 : tensor<1x2xi64>
                  %75 = arith.andi %68, %74 : tensor<1x2xi1>
                  %76 = tt.make_range {end = 2 : i32, start = 0 : i32} : tensor<2xi32>
                  %77 = tt.reshape %76 : tensor<2xi32> -> tensor<1x2xi32>
                  %78 = arith.extsi %77 : tensor<1x2xi32> to tensor<1x2xi64>
                  %79 = tt.broadcast %78 : tensor<1x2xi64> -> tensor<1x2xi64>
                  %c2_i64_20 = arith.constant 2 : i64
                  %80 = tt.splat %c2_i64_20 : i64 -> tensor<1x2xi64>
                  %81 = arith.cmpi slt, %79, %80 : tensor<1x2xi64>
                  %82 = arith.andi %75, %81 : tensor<1x2xi1>
                  %83 = tt.splat %true : i1 -> tensor<1x2xi1>
                  %84 = arith.andi %82, %83 : tensor<1x2xi1>
                  %c0_i64_21 = arith.constant 0 : i64
                  %85 = tt.splat %c0_i64_21 : i64 -> tensor<1x2xi64>
                  %86 = tt.splat %8 : i64 -> tensor<1x2xi64>
                  %87 = arith.addi %86, %72 : tensor<1x2xi64>
                  %88 = tt.splat %10 : i64 -> tensor<1x2xi64>
                  %89 = arith.cmpi slt, %87, %88 : tensor<1x2xi64>
                  %90 = arith.andi %84, %89 : tensor<1x2xi1>
                  %c2_i64_22 = arith.constant 2 : i64
                  %91 = tt.splat %c2_i64_22 : i64 -> tensor<1x2xi64>
                  %92 = arith.cmpi sge, %87, %85 : tensor<1x2xi64>
                  %93 = arith.cmpi slt, %87, %91 : tensor<1x2xi64>
                  %94 = arith.andi %92, %93 : tensor<1x2xi1>
                  %95 = arith.andi %90, %94 : tensor<1x2xi1>
                  %96 = tt.splat %9 : i64 -> tensor<1x2xi64>
                  %97 = arith.addi %96, %79 : tensor<1x2xi64>
                  %98 = tt.splat %11 : i64 -> tensor<1x2xi64>
                  %99 = arith.cmpi slt, %97, %98 : tensor<1x2xi64>
                  %100 = arith.andi %95, %99 : tensor<1x2xi1>
                  %c3_i64_23 = arith.constant 3 : i64
                  %101 = tt.splat %c3_i64_23 : i64 -> tensor<1x2xi64>
                  %102 = arith.cmpi sge, %97, %85 : tensor<1x2xi64>
                  %103 = arith.cmpi slt, %97, %101 : tensor<1x2xi64>
                  %104 = arith.andi %102, %103 : tensor<1x2xi1>
                  %105 = arith.andi %100, %104 : tensor<1x2xi1>
                  %c0_i64_24 = arith.constant 0 : i64
                  %106 = tt.splat %c0_i64_24 : i64 -> tensor<1x2xi64>
                  %107 = arith.select %104, %97, %106 : tensor<1x2xi1>, tensor<1x2xi64>
                  %c1_i64_25 = arith.constant 1 : i64
                  %108 = tt.splat %c1_i64_25 : i64 -> tensor<1x2xi64>
                  %109 = arith.muli %107, %108 : tensor<1x2xi64>
                  %110 = arith.addi %106, %109 : tensor<1x2xi64>
                  %111 = arith.select %94, %87, %106 : tensor<1x2xi1>, tensor<1x2xi64>
                  %c3_i64_26 = arith.constant 3 : i64
                  %112 = tt.splat %c3_i64_26 : i64 -> tensor<1x2xi64>
                  %113 = arith.muli %111, %112 : tensor<1x2xi64>
                  %114 = arith.addi %110, %113 : tensor<1x2xi64>
                  %115 = arith.select %105, %114, %106 : tensor<1x2xi1>, tensor<1x2xi64>
                  %116 = tt.splat %arg1 : !tt.ptr<f32> -> tensor<1x2x!tt.ptr<f32>>
                  %117 = tt.addptr %116, %115 : tensor<1x2x!tt.ptr<f32>>, tensor<1x2xi64>
                  tt.store %117, %67, %105 {operand_segment_sizes = array<i32: 1, 1, 1>} : tensor<1x2x!tt.ptr<f32>>
                }
                tt.return
              }
            }
        "},
        );
    }

    #[test]
    fn test_lower_read_write_parameter() {
        // The accumulator is one pointer that is loaded and then stored, and its loaded value reaches memory only
        // through the addition that its store writes.
        let r#type = ArrayType::new_static(DataType::F32, [2]);
        let definition = add_in_place::definition(&r#type, &r#type).unwrap();
        assert_eq!(
            definition.interpret(
                vec![Array::vector(vec![1f32, 2.0]).unwrap(), Array::vector(vec![10f32, 20.0]).unwrap()],
                1,
            ),
            Ok(vec![Array::vector(vec![11f32, 22.0]).unwrap()]),
        );

        assert_eq!(
            lowered_module(&definition),
            indoc! {"
            module {
              tt.func public @ryft_kernel(%arg0: !tt.ptr<f32>, %arg1: !tt.ptr<f32>) {
                %0 = tt.get_program_id x : i32
                %1 = arith.extsi %0 : i32 to i64
                %true = arith.constant true
                %c0_i64 = arith.constant 0 : i64
                %c2_i64 = arith.constant 2 : i64
                %2 = arith.addi %c0_i64, %c2_i64 : i64
                %c0_i64_0 = arith.constant 0 : i64
                %c2_i64_1 = arith.constant 2 : i64
                %3 = arith.addi %c0_i64_0, %c2_i64_1 : i64
                %cst = arith.constant 0.000000e+00 : f32
                %4 = tt.splat %cst : f32 -> tensor<2xf32>
                %true_2 = arith.constant true
                %5 = tt.splat %true_2 : i1 -> tensor<2xi1>
                %6 = tt.make_range {end = 2 : i32, start = 0 : i32} : tensor<2xi32>
                %7 = tt.reshape %6 : tensor<2xi32> -> tensor<2xi32>
                %8 = arith.extsi %7 : tensor<2xi32> to tensor<2xi64>
                %9 = tt.broadcast %8 : tensor<2xi64> -> tensor<2xi64>
                %c2_i64_3 = arith.constant 2 : i64
                %10 = tt.splat %c2_i64_3 : i64 -> tensor<2xi64>
                %11 = arith.cmpi slt, %9, %10 : tensor<2xi64>
                %12 = arith.andi %5, %11 : tensor<2xi1>
                %13 = tt.splat %true : i1 -> tensor<2xi1>
                %14 = arith.andi %12, %13 : tensor<2xi1>
                %c0_i64_4 = arith.constant 0 : i64
                %15 = tt.splat %c0_i64_4 : i64 -> tensor<2xi64>
                %16 = tt.splat %c0_i64_0 : i64 -> tensor<2xi64>
                %17 = arith.addi %16, %9 : tensor<2xi64>
                %18 = tt.splat %3 : i64 -> tensor<2xi64>
                %19 = arith.cmpi slt, %17, %18 : tensor<2xi64>
                %20 = arith.andi %14, %19 : tensor<2xi1>
                %c2_i64_5 = arith.constant 2 : i64
                %21 = tt.splat %c2_i64_5 : i64 -> tensor<2xi64>
                %22 = arith.cmpi sge, %17, %15 : tensor<2xi64>
                %23 = arith.cmpi slt, %17, %21 : tensor<2xi64>
                %24 = arith.andi %22, %23 : tensor<2xi1>
                %25 = arith.andi %20, %24 : tensor<2xi1>
                %c0_i64_6 = arith.constant 0 : i64
                %26 = tt.splat %c0_i64_6 : i64 -> tensor<2xi64>
                %27 = arith.select %24, %17, %26 : tensor<2xi1>, tensor<2xi64>
                %c1_i64 = arith.constant 1 : i64
                %28 = tt.splat %c1_i64 : i64 -> tensor<2xi64>
                %29 = arith.muli %27, %28 : tensor<2xi64>
                %30 = arith.addi %26, %29 : tensor<2xi64>
                %31 = arith.select %25, %30, %26 : tensor<2xi1>, tensor<2xi64>
                %32 = tt.splat %arg1 : !tt.ptr<f32> -> tensor<2x!tt.ptr<f32>>
                %33 = tt.addptr %32, %31 : tensor<2x!tt.ptr<f32>>, tensor<2xi64>
                %34 = tt.load %33, %25, %4 : tensor<2x!tt.ptr<f32>>
                %cst_7 = arith.constant 0.000000e+00 : f32
                %35 = tt.splat %cst_7 : f32 -> tensor<2xf32>
                %true_8 = arith.constant true
                %36 = tt.splat %true_8 : i1 -> tensor<2xi1>
                %37 = tt.make_range {end = 2 : i32, start = 0 : i32} : tensor<2xi32>
                %38 = tt.reshape %37 : tensor<2xi32> -> tensor<2xi32>
                %39 = arith.extsi %38 : tensor<2xi32> to tensor<2xi64>
                %40 = tt.broadcast %39 : tensor<2xi64> -> tensor<2xi64>
                %c2_i64_9 = arith.constant 2 : i64
                %41 = tt.splat %c2_i64_9 : i64 -> tensor<2xi64>
                %42 = arith.cmpi slt, %40, %41 : tensor<2xi64>
                %43 = arith.andi %36, %42 : tensor<2xi1>
                %44 = tt.splat %true : i1 -> tensor<2xi1>
                %45 = arith.andi %43, %44 : tensor<2xi1>
                %c0_i64_10 = arith.constant 0 : i64
                %46 = tt.splat %c0_i64_10 : i64 -> tensor<2xi64>
                %47 = tt.splat %c0_i64 : i64 -> tensor<2xi64>
                %48 = arith.addi %47, %40 : tensor<2xi64>
                %49 = tt.splat %2 : i64 -> tensor<2xi64>
                %50 = arith.cmpi slt, %48, %49 : tensor<2xi64>
                %51 = arith.andi %45, %50 : tensor<2xi1>
                %c2_i64_11 = arith.constant 2 : i64
                %52 = tt.splat %c2_i64_11 : i64 -> tensor<2xi64>
                %53 = arith.cmpi sge, %48, %46 : tensor<2xi64>
                %54 = arith.cmpi slt, %48, %52 : tensor<2xi64>
                %55 = arith.andi %53, %54 : tensor<2xi1>
                %56 = arith.andi %51, %55 : tensor<2xi1>
                %c0_i64_12 = arith.constant 0 : i64
                %57 = tt.splat %c0_i64_12 : i64 -> tensor<2xi64>
                %58 = arith.select %55, %48, %57 : tensor<2xi1>, tensor<2xi64>
                %c1_i64_13 = arith.constant 1 : i64
                %59 = tt.splat %c1_i64_13 : i64 -> tensor<2xi64>
                %60 = arith.muli %58, %59 : tensor<2xi64>
                %61 = arith.addi %57, %60 : tensor<2xi64>
                %62 = arith.select %56, %61, %57 : tensor<2xi1>, tensor<2xi64>
                %63 = tt.splat %arg0 : !tt.ptr<f32> -> tensor<2x!tt.ptr<f32>>
                %64 = tt.addptr %63, %62 : tensor<2x!tt.ptr<f32>>, tensor<2xi64>
                %65 = tt.load %64, %56, %35 : tensor<2x!tt.ptr<f32>>
                %66 = arith.addf %34, %65 : tensor<2xf32>
                %true_14 = arith.constant true
                %67 = tt.splat %true_14 : i1 -> tensor<2xi1>
                %68 = tt.make_range {end = 2 : i32, start = 0 : i32} : tensor<2xi32>
                %69 = tt.reshape %68 : tensor<2xi32> -> tensor<2xi32>
                %70 = arith.extsi %69 : tensor<2xi32> to tensor<2xi64>
                %71 = tt.broadcast %70 : tensor<2xi64> -> tensor<2xi64>
                %c2_i64_15 = arith.constant 2 : i64
                %72 = tt.splat %c2_i64_15 : i64 -> tensor<2xi64>
                %73 = arith.cmpi slt, %71, %72 : tensor<2xi64>
                %74 = arith.andi %67, %73 : tensor<2xi1>
                %75 = tt.splat %true : i1 -> tensor<2xi1>
                %76 = arith.andi %74, %75 : tensor<2xi1>
                %c0_i64_16 = arith.constant 0 : i64
                %77 = tt.splat %c0_i64_16 : i64 -> tensor<2xi64>
                %78 = tt.splat %c0_i64_0 : i64 -> tensor<2xi64>
                %79 = arith.addi %78, %71 : tensor<2xi64>
                %80 = tt.splat %3 : i64 -> tensor<2xi64>
                %81 = arith.cmpi slt, %79, %80 : tensor<2xi64>
                %82 = arith.andi %76, %81 : tensor<2xi1>
                %c2_i64_17 = arith.constant 2 : i64
                %83 = tt.splat %c2_i64_17 : i64 -> tensor<2xi64>
                %84 = arith.cmpi sge, %79, %77 : tensor<2xi64>
                %85 = arith.cmpi slt, %79, %83 : tensor<2xi64>
                %86 = arith.andi %84, %85 : tensor<2xi1>
                %87 = arith.andi %82, %86 : tensor<2xi1>
                %c0_i64_18 = arith.constant 0 : i64
                %88 = tt.splat %c0_i64_18 : i64 -> tensor<2xi64>
                %89 = arith.select %86, %79, %88 : tensor<2xi1>, tensor<2xi64>
                %c1_i64_19 = arith.constant 1 : i64
                %90 = tt.splat %c1_i64_19 : i64 -> tensor<2xi64>
                %91 = arith.muli %89, %90 : tensor<2xi64>
                %92 = arith.addi %88, %91 : tensor<2xi64>
                %93 = arith.select %87, %92, %88 : tensor<2xi1>, tensor<2xi64>
                %94 = tt.splat %arg1 : !tt.ptr<f32> -> tensor<2x!tt.ptr<f32>>
                %95 = tt.addptr %94, %93 : tensor<2x!tt.ptr<f32>>, tensor<2xi64>
                tt.store %95, %66, %87 {operand_segment_sizes = array<i32: 1, 1, 1>} : tensor<2x!tt.ptr<f32>>
                tt.return
              }
            }
        "},
        );
    }

    #[test]
    fn test_lower_add_update() {
        // The add update loads and stores its window through the same pointers under the same validity mask.
        let r#type = ArrayType::new_static(DataType::F32, [2]);
        let definition = accumulate_in_place::definition(&r#type, &r#type).unwrap();
        assert_eq!(
            definition.interpret(
                vec![Array::vector(vec![1f32, 2.0]).unwrap(), Array::vector(vec![10f32, 20.0]).unwrap()],
                1,
            ),
            Ok(vec![Array::vector(vec![11f32, 22.0]).unwrap()]),
        );

        assert_eq!(
            lowered_module(&definition),
            indoc! {"
            module {
              tt.func public @ryft_kernel(%arg0: !tt.ptr<f32>, %arg1: !tt.ptr<f32>) {
                %0 = tt.get_program_id x : i32
                %1 = arith.extsi %0 : i32 to i64
                %true = arith.constant true
                %c0_i64 = arith.constant 0 : i64
                %c2_i64 = arith.constant 2 : i64
                %2 = arith.addi %c0_i64, %c2_i64 : i64
                %c0_i64_0 = arith.constant 0 : i64
                %c2_i64_1 = arith.constant 2 : i64
                %3 = arith.addi %c0_i64_0, %c2_i64_1 : i64
                %cst = arith.constant 0.000000e+00 : f32
                %4 = tt.splat %cst : f32 -> tensor<2xf32>
                %true_2 = arith.constant true
                %5 = tt.splat %true_2 : i1 -> tensor<2xi1>
                %6 = tt.make_range {end = 2 : i32, start = 0 : i32} : tensor<2xi32>
                %7 = tt.reshape %6 : tensor<2xi32> -> tensor<2xi32>
                %8 = arith.extsi %7 : tensor<2xi32> to tensor<2xi64>
                %9 = tt.broadcast %8 : tensor<2xi64> -> tensor<2xi64>
                %c2_i64_3 = arith.constant 2 : i64
                %10 = tt.splat %c2_i64_3 : i64 -> tensor<2xi64>
                %11 = arith.cmpi slt, %9, %10 : tensor<2xi64>
                %12 = arith.andi %5, %11 : tensor<2xi1>
                %13 = tt.splat %true : i1 -> tensor<2xi1>
                %14 = arith.andi %12, %13 : tensor<2xi1>
                %c0_i64_4 = arith.constant 0 : i64
                %15 = tt.splat %c0_i64_4 : i64 -> tensor<2xi64>
                %16 = tt.splat %c0_i64 : i64 -> tensor<2xi64>
                %17 = arith.addi %16, %9 : tensor<2xi64>
                %18 = tt.splat %2 : i64 -> tensor<2xi64>
                %19 = arith.cmpi slt, %17, %18 : tensor<2xi64>
                %20 = arith.andi %14, %19 : tensor<2xi1>
                %c2_i64_5 = arith.constant 2 : i64
                %21 = tt.splat %c2_i64_5 : i64 -> tensor<2xi64>
                %22 = arith.cmpi sge, %17, %15 : tensor<2xi64>
                %23 = arith.cmpi slt, %17, %21 : tensor<2xi64>
                %24 = arith.andi %22, %23 : tensor<2xi1>
                %25 = arith.andi %20, %24 : tensor<2xi1>
                %c0_i64_6 = arith.constant 0 : i64
                %26 = tt.splat %c0_i64_6 : i64 -> tensor<2xi64>
                %27 = arith.select %24, %17, %26 : tensor<2xi1>, tensor<2xi64>
                %c1_i64 = arith.constant 1 : i64
                %28 = tt.splat %c1_i64 : i64 -> tensor<2xi64>
                %29 = arith.muli %27, %28 : tensor<2xi64>
                %30 = arith.addi %26, %29 : tensor<2xi64>
                %31 = arith.select %25, %30, %26 : tensor<2xi1>, tensor<2xi64>
                %32 = tt.splat %arg0 : !tt.ptr<f32> -> tensor<2x!tt.ptr<f32>>
                %33 = tt.addptr %32, %31 : tensor<2x!tt.ptr<f32>>, tensor<2xi64>
                %34 = tt.load %33, %25, %4 : tensor<2x!tt.ptr<f32>>
                %true_7 = arith.constant true
                %35 = tt.splat %true_7 : i1 -> tensor<2xi1>
                %36 = tt.make_range {end = 2 : i32, start = 0 : i32} : tensor<2xi32>
                %37 = tt.reshape %36 : tensor<2xi32> -> tensor<2xi32>
                %38 = arith.extsi %37 : tensor<2xi32> to tensor<2xi64>
                %39 = tt.broadcast %38 : tensor<2xi64> -> tensor<2xi64>
                %c2_i64_8 = arith.constant 2 : i64
                %40 = tt.splat %c2_i64_8 : i64 -> tensor<2xi64>
                %41 = arith.cmpi slt, %39, %40 : tensor<2xi64>
                %42 = arith.andi %35, %41 : tensor<2xi1>
                %43 = tt.splat %true : i1 -> tensor<2xi1>
                %44 = arith.andi %42, %43 : tensor<2xi1>
                %c0_i64_9 = arith.constant 0 : i64
                %45 = tt.splat %c0_i64_9 : i64 -> tensor<2xi64>
                %46 = tt.splat %c0_i64_0 : i64 -> tensor<2xi64>
                %47 = arith.addi %46, %39 : tensor<2xi64>
                %48 = tt.splat %3 : i64 -> tensor<2xi64>
                %49 = arith.cmpi slt, %47, %48 : tensor<2xi64>
                %50 = arith.andi %44, %49 : tensor<2xi1>
                %c2_i64_10 = arith.constant 2 : i64
                %51 = tt.splat %c2_i64_10 : i64 -> tensor<2xi64>
                %52 = arith.cmpi sge, %47, %45 : tensor<2xi64>
                %53 = arith.cmpi slt, %47, %51 : tensor<2xi64>
                %54 = arith.andi %52, %53 : tensor<2xi1>
                %55 = arith.andi %50, %54 : tensor<2xi1>
                %c0_i64_11 = arith.constant 0 : i64
                %56 = tt.splat %c0_i64_11 : i64 -> tensor<2xi64>
                %57 = arith.select %54, %47, %56 : tensor<2xi1>, tensor<2xi64>
                %c1_i64_12 = arith.constant 1 : i64
                %58 = tt.splat %c1_i64_12 : i64 -> tensor<2xi64>
                %59 = arith.muli %57, %58 : tensor<2xi64>
                %60 = arith.addi %56, %59 : tensor<2xi64>
                %61 = arith.select %55, %60, %56 : tensor<2xi1>, tensor<2xi64>
                %62 = tt.splat %arg1 : !tt.ptr<f32> -> tensor<2x!tt.ptr<f32>>
                %63 = tt.addptr %62, %61 : tensor<2x!tt.ptr<f32>>, tensor<2xi64>
                %cst_13 = arith.constant 0.000000e+00 : f32
                %64 = tt.splat %cst_13 : f32 -> tensor<2xf32>
                %65 = tt.load %63, %55, %64 : tensor<2x!tt.ptr<f32>>
                %66 = arith.addf %65, %34 : tensor<2xf32>
                tt.store %63, %66, %55 {operand_segment_sizes = array<i32: 1, 1, 1>} : tensor<2x!tt.ptr<f32>>
                tt.return
              }
            }
        "},
        );
    }

    #[test]
    fn test_lower_atomic_add_update() {
        // Every program adds the sum of its window to the scalar total with one masked atomic addition.
        let definition =
            parallel_sum::definition(&ArrayType::new_static(DataType::F32, [4]), &ArrayType::scalar(DataType::F32))
                .unwrap();
        assert_eq!(
            definition
                .interpret(vec![Array::vector(vec![1f32, 2.0, 3.0, 4.0]).unwrap(), Array::scalar(10f32).unwrap()], 1,),
            Ok(vec![Array::scalar(20f32).unwrap()]),
        );

        let context = Context::new();
        let verified = definition.verify().unwrap();
        let lowered = lower(&context, &verified, &Options::default(), &KernelSchedule::default()).unwrap();
        let atomics = operations(&lowered.module, "tt.atomic_rmw");
        assert_eq!(atomics.len(), 1);
        let atomic = unsafe { atomics[0].cast::<AtomicRmwOperationRef>() }.unwrap();
        assert_eq!(atomic.atomic_rmw_op().unwrap().value(), Ok(RmwOp::FloatAdd));
        assert_eq!(atomic.sem().unwrap().value(), Ok(MemSemantic::AcquireRelease));
        assert_eq!(atomic.scope().unwrap().value(), Ok(MemSyncScope::Gpu));
        assert!(atomic.mask().unwrap().is_some());
        assert!(!lowered.ordered_atomics);

        let target = Target::Rocm { architecture: "gfx942".into() };
        let lowered =
            lower_for_target(&context, &verified, &target, &Options::default(), &KernelSchedule::default()).unwrap();
        let atomics = operations(&lowered.module, "tt.atomic_cas");
        assert_eq!(atomics.len(), 1);
        let atomic = unsafe { atomics[0].cast::<AtomicCasOperationRef>() }.unwrap();
        assert_eq!(atomic.sem().unwrap().value().unwrap(), MemSemantic::AcquireRelease);
        assert_eq!(atomic.scope().unwrap().value().unwrap(), MemSyncScope::Gpu);
        assert!(operations(&lowered.module, "tt.atomic_rmw").is_empty());
        assert_eq!(atomic.val().unwrap().r#type().unwrap(), context.float32_type().as_ref());
        assert!(operations(&lowered.module, "tt.store").is_empty());
    }

    #[test]
    fn test_lower_masked_atomic_add_update() {
        #[kernel(crate = "ryft_kernels", grid(i = sequential(state.shape()[0].div_ceil(4))))]
        fn update(#[inout(data_type = F32, rank = 1, block = [4], index = [i], boundary = masked)] state: &mut Array) {
            state.atomic_accumulate_where(ones::<f32>([4]), iota::<u32>(4) < 2u32);
        }

        // Intersect the explicit comparison with the validity mask of the partial window.
        let definition = update::definition(&ArrayType::new_static(DataType::F32, [3])).unwrap();
        let context = Context::new();
        let kernel = definition.verify().unwrap();
        let lowered = lower(&context, &kernel, &Options::default(), &KernelSchedule::default()).unwrap();
        let atomics = operations(&lowered.module, "tt.atomic_rmw");
        let atomic = unsafe { atomics[0].cast::<AtomicRmwOperationRef>() }.unwrap();
        let mask = atomic.mask().unwrap().unwrap().cast::<OperationResultRef>().unwrap();
        assert_eq!(mask.operation().unwrap().name().as_str().unwrap(), "arith.andi");

        let target = Target::Rocm { architecture: "gfx942".into() };
        let lowered =
            lower_for_target(&context, &kernel, &target, &Options::default(), &KernelSchedule::default()).unwrap();
        let loops = operations(&lowered.module, "scf.while");
        assert_eq!(loops.len(), 1);
        let mask = loops[0].operand_value(1).unwrap().cast::<OperationResultRef>().unwrap().operation().unwrap();
        assert_eq!(mask.name().as_str().unwrap(), "arith.andi");
        let explicit = mask.operand_value(1).unwrap().cast::<OperationResultRef>().unwrap();
        assert_eq!(explicit.operation().unwrap().name().as_str().unwrap(), "arith.cmpi");

        // The first addition also needs a barrier when another iteration can precede it.
        let definition = update::definition(&ArrayType::new_static(DataType::F32, [5])).unwrap();
        let kernel = definition.verify().unwrap();
        assert_eq!(validate_memory_ordering(&kernel).unwrap().barriers_before.len(), 1);
    }

    #[test]
    fn test_lower_atomic_tile_store() {
        #[kernel(crate = "ryft_kernels", grid(i = 2))]
        fn update(
            #[inout(data_type = U32, rank = 1)] state: &mut Array,
            #[inout(data_type = F32, rank = 1)] totals: &mut Array,
        ) {
            let tiles = state.tiles([2]);
            let sums = totals.tiles([2]);

            // Neither the repeated reductions nor the first strict addition after them require a barrier.
            for j in 0..2 {
                sums.reduce_add([j], ones::<f32>([2]));
            }
            tiles.atomic_accumulate([i], ones::<u32>([2]));
        }

        let definition =
            update::definition(&ArrayType::new_static(DataType::U32, [3]), &ArrayType::new_static(DataType::F32, [3]))
                .unwrap();
        let context = Context::new();
        let kernel = definition.verify().unwrap();
        let lowered = lower(&context, &kernel, &Options::default(), &KernelSchedule::default()).unwrap();
        assert!(operations(&lowered.module, "ttg.barrier").is_empty());
        let atomics = operations(&lowered.module, "tt.atomic_rmw");
        assert_eq!(atomics.len(), 2);
        let reduction = unsafe { atomics[0].cast::<AtomicRmwOperationRef>() }.unwrap();
        assert_eq!(reduction.atomic_rmw_op().unwrap().value(), Ok(RmwOp::FloatAdd));
        assert_eq!(reduction.sem().unwrap().value(), Ok(MemSemantic::Relaxed));
        assert_eq!(reduction.scope().unwrap().value(), Ok(MemSyncScope::Gpu));
        assert!(reduction.mask().unwrap().is_some());

        let addition = unsafe { atomics[1].cast::<AtomicRmwOperationRef>() }.unwrap();
        assert_eq!(addition.atomic_rmw_op().unwrap().value(), Ok(RmwOp::Add));
        assert_eq!(addition.sem().unwrap().value(), Ok(MemSemantic::AcquireRelease));
        assert_eq!(addition.scope().unwrap().value(), Ok(MemSyncScope::Gpu));
        assert!(addition.mask().unwrap().is_some());
    }

    #[test]
    fn test_lower_conditional_atomic_additions() {
        #[kernel(crate = "ryft_kernels", grid(i = 2))]
        fn update(#[inout(data_type = U32, rank = 1)] total: &mut Array) {
            if i == 0 {
                total.atomic_accumulate(ones::<u32>([2]));
            } else {
                total.atomic_accumulate(zeros::<u32>([2]));
            }
        }

        // The two additions are mutually exclusive, so neither has a predecessor.
        let definition = update::definition(&ArrayType::new_static(DataType::U32, [2])).unwrap();
        let context = Context::new();
        let kernel = definition.verify().unwrap();
        let lowered = lower(&context, &kernel, &Options::default(), &KernelSchedule::default()).unwrap();
        assert_eq!(operations(&lowered.module, "tt.atomic_rmw").len(), 2);
        assert!(operations(&lowered.module, "ttg.barrier").is_empty());
    }

    #[test]
    fn test_lower_atomic_addition_dimension_check() {
        #[kernel(crate = "ryft_kernels", grid(i = sequential(STEPS)))]
        fn update<const STEPS: usize>(
            #[input(data_type = I32, rank = 0)] index: &Array,
            #[inout(data_type = F32, rank = 1)] total: &mut Array,
            #[inout(data_type = F32, rank = 1)] sums: &mut Array,
        ) {
            total.atomic_accumulate(ones::<f32>([2]));
            total.atomic_accumulate(ones::<f32>([2]));
            let tiles = sums.tiles([1]);
            tiles.reduce_add([index.load()], ones::<f32>([1]));
        }

        // Only a second step can reach a barrier after checking the signed index.
        let index = ArrayType::scalar(DataType::I32);
        let array = ArrayType::new_static(DataType::F32, [2]);
        let single = update::definition::<1>(&index, &array, &array).unwrap();
        let repeated = update::definition::<2>(&index, &array, &array).unwrap();
        let kernel = single.verify().unwrap();
        let ordering = validate_memory_ordering(&kernel).unwrap();
        assert_eq!(ordering.barriers_before.len(), 1);
        assert!(ordering.checks_before_barriers.is_empty());
        let ordering = validate_memory_ordering(&repeated.verify().unwrap()).unwrap();
        assert_eq!(ordering.checks_before_barriers.len(), 1);

        if DialectHandle::triton_ttg().is_ok() {
            let context = Context::new();
            let lowered = lower(&context, &kernel, &Options::default(), &KernelSchedule::default()).unwrap();
            assert_eq!(operations(&lowered.module, "tt.assert").len(), 1);
            assert_eq!(
                rejection(&repeated).1,
                "a runtime dimension check can prevent threads from reaching a CTA barrier"
            );
        }
    }

    #[test]
    fn test_lower_atomic_add_ordering() {
        // The masked update can execute on different threads from the first update. Each iteration must also wait
        // for the preceding update, including the previous iteration's.
        let array = ArrayType::new_static(DataType::F32, [4]);
        let definition = ordered_additions::definition(&array, &array).unwrap();
        let kernel = definition.verify().unwrap();
        let ordering = validate_memory_ordering(&kernel).unwrap();
        let mut ordered = ordering
            .barriers_before
            .iter()
            .map(|&id| definition.body().instruction(id).unwrap().operation().name())
            .collect::<Vec<_>>();
        ordered.sort_unstable();
        assert_eq!(ordered, ["masked_atomic_add_update", "tile_store"]);

        let context = Context::new();
        let lowered = lower(&context, &kernel, &Options::default(), &KernelSchedule::default());
        if DialectHandle::triton_ttg().is_err() {
            assert!(matches!(
                lowered.map_err(Error::into_cause),
                Err(Error::Unsupported { reason, .. })
                    if reason == "the linked native archive lacks TritonGPU barriers",
            ));
            return;
        }

        let lowered = lowered.unwrap();
        let mut sequence = Vec::new();
        lowered.module.as_operation().unwrap().walk(WalkOrder::PreOrder, |operation| {
            let name = operation.name();
            let name = name.as_str().unwrap();
            if matches!(name, "tt.atomic_rmw" | "ttg.barrier" | "scf.for") {
                sequence.push(name.to_owned());
            }
            WalkResult::Advance
        });
        assert!(lowered.ordered_atomics);
        assert_eq!(
            sequence,
            ["tt.atomic_rmw", "ttg.barrier", "tt.atomic_rmw", "scf.for", "ttg.barrier", "tt.atomic_rmw"]
        );
    }

    #[test]
    fn test_lower_promoted_carried_accumulation() {
        // The output repeats along the sequential axis, so its window lives in one SSA value that starts from zeros, is
        // zeroed again at the first step, and accumulates every masked input window. The loop stores nothing, and the
        // value is stored once after it.
        let definition = carried_sum::definition(&ArrayType::new_static(DataType::F32, [4])).unwrap();
        assert_eq!(
            definition.interpret(vec![Array::vector(vec![1f32, 2.0, 3.0, 4.0]).unwrap()], 2),
            Ok(vec![Array::vector(vec![4f32, 6.0]).unwrap()]),
        );

        assert_eq!(
            lowered_module(&definition),
            indoc! {"
            module {
              tt.func public @ryft_kernel(%arg0: !tt.ptr<f32>, %arg1: !tt.ptr<f32>) {
                %0 = tt.get_program_id x : i32
                %1 = arith.extsi %0 : i32 to i64
                %true = arith.constant true
                %c0_i64 = arith.constant 0 : i64
                %c0_i64_0 = arith.constant 0 : i64
                %c2_i64 = arith.constant 2 : i64
                %2 = arith.addi %c0_i64_0, %c2_i64 : i64
                %cst = arith.constant 0.000000e+00 : f32
                %3 = tt.splat %cst : f32 -> tensor<2xf32>
                %c0_i64_1 = arith.constant 0 : i64
                %c2_i64_2 = arith.constant 2 : i64
                %c1_i64 = arith.constant 1 : i64
                %4 = scf.for %arg2 = %c0_i64_1 to %c2_i64_2 step %c1_i64 iter_args(%arg3 = %3) -> (tensor<2xf32>)  : \
                    i64 {
                  %c2_i64_9 = arith.constant 2 : i64
                  %34 = arith.muli %arg2, %c2_i64_9 : i64
                  %c2_i64_10 = arith.constant 2 : i64
                  %35 = arith.addi %34, %c2_i64_10 : i64
                  %c0_i64_11 = arith.constant 0 : i64
                  %c2_i64_12 = arith.constant 2 : i64
                  %36 = arith.addi %c0_i64_11, %c2_i64_12 : i64
                  %c0_i64_13 = arith.constant 0 : i64
                  %37 = arith.cmpi eq, %arg2, %c0_i64_13 : i64
                  %38 = scf.if %37 -> (tensor<2xf32>) {
                    %cst_20 = arith.constant 0.000000e+00 : f32
                    %74 = tt.splat %cst_20 : f32 -> tensor<2xf32>
                    scf.yield %74 : tensor<2xf32>
                  } else {
                    scf.yield %arg3 : tensor<2xf32>
                  }
                  %true_14 = arith.constant true
                  %39 = tt.splat %true_14 : i1 -> tensor<2xi1>
                  %c0_i32 = arith.constant 0 : i32
                  %40 = arith.bitcast %c0_i32 : i32 to f32
                  %41 = tt.splat %40 : f32 -> tensor<2xf32>
                  %true_15 = arith.constant true
                  %42 = tt.splat %true_15 : i1 -> tensor<2xi1>
                  %43 = tt.make_range {end = 2 : i32, start = 0 : i32} : tensor<2xi32>
                  %44 = tt.reshape %43 : tensor<2xi32> -> tensor<2xi32>
                  %45 = arith.extsi %44 : tensor<2xi32> to tensor<2xi64>
                  %46 = tt.broadcast %45 : tensor<2xi64> -> tensor<2xi64>
                  %c2_i64_16 = arith.constant 2 : i64
                  %47 = tt.splat %c2_i64_16 : i64 -> tensor<2xi64>
                  %48 = arith.cmpi slt, %46, %47 : tensor<2xi64>
                  %49 = arith.andi %42, %48 : tensor<2xi1>
                  %50 = tt.splat %true : i1 -> tensor<2xi1>
                  %51 = arith.andi %49, %50 : tensor<2xi1>
                  %c0_i64_17 = arith.constant 0 : i64
                  %52 = tt.splat %c0_i64_17 : i64 -> tensor<2xi64>
                  %53 = tt.splat %34 : i64 -> tensor<2xi64>
                  %54 = arith.addi %53, %46 : tensor<2xi64>
                  %55 = tt.splat %35 : i64 -> tensor<2xi64>
                  %56 = arith.cmpi slt, %54, %55 : tensor<2xi64>
                  %57 = arith.andi %51, %56 : tensor<2xi1>
                  %c4_i64 = arith.constant 4 : i64
                  %58 = tt.splat %c4_i64 : i64 -> tensor<2xi64>
                  %59 = arith.cmpi sge, %54, %52 : tensor<2xi64>
                  %60 = arith.cmpi slt, %54, %58 : tensor<2xi64>
                  %61 = arith.andi %59, %60 : tensor<2xi1>
                  %62 = arith.andi %57, %61 : tensor<2xi1>
                  %c0_i64_18 = arith.constant 0 : i64
                  %63 = tt.splat %c0_i64_18 : i64 -> tensor<2xi64>
                  %64 = arith.select %61, %54, %63 : tensor<2xi1>, tensor<2xi64>
                  %c1_i64_19 = arith.constant 1 : i64
                  %65 = tt.splat %c1_i64_19 : i64 -> tensor<2xi64>
                  %66 = arith.muli %64, %65 : tensor<2xi64>
                  %67 = arith.addi %63, %66 : tensor<2xi64>
                  %68 = arith.select %62, %67, %63 : tensor<2xi1>, tensor<2xi64>
                  %69 = tt.splat %arg0 : !tt.ptr<f32> -> tensor<2x!tt.ptr<f32>>
                  %70 = tt.addptr %69, %68 : tensor<2x!tt.ptr<f32>>, tensor<2xi64>
                  %71 = arith.andi %62, %39 : tensor<2xi1>
                  %72 = tt.load %70, %71, %41 : tensor<2x!tt.ptr<f32>>
                  %73 = arith.addf %38, %72 : tensor<2xf32>
                  scf.yield %73 : tensor<2xf32>
                }
                %true_3 = arith.constant true
                %5 = tt.splat %true_3 : i1 -> tensor<2xi1>
                %6 = tt.make_range {end = 2 : i32, start = 0 : i32} : tensor<2xi32>
                %7 = tt.reshape %6 : tensor<2xi32> -> tensor<2xi32>
                %8 = arith.extsi %7 : tensor<2xi32> to tensor<2xi64>
                %9 = tt.broadcast %8 : tensor<2xi64> -> tensor<2xi64>
                %c2_i64_4 = arith.constant 2 : i64
                %10 = tt.splat %c2_i64_4 : i64 -> tensor<2xi64>
                %11 = arith.cmpi slt, %9, %10 : tensor<2xi64>
                %12 = arith.andi %5, %11 : tensor<2xi1>
                %13 = tt.splat %true : i1 -> tensor<2xi1>
                %14 = arith.andi %12, %13 : tensor<2xi1>
                %c0_i64_5 = arith.constant 0 : i64
                %15 = tt.splat %c0_i64_5 : i64 -> tensor<2xi64>
                %16 = tt.splat %c0_i64_0 : i64 -> tensor<2xi64>
                %17 = arith.addi %16, %9 : tensor<2xi64>
                %18 = tt.splat %2 : i64 -> tensor<2xi64>
                %19 = arith.cmpi slt, %17, %18 : tensor<2xi64>
                %20 = arith.andi %14, %19 : tensor<2xi1>
                %c2_i64_6 = arith.constant 2 : i64
                %21 = tt.splat %c2_i64_6 : i64 -> tensor<2xi64>
                %22 = arith.cmpi sge, %17, %15 : tensor<2xi64>
                %23 = arith.cmpi slt, %17, %21 : tensor<2xi64>
                %24 = arith.andi %22, %23 : tensor<2xi1>
                %25 = arith.andi %20, %24 : tensor<2xi1>
                %c0_i64_7 = arith.constant 0 : i64
                %26 = tt.splat %c0_i64_7 : i64 -> tensor<2xi64>
                %27 = arith.select %24, %17, %26 : tensor<2xi1>, tensor<2xi64>
                %c1_i64_8 = arith.constant 1 : i64
                %28 = tt.splat %c1_i64_8 : i64 -> tensor<2xi64>
                %29 = arith.muli %27, %28 : tensor<2xi64>
                %30 = arith.addi %26, %29 : tensor<2xi64>
                %31 = arith.select %25, %30, %26 : tensor<2xi1>, tensor<2xi64>
                %32 = tt.splat %arg1 : !tt.ptr<f32> -> tensor<2x!tt.ptr<f32>>
                %33 = tt.addptr %32, %31 : tensor<2x!tt.ptr<f32>>, tensor<2xi64>
                tt.store %33, %4, %25 {operand_segment_sizes = array<i32: 1, 1, 1>} : tensor<2x!tt.ptr<f32>>
                tt.return
              }
            }
        "},
        );
    }

    #[test]
    fn test_lower_promoted_carried_accumulation_masked_edges() {
        // The second output window and the input windows of the last row and column cross the ends of their arrays. The
        // masked accumulation selects only valid elements of the promoted value, and its final store is masked by the
        // window validity, so the padding element of the output is never stored.
        let definition = row_sums::definition(&ArrayType::new_static(DataType::F32, [3, 3])).unwrap();
        assert_eq!(
            definition
                .interpret(vec![Array::matrix(3, 3, vec![1f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0]).unwrap()], 2,),
            Ok(vec![Array::vector(vec![6f32, 15.0, 24.0]).unwrap()]),
        );

        let context = Context::new();
        let verified = definition.verify().unwrap();
        let lowered = lower(&context, &verified, &Options::default(), &KernelSchedule::default()).unwrap();
        let loops = operations(&lowered.module, "scf.for");
        let stores = operations(&lowered.module, "tt.store");
        assert_eq!(loops.len(), 1);
        assert_eq!(stores.len(), 1);
        let store = unsafe { stores[0].cast::<StoreOperationRef>() }.unwrap();
        assert_eq!(store.value().unwrap(), loops[0].result(0).unwrap().as_ref());
        let mask = store.mask().unwrap().unwrap().cast::<OperationResultRef>().unwrap();
        assert_eq!(mask.operation().unwrap().name().as_str().unwrap(), "arith.andi");

        // The masked update yields the previous carry for inactive lanes.
        let yields = operations(&lowered.module, "scf.yield");
        let update = yields.last().unwrap().operand_value(0).unwrap().cast::<OperationResultRef>().unwrap();
        let select = update.operation().unwrap();
        assert_eq!(select.name().as_str().unwrap(), "arith.select");
        let sum = select.operand_value(1).unwrap().cast::<OperationResultRef>().unwrap();
        assert_eq!(sum.operation().unwrap().name().as_str().unwrap(), "arith.addf");
        let initial = operations(&lowered.module, "scf.if");
        assert_eq!(select.operand_value(2).unwrap(), initial[0].result(0).unwrap().as_ref());
    }

    #[test]
    fn test_lower_promoted_repeated_writes() {
        // The second write replaces the promoted value, and only that value is stored.
        let definition = write_twice::definition(&ArrayType::new_static(DataType::F32, [2])).unwrap();
        assert_eq!(
            definition.interpret(vec![Array::vector(vec![1f32, 2.0]).unwrap()], 1),
            Ok(vec![Array::vector(vec![2f32, 4.0]).unwrap()]),
        );

        assert_eq!(
            lowered_module(&definition),
            indoc! {"
            module {
              tt.func public @ryft_kernel(%arg0: !tt.ptr<f32>, %arg1: !tt.ptr<f32>) {
                %0 = tt.get_program_id x : i32
                %1 = arith.extsi %0 : i32 to i64
                %true = arith.constant true
                %c0_i64 = arith.constant 0 : i64
                %c0_i64_0 = arith.constant 0 : i64
                %c2_i64 = arith.constant 2 : i64
                %2 = arith.addi %c0_i64_0, %c2_i64 : i64
                %cst = arith.constant 0.000000e+00 : f32
                %3 = tt.splat %cst : f32 -> tensor<2xf32>
                %c0_i64_1 = arith.constant 0 : i64
                %c2_i64_2 = arith.constant 2 : i64
                %4 = arith.addi %c0_i64_1, %c2_i64_2 : i64
                %c0_i64_3 = arith.constant 0 : i64
                %c2_i64_4 = arith.constant 2 : i64
                %5 = arith.addi %c0_i64_3, %c2_i64_4 : i64
                %cst_5 = arith.constant 0.000000e+00 : f32
                %6 = tt.splat %cst_5 : f32 -> tensor<2xf32>
                %true_6 = arith.constant true
                %7 = tt.splat %true_6 : i1 -> tensor<2xi1>
                %8 = tt.make_range {end = 2 : i32, start = 0 : i32} : tensor<2xi32>
                %9 = tt.reshape %8 : tensor<2xi32> -> tensor<2xi32>
                %10 = arith.extsi %9 : tensor<2xi32> to tensor<2xi64>
                %11 = tt.broadcast %10 : tensor<2xi64> -> tensor<2xi64>
                %c2_i64_7 = arith.constant 2 : i64
                %12 = tt.splat %c2_i64_7 : i64 -> tensor<2xi64>
                %13 = arith.cmpi slt, %11, %12 : tensor<2xi64>
                %14 = arith.andi %7, %13 : tensor<2xi1>
                %15 = tt.splat %true : i1 -> tensor<2xi1>
                %16 = arith.andi %14, %15 : tensor<2xi1>
                %c0_i64_8 = arith.constant 0 : i64
                %17 = tt.splat %c0_i64_8 : i64 -> tensor<2xi64>
                %18 = tt.splat %c0_i64_1 : i64 -> tensor<2xi64>
                %19 = arith.addi %18, %11 : tensor<2xi64>
                %20 = tt.splat %4 : i64 -> tensor<2xi64>
                %21 = arith.cmpi slt, %19, %20 : tensor<2xi64>
                %22 = arith.andi %16, %21 : tensor<2xi1>
                %c2_i64_9 = arith.constant 2 : i64
                %23 = tt.splat %c2_i64_9 : i64 -> tensor<2xi64>
                %24 = arith.cmpi sge, %19, %17 : tensor<2xi64>
                %25 = arith.cmpi slt, %19, %23 : tensor<2xi64>
                %26 = arith.andi %24, %25 : tensor<2xi1>
                %27 = arith.andi %22, %26 : tensor<2xi1>
                %c0_i64_10 = arith.constant 0 : i64
                %28 = tt.splat %c0_i64_10 : i64 -> tensor<2xi64>
                %29 = arith.select %26, %19, %28 : tensor<2xi1>, tensor<2xi64>
                %c1_i64 = arith.constant 1 : i64
                %30 = tt.splat %c1_i64 : i64 -> tensor<2xi64>
                %31 = arith.muli %29, %30 : tensor<2xi64>
                %32 = arith.addi %28, %31 : tensor<2xi64>
                %33 = arith.select %27, %32, %28 : tensor<2xi1>, tensor<2xi64>
                %34 = tt.splat %arg0 : !tt.ptr<f32> -> tensor<2x!tt.ptr<f32>>
                %35 = tt.addptr %34, %33 : tensor<2x!tt.ptr<f32>>, tensor<2xi64>
                %36 = tt.load %35, %27, %6 : tensor<2x!tt.ptr<f32>>
                %cst_11 = arith.constant 0.000000e+00 : f32
                %37 = tt.splat %cst_11 : f32 -> tensor<2xf32>
                %true_12 = arith.constant true
                %38 = tt.splat %true_12 : i1 -> tensor<2xi1>
                %39 = tt.make_range {end = 2 : i32, start = 0 : i32} : tensor<2xi32>
                %40 = tt.reshape %39 : tensor<2xi32> -> tensor<2xi32>
                %41 = arith.extsi %40 : tensor<2xi32> to tensor<2xi64>
                %42 = tt.broadcast %41 : tensor<2xi64> -> tensor<2xi64>
                %c2_i64_13 = arith.constant 2 : i64
                %43 = tt.splat %c2_i64_13 : i64 -> tensor<2xi64>
                %44 = arith.cmpi slt, %42, %43 : tensor<2xi64>
                %45 = arith.andi %38, %44 : tensor<2xi1>
                %46 = tt.splat %true : i1 -> tensor<2xi1>
                %47 = arith.andi %45, %46 : tensor<2xi1>
                %c0_i64_14 = arith.constant 0 : i64
                %48 = tt.splat %c0_i64_14 : i64 -> tensor<2xi64>
                %49 = tt.splat %c0_i64_1 : i64 -> tensor<2xi64>
                %50 = arith.addi %49, %42 : tensor<2xi64>
                %51 = tt.splat %4 : i64 -> tensor<2xi64>
                %52 = arith.cmpi slt, %50, %51 : tensor<2xi64>
                %53 = arith.andi %47, %52 : tensor<2xi1>
                %c2_i64_15 = arith.constant 2 : i64
                %54 = tt.splat %c2_i64_15 : i64 -> tensor<2xi64>
                %55 = arith.cmpi sge, %50, %48 : tensor<2xi64>
                %56 = arith.cmpi slt, %50, %54 : tensor<2xi64>
                %57 = arith.andi %55, %56 : tensor<2xi1>
                %58 = arith.andi %53, %57 : tensor<2xi1>
                %c0_i64_16 = arith.constant 0 : i64
                %59 = tt.splat %c0_i64_16 : i64 -> tensor<2xi64>
                %60 = arith.select %57, %50, %59 : tensor<2xi1>, tensor<2xi64>
                %c1_i64_17 = arith.constant 1 : i64
                %61 = tt.splat %c1_i64_17 : i64 -> tensor<2xi64>
                %62 = arith.muli %60, %61 : tensor<2xi64>
                %63 = arith.addi %59, %62 : tensor<2xi64>
                %64 = arith.select %58, %63, %59 : tensor<2xi1>, tensor<2xi64>
                %65 = tt.splat %arg0 : !tt.ptr<f32> -> tensor<2x!tt.ptr<f32>>
                %66 = tt.addptr %65, %64 : tensor<2x!tt.ptr<f32>>, tensor<2xi64>
                %67 = tt.load %66, %58, %37 : tensor<2x!tt.ptr<f32>>
                %cst_18 = arith.constant 0.000000e+00 : f32
                %68 = tt.splat %cst_18 : f32 -> tensor<2xf32>
                %true_19 = arith.constant true
                %69 = tt.splat %true_19 : i1 -> tensor<2xi1>
                %70 = tt.make_range {end = 2 : i32, start = 0 : i32} : tensor<2xi32>
                %71 = tt.reshape %70 : tensor<2xi32> -> tensor<2xi32>
                %72 = arith.extsi %71 : tensor<2xi32> to tensor<2xi64>
                %73 = tt.broadcast %72 : tensor<2xi64> -> tensor<2xi64>
                %c2_i64_20 = arith.constant 2 : i64
                %74 = tt.splat %c2_i64_20 : i64 -> tensor<2xi64>
                %75 = arith.cmpi slt, %73, %74 : tensor<2xi64>
                %76 = arith.andi %69, %75 : tensor<2xi1>
                %77 = tt.splat %true : i1 -> tensor<2xi1>
                %78 = arith.andi %76, %77 : tensor<2xi1>
                %c0_i64_21 = arith.constant 0 : i64
                %79 = tt.splat %c0_i64_21 : i64 -> tensor<2xi64>
                %80 = tt.splat %c0_i64_1 : i64 -> tensor<2xi64>
                %81 = arith.addi %80, %73 : tensor<2xi64>
                %82 = tt.splat %4 : i64 -> tensor<2xi64>
                %83 = arith.cmpi slt, %81, %82 : tensor<2xi64>
                %84 = arith.andi %78, %83 : tensor<2xi1>
                %c2_i64_22 = arith.constant 2 : i64
                %85 = tt.splat %c2_i64_22 : i64 -> tensor<2xi64>
                %86 = arith.cmpi sge, %81, %79 : tensor<2xi64>
                %87 = arith.cmpi slt, %81, %85 : tensor<2xi64>
                %88 = arith.andi %86, %87 : tensor<2xi1>
                %89 = arith.andi %84, %88 : tensor<2xi1>
                %c0_i64_23 = arith.constant 0 : i64
                %90 = tt.splat %c0_i64_23 : i64 -> tensor<2xi64>
                %91 = arith.select %88, %81, %90 : tensor<2xi1>, tensor<2xi64>
                %c1_i64_24 = arith.constant 1 : i64
                %92 = tt.splat %c1_i64_24 : i64 -> tensor<2xi64>
                %93 = arith.muli %91, %92 : tensor<2xi64>
                %94 = arith.addi %90, %93 : tensor<2xi64>
                %95 = arith.select %89, %94, %90 : tensor<2xi1>, tensor<2xi64>
                %96 = tt.splat %arg0 : !tt.ptr<f32> -> tensor<2x!tt.ptr<f32>>
                %97 = tt.addptr %96, %95 : tensor<2x!tt.ptr<f32>>, tensor<2xi64>
                %98 = tt.load %97, %89, %68 : tensor<2x!tt.ptr<f32>>
                %99 = arith.addf %67, %98 : tensor<2xf32>
                %true_25 = arith.constant true
                %100 = tt.splat %true_25 : i1 -> tensor<2xi1>
                %101 = tt.make_range {end = 2 : i32, start = 0 : i32} : tensor<2xi32>
                %102 = tt.reshape %101 : tensor<2xi32> -> tensor<2xi32>
                %103 = arith.extsi %102 : tensor<2xi32> to tensor<2xi64>
                %104 = tt.broadcast %103 : tensor<2xi64> -> tensor<2xi64>
                %c2_i64_26 = arith.constant 2 : i64
                %105 = tt.splat %c2_i64_26 : i64 -> tensor<2xi64>
                %106 = arith.cmpi slt, %104, %105 : tensor<2xi64>
                %107 = arith.andi %100, %106 : tensor<2xi1>
                %108 = tt.splat %true : i1 -> tensor<2xi1>
                %109 = arith.andi %107, %108 : tensor<2xi1>
                %c0_i64_27 = arith.constant 0 : i64
                %110 = tt.splat %c0_i64_27 : i64 -> tensor<2xi64>
                %111 = tt.splat %c0_i64_0 : i64 -> tensor<2xi64>
                %112 = arith.addi %111, %104 : tensor<2xi64>
                %113 = tt.splat %2 : i64 -> tensor<2xi64>
                %114 = arith.cmpi slt, %112, %113 : tensor<2xi64>
                %115 = arith.andi %109, %114 : tensor<2xi1>
                %c2_i64_28 = arith.constant 2 : i64
                %116 = tt.splat %c2_i64_28 : i64 -> tensor<2xi64>
                %117 = arith.cmpi sge, %112, %110 : tensor<2xi64>
                %118 = arith.cmpi slt, %112, %116 : tensor<2xi64>
                %119 = arith.andi %117, %118 : tensor<2xi1>
                %120 = arith.andi %115, %119 : tensor<2xi1>
                %c0_i64_29 = arith.constant 0 : i64
                %121 = tt.splat %c0_i64_29 : i64 -> tensor<2xi64>
                %122 = arith.select %119, %112, %121 : tensor<2xi1>, tensor<2xi64>
                %c1_i64_30 = arith.constant 1 : i64
                %123 = tt.splat %c1_i64_30 : i64 -> tensor<2xi64>
                %124 = arith.muli %122, %123 : tensor<2xi64>
                %125 = arith.addi %121, %124 : tensor<2xi64>
                %126 = arith.select %120, %125, %121 : tensor<2xi1>, tensor<2xi64>
                %127 = tt.splat %arg1 : !tt.ptr<f32> -> tensor<2x!tt.ptr<f32>>
                %128 = tt.addptr %127, %126 : tensor<2x!tt.ptr<f32>>, tensor<2xi64>
                tt.store %128, %99, %120 {operand_segment_sizes = array<i32: 1, 1, 1>} : tensor<2x!tt.ptr<f32>>
                tt.return
              }
            }
        "},
        );
    }

    #[test]
    fn test_lower_promoted_read_after_write() {
        // Both reads use the value from the first write, so the promoted output never needs a load.
        let definition = copy_and_double::definition(&ArrayType::new_static(DataType::F32, [2])).unwrap();
        assert_eq!(
            definition.interpret(vec![Array::vector(vec![1f32, 2.0]).unwrap()], 1),
            Ok(vec![Array::vector(vec![2f32, 4.0]).unwrap()]),
        );

        assert_eq!(
            lowered_module(&definition),
            indoc! {"
            module {
              tt.func public @ryft_kernel(%arg0: !tt.ptr<f32>, %arg1: !tt.ptr<f32>) {
                %0 = tt.get_program_id x : i32
                %1 = arith.extsi %0 : i32 to i64
                %true = arith.constant true
                %c0_i64 = arith.constant 0 : i64
                %c0_i64_0 = arith.constant 0 : i64
                %c2_i64 = arith.constant 2 : i64
                %2 = arith.addi %c0_i64_0, %c2_i64 : i64
                %cst = arith.constant 0.000000e+00 : f32
                %3 = tt.splat %cst : f32 -> tensor<2xf32>
                %c0_i64_1 = arith.constant 0 : i64
                %c2_i64_2 = arith.constant 2 : i64
                %4 = arith.addi %c0_i64_1, %c2_i64_2 : i64
                %c0_i64_3 = arith.constant 0 : i64
                %c2_i64_4 = arith.constant 2 : i64
                %5 = arith.addi %c0_i64_3, %c2_i64_4 : i64
                %cst_5 = arith.constant 0.000000e+00 : f32
                %6 = tt.splat %cst_5 : f32 -> tensor<2xf32>
                %true_6 = arith.constant true
                %7 = tt.splat %true_6 : i1 -> tensor<2xi1>
                %8 = tt.make_range {end = 2 : i32, start = 0 : i32} : tensor<2xi32>
                %9 = tt.reshape %8 : tensor<2xi32> -> tensor<2xi32>
                %10 = arith.extsi %9 : tensor<2xi32> to tensor<2xi64>
                %11 = tt.broadcast %10 : tensor<2xi64> -> tensor<2xi64>
                %c2_i64_7 = arith.constant 2 : i64
                %12 = tt.splat %c2_i64_7 : i64 -> tensor<2xi64>
                %13 = arith.cmpi slt, %11, %12 : tensor<2xi64>
                %14 = arith.andi %7, %13 : tensor<2xi1>
                %15 = tt.splat %true : i1 -> tensor<2xi1>
                %16 = arith.andi %14, %15 : tensor<2xi1>
                %c0_i64_8 = arith.constant 0 : i64
                %17 = tt.splat %c0_i64_8 : i64 -> tensor<2xi64>
                %18 = tt.splat %c0_i64_1 : i64 -> tensor<2xi64>
                %19 = arith.addi %18, %11 : tensor<2xi64>
                %20 = tt.splat %4 : i64 -> tensor<2xi64>
                %21 = arith.cmpi slt, %19, %20 : tensor<2xi64>
                %22 = arith.andi %16, %21 : tensor<2xi1>
                %c2_i64_9 = arith.constant 2 : i64
                %23 = tt.splat %c2_i64_9 : i64 -> tensor<2xi64>
                %24 = arith.cmpi sge, %19, %17 : tensor<2xi64>
                %25 = arith.cmpi slt, %19, %23 : tensor<2xi64>
                %26 = arith.andi %24, %25 : tensor<2xi1>
                %27 = arith.andi %22, %26 : tensor<2xi1>
                %c0_i64_10 = arith.constant 0 : i64
                %28 = tt.splat %c0_i64_10 : i64 -> tensor<2xi64>
                %29 = arith.select %26, %19, %28 : tensor<2xi1>, tensor<2xi64>
                %c1_i64 = arith.constant 1 : i64
                %30 = tt.splat %c1_i64 : i64 -> tensor<2xi64>
                %31 = arith.muli %29, %30 : tensor<2xi64>
                %32 = arith.addi %28, %31 : tensor<2xi64>
                %33 = arith.select %27, %32, %28 : tensor<2xi1>, tensor<2xi64>
                %34 = tt.splat %arg0 : !tt.ptr<f32> -> tensor<2x!tt.ptr<f32>>
                %35 = tt.addptr %34, %33 : tensor<2x!tt.ptr<f32>>, tensor<2xi64>
                %36 = tt.load %35, %27, %6 : tensor<2x!tt.ptr<f32>>
                %37 = arith.addf %36, %36 : tensor<2xf32>
                %true_11 = arith.constant true
                %38 = tt.splat %true_11 : i1 -> tensor<2xi1>
                %39 = tt.make_range {end = 2 : i32, start = 0 : i32} : tensor<2xi32>
                %40 = tt.reshape %39 : tensor<2xi32> -> tensor<2xi32>
                %41 = arith.extsi %40 : tensor<2xi32> to tensor<2xi64>
                %42 = tt.broadcast %41 : tensor<2xi64> -> tensor<2xi64>
                %c2_i64_12 = arith.constant 2 : i64
                %43 = tt.splat %c2_i64_12 : i64 -> tensor<2xi64>
                %44 = arith.cmpi slt, %42, %43 : tensor<2xi64>
                %45 = arith.andi %38, %44 : tensor<2xi1>
                %46 = tt.splat %true : i1 -> tensor<2xi1>
                %47 = arith.andi %45, %46 : tensor<2xi1>
                %c0_i64_13 = arith.constant 0 : i64
                %48 = tt.splat %c0_i64_13 : i64 -> tensor<2xi64>
                %49 = tt.splat %c0_i64_0 : i64 -> tensor<2xi64>
                %50 = arith.addi %49, %42 : tensor<2xi64>
                %51 = tt.splat %2 : i64 -> tensor<2xi64>
                %52 = arith.cmpi slt, %50, %51 : tensor<2xi64>
                %53 = arith.andi %47, %52 : tensor<2xi1>
                %c2_i64_14 = arith.constant 2 : i64
                %54 = tt.splat %c2_i64_14 : i64 -> tensor<2xi64>
                %55 = arith.cmpi sge, %50, %48 : tensor<2xi64>
                %56 = arith.cmpi slt, %50, %54 : tensor<2xi64>
                %57 = arith.andi %55, %56 : tensor<2xi1>
                %58 = arith.andi %53, %57 : tensor<2xi1>
                %c0_i64_15 = arith.constant 0 : i64
                %59 = tt.splat %c0_i64_15 : i64 -> tensor<2xi64>
                %60 = arith.select %57, %50, %59 : tensor<2xi1>, tensor<2xi64>
                %c1_i64_16 = arith.constant 1 : i64
                %61 = tt.splat %c1_i64_16 : i64 -> tensor<2xi64>
                %62 = arith.muli %60, %61 : tensor<2xi64>
                %63 = arith.addi %59, %62 : tensor<2xi64>
                %64 = arith.select %58, %63, %59 : tensor<2xi1>, tensor<2xi64>
                %65 = tt.splat %arg1 : !tt.ptr<f32> -> tensor<2x!tt.ptr<f32>>
                %66 = tt.addptr %65, %64 : tensor<2x!tt.ptr<f32>>, tensor<2xi64>
                tt.store %66, %37, %58 {operand_segment_sizes = array<i32: 1, 1, 1>} : tensor<2x!tt.ptr<f32>>
                tt.return
              }
            }
        "},
        );
    }

    #[test]
    fn test_lower_promoted_condition_write() {
        // The condition yields the promoted value from both branches, and the first program stores zeros.
        let definition = zero_first::definition(&ArrayType::new_static(DataType::F32, [4])).unwrap();
        assert_eq!(
            definition.interpret(vec![Array::vector(vec![1f32, 2.0, 3.0, 4.0]).unwrap()], 1),
            Ok(vec![Array::vector(vec![0f32, 0.0, 3.0, 4.0]).unwrap()]),
        );

        assert_eq!(
            lowered_module(&definition),
            indoc! {"
            module {
              tt.func public @ryft_kernel(%arg0: !tt.ptr<f32>, %arg1: !tt.ptr<f32>) {
                %0 = tt.get_program_id x : i32
                %1 = arith.extsi %0 : i32 to i64
                %c2_i64 = arith.constant 2 : i64
                %2 = arith.remsi %1, %c2_i64 : i64
                %3 = arith.divsi %1, %c2_i64 : i64
                %true = arith.constant true
                %c0_i64 = arith.constant 0 : i64
                %c2_i64_0 = arith.constant 2 : i64
                %4 = arith.muli %2, %c2_i64_0 : i64
                %c2_i64_1 = arith.constant 2 : i64
                %5 = arith.addi %4, %c2_i64_1 : i64
                %cst = arith.constant 0.000000e+00 : f32
                %6 = tt.splat %cst : f32 -> tensor<2xf32>
                %c2_i64_2 = arith.constant 2 : i64
                %7 = arith.muli %2, %c2_i64_2 : i64
                %c2_i64_3 = arith.constant 2 : i64
                %8 = arith.addi %7, %c2_i64_3 : i64
                %c2_i64_4 = arith.constant 2 : i64
                %9 = arith.muli %2, %c2_i64_4 : i64
                %c2_i64_5 = arith.constant 2 : i64
                %10 = arith.addi %9, %c2_i64_5 : i64
                %c0_i64_6 = arith.constant 0 : i64
                %cst_7 = arith.constant 0.000000e+00 : f32
                %11 = tt.splat %cst_7 : f32 -> tensor<2xf32>
                %true_8 = arith.constant true
                %12 = tt.splat %true_8 : i1 -> tensor<2xi1>
                %13 = tt.make_range {end = 2 : i32, start = 0 : i32} : tensor<2xi32>
                %14 = tt.reshape %13 : tensor<2xi32> -> tensor<2xi32>
                %15 = arith.extsi %14 : tensor<2xi32> to tensor<2xi64>
                %16 = tt.broadcast %15 : tensor<2xi64> -> tensor<2xi64>
                %c2_i64_9 = arith.constant 2 : i64
                %17 = tt.splat %c2_i64_9 : i64 -> tensor<2xi64>
                %18 = arith.cmpi slt, %16, %17 : tensor<2xi64>
                %19 = arith.andi %12, %18 : tensor<2xi1>
                %20 = tt.splat %true : i1 -> tensor<2xi1>
                %21 = arith.andi %19, %20 : tensor<2xi1>
                %c0_i64_10 = arith.constant 0 : i64
                %22 = tt.splat %c0_i64_10 : i64 -> tensor<2xi64>
                %23 = tt.splat %7 : i64 -> tensor<2xi64>
                %24 = arith.addi %23, %16 : tensor<2xi64>
                %25 = tt.splat %8 : i64 -> tensor<2xi64>
                %26 = arith.cmpi slt, %24, %25 : tensor<2xi64>
                %27 = arith.andi %21, %26 : tensor<2xi1>
                %c4_i64 = arith.constant 4 : i64
                %28 = tt.splat %c4_i64 : i64 -> tensor<2xi64>
                %29 = arith.cmpi sge, %24, %22 : tensor<2xi64>
                %30 = arith.cmpi slt, %24, %28 : tensor<2xi64>
                %31 = arith.andi %29, %30 : tensor<2xi1>
                %32 = arith.andi %27, %31 : tensor<2xi1>
                %c0_i64_11 = arith.constant 0 : i64
                %33 = tt.splat %c0_i64_11 : i64 -> tensor<2xi64>
                %34 = arith.select %31, %24, %33 : tensor<2xi1>, tensor<2xi64>
                %c1_i64 = arith.constant 1 : i64
                %35 = tt.splat %c1_i64 : i64 -> tensor<2xi64>
                %36 = arith.muli %34, %35 : tensor<2xi64>
                %37 = arith.addi %33, %36 : tensor<2xi64>
                %38 = arith.select %32, %37, %33 : tensor<2xi1>, tensor<2xi64>
                %39 = tt.splat %arg0 : !tt.ptr<f32> -> tensor<2x!tt.ptr<f32>>
                %40 = tt.addptr %39, %38 : tensor<2x!tt.ptr<f32>>, tensor<2xi64>
                %41 = tt.load %40, %32, %11 : tensor<2x!tt.ptr<f32>>
                %42 = arith.cmpi eq, %2, %c0_i64_6 : i64
                %43 = scf.if %42 -> (tensor<2xf32>) {
                  %cst_18 = arith.constant 0.000000e+00 : f32
                  %73 = tt.splat %cst_18 : f32 -> tensor<2xf32>
                  scf.yield %73 : tensor<2xf32>
                } else {
                  scf.yield %41 : tensor<2xf32>
                }
                %true_12 = arith.constant true
                %44 = tt.splat %true_12 : i1 -> tensor<2xi1>
                %45 = tt.make_range {end = 2 : i32, start = 0 : i32} : tensor<2xi32>
                %46 = tt.reshape %45 : tensor<2xi32> -> tensor<2xi32>
                %47 = arith.extsi %46 : tensor<2xi32> to tensor<2xi64>
                %48 = tt.broadcast %47 : tensor<2xi64> -> tensor<2xi64>
                %c2_i64_13 = arith.constant 2 : i64
                %49 = tt.splat %c2_i64_13 : i64 -> tensor<2xi64>
                %50 = arith.cmpi slt, %48, %49 : tensor<2xi64>
                %51 = arith.andi %44, %50 : tensor<2xi1>
                %52 = tt.splat %true : i1 -> tensor<2xi1>
                %53 = arith.andi %51, %52 : tensor<2xi1>
                %c0_i64_14 = arith.constant 0 : i64
                %54 = tt.splat %c0_i64_14 : i64 -> tensor<2xi64>
                %55 = tt.splat %4 : i64 -> tensor<2xi64>
                %56 = arith.addi %55, %48 : tensor<2xi64>
                %57 = tt.splat %5 : i64 -> tensor<2xi64>
                %58 = arith.cmpi slt, %56, %57 : tensor<2xi64>
                %59 = arith.andi %53, %58 : tensor<2xi1>
                %c4_i64_15 = arith.constant 4 : i64
                %60 = tt.splat %c4_i64_15 : i64 -> tensor<2xi64>
                %61 = arith.cmpi sge, %56, %54 : tensor<2xi64>
                %62 = arith.cmpi slt, %56, %60 : tensor<2xi64>
                %63 = arith.andi %61, %62 : tensor<2xi1>
                %64 = arith.andi %59, %63 : tensor<2xi1>
                %c0_i64_16 = arith.constant 0 : i64
                %65 = tt.splat %c0_i64_16 : i64 -> tensor<2xi64>
                %66 = arith.select %63, %56, %65 : tensor<2xi1>, tensor<2xi64>
                %c1_i64_17 = arith.constant 1 : i64
                %67 = tt.splat %c1_i64_17 : i64 -> tensor<2xi64>
                %68 = arith.muli %66, %67 : tensor<2xi64>
                %69 = arith.addi %65, %68 : tensor<2xi64>
                %70 = arith.select %64, %69, %65 : tensor<2xi1>, tensor<2xi64>
                %71 = tt.splat %arg1 : !tt.ptr<f32> -> tensor<2x!tt.ptr<f32>>
                %72 = tt.addptr %71, %70 : tensor<2x!tt.ptr<f32>>, tensor<2xi64>
                tt.store %72, %43, %64 {operand_segment_sizes = array<i32: 1, 1, 1>} : tensor<2x!tt.ptr<f32>>
                tt.return
              }
            }
        "},
        );
    }

    #[test]
    fn test_lower_promoted_read_write_accumulation() {
        // The read-write total is loaded once before the sequential loop, accumulates every input window in the loop,
        // and is stored once after it.
        let r#type = ArrayType::new_static(DataType::F32, [2]);
        let definition = accumulate_windows::definition(&ArrayType::new_static(DataType::F32, [4]), &r#type).unwrap();
        assert_eq!(
            definition.interpret(
                vec![Array::vector(vec![1f32, 2.0, 3.0, 4.0]).unwrap(), Array::vector(vec![10f32, 20.0]).unwrap()],
                1,
            ),
            Ok(vec![Array::vector(vec![14f32, 26.0]).unwrap()]),
        );

        assert_eq!(
            lowered_module(&definition),
            indoc! {"
            module {
              tt.func public @ryft_kernel(%arg0: !tt.ptr<f32>, %arg1: !tt.ptr<f32>) {
                %0 = tt.get_program_id x : i32
                %1 = arith.extsi %0 : i32 to i64
                %true = arith.constant true
                %c0_i64 = arith.constant 0 : i64
                %c0_i64_0 = arith.constant 0 : i64
                %c2_i64 = arith.constant 2 : i64
                %2 = arith.addi %c0_i64_0, %c2_i64 : i64
                %cst = arith.constant 0.000000e+00 : f32
                %3 = tt.splat %cst : f32 -> tensor<2xf32>
                %true_1 = arith.constant true
                %4 = tt.splat %true_1 : i1 -> tensor<2xi1>
                %5 = tt.make_range {end = 2 : i32, start = 0 : i32} : tensor<2xi32>
                %6 = tt.reshape %5 : tensor<2xi32> -> tensor<2xi32>
                %7 = arith.extsi %6 : tensor<2xi32> to tensor<2xi64>
                %8 = tt.broadcast %7 : tensor<2xi64> -> tensor<2xi64>
                %c2_i64_2 = arith.constant 2 : i64
                %9 = tt.splat %c2_i64_2 : i64 -> tensor<2xi64>
                %10 = arith.cmpi slt, %8, %9 : tensor<2xi64>
                %11 = arith.andi %4, %10 : tensor<2xi1>
                %12 = tt.splat %true : i1 -> tensor<2xi1>
                %13 = arith.andi %11, %12 : tensor<2xi1>
                %c0_i64_3 = arith.constant 0 : i64
                %14 = tt.splat %c0_i64_3 : i64 -> tensor<2xi64>
                %15 = tt.splat %c0_i64_0 : i64 -> tensor<2xi64>
                %16 = arith.addi %15, %8 : tensor<2xi64>
                %17 = tt.splat %2 : i64 -> tensor<2xi64>
                %18 = arith.cmpi slt, %16, %17 : tensor<2xi64>
                %19 = arith.andi %13, %18 : tensor<2xi1>
                %c2_i64_4 = arith.constant 2 : i64
                %20 = tt.splat %c2_i64_4 : i64 -> tensor<2xi64>
                %21 = arith.cmpi sge, %16, %14 : tensor<2xi64>
                %22 = arith.cmpi slt, %16, %20 : tensor<2xi64>
                %23 = arith.andi %21, %22 : tensor<2xi1>
                %24 = arith.andi %19, %23 : tensor<2xi1>
                %c0_i64_5 = arith.constant 0 : i64
                %25 = tt.splat %c0_i64_5 : i64 -> tensor<2xi64>
                %26 = arith.select %23, %16, %25 : tensor<2xi1>, tensor<2xi64>
                %c1_i64 = arith.constant 1 : i64
                %27 = tt.splat %c1_i64 : i64 -> tensor<2xi64>
                %28 = arith.muli %26, %27 : tensor<2xi64>
                %29 = arith.addi %25, %28 : tensor<2xi64>
                %30 = arith.select %24, %29, %25 : tensor<2xi1>, tensor<2xi64>
                %31 = tt.splat %arg1 : !tt.ptr<f32> -> tensor<2x!tt.ptr<f32>>
                %32 = tt.addptr %31, %30 : tensor<2x!tt.ptr<f32>>, tensor<2xi64>
                %33 = tt.load %32, %24, %3 : tensor<2x!tt.ptr<f32>>
                %c0_i64_6 = arith.constant 0 : i64
                %c2_i64_7 = arith.constant 2 : i64
                %c1_i64_8 = arith.constant 1 : i64
                %34 = scf.for %arg2 = %c0_i64_6 to %c2_i64_7 step %c1_i64_8 iter_args(%arg3 = %33) -> (tensor<2xf32>)  \
                    : i64 {
                  %c2_i64_15 = arith.constant 2 : i64
                  %64 = arith.muli %arg2, %c2_i64_15 : i64
                  %c2_i64_16 = arith.constant 2 : i64
                  %65 = arith.addi %64, %c2_i64_16 : i64
                  %c0_i64_17 = arith.constant 0 : i64
                  %c2_i64_18 = arith.constant 2 : i64
                  %66 = arith.addi %c0_i64_17, %c2_i64_18 : i64
                  %cst_19 = arith.constant 0.000000e+00 : f32
                  %67 = tt.splat %cst_19 : f32 -> tensor<2xf32>
                  %true_20 = arith.constant true
                  %68 = tt.splat %true_20 : i1 -> tensor<2xi1>
                  %69 = tt.make_range {end = 2 : i32, start = 0 : i32} : tensor<2xi32>
                  %70 = tt.reshape %69 : tensor<2xi32> -> tensor<2xi32>
                  %71 = arith.extsi %70 : tensor<2xi32> to tensor<2xi64>
                  %72 = tt.broadcast %71 : tensor<2xi64> -> tensor<2xi64>
                  %c2_i64_21 = arith.constant 2 : i64
                  %73 = tt.splat %c2_i64_21 : i64 -> tensor<2xi64>
                  %74 = arith.cmpi slt, %72, %73 : tensor<2xi64>
                  %75 = arith.andi %68, %74 : tensor<2xi1>
                  %76 = tt.splat %true : i1 -> tensor<2xi1>
                  %77 = arith.andi %75, %76 : tensor<2xi1>
                  %c0_i64_22 = arith.constant 0 : i64
                  %78 = tt.splat %c0_i64_22 : i64 -> tensor<2xi64>
                  %79 = tt.splat %64 : i64 -> tensor<2xi64>
                  %80 = arith.addi %79, %72 : tensor<2xi64>
                  %81 = tt.splat %65 : i64 -> tensor<2xi64>
                  %82 = arith.cmpi slt, %80, %81 : tensor<2xi64>
                  %83 = arith.andi %77, %82 : tensor<2xi1>
                  %c4_i64 = arith.constant 4 : i64
                  %84 = tt.splat %c4_i64 : i64 -> tensor<2xi64>
                  %85 = arith.cmpi sge, %80, %78 : tensor<2xi64>
                  %86 = arith.cmpi slt, %80, %84 : tensor<2xi64>
                  %87 = arith.andi %85, %86 : tensor<2xi1>
                  %88 = arith.andi %83, %87 : tensor<2xi1>
                  %c0_i64_23 = arith.constant 0 : i64
                  %89 = tt.splat %c0_i64_23 : i64 -> tensor<2xi64>
                  %90 = arith.select %87, %80, %89 : tensor<2xi1>, tensor<2xi64>
                  %c1_i64_24 = arith.constant 1 : i64
                  %91 = tt.splat %c1_i64_24 : i64 -> tensor<2xi64>
                  %92 = arith.muli %90, %91 : tensor<2xi64>
                  %93 = arith.addi %89, %92 : tensor<2xi64>
                  %94 = arith.select %88, %93, %89 : tensor<2xi1>, tensor<2xi64>
                  %95 = tt.splat %arg0 : !tt.ptr<f32> -> tensor<2x!tt.ptr<f32>>
                  %96 = tt.addptr %95, %94 : tensor<2x!tt.ptr<f32>>, tensor<2xi64>
                  %97 = tt.load %96, %88, %67 : tensor<2x!tt.ptr<f32>>
                  %98 = arith.addf %arg3, %97 : tensor<2xf32>
                  scf.yield %98 : tensor<2xf32>
                }
                %true_9 = arith.constant true
                %35 = tt.splat %true_9 : i1 -> tensor<2xi1>
                %36 = tt.make_range {end = 2 : i32, start = 0 : i32} : tensor<2xi32>
                %37 = tt.reshape %36 : tensor<2xi32> -> tensor<2xi32>
                %38 = arith.extsi %37 : tensor<2xi32> to tensor<2xi64>
                %39 = tt.broadcast %38 : tensor<2xi64> -> tensor<2xi64>
                %c2_i64_10 = arith.constant 2 : i64
                %40 = tt.splat %c2_i64_10 : i64 -> tensor<2xi64>
                %41 = arith.cmpi slt, %39, %40 : tensor<2xi64>
                %42 = arith.andi %35, %41 : tensor<2xi1>
                %43 = tt.splat %true : i1 -> tensor<2xi1>
                %44 = arith.andi %42, %43 : tensor<2xi1>
                %c0_i64_11 = arith.constant 0 : i64
                %45 = tt.splat %c0_i64_11 : i64 -> tensor<2xi64>
                %46 = tt.splat %c0_i64_0 : i64 -> tensor<2xi64>
                %47 = arith.addi %46, %39 : tensor<2xi64>
                %48 = tt.splat %2 : i64 -> tensor<2xi64>
                %49 = arith.cmpi slt, %47, %48 : tensor<2xi64>
                %50 = arith.andi %44, %49 : tensor<2xi1>
                %c2_i64_12 = arith.constant 2 : i64
                %51 = tt.splat %c2_i64_12 : i64 -> tensor<2xi64>
                %52 = arith.cmpi sge, %47, %45 : tensor<2xi64>
                %53 = arith.cmpi slt, %47, %51 : tensor<2xi64>
                %54 = arith.andi %52, %53 : tensor<2xi1>
                %55 = arith.andi %50, %54 : tensor<2xi1>
                %c0_i64_13 = arith.constant 0 : i64
                %56 = tt.splat %c0_i64_13 : i64 -> tensor<2xi64>
                %57 = arith.select %54, %47, %56 : tensor<2xi1>, tensor<2xi64>
                %c1_i64_14 = arith.constant 1 : i64
                %58 = tt.splat %c1_i64_14 : i64 -> tensor<2xi64>
                %59 = arith.muli %57, %58 : tensor<2xi64>
                %60 = arith.addi %56, %59 : tensor<2xi64>
                %61 = arith.select %55, %60, %56 : tensor<2xi1>, tensor<2xi64>
                %62 = tt.splat %arg1 : !tt.ptr<f32> -> tensor<2x!tt.ptr<f32>>
                %63 = tt.addptr %62, %61 : tensor<2x!tt.ptr<f32>>, tensor<2xi64>
                tt.store %63, %34, %55 {operand_segment_sizes = array<i32: 1, 1, 1>} : tensor<2x!tt.ptr<f32>>
                tt.return
              }
            }
        "},
        );
    }

    #[test]
    fn test_lower_promoted_read_write_loop() {
        // The induction variable supplies the index, so the promoted window is the only loop carry.
        let definition = double_repeatedly::definition(&ArrayType::new_static(DataType::F32, [2])).unwrap();
        assert_eq!(
            definition.interpret(vec![Array::vector(vec![1f32, 2.0]).unwrap()], 1),
            Ok(vec![Array::vector(vec![4f32, 8.0]).unwrap()]),
        );

        assert_eq!(
            lowered_module(&definition),
            indoc! {"
            module {
              tt.func public @ryft_kernel(%arg0: !tt.ptr<f32>) {
                %0 = tt.get_program_id x : i32
                %1 = arith.extsi %0 : i32 to i64
                %true = arith.constant true
                %c0_i64 = arith.constant 0 : i64
                %c0_i64_0 = arith.constant 0 : i64
                %c2_i64 = arith.constant 2 : i64
                %2 = arith.addi %c0_i64_0, %c2_i64 : i64
                %cst = arith.constant 0.000000e+00 : f32
                %3 = tt.splat %cst : f32 -> tensor<2xf32>
                %true_1 = arith.constant true
                %4 = tt.splat %true_1 : i1 -> tensor<2xi1>
                %5 = tt.make_range {end = 2 : i32, start = 0 : i32} : tensor<2xi32>
                %6 = tt.reshape %5 : tensor<2xi32> -> tensor<2xi32>
                %7 = arith.extsi %6 : tensor<2xi32> to tensor<2xi64>
                %8 = tt.broadcast %7 : tensor<2xi64> -> tensor<2xi64>
                %c2_i64_2 = arith.constant 2 : i64
                %9 = tt.splat %c2_i64_2 : i64 -> tensor<2xi64>
                %10 = arith.cmpi slt, %8, %9 : tensor<2xi64>
                %11 = arith.andi %4, %10 : tensor<2xi1>
                %12 = tt.splat %true : i1 -> tensor<2xi1>
                %13 = arith.andi %11, %12 : tensor<2xi1>
                %c0_i64_3 = arith.constant 0 : i64
                %14 = tt.splat %c0_i64_3 : i64 -> tensor<2xi64>
                %15 = tt.splat %c0_i64_0 : i64 -> tensor<2xi64>
                %16 = arith.addi %15, %8 : tensor<2xi64>
                %17 = tt.splat %2 : i64 -> tensor<2xi64>
                %18 = arith.cmpi slt, %16, %17 : tensor<2xi64>
                %19 = arith.andi %13, %18 : tensor<2xi1>
                %c2_i64_4 = arith.constant 2 : i64
                %20 = tt.splat %c2_i64_4 : i64 -> tensor<2xi64>
                %21 = arith.cmpi sge, %16, %14 : tensor<2xi64>
                %22 = arith.cmpi slt, %16, %20 : tensor<2xi64>
                %23 = arith.andi %21, %22 : tensor<2xi1>
                %24 = arith.andi %19, %23 : tensor<2xi1>
                %c0_i64_5 = arith.constant 0 : i64
                %25 = tt.splat %c0_i64_5 : i64 -> tensor<2xi64>
                %26 = arith.select %23, %16, %25 : tensor<2xi1>, tensor<2xi64>
                %c1_i64 = arith.constant 1 : i64
                %27 = tt.splat %c1_i64 : i64 -> tensor<2xi64>
                %28 = arith.muli %26, %27 : tensor<2xi64>
                %29 = arith.addi %25, %28 : tensor<2xi64>
                %30 = arith.select %24, %29, %25 : tensor<2xi1>, tensor<2xi64>
                %31 = tt.splat %arg0 : !tt.ptr<f32> -> tensor<2x!tt.ptr<f32>>
                %32 = tt.addptr %31, %30 : tensor<2x!tt.ptr<f32>>, tensor<2xi64>
                %33 = tt.load %32, %24, %3 : tensor<2x!tt.ptr<f32>>
                %c0_i64_6 = arith.constant 0 : i64
                %c2_i64_7 = arith.constant 2 : i64
                %34 = arith.addi %c0_i64_6, %c2_i64_7 : i64
                %c0_i64_8 = arith.constant 0 : i64
                %c0_i64_9 = arith.constant 0 : i64
                %c2_i64_10 = arith.constant 2 : i64
                %c1_i64_11 = arith.constant 1 : i64
                %35 = scf.for %arg1 = %c0_i64_9 to %c2_i64_10 step %c1_i64_11 iter_args(%arg2 = %33) -> \
                    (tensor<2xf32>)  : i64 {
                  %c1_i64_18 = arith.constant 1 : i64
                  %65 = arith.addf %arg2, %arg2 : tensor<2xf32>
                  %66 = arith.addi %arg1, %c1_i64_18 : i64
                  scf.yield %65 : tensor<2xf32>
                }
                %true_12 = arith.constant true
                %36 = tt.splat %true_12 : i1 -> tensor<2xi1>
                %37 = tt.make_range {end = 2 : i32, start = 0 : i32} : tensor<2xi32>
                %38 = tt.reshape %37 : tensor<2xi32> -> tensor<2xi32>
                %39 = arith.extsi %38 : tensor<2xi32> to tensor<2xi64>
                %40 = tt.broadcast %39 : tensor<2xi64> -> tensor<2xi64>
                %c2_i64_13 = arith.constant 2 : i64
                %41 = tt.splat %c2_i64_13 : i64 -> tensor<2xi64>
                %42 = arith.cmpi slt, %40, %41 : tensor<2xi64>
                %43 = arith.andi %36, %42 : tensor<2xi1>
                %44 = tt.splat %true : i1 -> tensor<2xi1>
                %45 = arith.andi %43, %44 : tensor<2xi1>
                %c0_i64_14 = arith.constant 0 : i64
                %46 = tt.splat %c0_i64_14 : i64 -> tensor<2xi64>
                %47 = tt.splat %c0_i64_0 : i64 -> tensor<2xi64>
                %48 = arith.addi %47, %40 : tensor<2xi64>
                %49 = tt.splat %2 : i64 -> tensor<2xi64>
                %50 = arith.cmpi slt, %48, %49 : tensor<2xi64>
                %51 = arith.andi %45, %50 : tensor<2xi1>
                %c2_i64_15 = arith.constant 2 : i64
                %52 = tt.splat %c2_i64_15 : i64 -> tensor<2xi64>
                %53 = arith.cmpi sge, %48, %46 : tensor<2xi64>
                %54 = arith.cmpi slt, %48, %52 : tensor<2xi64>
                %55 = arith.andi %53, %54 : tensor<2xi1>
                %56 = arith.andi %51, %55 : tensor<2xi1>
                %c0_i64_16 = arith.constant 0 : i64
                %57 = tt.splat %c0_i64_16 : i64 -> tensor<2xi64>
                %58 = arith.select %55, %48, %57 : tensor<2xi1>, tensor<2xi64>
                %c1_i64_17 = arith.constant 1 : i64
                %59 = tt.splat %c1_i64_17 : i64 -> tensor<2xi64>
                %60 = arith.muli %58, %59 : tensor<2xi64>
                %61 = arith.addi %57, %60 : tensor<2xi64>
                %62 = arith.select %56, %61, %57 : tensor<2xi1>, tensor<2xi64>
                %63 = tt.splat %arg0 : !tt.ptr<f32> -> tensor<2x!tt.ptr<f32>>
                %64 = tt.addptr %63, %62 : tensor<2x!tt.ptr<f32>>, tensor<2xi64>
                tt.store %64, %35, %56 {operand_segment_sizes = array<i32: 1, 1, 1>} : tensor<2x!tt.ptr<f32>>
                tt.return
              }
            }
        "},
        );
    }

    #[test]
    fn test_lower_rejects_partial_promoted_windows() {
        // Only whole windows are promoted, so the second write of the output through a slice keeps its reason.
        let definition = overwrite_first::definition(&ArrayType::new_static(DataType::F32, [2])).unwrap();
        assert_eq!(
            rejection(&definition),
            (
                "reference_write",
                "repeated writes of one window need a CTA barrier outside the supported access pattern".to_owned(),
            ),
        );
    }

    #[test]
    fn test_lower_read_written_slice() {
        let definition = read_written_slice::definition(&ArrayType::new_static(DataType::F32, [256])).unwrap();
        let verified = definition.verify().unwrap();
        let ordering = validate_memory_ordering(&verified).unwrap();
        assert!(ordering.promotions.is_empty());
        assert_eq!(ordering.barriers_before.len(), 1);

        let context = Context::new();
        let lowered = lower(&context, &verified, &Options::default(), &KernelSchedule::default());
        if DialectHandle::triton_ttg().is_err() {
            assert!(matches!(lowered.map_err(Error::into_cause),
                Err(Error::Unsupported { operation: "reference_read", reason })
                if reason == "the linked native archive lacks TritonGPU barriers"));
            return;
        }
        let module = lowered.unwrap().module.to_string();
        assert_eq!(module.matches("ttg.barrier").count(), 1);
        assert!(module.find("tt.store").unwrap() < module.find("ttg.barrier").unwrap());
        assert!(module.find("ttg.barrier").unwrap() < module.rfind("tt.load").unwrap());
    }

    #[cfg(any(feature = "cuda", feature = "rocm"))]
    #[test]
    fn test_lower_read_written_slice_native() {
        if var("RYFT_RUN_TRITON_COMPILER_TESTS").ok().as_deref() != Some("1") {
            return;
        }
        let definition = read_written_slice::definition(&ArrayType::new_static(DataType::F32, [256])).unwrap();
        let kernel = definition.verify().unwrap();
        let compiler = Compiler::new();
        let options = Options::default();
        for stages in [1, 2, 3] {
            let schedule = KernelSchedule::default().with_pipeline_stages(NonZeroUsize::new(stages).unwrap());
            for target in native_targets() {
                let compiled = compiler.compile(&kernel, &target, &options, &schedule).unwrap();
                match compiled.artifact() {
                    #[cfg(feature = "cuda")]
                    Artifact::Cuda(artifact) => {
                        let ptx = from_utf8(artifact.bytes()).unwrap();
                        assert!(ptx.contains("bar.sync") || ptx.contains("barrier.sync"));
                    }
                    #[cfg(feature = "rocm")]
                    Artifact::Rocm(artifact) => assert_eq!(artifact.parameter_count(), 3),
                }
            }
        }
    }

    #[test]
    fn test_lower_rejects_carried_windows() {
        // The output window repeats along the outer sequential axis but changes along the inner one, so no SSA value
        // can hold it across the outer loop, and the stores of two of its steps could land in either order.
        let definition = repeated_copy::definition(&ArrayType::new_static(DataType::F32, [4])).unwrap();
        assert_eq!(
            rejection(&definition),
            (
                "kernel_call",
                "windows that repeat along a sequential grid axis need a CTA barrier outside the supported \
                 access pattern"
                    .to_owned(),
            ),
        );
    }

    #[test]
    fn test_lower_rejects_partial_read_write_windows() {
        let definition = update_first::definition(&ArrayType::new_static(DataType::F32, [2])).unwrap();
        assert_eq!(
            rejection(&definition),
            ("reference_read", "read-write parameters must be accessed through their whole window".to_owned()),
        );
    }

    #[test]
    fn test_lower_rejects_read_write_values_reaching_other_writes() {
        // Another thread may load an element of `values` after the store of `values` overwrites it and copy that new
        // value into `output`. Promoting `values` for its read after a write leaves one entry load and one exit store,
        // which are just as unordered.
        let r#type = ArrayType::new_static(DataType::F32, [2]);
        let reason = (
            "reference_write",
            "values read from a read-write parameter may reach memory only elementwise through its own write"
                .to_owned(),
        );
        assert_eq!(rejection(&copy_then_update::definition(&r#type).unwrap()), reason);
        assert_eq!(rejection(&read_after_write::definition(&r#type).unwrap()), reason);
    }

    #[test]
    fn test_lower_rejects_read_write_values_entering_control_flow() {
        // The value read before the loop enters it as a carry, and values read from a read-write parameter may not
        // cross region boundaries.
        let definition = double_before_loop::definition(&ArrayType::new_static(DataType::F32, [2])).unwrap();
        assert_eq!(
            rejection(&definition),
            (
                "while",
                "values read from a read-write parameter may reach memory only elementwise through its own write"
                    .to_owned(),
            ),
        );
    }

    #[test]
    fn test_lower_rejects_half_precision_atomic_addition() {
        #[kernel(crate = "ryft_kernels")]
        fn update(
            #[input(data_type = F16, rank = 1)] input: &Array,
            #[inout(data_type = F16, rank = 1)] state: &mut Array,
        ) {
            let tiles = state.tiles([4]);
            tiles.atomic_accumulate([0], input.load());
        }

        let array = ArrayType::new_static(DataType::F16, [4]);
        let definition = update::definition(&array, &array).unwrap();
        assert_eq!(
            rejection(&definition),
            ("tile_store", "atomic additions require F32, I32 or U32 elements".to_owned())
        );
    }

    #[test]
    fn test_lower_rejects_mixed_atomic_accesses() {
        let definition = read_atomic_total::definition(
            &ArrayType::new_static(DataType::F32, [2]),
            &ArrayType::scalar(DataType::F32),
        )
        .unwrap();
        assert_eq!(
            rejection(&definition),
            (
                "kernel_call",
                "atomic and other accesses of one parameter need a CTA barrier outside the supported access pattern"
                    .to_owned(),
            ),
        );
    }

    #[test]
    fn test_lower_rejects_boundary_assertions() {
        // Coordinate product `c * (1 - c)` on `{0, 1}` always evaluates to zero when enumerated, yet its non-affine
        // window start carries a boundary assertion that lowering rejects both alone and alongside a body assertion.
        for body_assertion in [false, true] {
            let coordinate = MappingExpression::GridCoordinate(0);
            let call = KernelCallOperation::from_windows(
                Grid::new(vec![GridAxis::sequential(2usize)]).unwrap(),
                vec![(
                    ArrayType::new_static(DataType::F32, [2]),
                    KernelParameterAccess::ReadWrite,
                    ParameterWindow::ElementStarts {
                        block_shape: vec![2],
                        boundary: BoundaryPolicy::InBounds,
                        starts: vec![coordinate.clone() * (MappingExpression::Constant(1) - coordinate)],
                    },
                )],
                vec![],
            )
            .unwrap();

            let definition: KernelDefinition = KernelDefinition::trace(call, |(references, _)| {
                let context = references[0].context();
                if body_assertion {
                    let scalar = context.lift(ArrayIrValue::Array(Array::scalar(1i32)?))?;
                    context.bind(
                        ArrayIrOperation::DimensionFromScalar(DimensionFromScalarOperation::new(DimensionType::new(
                            "extent",
                            DimensionBounds::new(0, Some(4))?,
                        ))),
                        vec![],
                        &[scalar],
                    )?;
                }
                references[0].write(&references[0].read()?)
            })
            .unwrap();

            let verified = definition.verify().unwrap();
            assert_eq!(verified.call_effect_classes(), EffectClasses::single(EffectClass::OrderedAssertion));
            assert_eq!(definition.body().effects().classes().contains(EffectClass::OrderedAssertion), body_assertion,);
            assert_eq!(
                rejection(&definition),
                (
                    "kernel_call",
                    "runtime checks in grid or block mappings require native failure propagation".to_owned(),
                ),
            );
        }
    }

    #[test]
    fn test_lower_tile_load() {
        // A masked window at element 3 of `[3, 5, 7, 9]` loads its valid element and takes the padding value for the
        // element beyond the source view.
        let source = Array::vector(vec![3f32, 5.0, 7.0, 9.0]).unwrap();
        let definition = tile_load_definition(BoundaryPolicy::Masked, 3, vec![]);
        assert_eq!(definition.interpret(vec![source.clone()], 1), Ok(vec![Array::vector(vec![9f32, -1.0]).unwrap()]));

        assert_eq!(
            lowered_module(&definition),
            indoc! {"
            module {
              tt.func public @ryft_kernel(%arg0: !tt.ptr<f32>, %arg1: !tt.ptr<f32>) {
                %0 = tt.get_program_id x : i32
                %1 = arith.extsi %0 : i32 to i64
                %true = arith.constant true
                %c0_i64 = arith.constant 0 : i64
                %c4_i64 = arith.constant 4 : i64
                %2 = arith.addi %c0_i64, %c4_i64 : i64
                %c0_i64_0 = arith.constant 0 : i64
                %c2_i64 = arith.constant 2 : i64
                %3 = arith.addi %c0_i64_0, %c2_i64 : i64
                %c3_i64 = arith.constant 3 : i64
                %c-1082130432_i32 = arith.constant -1082130432 : i32
                %4 = arith.bitcast %c-1082130432_i32 : i32 to f32
                %5 = arith.addi %c0_i64, %c3_i64 : i64
                %6 = tt.splat %4 : f32 -> tensor<2xf32>
                %true_1 = arith.constant true
                %7 = tt.splat %true_1 : i1 -> tensor<2xi1>
                %8 = tt.make_range {end = 2 : i32, start = 0 : i32} : tensor<2xi32>
                %9 = tt.reshape %8 : tensor<2xi32> -> tensor<2xi32>
                %10 = arith.extsi %9 : tensor<2xi32> to tensor<2xi64>
                %11 = tt.broadcast %10 : tensor<2xi64> -> tensor<2xi64>
                %c2_i64_2 = arith.constant 2 : i64
                %12 = tt.splat %c2_i64_2 : i64 -> tensor<2xi64>
                %13 = arith.cmpi slt, %11, %12 : tensor<2xi64>
                %14 = arith.andi %7, %13 : tensor<2xi1>
                %15 = tt.splat %true : i1 -> tensor<2xi1>
                %16 = arith.andi %14, %15 : tensor<2xi1>
                %c0_i64_3 = arith.constant 0 : i64
                %17 = tt.splat %c0_i64_3 : i64 -> tensor<2xi64>
                %18 = tt.splat %5 : i64 -> tensor<2xi64>
                %19 = arith.addi %18, %11 : tensor<2xi64>
                %20 = tt.splat %2 : i64 -> tensor<2xi64>
                %21 = arith.cmpi slt, %19, %20 : tensor<2xi64>
                %22 = arith.andi %16, %21 : tensor<2xi1>
                %c4_i64_4 = arith.constant 4 : i64
                %23 = tt.splat %c4_i64_4 : i64 -> tensor<2xi64>
                %24 = arith.cmpi sge, %19, %17 : tensor<2xi64>
                %25 = arith.cmpi slt, %19, %23 : tensor<2xi64>
                %26 = arith.andi %24, %25 : tensor<2xi1>
                %27 = arith.andi %22, %26 : tensor<2xi1>
                %c0_i64_5 = arith.constant 0 : i64
                %28 = tt.splat %c0_i64_5 : i64 -> tensor<2xi64>
                %29 = arith.select %26, %19, %28 : tensor<2xi1>, tensor<2xi64>
                %c1_i64 = arith.constant 1 : i64
                %30 = tt.splat %c1_i64 : i64 -> tensor<2xi64>
                %31 = arith.muli %29, %30 : tensor<2xi64>
                %32 = arith.addi %28, %31 : tensor<2xi64>
                %33 = arith.select %27, %32, %28 : tensor<2xi1>, tensor<2xi64>
                %34 = tt.splat %arg0 : !tt.ptr<f32> -> tensor<2x!tt.ptr<f32>>
                %35 = tt.addptr %34, %33 : tensor<2x!tt.ptr<f32>>, tensor<2xi64>
                %36 = tt.load %35, %27, %6 : tensor<2x!tt.ptr<f32>>
                %true_6 = arith.constant true
                %37 = tt.splat %true_6 : i1 -> tensor<2xi1>
                %38 = tt.make_range {end = 2 : i32, start = 0 : i32} : tensor<2xi32>
                %39 = tt.reshape %38 : tensor<2xi32> -> tensor<2xi32>
                %40 = arith.extsi %39 : tensor<2xi32> to tensor<2xi64>
                %41 = tt.broadcast %40 : tensor<2xi64> -> tensor<2xi64>
                %c2_i64_7 = arith.constant 2 : i64
                %42 = tt.splat %c2_i64_7 : i64 -> tensor<2xi64>
                %43 = arith.cmpi slt, %41, %42 : tensor<2xi64>
                %44 = arith.andi %37, %43 : tensor<2xi1>
                %45 = tt.splat %true : i1 -> tensor<2xi1>
                %46 = arith.andi %44, %45 : tensor<2xi1>
                %c0_i64_8 = arith.constant 0 : i64
                %47 = tt.splat %c0_i64_8 : i64 -> tensor<2xi64>
                %48 = tt.splat %c0_i64_0 : i64 -> tensor<2xi64>
                %49 = arith.addi %48, %41 : tensor<2xi64>
                %50 = tt.splat %3 : i64 -> tensor<2xi64>
                %51 = arith.cmpi slt, %49, %50 : tensor<2xi64>
                %52 = arith.andi %46, %51 : tensor<2xi1>
                %c2_i64_9 = arith.constant 2 : i64
                %53 = tt.splat %c2_i64_9 : i64 -> tensor<2xi64>
                %54 = arith.cmpi sge, %49, %47 : tensor<2xi64>
                %55 = arith.cmpi slt, %49, %53 : tensor<2xi64>
                %56 = arith.andi %54, %55 : tensor<2xi1>
                %57 = arith.andi %52, %56 : tensor<2xi1>
                %c0_i64_10 = arith.constant 0 : i64
                %58 = tt.splat %c0_i64_10 : i64 -> tensor<2xi64>
                %59 = arith.select %56, %49, %58 : tensor<2xi1>, tensor<2xi64>
                %c1_i64_11 = arith.constant 1 : i64
                %60 = tt.splat %c1_i64_11 : i64 -> tensor<2xi64>
                %61 = arith.muli %59, %60 : tensor<2xi64>
                %62 = arith.addi %58, %61 : tensor<2xi64>
                %63 = arith.select %57, %62, %58 : tensor<2xi1>, tensor<2xi64>
                %64 = tt.splat %arg1 : !tt.ptr<f32> -> tensor<2x!tt.ptr<f32>>
                %65 = tt.addptr %64, %63 : tensor<2x!tt.ptr<f32>>, tensor<2xi64>
                tt.store %65, %36, %57 {operand_segment_sizes = array<i32: 1, 1, 1>} : tensor<2x!tt.ptr<f32>>
                tt.return
              }
            }
        "},
        );

        // The same window under the in-bounds policy fails on the host. Triton cannot report that failure at run time,
        // so admission rejects every in-bounds load whose start bounds do not prove the window valid.
        let definition = tile_load_definition(BoundaryPolicy::InBounds, 3, vec![]);
        assert_eq!(
            definition.interpret(vec![source], 1),
            Err(ProgramError::custom(BlockMappingError::OutOfBounds { axis: 0, start: 3, limit: 5, extent: 4 })),
        );
        assert_eq!(rejection(&definition), (TILE_LOAD_OPERATION_NAME, IN_BOUNDS_REASON.to_owned()));
    }

    #[test]
    fn test_lower_tile_load_boundaries() {
        let source = Array::vector(vec![3f32, 5.0, 7.0, 9.0]).unwrap();

        // An in-bounds load whose start bounds prove a wholly valid window lowers like the masked load of that window.
        let definition = tile_load_definition(BoundaryPolicy::InBounds, 2, vec![]);
        assert_eq!(definition.interpret(vec![source.clone()], 1), Ok(vec![Array::vector(vec![7f32, 9.0]).unwrap()]));
        assert_eq!(
            lowered_module(&definition),
            lowered_module(&tile_load_definition(BoundaryPolicy::Masked, 2, vec![])),
        );

        // Bounds apply to the selected view `[5, 7, 9]` rather than to the whole source, so the window at element 2 of
        // that view fails even though it lies inside the source.
        let slice = vec![ArrayReferenceTransform::Slice { axes: vec![ArraySliceAxis::new(1, 3, 1)] }];
        let definition = tile_load_definition(BoundaryPolicy::InBounds, 1, slice.clone());
        assert_eq!(definition.interpret(vec![source.clone()], 1), Ok(vec![Array::vector(vec![7f32, 9.0]).unwrap()]));
        assert_eq!(
            lowered_module(&definition),
            lowered_module(&tile_load_definition(BoundaryPolicy::Masked, 1, slice.clone())),
        );
        let definition = tile_load_definition(BoundaryPolicy::InBounds, 2, slice);
        assert_eq!(
            definition.interpret(vec![source.clone()], 1),
            Err(ProgramError::custom(BlockMappingError::OutOfBounds { axis: 0, start: 2, limit: 4, extent: 3 })),
        );
        assert_eq!(rejection(&definition), (TILE_LOAD_OPERATION_NAME, IN_BOUNDS_REASON.to_owned()));

        // A masked window that starts beyond the view consists entirely of padding.
        let definition = tile_load_definition(BoundaryPolicy::Masked, 4, vec![]);
        assert_eq!(definition.interpret(vec![source.clone()], 1), Ok(vec![Array::vector(vec![-1f32, -1.0]).unwrap()]));
        lowered_module(&definition);

        // A window limit beyond the canonical dimension width fails on the host under either policy, and Triton rejects
        // its start before it reaches the load because the start exceeds the unsigned 32-bit indexing range.
        let definition = tile_load_definition(BoundaryPolicy::Masked, MAX_DIMENSION_EXTENT - 1, vec![]);
        assert_eq!(
            definition.interpret(vec![source], 1),
            Err(ProgramError::custom(BlockMappingError::WindowLimitOverflow {
                axis: 0,
                start: MAX_DIMENSION_EXTENT - 1,
                block_extent: 2,
            })),
        );
        assert_eq!(
            rejection(&definition),
            ("dimension", "dimension bounds must fit the unsigned 32-bit indexing domain".to_owned()),
        );
    }

    #[test]
    fn test_lower_tile_load_unreachable() {
        // Admission cannot tell whether an in-bounds load runs, so it rejects the load even where the host never
        // executes it. This is a missing capability of the compiler, unlike a malformed load, which fails when it is
        // staged and never reaches a compiler.
        let source = Array::vector(vec![3f32, 5.0, 7.0, 9.0]).unwrap();
        let [empty_grid, untaken_branch] = unreachable_tile_load_definitions().try_into().ok().unwrap();
        let output = Array::vector(vec![1f32, 2.0]).unwrap();
        assert_eq!(empty_grid.interpret(vec![source.clone(), output.clone()], 1), Ok(vec![output]));
        assert_eq!(rejection(&empty_grid), (TILE_LOAD_OPERATION_NAME, IN_BOUNDS_REASON.to_owned()));
        assert_eq!(untaken_branch.interpret(vec![source], 1), Ok(vec![Array::vector(vec![-1f32, -1.0]).unwrap()]));
        assert_eq!(rejection(&untaken_branch), (TILE_LOAD_OPERATION_NAME, IN_BOUNDS_REASON.to_owned()));

        let mut builder = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
        let reference = builder.add_input(
            KernelParameter::whole_array(ArrayType::new_static(DataType::F32, [4]), KernelParameterAccess::ReadOnly)
                .unwrap()
                .body_type(),
        );
        let start = builder.add_constant(ArrayIrValue::Dimension(DimensionValue::constant(0).unwrap()));
        let other = builder.add_constant(ArrayIrValue::Array(Array::scalar(-1f32).unwrap()));
        let operation = TileLoadOperation::new(vec![2, 2], BoundaryPolicy::InBounds).unwrap();
        assert_eq!(
            builder.add_instruction(operation, vec![], vec![reference, start, start, other], None),
            Err(ProgramError::Type(TypeError::invalid(format!(
                "`{TILE_LOAD_OPERATION_NAME}` source requires a static shape with the block rank",
            )))),
        );
    }

    #[test]
    fn test_lower_masked_load() {
        // The load mask intersects the window validity with the explicit mask, so the padding element and the physical
        // padding take the value `other`.
        let operation = tiled_call(vec![
            (ArrayType::new_static(DataType::F32, [2]), KernelParameterAccess::ReadOnly, BoundaryPolicy::Masked),
            (ArrayType::new_static(DataType::F32, [3]), KernelParameterAccess::WriteOnly, BoundaryPolicy::InBounds),
        ]);
        let definition: KernelDefinition = KernelDefinition::trace(operation, |(references, _)| {
            references[1].write(&references[0].context().masked_load_or(&references[0], -1f32)?)
        })
        .unwrap();
        assert_eq!(
            definition.interpret(vec![Array::vector(vec![1f32, 2.0]).unwrap()], 1),
            Ok(vec![Array::vector(vec![1f32, 2.0, -1.0]).unwrap()]),
        );

        assert_eq!(
            lowered_module(&definition),
            indoc! {"
            module {
              tt.func public @ryft_kernel(%arg0: !tt.ptr<f32>, %arg1: !tt.ptr<f32>) {
                %0 = tt.get_program_id x : i32
                %1 = arith.extsi %0 : i32 to i64
                %c1_i64 = arith.constant 1 : i64
                %2 = arith.remsi %1, %c1_i64 : i64
                %3 = arith.divsi %1, %c1_i64 : i64
                %true = arith.constant true
                %c3_i64 = arith.constant 3 : i64
                %4 = arith.muli %2, %c3_i64 : i64
                %c3_i64_0 = arith.constant 3 : i64
                %5 = arith.addi %4, %c3_i64_0 : i64
                %c3_i64_1 = arith.constant 3 : i64
                %6 = arith.muli %2, %c3_i64_1 : i64
                %c3_i64_2 = arith.constant 3 : i64
                %7 = arith.addi %6, %c3_i64_2 : i64
                %true_3 = arith.constant true
                %8 = tt.splat %true_3 : i1 -> tensor<4xi1>
                %c-1082130432_i32 = arith.constant -1082130432 : i32
                %9 = arith.bitcast %c-1082130432_i32 : i32 to f32
                %10 = tt.splat %9 : f32 -> tensor<4xf32>
                %true_4 = arith.constant true
                %11 = tt.splat %true_4 : i1 -> tensor<4xi1>
                %12 = tt.make_range {end = 4 : i32, start = 0 : i32} : tensor<4xi32>
                %13 = tt.reshape %12 : tensor<4xi32> -> tensor<4xi32>
                %14 = arith.extsi %13 : tensor<4xi32> to tensor<4xi64>
                %15 = tt.broadcast %14 : tensor<4xi64> -> tensor<4xi64>
                %c3_i64_5 = arith.constant 3 : i64
                %16 = tt.splat %c3_i64_5 : i64 -> tensor<4xi64>
                %17 = arith.cmpi slt, %15, %16 : tensor<4xi64>
                %18 = arith.andi %11, %17 : tensor<4xi1>
                %19 = tt.splat %true : i1 -> tensor<4xi1>
                %20 = arith.andi %18, %19 : tensor<4xi1>
                %c0_i64 = arith.constant 0 : i64
                %21 = tt.splat %c0_i64 : i64 -> tensor<4xi64>
                %22 = tt.splat %4 : i64 -> tensor<4xi64>
                %23 = arith.addi %22, %15 : tensor<4xi64>
                %24 = tt.splat %5 : i64 -> tensor<4xi64>
                %25 = arith.cmpi slt, %23, %24 : tensor<4xi64>
                %26 = arith.andi %20, %25 : tensor<4xi1>
                %c2_i64 = arith.constant 2 : i64
                %27 = tt.splat %c2_i64 : i64 -> tensor<4xi64>
                %28 = arith.cmpi sge, %23, %21 : tensor<4xi64>
                %29 = arith.cmpi slt, %23, %27 : tensor<4xi64>
                %30 = arith.andi %28, %29 : tensor<4xi1>
                %31 = arith.andi %26, %30 : tensor<4xi1>
                %c0_i64_6 = arith.constant 0 : i64
                %32 = tt.splat %c0_i64_6 : i64 -> tensor<4xi64>
                %33 = arith.select %30, %23, %32 : tensor<4xi1>, tensor<4xi64>
                %c1_i64_7 = arith.constant 1 : i64
                %34 = tt.splat %c1_i64_7 : i64 -> tensor<4xi64>
                %35 = arith.muli %33, %34 : tensor<4xi64>
                %36 = arith.addi %32, %35 : tensor<4xi64>
                %37 = arith.select %31, %36, %32 : tensor<4xi1>, tensor<4xi64>
                %38 = tt.splat %arg0 : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>>
                %39 = tt.addptr %38, %37 : tensor<4x!tt.ptr<f32>>, tensor<4xi64>
                %40 = arith.andi %31, %8 : tensor<4xi1>
                %41 = tt.load %39, %40, %10 : tensor<4x!tt.ptr<f32>>
                %true_8 = arith.constant true
                %42 = tt.splat %true_8 : i1 -> tensor<4xi1>
                %43 = tt.make_range {end = 4 : i32, start = 0 : i32} : tensor<4xi32>
                %44 = tt.reshape %43 : tensor<4xi32> -> tensor<4xi32>
                %45 = arith.extsi %44 : tensor<4xi32> to tensor<4xi64>
                %46 = tt.broadcast %45 : tensor<4xi64> -> tensor<4xi64>
                %c3_i64_9 = arith.constant 3 : i64
                %47 = tt.splat %c3_i64_9 : i64 -> tensor<4xi64>
                %48 = arith.cmpi slt, %46, %47 : tensor<4xi64>
                %49 = arith.andi %42, %48 : tensor<4xi1>
                %50 = tt.splat %true : i1 -> tensor<4xi1>
                %51 = arith.andi %49, %50 : tensor<4xi1>
                %c0_i64_10 = arith.constant 0 : i64
                %52 = tt.splat %c0_i64_10 : i64 -> tensor<4xi64>
                %53 = tt.splat %6 : i64 -> tensor<4xi64>
                %54 = arith.addi %53, %46 : tensor<4xi64>
                %55 = tt.splat %7 : i64 -> tensor<4xi64>
                %56 = arith.cmpi slt, %54, %55 : tensor<4xi64>
                %57 = arith.andi %51, %56 : tensor<4xi1>
                %c3_i64_11 = arith.constant 3 : i64
                %58 = tt.splat %c3_i64_11 : i64 -> tensor<4xi64>
                %59 = arith.cmpi sge, %54, %52 : tensor<4xi64>
                %60 = arith.cmpi slt, %54, %58 : tensor<4xi64>
                %61 = arith.andi %59, %60 : tensor<4xi1>
                %62 = arith.andi %57, %61 : tensor<4xi1>
                %c0_i64_12 = arith.constant 0 : i64
                %63 = tt.splat %c0_i64_12 : i64 -> tensor<4xi64>
                %64 = arith.select %61, %54, %63 : tensor<4xi1>, tensor<4xi64>
                %c1_i64_13 = arith.constant 1 : i64
                %65 = tt.splat %c1_i64_13 : i64 -> tensor<4xi64>
                %66 = arith.muli %64, %65 : tensor<4xi64>
                %67 = arith.addi %63, %66 : tensor<4xi64>
                %68 = arith.select %62, %67, %63 : tensor<4xi1>, tensor<4xi64>
                %69 = tt.splat %arg1 : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>>
                %70 = tt.addptr %69, %68 : tensor<4x!tt.ptr<f32>>, tensor<4xi64>
                tt.store %70, %41, %62 {operand_segment_sizes = array<i32: 1, 1, 1>} : tensor<4x!tt.ptr<f32>>
                tt.return
              }
            }
        "},
        );
    }

    #[test]
    fn test_lower_masked_store() {
        let operation = tiled_call(vec![(
            ArrayType::new_static(DataType::F32, [2]),
            KernelParameterAccess::WriteOnly,
            BoundaryPolicy::Masked,
        )]);
        let definition: KernelDefinition = KernelDefinition::trace(operation, |(references, _)| {
            let context = references[0].context();
            let value = context.lift(ArrayIrValue::Array(Array::vector(vec![5f32; 3])?))?;
            let mask = context.lift(ArrayIrValue::Array(Array::vector(vec![true; 3])?))?;
            context.masked_store(&references[0], &value, &mask)
        })
        .unwrap();
        assert_eq!(definition.interpret(vec![], 1), Ok(vec![Array::vector(vec![5f32, 5.0]).unwrap()]));

        assert_eq!(
            lowered_module(&definition),
            indoc! {"
            module {
              tt.func public @ryft_kernel(%arg0: !tt.ptr<f32>) {
                %0 = tt.get_program_id x : i32
                %1 = arith.extsi %0 : i32 to i64
                %c1_i64 = arith.constant 1 : i64
                %2 = arith.remsi %1, %c1_i64 : i64
                %3 = arith.divsi %1, %c1_i64 : i64
                %true = arith.constant true
                %c3_i64 = arith.constant 3 : i64
                %4 = arith.muli %2, %c3_i64 : i64
                %c3_i64_0 = arith.constant 3 : i64
                %5 = arith.addi %4, %c3_i64_0 : i64
                %c1084227584_i32 = arith.constant 1084227584 : i32
                %6 = arith.bitcast %c1084227584_i32 : i32 to f32
                %7 = tt.splat %6 : f32 -> tensor<4xf32>
                %true_1 = arith.constant true
                %8 = tt.splat %true_1 : i1 -> tensor<4xi1>
                %true_2 = arith.constant true
                %9 = tt.splat %true_2 : i1 -> tensor<4xi1>
                %10 = tt.make_range {end = 4 : i32, start = 0 : i32} : tensor<4xi32>
                %11 = tt.reshape %10 : tensor<4xi32> -> tensor<4xi32>
                %12 = arith.extsi %11 : tensor<4xi32> to tensor<4xi64>
                %13 = tt.broadcast %12 : tensor<4xi64> -> tensor<4xi64>
                %c3_i64_3 = arith.constant 3 : i64
                %14 = tt.splat %c3_i64_3 : i64 -> tensor<4xi64>
                %15 = arith.cmpi slt, %13, %14 : tensor<4xi64>
                %16 = arith.andi %9, %15 : tensor<4xi1>
                %17 = tt.splat %true : i1 -> tensor<4xi1>
                %18 = arith.andi %16, %17 : tensor<4xi1>
                %c0_i64 = arith.constant 0 : i64
                %19 = tt.splat %c0_i64 : i64 -> tensor<4xi64>
                %20 = tt.splat %4 : i64 -> tensor<4xi64>
                %21 = arith.addi %20, %13 : tensor<4xi64>
                %22 = tt.splat %5 : i64 -> tensor<4xi64>
                %23 = arith.cmpi slt, %21, %22 : tensor<4xi64>
                %24 = arith.andi %18, %23 : tensor<4xi1>
                %c2_i64 = arith.constant 2 : i64
                %25 = tt.splat %c2_i64 : i64 -> tensor<4xi64>
                %26 = arith.cmpi sge, %21, %19 : tensor<4xi64>
                %27 = arith.cmpi slt, %21, %25 : tensor<4xi64>
                %28 = arith.andi %26, %27 : tensor<4xi1>
                %29 = arith.andi %24, %28 : tensor<4xi1>
                %c0_i64_4 = arith.constant 0 : i64
                %30 = tt.splat %c0_i64_4 : i64 -> tensor<4xi64>
                %31 = arith.select %28, %21, %30 : tensor<4xi1>, tensor<4xi64>
                %c1_i64_5 = arith.constant 1 : i64
                %32 = tt.splat %c1_i64_5 : i64 -> tensor<4xi64>
                %33 = arith.muli %31, %32 : tensor<4xi64>
                %34 = arith.addi %30, %33 : tensor<4xi64>
                %35 = arith.select %29, %34, %30 : tensor<4xi1>, tensor<4xi64>
                %36 = tt.splat %arg0 : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>>
                %37 = tt.addptr %36, %35 : tensor<4x!tt.ptr<f32>>, tensor<4xi64>
                %38 = arith.andi %29, %8 : tensor<4xi1>
                tt.store %37, %7, %38 {operand_segment_sizes = array<i32: 1, 1, 1>} : tensor<4x!tt.ptr<f32>>
                tt.return
              }
            }
        "},
        );
    }

    #[test]
    fn test_lower_masked_swap() {
        // A swap whose old value is dead stores without reading, so it is admitted on a write-only parameter.
        let operation = tiled_call(vec![(
            ArrayType::new_static(DataType::F32, [2]),
            KernelParameterAccess::WriteOnly,
            BoundaryPolicy::Masked,
        )]);
        let definition: KernelDefinition = KernelDefinition::trace(operation, |(references, _)| {
            let context = references[0].context();
            let value = context.lift(ArrayIrValue::Array(Array::vector(vec![5f32; 3])?))?;
            let mask = context.lift(ArrayIrValue::Array(Array::vector(vec![true; 3])?))?;
            context.masked_swap(&references[0], &value, &mask, -1f32)?;
            Ok(())
        })
        .unwrap();
        assert_eq!(definition.interpret(vec![], 1), Ok(vec![Array::vector(vec![5f32, 5.0]).unwrap()]));

        assert_eq!(
            lowered_module(&definition),
            indoc! {"
            module {
              tt.func public @ryft_kernel(%arg0: !tt.ptr<f32>) {
                %0 = tt.get_program_id x : i32
                %1 = arith.extsi %0 : i32 to i64
                %c1_i64 = arith.constant 1 : i64
                %2 = arith.remsi %1, %c1_i64 : i64
                %3 = arith.divsi %1, %c1_i64 : i64
                %true = arith.constant true
                %c3_i64 = arith.constant 3 : i64
                %4 = arith.muli %2, %c3_i64 : i64
                %c3_i64_0 = arith.constant 3 : i64
                %5 = arith.addi %4, %c3_i64_0 : i64
                %c1084227584_i32 = arith.constant 1084227584 : i32
                %6 = arith.bitcast %c1084227584_i32 : i32 to f32
                %7 = tt.splat %6 : f32 -> tensor<4xf32>
                %true_1 = arith.constant true
                %8 = tt.splat %true_1 : i1 -> tensor<4xi1>
                %c-1082130432_i32 = arith.constant -1082130432 : i32
                %9 = arith.bitcast %c-1082130432_i32 : i32 to f32
                %10 = tt.splat %9 : f32 -> tensor<4xf32>
                %true_2 = arith.constant true
                %11 = tt.splat %true_2 : i1 -> tensor<4xi1>
                %12 = tt.make_range {end = 4 : i32, start = 0 : i32} : tensor<4xi32>
                %13 = tt.reshape %12 : tensor<4xi32> -> tensor<4xi32>
                %14 = arith.extsi %13 : tensor<4xi32> to tensor<4xi64>
                %15 = tt.broadcast %14 : tensor<4xi64> -> tensor<4xi64>
                %c3_i64_3 = arith.constant 3 : i64
                %16 = tt.splat %c3_i64_3 : i64 -> tensor<4xi64>
                %17 = arith.cmpi slt, %15, %16 : tensor<4xi64>
                %18 = arith.andi %11, %17 : tensor<4xi1>
                %19 = tt.splat %true : i1 -> tensor<4xi1>
                %20 = arith.andi %18, %19 : tensor<4xi1>
                %c0_i64 = arith.constant 0 : i64
                %21 = tt.splat %c0_i64 : i64 -> tensor<4xi64>
                %22 = tt.splat %4 : i64 -> tensor<4xi64>
                %23 = arith.addi %22, %15 : tensor<4xi64>
                %24 = tt.splat %5 : i64 -> tensor<4xi64>
                %25 = arith.cmpi slt, %23, %24 : tensor<4xi64>
                %26 = arith.andi %20, %25 : tensor<4xi1>
                %c2_i64 = arith.constant 2 : i64
                %27 = tt.splat %c2_i64 : i64 -> tensor<4xi64>
                %28 = arith.cmpi sge, %23, %21 : tensor<4xi64>
                %29 = arith.cmpi slt, %23, %27 : tensor<4xi64>
                %30 = arith.andi %28, %29 : tensor<4xi1>
                %31 = arith.andi %26, %30 : tensor<4xi1>
                %c0_i64_4 = arith.constant 0 : i64
                %32 = tt.splat %c0_i64_4 : i64 -> tensor<4xi64>
                %33 = arith.select %30, %23, %32 : tensor<4xi1>, tensor<4xi64>
                %c1_i64_5 = arith.constant 1 : i64
                %34 = tt.splat %c1_i64_5 : i64 -> tensor<4xi64>
                %35 = arith.muli %33, %34 : tensor<4xi64>
                %36 = arith.addi %32, %35 : tensor<4xi64>
                %37 = arith.select %31, %36, %32 : tensor<4xi1>, tensor<4xi64>
                %38 = tt.splat %arg0 : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>>
                %39 = tt.addptr %38, %37 : tensor<4x!tt.ptr<f32>>, tensor<4xi64>
                %40 = arith.andi %31, %8 : tensor<4xi1>
                tt.store %39, %7, %40 {operand_segment_sizes = array<i32: 1, 1, 1>} : tensor<4x!tt.ptr<f32>>
                tt.return
              }
            }
        "},
        );
    }

    #[test]
    fn test_lower_masked_swap_used_old_value() {
        // The first output is promoted, so the swap takes its old value from the promoted value, with `other` at the
        // padding element and at the physical padding, and the second output stores that old value.
        let operation = tiled_call(vec![
            (ArrayType::new_static(DataType::F32, [2]), KernelParameterAccess::WriteOnly, BoundaryPolicy::Masked),
            (ArrayType::new_static(DataType::F32, [3]), KernelParameterAccess::WriteOnly, BoundaryPolicy::InBounds),
        ]);
        let definition: KernelDefinition = KernelDefinition::trace(operation, |(references, _)| {
            let context = references[0].context();
            let value = context.lift(ArrayIrValue::Array(Array::vector(vec![5f32; 3])?))?;
            let mask = context.window_mask(&references[0])?;
            context.masked_store(&references[0], &value, &mask)?;
            let previous = context.masked_swap(&references[0], &value, &mask, -1f32)?;
            references[1].write(&previous)
        })
        .unwrap();
        assert_eq!(
            definition.interpret(vec![], 1),
            Ok(vec![Array::vector(vec![5f32, 5.0]).unwrap(), Array::vector(vec![5f32, 5.0, -1.0]).unwrap()]),
        );

        assert_eq!(
            lowered_module(&definition),
            indoc! {"
            module {
              tt.func public @ryft_kernel(%arg0: !tt.ptr<f32>, %arg1: !tt.ptr<f32>) {
                %0 = tt.get_program_id x : i32
                %1 = arith.extsi %0 : i32 to i64
                %c1_i64 = arith.constant 1 : i64
                %2 = arith.remsi %1, %c1_i64 : i64
                %3 = arith.divsi %1, %c1_i64 : i64
                %true = arith.constant true
                %c0_i64 = arith.constant 0 : i64
                %c3_i64 = arith.constant 3 : i64
                %4 = arith.muli %2, %c3_i64 : i64
                %c3_i64_0 = arith.constant 3 : i64
                %5 = arith.addi %4, %c3_i64_0 : i64
                %cst = arith.constant 0.000000e+00 : f32
                %6 = tt.splat %cst : f32 -> tensor<4xf32>
                %c3_i64_1 = arith.constant 3 : i64
                %7 = arith.muli %2, %c3_i64_1 : i64
                %c3_i64_2 = arith.constant 3 : i64
                %8 = arith.addi %7, %c3_i64_2 : i64
                %c3_i64_3 = arith.constant 3 : i64
                %9 = arith.muli %2, %c3_i64_3 : i64
                %c3_i64_4 = arith.constant 3 : i64
                %10 = arith.addi %9, %c3_i64_4 : i64
                %c1084227584_i32 = arith.constant 1084227584 : i32
                %11 = arith.bitcast %c1084227584_i32 : i32 to f32
                %12 = tt.splat %11 : f32 -> tensor<4xf32>
                %true_5 = arith.constant true
                %13 = tt.splat %true_5 : i1 -> tensor<4xi1>
                %14 = tt.make_range {end = 4 : i32, start = 0 : i32} : tensor<4xi32>
                %15 = tt.reshape %14 : tensor<4xi32> -> tensor<4xi32>
                %16 = arith.extsi %15 : tensor<4xi32> to tensor<4xi64>
                %17 = tt.broadcast %16 : tensor<4xi64> -> tensor<4xi64>
                %c3_i64_6 = arith.constant 3 : i64
                %18 = tt.splat %c3_i64_6 : i64 -> tensor<4xi64>
                %19 = arith.cmpi slt, %17, %18 : tensor<4xi64>
                %20 = arith.andi %13, %19 : tensor<4xi1>
                %21 = tt.splat %true : i1 -> tensor<4xi1>
                %22 = arith.andi %20, %21 : tensor<4xi1>
                %c0_i64_7 = arith.constant 0 : i64
                %23 = tt.splat %c0_i64_7 : i64 -> tensor<4xi64>
                %24 = tt.splat %7 : i64 -> tensor<4xi64>
                %25 = arith.addi %24, %17 : tensor<4xi64>
                %26 = tt.splat %8 : i64 -> tensor<4xi64>
                %27 = arith.cmpi slt, %25, %26 : tensor<4xi64>
                %28 = arith.andi %22, %27 : tensor<4xi1>
                %c2_i64 = arith.constant 2 : i64
                %29 = tt.splat %c2_i64 : i64 -> tensor<4xi64>
                %30 = arith.cmpi sge, %25, %23 : tensor<4xi64>
                %31 = arith.cmpi slt, %25, %29 : tensor<4xi64>
                %32 = arith.andi %30, %31 : tensor<4xi1>
                %33 = arith.andi %28, %32 : tensor<4xi1>
                %true_8 = arith.constant true
                %34 = tt.splat %true_8 : i1 -> tensor<4xi1>
                %35 = tt.make_range {end = 4 : i32, start = 0 : i32} : tensor<4xi32>
                %36 = tt.reshape %35 : tensor<4xi32> -> tensor<4xi32>
                %37 = arith.extsi %36 : tensor<4xi32> to tensor<4xi64>
                %38 = tt.broadcast %37 : tensor<4xi64> -> tensor<4xi64>
                %c3_i64_9 = arith.constant 3 : i64
                %39 = tt.splat %c3_i64_9 : i64 -> tensor<4xi64>
                %40 = arith.cmpi slt, %38, %39 : tensor<4xi64>
                %41 = arith.andi %34, %40 : tensor<4xi1>
                %42 = tt.splat %true : i1 -> tensor<4xi1>
                %43 = arith.andi %41, %42 : tensor<4xi1>
                %c0_i64_10 = arith.constant 0 : i64
                %44 = tt.splat %c0_i64_10 : i64 -> tensor<4xi64>
                %45 = tt.splat %7 : i64 -> tensor<4xi64>
                %46 = arith.addi %45, %38 : tensor<4xi64>
                %47 = tt.splat %8 : i64 -> tensor<4xi64>
                %48 = arith.cmpi slt, %46, %47 : tensor<4xi64>
                %49 = arith.andi %43, %48 : tensor<4xi1>
                %c2_i64_11 = arith.constant 2 : i64
                %50 = tt.splat %c2_i64_11 : i64 -> tensor<4xi64>
                %51 = arith.cmpi sge, %46, %44 : tensor<4xi64>
                %52 = arith.cmpi slt, %46, %50 : tensor<4xi64>
                %53 = arith.andi %51, %52 : tensor<4xi1>
                %54 = arith.andi %49, %53 : tensor<4xi1>
                %55 = arith.andi %54, %33 : tensor<4xi1>
                %56 = arith.select %55, %12, %6 : tensor<4xi1>, tensor<4xf32>
                %c-1082130432_i32 = arith.constant -1082130432 : i32
                %57 = arith.bitcast %c-1082130432_i32 : i32 to f32
                %58 = tt.splat %57 : f32 -> tensor<4xf32>
                %true_12 = arith.constant true
                %59 = tt.splat %true_12 : i1 -> tensor<4xi1>
                %60 = tt.make_range {end = 4 : i32, start = 0 : i32} : tensor<4xi32>
                %61 = tt.reshape %60 : tensor<4xi32> -> tensor<4xi32>
                %62 = arith.extsi %61 : tensor<4xi32> to tensor<4xi64>
                %63 = tt.broadcast %62 : tensor<4xi64> -> tensor<4xi64>
                %c3_i64_13 = arith.constant 3 : i64
                %64 = tt.splat %c3_i64_13 : i64 -> tensor<4xi64>
                %65 = arith.cmpi slt, %63, %64 : tensor<4xi64>
                %66 = arith.andi %59, %65 : tensor<4xi1>
                %67 = tt.splat %true : i1 -> tensor<4xi1>
                %68 = arith.andi %66, %67 : tensor<4xi1>
                %c0_i64_14 = arith.constant 0 : i64
                %69 = tt.splat %c0_i64_14 : i64 -> tensor<4xi64>
                %70 = tt.splat %7 : i64 -> tensor<4xi64>
                %71 = arith.addi %70, %63 : tensor<4xi64>
                %72 = tt.splat %8 : i64 -> tensor<4xi64>
                %73 = arith.cmpi slt, %71, %72 : tensor<4xi64>
                %74 = arith.andi %68, %73 : tensor<4xi1>
                %c2_i64_15 = arith.constant 2 : i64
                %75 = tt.splat %c2_i64_15 : i64 -> tensor<4xi64>
                %76 = arith.cmpi sge, %71, %69 : tensor<4xi64>
                %77 = arith.cmpi slt, %71, %75 : tensor<4xi64>
                %78 = arith.andi %76, %77 : tensor<4xi1>
                %79 = arith.andi %74, %78 : tensor<4xi1>
                %80 = arith.andi %79, %33 : tensor<4xi1>
                %81 = arith.select %80, %56, %58 : tensor<4xi1>, tensor<4xf32>
                %82 = arith.select %80, %12, %56 : tensor<4xi1>, tensor<4xf32>
                %true_16 = arith.constant true
                %83 = tt.splat %true_16 : i1 -> tensor<4xi1>
                %84 = tt.make_range {end = 4 : i32, start = 0 : i32} : tensor<4xi32>
                %85 = tt.reshape %84 : tensor<4xi32> -> tensor<4xi32>
                %86 = arith.extsi %85 : tensor<4xi32> to tensor<4xi64>
                %87 = tt.broadcast %86 : tensor<4xi64> -> tensor<4xi64>
                %c3_i64_17 = arith.constant 3 : i64
                %88 = tt.splat %c3_i64_17 : i64 -> tensor<4xi64>
                %89 = arith.cmpi slt, %87, %88 : tensor<4xi64>
                %90 = arith.andi %83, %89 : tensor<4xi1>
                %91 = tt.splat %true : i1 -> tensor<4xi1>
                %92 = arith.andi %90, %91 : tensor<4xi1>
                %c0_i64_18 = arith.constant 0 : i64
                %93 = tt.splat %c0_i64_18 : i64 -> tensor<4xi64>
                %94 = tt.splat %9 : i64 -> tensor<4xi64>
                %95 = arith.addi %94, %87 : tensor<4xi64>
                %96 = tt.splat %10 : i64 -> tensor<4xi64>
                %97 = arith.cmpi slt, %95, %96 : tensor<4xi64>
                %98 = arith.andi %92, %97 : tensor<4xi1>
                %c3_i64_19 = arith.constant 3 : i64
                %99 = tt.splat %c3_i64_19 : i64 -> tensor<4xi64>
                %100 = arith.cmpi sge, %95, %93 : tensor<4xi64>
                %101 = arith.cmpi slt, %95, %99 : tensor<4xi64>
                %102 = arith.andi %100, %101 : tensor<4xi1>
                %103 = arith.andi %98, %102 : tensor<4xi1>
                %c0_i64_20 = arith.constant 0 : i64
                %104 = tt.splat %c0_i64_20 : i64 -> tensor<4xi64>
                %105 = arith.select %102, %95, %104 : tensor<4xi1>, tensor<4xi64>
                %c1_i64_21 = arith.constant 1 : i64
                %106 = tt.splat %c1_i64_21 : i64 -> tensor<4xi64>
                %107 = arith.muli %105, %106 : tensor<4xi64>
                %108 = arith.addi %104, %107 : tensor<4xi64>
                %109 = arith.select %103, %108, %104 : tensor<4xi1>, tensor<4xi64>
                %110 = tt.splat %arg1 : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>>
                %111 = tt.addptr %110, %109 : tensor<4x!tt.ptr<f32>>, tensor<4xi64>
                tt.store %111, %81, %103 {operand_segment_sizes = array<i32: 1, 1, 1>} : tensor<4x!tt.ptr<f32>>
                %true_22 = arith.constant true
                %112 = tt.splat %true_22 : i1 -> tensor<4xi1>
                %113 = tt.make_range {end = 4 : i32, start = 0 : i32} : tensor<4xi32>
                %114 = tt.reshape %113 : tensor<4xi32> -> tensor<4xi32>
                %115 = arith.extsi %114 : tensor<4xi32> to tensor<4xi64>
                %116 = tt.broadcast %115 : tensor<4xi64> -> tensor<4xi64>
                %c3_i64_23 = arith.constant 3 : i64
                %117 = tt.splat %c3_i64_23 : i64 -> tensor<4xi64>
                %118 = arith.cmpi slt, %116, %117 : tensor<4xi64>
                %119 = arith.andi %112, %118 : tensor<4xi1>
                %120 = tt.splat %true : i1 -> tensor<4xi1>
                %121 = arith.andi %119, %120 : tensor<4xi1>
                %c0_i64_24 = arith.constant 0 : i64
                %122 = tt.splat %c0_i64_24 : i64 -> tensor<4xi64>
                %123 = tt.splat %4 : i64 -> tensor<4xi64>
                %124 = arith.addi %123, %116 : tensor<4xi64>
                %125 = tt.splat %5 : i64 -> tensor<4xi64>
                %126 = arith.cmpi slt, %124, %125 : tensor<4xi64>
                %127 = arith.andi %121, %126 : tensor<4xi1>
                %c2_i64_25 = arith.constant 2 : i64
                %128 = tt.splat %c2_i64_25 : i64 -> tensor<4xi64>
                %129 = arith.cmpi sge, %124, %122 : tensor<4xi64>
                %130 = arith.cmpi slt, %124, %128 : tensor<4xi64>
                %131 = arith.andi %129, %130 : tensor<4xi1>
                %132 = arith.andi %127, %131 : tensor<4xi1>
                %c0_i64_26 = arith.constant 0 : i64
                %133 = tt.splat %c0_i64_26 : i64 -> tensor<4xi64>
                %134 = arith.select %131, %124, %133 : tensor<4xi1>, tensor<4xi64>
                %c1_i64_27 = arith.constant 1 : i64
                %135 = tt.splat %c1_i64_27 : i64 -> tensor<4xi64>
                %136 = arith.muli %134, %135 : tensor<4xi64>
                %137 = arith.addi %133, %136 : tensor<4xi64>
                %138 = arith.select %132, %137, %133 : tensor<4xi1>, tensor<4xi64>
                %139 = tt.splat %arg0 : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>>
                %140 = tt.addptr %139, %138 : tensor<4x!tt.ptr<f32>>, tensor<4xi64>
                tt.store %140, %82, %132 {operand_segment_sizes = array<i32: 1, 1, 1>} : tensor<4x!tt.ptr<f32>>
                tt.return
              }
            }
        "},
        );
    }

    #[test]
    fn test_lower_window_mask() {
        // The window mask is false at the padding element and at the physical padding, and it guards the store that
        // initializes the masked output.
        let operation = tiled_call(vec![(
            ArrayType::new_static(DataType::F32, [2]),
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
        assert_eq!(definition.interpret(vec![], 1), Ok(vec![Array::vector(vec![5f32, 5.0]).unwrap()]));

        assert_eq!(
            lowered_module(&definition),
            indoc! {"
            module {
              tt.func public @ryft_kernel(%arg0: !tt.ptr<f32>) {
                %0 = tt.get_program_id x : i32
                %1 = arith.extsi %0 : i32 to i64
                %c1_i64 = arith.constant 1 : i64
                %2 = arith.remsi %1, %c1_i64 : i64
                %3 = arith.divsi %1, %c1_i64 : i64
                %true = arith.constant true
                %c3_i64 = arith.constant 3 : i64
                %4 = arith.muli %2, %c3_i64 : i64
                %c3_i64_0 = arith.constant 3 : i64
                %5 = arith.addi %4, %c3_i64_0 : i64
                %c1084227584_i32 = arith.constant 1084227584 : i32
                %6 = arith.bitcast %c1084227584_i32 : i32 to f32
                %7 = tt.splat %6 : f32 -> tensor<4xf32>
                %true_1 = arith.constant true
                %8 = tt.splat %true_1 : i1 -> tensor<4xi1>
                %9 = tt.make_range {end = 4 : i32, start = 0 : i32} : tensor<4xi32>
                %10 = tt.reshape %9 : tensor<4xi32> -> tensor<4xi32>
                %11 = arith.extsi %10 : tensor<4xi32> to tensor<4xi64>
                %12 = tt.broadcast %11 : tensor<4xi64> -> tensor<4xi64>
                %c3_i64_2 = arith.constant 3 : i64
                %13 = tt.splat %c3_i64_2 : i64 -> tensor<4xi64>
                %14 = arith.cmpi slt, %12, %13 : tensor<4xi64>
                %15 = arith.andi %8, %14 : tensor<4xi1>
                %16 = tt.splat %true : i1 -> tensor<4xi1>
                %17 = arith.andi %15, %16 : tensor<4xi1>
                %c0_i64 = arith.constant 0 : i64
                %18 = tt.splat %c0_i64 : i64 -> tensor<4xi64>
                %19 = tt.splat %4 : i64 -> tensor<4xi64>
                %20 = arith.addi %19, %12 : tensor<4xi64>
                %21 = tt.splat %5 : i64 -> tensor<4xi64>
                %22 = arith.cmpi slt, %20, %21 : tensor<4xi64>
                %23 = arith.andi %17, %22 : tensor<4xi1>
                %c2_i64 = arith.constant 2 : i64
                %24 = tt.splat %c2_i64 : i64 -> tensor<4xi64>
                %25 = arith.cmpi sge, %20, %18 : tensor<4xi64>
                %26 = arith.cmpi slt, %20, %24 : tensor<4xi64>
                %27 = arith.andi %25, %26 : tensor<4xi1>
                %28 = arith.andi %23, %27 : tensor<4xi1>
                %true_3 = arith.constant true
                %29 = tt.splat %true_3 : i1 -> tensor<4xi1>
                %30 = tt.make_range {end = 4 : i32, start = 0 : i32} : tensor<4xi32>
                %31 = tt.reshape %30 : tensor<4xi32> -> tensor<4xi32>
                %32 = arith.extsi %31 : tensor<4xi32> to tensor<4xi64>
                %33 = tt.broadcast %32 : tensor<4xi64> -> tensor<4xi64>
                %c3_i64_4 = arith.constant 3 : i64
                %34 = tt.splat %c3_i64_4 : i64 -> tensor<4xi64>
                %35 = arith.cmpi slt, %33, %34 : tensor<4xi64>
                %36 = arith.andi %29, %35 : tensor<4xi1>
                %37 = tt.splat %true : i1 -> tensor<4xi1>
                %38 = arith.andi %36, %37 : tensor<4xi1>
                %c0_i64_5 = arith.constant 0 : i64
                %39 = tt.splat %c0_i64_5 : i64 -> tensor<4xi64>
                %40 = tt.splat %4 : i64 -> tensor<4xi64>
                %41 = arith.addi %40, %33 : tensor<4xi64>
                %42 = tt.splat %5 : i64 -> tensor<4xi64>
                %43 = arith.cmpi slt, %41, %42 : tensor<4xi64>
                %44 = arith.andi %38, %43 : tensor<4xi1>
                %c2_i64_6 = arith.constant 2 : i64
                %45 = tt.splat %c2_i64_6 : i64 -> tensor<4xi64>
                %46 = arith.cmpi sge, %41, %39 : tensor<4xi64>
                %47 = arith.cmpi slt, %41, %45 : tensor<4xi64>
                %48 = arith.andi %46, %47 : tensor<4xi1>
                %49 = arith.andi %44, %48 : tensor<4xi1>
                %c0_i64_7 = arith.constant 0 : i64
                %50 = tt.splat %c0_i64_7 : i64 -> tensor<4xi64>
                %51 = arith.select %48, %41, %50 : tensor<4xi1>, tensor<4xi64>
                %c1_i64_8 = arith.constant 1 : i64
                %52 = tt.splat %c1_i64_8 : i64 -> tensor<4xi64>
                %53 = arith.muli %51, %52 : tensor<4xi64>
                %54 = arith.addi %50, %53 : tensor<4xi64>
                %55 = arith.select %49, %54, %50 : tensor<4xi1>, tensor<4xi64>
                %56 = tt.splat %arg0 : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>>
                %57 = tt.addptr %56, %55 : tensor<4x!tt.ptr<f32>>, tensor<4xi64>
                %58 = arith.andi %49, %28 : tensor<4xi1>
                tt.store %57, %7, %58 {operand_segment_sizes = array<i32: 1, 1, 1>} : tensor<4x!tt.ptr<f32>>
                tt.return
              }
            }
        "},
        );
    }

    #[test]
    fn test_lower_scalar_comparison() {
        // The rank-0 threshold is splat to the tile shape before the comparison, which selects the loaded elements.
        let operation = tiled_call(vec![
            (ArrayType::new_static(DataType::F32, [3]), KernelParameterAccess::ReadOnly, BoundaryPolicy::InBounds),
            (ArrayType::new_static(DataType::F32, [3]), KernelParameterAccess::ReadOnly, BoundaryPolicy::InBounds),
            (ArrayType::new_static(DataType::F32, [3]), KernelParameterAccess::WriteOnly, BoundaryPolicy::InBounds),
        ]);
        let definition: KernelDefinition = KernelDefinition::trace(operation, |(references, _)| {
            let context = references[0].context();
            let threshold = context.lift(ArrayIrValue::Array(Array::scalar(0f32)?))?;
            let mask = references[1].read()?.compare(&threshold, ComparisonDirection::GreaterThan)?;
            references[2].write(&context.masked_load(&references[0], &mask, 0f32)?)
        })
        .unwrap();
        assert_eq!(
            definition.interpret(
                vec![Array::vector(vec![1f32, 2.0, 3.0]).unwrap(), Array::vector(vec![1f32, -1.0, 2.0]).unwrap()],
                1,
            ),
            Ok(vec![Array::vector(vec![1f32, 0.0, 3.0]).unwrap()]),
        );

        assert_eq!(
            lowered_module(&definition),
            indoc! {"
            module {
              tt.func public @ryft_kernel(%arg0: !tt.ptr<f32>, %arg1: !tt.ptr<f32>, %arg2: !tt.ptr<f32>) {
                %0 = tt.get_program_id x : i32
                %1 = arith.extsi %0 : i32 to i64
                %c1_i64 = arith.constant 1 : i64
                %2 = arith.remsi %1, %c1_i64 : i64
                %3 = arith.divsi %1, %c1_i64 : i64
                %true = arith.constant true
                %c3_i64 = arith.constant 3 : i64
                %4 = arith.muli %2, %c3_i64 : i64
                %c3_i64_0 = arith.constant 3 : i64
                %5 = arith.addi %4, %c3_i64_0 : i64
                %c3_i64_1 = arith.constant 3 : i64
                %6 = arith.muli %2, %c3_i64_1 : i64
                %c3_i64_2 = arith.constant 3 : i64
                %7 = arith.addi %6, %c3_i64_2 : i64
                %c3_i64_3 = arith.constant 3 : i64
                %8 = arith.muli %2, %c3_i64_3 : i64
                %c3_i64_4 = arith.constant 3 : i64
                %9 = arith.addi %8, %c3_i64_4 : i64
                %c0_i32 = arith.constant 0 : i32
                %10 = arith.bitcast %c0_i32 : i32 to f32
                %cst = arith.constant 0.000000e+00 : f32
                %11 = tt.splat %cst : f32 -> tensor<4xf32>
                %true_5 = arith.constant true
                %12 = tt.splat %true_5 : i1 -> tensor<4xi1>
                %13 = tt.make_range {end = 4 : i32, start = 0 : i32} : tensor<4xi32>
                %14 = tt.reshape %13 : tensor<4xi32> -> tensor<4xi32>
                %15 = arith.extsi %14 : tensor<4xi32> to tensor<4xi64>
                %16 = tt.broadcast %15 : tensor<4xi64> -> tensor<4xi64>
                %c3_i64_6 = arith.constant 3 : i64
                %17 = tt.splat %c3_i64_6 : i64 -> tensor<4xi64>
                %18 = arith.cmpi slt, %16, %17 : tensor<4xi64>
                %19 = arith.andi %12, %18 : tensor<4xi1>
                %20 = tt.splat %true : i1 -> tensor<4xi1>
                %21 = arith.andi %19, %20 : tensor<4xi1>
                %c0_i64 = arith.constant 0 : i64
                %22 = tt.splat %c0_i64 : i64 -> tensor<4xi64>
                %23 = tt.splat %6 : i64 -> tensor<4xi64>
                %24 = arith.addi %23, %16 : tensor<4xi64>
                %25 = tt.splat %7 : i64 -> tensor<4xi64>
                %26 = arith.cmpi slt, %24, %25 : tensor<4xi64>
                %27 = arith.andi %21, %26 : tensor<4xi1>
                %c3_i64_7 = arith.constant 3 : i64
                %28 = tt.splat %c3_i64_7 : i64 -> tensor<4xi64>
                %29 = arith.cmpi sge, %24, %22 : tensor<4xi64>
                %30 = arith.cmpi slt, %24, %28 : tensor<4xi64>
                %31 = arith.andi %29, %30 : tensor<4xi1>
                %32 = arith.andi %27, %31 : tensor<4xi1>
                %c0_i64_8 = arith.constant 0 : i64
                %33 = tt.splat %c0_i64_8 : i64 -> tensor<4xi64>
                %34 = arith.select %31, %24, %33 : tensor<4xi1>, tensor<4xi64>
                %c1_i64_9 = arith.constant 1 : i64
                %35 = tt.splat %c1_i64_9 : i64 -> tensor<4xi64>
                %36 = arith.muli %34, %35 : tensor<4xi64>
                %37 = arith.addi %33, %36 : tensor<4xi64>
                %38 = arith.select %32, %37, %33 : tensor<4xi1>, tensor<4xi64>
                %39 = tt.splat %arg1 : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>>
                %40 = tt.addptr %39, %38 : tensor<4x!tt.ptr<f32>>, tensor<4xi64>
                %41 = tt.load %40, %32, %11 : tensor<4x!tt.ptr<f32>>
                %42 = tt.splat %10 : f32 -> tensor<4xf32>
                %43 = arith.cmpf ogt, %41, %42 : tensor<4xf32>
                %c0_i32_10 = arith.constant 0 : i32
                %44 = arith.bitcast %c0_i32_10 : i32 to f32
                %45 = tt.splat %44 : f32 -> tensor<4xf32>
                %true_11 = arith.constant true
                %46 = tt.splat %true_11 : i1 -> tensor<4xi1>
                %47 = tt.make_range {end = 4 : i32, start = 0 : i32} : tensor<4xi32>
                %48 = tt.reshape %47 : tensor<4xi32> -> tensor<4xi32>
                %49 = arith.extsi %48 : tensor<4xi32> to tensor<4xi64>
                %50 = tt.broadcast %49 : tensor<4xi64> -> tensor<4xi64>
                %c3_i64_12 = arith.constant 3 : i64
                %51 = tt.splat %c3_i64_12 : i64 -> tensor<4xi64>
                %52 = arith.cmpi slt, %50, %51 : tensor<4xi64>
                %53 = arith.andi %46, %52 : tensor<4xi1>
                %54 = tt.splat %true : i1 -> tensor<4xi1>
                %55 = arith.andi %53, %54 : tensor<4xi1>
                %c0_i64_13 = arith.constant 0 : i64
                %56 = tt.splat %c0_i64_13 : i64 -> tensor<4xi64>
                %57 = tt.splat %4 : i64 -> tensor<4xi64>
                %58 = arith.addi %57, %50 : tensor<4xi64>
                %59 = tt.splat %5 : i64 -> tensor<4xi64>
                %60 = arith.cmpi slt, %58, %59 : tensor<4xi64>
                %61 = arith.andi %55, %60 : tensor<4xi1>
                %c3_i64_14 = arith.constant 3 : i64
                %62 = tt.splat %c3_i64_14 : i64 -> tensor<4xi64>
                %63 = arith.cmpi sge, %58, %56 : tensor<4xi64>
                %64 = arith.cmpi slt, %58, %62 : tensor<4xi64>
                %65 = arith.andi %63, %64 : tensor<4xi1>
                %66 = arith.andi %61, %65 : tensor<4xi1>
                %c0_i64_15 = arith.constant 0 : i64
                %67 = tt.splat %c0_i64_15 : i64 -> tensor<4xi64>
                %68 = arith.select %65, %58, %67 : tensor<4xi1>, tensor<4xi64>
                %c1_i64_16 = arith.constant 1 : i64
                %69 = tt.splat %c1_i64_16 : i64 -> tensor<4xi64>
                %70 = arith.muli %68, %69 : tensor<4xi64>
                %71 = arith.addi %67, %70 : tensor<4xi64>
                %72 = arith.select %66, %71, %67 : tensor<4xi1>, tensor<4xi64>
                %73 = tt.splat %arg0 : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>>
                %74 = tt.addptr %73, %72 : tensor<4x!tt.ptr<f32>>, tensor<4xi64>
                %75 = arith.andi %66, %43 : tensor<4xi1>
                %76 = tt.load %74, %75, %45 : tensor<4x!tt.ptr<f32>>
                %true_17 = arith.constant true
                %77 = tt.splat %true_17 : i1 -> tensor<4xi1>
                %78 = tt.make_range {end = 4 : i32, start = 0 : i32} : tensor<4xi32>
                %79 = tt.reshape %78 : tensor<4xi32> -> tensor<4xi32>
                %80 = arith.extsi %79 : tensor<4xi32> to tensor<4xi64>
                %81 = tt.broadcast %80 : tensor<4xi64> -> tensor<4xi64>
                %c3_i64_18 = arith.constant 3 : i64
                %82 = tt.splat %c3_i64_18 : i64 -> tensor<4xi64>
                %83 = arith.cmpi slt, %81, %82 : tensor<4xi64>
                %84 = arith.andi %77, %83 : tensor<4xi1>
                %85 = tt.splat %true : i1 -> tensor<4xi1>
                %86 = arith.andi %84, %85 : tensor<4xi1>
                %c0_i64_19 = arith.constant 0 : i64
                %87 = tt.splat %c0_i64_19 : i64 -> tensor<4xi64>
                %88 = tt.splat %8 : i64 -> tensor<4xi64>
                %89 = arith.addi %88, %81 : tensor<4xi64>
                %90 = tt.splat %9 : i64 -> tensor<4xi64>
                %91 = arith.cmpi slt, %89, %90 : tensor<4xi64>
                %92 = arith.andi %86, %91 : tensor<4xi1>
                %c3_i64_20 = arith.constant 3 : i64
                %93 = tt.splat %c3_i64_20 : i64 -> tensor<4xi64>
                %94 = arith.cmpi sge, %89, %87 : tensor<4xi64>
                %95 = arith.cmpi slt, %89, %93 : tensor<4xi64>
                %96 = arith.andi %94, %95 : tensor<4xi1>
                %97 = arith.andi %92, %96 : tensor<4xi1>
                %c0_i64_21 = arith.constant 0 : i64
                %98 = tt.splat %c0_i64_21 : i64 -> tensor<4xi64>
                %99 = arith.select %96, %89, %98 : tensor<4xi1>, tensor<4xi64>
                %c1_i64_22 = arith.constant 1 : i64
                %100 = tt.splat %c1_i64_22 : i64 -> tensor<4xi64>
                %101 = arith.muli %99, %100 : tensor<4xi64>
                %102 = arith.addi %98, %101 : tensor<4xi64>
                %103 = arith.select %97, %102, %98 : tensor<4xi1>, tensor<4xi64>
                %104 = tt.splat %arg2 : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>>
                %105 = tt.addptr %104, %103 : tensor<4x!tt.ptr<f32>>, tensor<4xi64>
                tt.store %105, %76, %97 {operand_segment_sizes = array<i32: 1, 1, 1>} : tensor<4x!tt.ptr<f32>>
                tt.return
              }
            }
        "},
        );
    }

    #[test]
    fn test_lowering_rejects_assertions() {
        for operation in [
            ArrayIrOperation::Assert(AssertOperation::new("check")),
            ArrayIrOperation::Array(ArrayOperation::Assert(AssertOperation::new("check"))),
        ] {
            let mut builder = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
            let predicate = builder.add_input(ArrayType::scalar(DataType::Boolean).into());
            builder
                .add_instruction(KernelOperation::Portable(operation), vec![], vec![predicate], None)
                .unwrap();
            let program = builder
                .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(vec![], vec![Placeholder], vec![])
                .unwrap();

            let context = Context::new();
            let mut lowering = lowering(&context);
            let mut block = context.block_with_no_arguments();
            let predicate = lowering.boolean(&mut block, true).unwrap();
            assert!(matches!(
                lowering.region(&mut block, program.entry_region_ref(), &[LoweringValue::Native(predicate)], false)
                    .map_err(Error::into_cause),
                Err(Error::Unsupported { operation: "assert", reason })
                    if reason == "runtime assertions require native failure propagation",
            ));
        }
    }

    #[test]
    fn test_lowering_region_reuses_only_identical_reference_transforms() {
        let context = Context::new();
        let source = ArrayType::new_static(DataType::F32, [2]);
        let call = KernelCallOperation::new(
            Grid::empty(),
            vec![
                KernelParameter::whole_array(source.clone(), KernelParameterAccess::ReadOnly).unwrap(),
                KernelParameter::whole_array(source, KernelParameterAccess::ReadOnly).unwrap(),
            ],
        )
        .unwrap();
        let mut builder = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
        let inputs = call.body_input_types().into_iter().map(|r#type| builder.add_input(r#type)).collect::<Vec<_>>();
        let zero = builder.add_constant(ArrayIrValue::Array(Array::scalar(0i32).unwrap()));
        let one = builder.add_constant(ArrayIrValue::Array(Array::scalar(1i32).unwrap()));

        // Only identical paths, including the root and dynamic binding, share a coordinate. Loads stay distinct.
        for (root, index, binding) in [
            (0, ArrayReferenceTransformIndex::Static(0), None),
            (0, ArrayReferenceTransformIndex::Static(0), None),
            (0, ArrayReferenceTransformIndex::Static(1), None),
            (1, ArrayReferenceTransformIndex::Static(0), None),
            (0, ArrayReferenceTransformIndex::Dynamic, Some(zero)),
            (0, ArrayReferenceTransformIndex::Dynamic, Some(zero)),
            (0, ArrayReferenceTransformIndex::Dynamic, Some(one)),
        ] {
            let read =
                ReferenceReadOperation::new().with_transforms(vec![ArrayReferenceTransform::Index { axis: 0, index }]);
            let mut input_ids = vec![inputs[root]];
            input_ids.extend(binding);
            builder.add_instruction(read, vec![], input_ids, None).unwrap();
        }

        let body = builder.build(vec![], vec![Placeholder; 2], vec![]).unwrap();
        let definition = KernelDefinition::new(call, body).unwrap();
        let kernel = definition.verify().unwrap();
        let lowered = lower(&context, &kernel, &Options::default(), &KernelSchedule::default()).unwrap();
        assert_eq!(operations(&lowered.module, "tt.load").len(), 7);

        // The allocation lower-bound comparison uses the fixed coordinate directly for each indexed scalar.
        let coordinates = operations(&lowered.module, "arith.cmpi")
            .into_iter()
            .map(|operation| unsafe { operation.cast::<CmpiOperationRef>() }.unwrap())
            .filter(|comparison| {
                comparison.predicate().unwrap() == IntegerComparisonPredicate::SignedGreaterThanOrEqual
            })
            .map(|comparison| comparison.lhs().unwrap())
            .collect::<Vec<_>>();
        assert_eq!(coordinates.len(), 7);
        assert_eq!(coordinates[0], coordinates[1]);
        assert_ne!(coordinates[0], coordinates[2]);
        assert_ne!(coordinates[0], coordinates[3]);
        assert_eq!(coordinates[4], coordinates[5]);
        assert_ne!(coordinates[4], coordinates[6]);
    }

    #[test]
    fn test_lowering_physical() {
        let context = Context::new();
        let lowering = Lowering { maximum_tile_elements: 1024, ..lowering(&context) };

        assert_eq!(lowering.physical(&[0, 3]).unwrap(), vec![1, 4]);
        assert_eq!(lowering.physical(&[32, 32]).unwrap(), vec![32, 32]);
        assert!(matches!(lowering.physical(&[33, 32]), Err(Error::Unsupported { operation: "array", reason })
            if reason == "physical tile exceeds the element budget"));
        assert!(matches!(lowering.physical(&[1; 5]), Err(Error::Unsupported { operation: "array", reason })
            if reason == "tile rank exceeds four"));
        assert!(matches!(lowering.physical(&[usize::MAX]), Err(Error::Unsupported { operation: "array", reason })
            if reason == "physical tile extent overflows"));
    }

    #[test]
    fn test_lowering_charge() {
        let context = Context::new();
        let mut lowering = Lowering { remaining: 2, ..lowering(&context) };

        lowering.charge(2).unwrap();
        assert_eq!(lowering.remaining, 0);
        assert!(matches!(lowering.charge(1), Err(Error::Unsupported { operation: "kernel_call", reason })
            if reason == "construction exceeds the instruction budget"));
    }

    #[test]
    fn test_shape() {
        assert_eq!(shape(&ArrayType::new_static(DataType::F32, [3, 0])).unwrap(), vec![3, 0]);
        assert!(matches!(shape(&ArrayType::new_static(DataType::F32, [i32::MAX as usize + 1])),
            Err(Error::Unsupported { operation: "array", reason })
                if reason == "array extents exceed signed 32-bit indexing"));
    }

    #[test]
    fn test_lowering_region_refined_dimension_size() {
        let variable = DimensionVariable::new("extent", DimensionBounds::new(2, Some(8)).unwrap());
        let declared = ArrayType::new(DataType::F32, Shape::new(vec![Dimension::Dynamic(variable)]));
        let mut builder = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
        let input = builder.add_constant(ArrayIrValue::Array(Array::vector(vec![0f32; 5]).unwrap()));
        let operation = DimensionSizeOperation::new(&declared, 0).unwrap();
        let output = builder.add_instruction(operation, vec![], vec![input], None).unwrap()[0];
        let program = builder.build::<(), ArrayIrValue<Array>>(vec![output], (), Placeholder).unwrap();

        let context = Context::new();
        let mut block = context.block_with_no_arguments();
        let outputs = lowering(&context).region(&mut block, program.entry_region_ref(), &[], false).unwrap();
        let result = outputs[0].native().unwrap().cast::<OperationResultRef>().unwrap();
        assert_eq!(result.operation().unwrap().integer_attribute("value").unwrap().signless_value(), 5);
    }

    #[test]
    fn test_lower_dimension_from_scalar_bounds() {
        let definition = |bounds| {
            let call = KernelCallOperation::new(Grid::new(vec![]).unwrap(), vec![]).unwrap();
            let mut builder = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
            let input = builder.add_constant(ArrayIrValue::Array(Array::scalar(3i64).unwrap()));
            builder
                .add_instruction(
                    DimensionFromScalarOperation::new(DimensionType::new("extent", bounds)),
                    vec![],
                    vec![input],
                    None,
                )
                .unwrap();
            KernelDefinition::new(call, builder.build(vec![], vec![], vec![]).unwrap()).unwrap()
        };

        let context = Context::new();
        let bounded = definition(DimensionBounds::new(2, Some(5)).unwrap());
        let kernel = bounded.verify().unwrap();
        let lowered = lower(&context, &kernel, &Options::default(), &KernelSchedule::default()).unwrap();
        let comparisons = operations(&lowered.module, "arith.cmpi")
            .into_iter()
            .map(|operation| {
                let comparison = unsafe { operation.cast::<CmpiOperationRef>() }.unwrap();
                let bound = comparison.rhs().unwrap().cast::<OperationResultRef>().unwrap();
                (
                    comparison.predicate().unwrap(),
                    bound.operation().unwrap().integer_attribute("value").unwrap().signless_value(),
                )
            })
            .collect::<Vec<_>>();
        assert_eq!(
            comparisons,
            [
                (IntegerComparisonPredicate::SignedGreaterThanOrEqual, 2),
                (IntegerComparisonPredicate::SignedLessThanOrEqual, 4),
            ]
        );
        assert_eq!(operations(&lowered.module, "tt.assert").len(), 1);

        assert_eq!(
            rejection(&definition(DimensionBounds::unbounded())),
            ("dimension", "dimension bounds must fit the unsigned 32-bit indexing domain".to_owned()),
        );
    }

    #[test]
    fn test_validate_dimension() {
        let bounded = DimensionType::new("index", DimensionBounds::non_negative(Some(u32::MAX as usize + 1)).unwrap());
        validate_dimension(&bounded).unwrap();
        let unbounded = DimensionType::new("index", DimensionBounds::non_negative(None).unwrap());
        assert!(matches!(validate_dimension(&unbounded), Err(Error::Unsupported { operation: "dimension", reason })
            if reason == "dimension bounds must fit the unsigned 32-bit indexing domain"));
    }
}
