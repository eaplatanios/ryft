//! Allocation tests for the reference [`Array`] backend. Direct typed kernels must allocate their output storage
//! without adding a payload-sized intermediate, and deriving the identity renaming of identity-free array IR signatures
//! must not allocate at all. Ordinary assertions cannot observe these contracts, so this binary counts allocations with
//! its own global allocator. That is why these tests form a dedicated integration test binary rather than unit tests.
//! A binary has exactly one global allocator, and a counting one in the unit test binary would slow down every other
//! test. The unit tests of `arrays::arrays` and `arrays::ir` pin the storage sharing of array clones and the
//! allocation-free member projections out of [`ArrayIrValue`](ryft_core::ArrayIrValue) through pointer identity,
//! which needs no allocator.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::hint::black_box;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

use ryft_core::{
    Add, Array, ArrayIrType, ArrayType, Broadcastable, DataType, Dimension, DimensionType, Div, EagerContext, Fill,
    FillLike, Iota, Mul, RandomAlgorithm, RandomState, Select, Shape, Sin, Type,
};

/// Allocator that counts the allocations made by this integration test binary.
struct CountingAllocator;

/// Number of allocations made since the latest measurement reset.
static ALLOCATION_COUNT: AtomicUsize = AtomicUsize::new(0);

/// Total number of bytes requested across allocations since the latest measurement reset.
static ALLOCATED_BYTE_COUNT: AtomicUsize = AtomicUsize::new(0);

/// Largest allocation requested since the latest measurement reset.
static LARGEST_ALLOCATION_BYTE_COUNT: AtomicUsize = AtomicUsize::new(0);

/// Serializes measurements because the allocation counters are global to this test binary.
static MEASUREMENT_LOCK: Mutex<()> = Mutex::new(());

thread_local! {
    /// Whether allocations on the current test thread belong to the active measurement.
    static COUNT_ALLOCATIONS: Cell<bool> = const { Cell::new(false) };
}

/// Records one allocation of `byte_count` bytes when the current thread is inside the measured interval.
fn record_allocation(byte_count: usize) {
    if COUNT_ALLOCATIONS.get() {
        ALLOCATION_COUNT.fetch_add(1, Ordering::Relaxed);
        ALLOCATED_BYTE_COUNT.fetch_add(byte_count, Ordering::Relaxed);
        LARGEST_ALLOCATION_BYTE_COUNT.fetch_max(byte_count, Ordering::Relaxed);
    }
}

unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        record_allocation(layout.size());
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, pointer: *mut u8, layout: Layout) {
        unsafe { System.dealloc(pointer, layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        record_allocation(layout.size());
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, pointer: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        record_allocation(new_size);
        unsafe { System.realloc(pointer, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL_ALLOCATOR: CountingAllocator = CountingAllocator;

/// Allocation activity measured during one operation.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
struct AllocationStatistics {
    /// Number of allocation requests.
    allocation_count: usize,

    /// Total number of bytes requested across all allocations.
    allocated_byte_count: usize,

    /// Number of bytes requested by the largest single allocation.
    largest_allocation_byte_count: usize,
}

/// Runs `setup` outside the counted interval and then returns the allocations performed by `operation`.
fn measure_allocations<S, T>(setup: impl FnOnce() -> S, operation: impl FnOnce(S) -> T) -> AllocationStatistics {
    let _guard = MEASUREMENT_LOCK.lock().expect("allocation measurement mutex is poisoned");
    let state = setup();
    ALLOCATION_COUNT.store(0, Ordering::Relaxed);
    ALLOCATED_BYTE_COUNT.store(0, Ordering::Relaxed);
    LARGEST_ALLOCATION_BYTE_COUNT.store(0, Ordering::Relaxed);
    COUNT_ALLOCATIONS.set(true);
    let result = operation(state);
    COUNT_ALLOCATIONS.set(false);
    black_box(&result);
    AllocationStatistics {
        allocation_count: ALLOCATION_COUNT.load(Ordering::Relaxed),
        allocated_byte_count: ALLOCATED_BYTE_COUNT.load(Ordering::Relaxed),
        largest_allocation_byte_count: LARGEST_ALLOCATION_BYTE_COUNT.load(Ordering::Relaxed),
    }
}

#[test]
fn test_array_type_broadcast_does_not_allocate_for_matching_types() {
    let statistics = measure_allocations(
        || (ArrayType::new_static(DataType::F32, [2, 3]), ArrayType::new_static(DataType::F32, [2, 3])),
        |(left, right)| left.broadcast(&right).unwrap(),
    );
    assert_eq!(statistics, AllocationStatistics::default());
}

#[test]
fn test_array_sin_allocates_one_payload_buffer() {
    // Growing the input from 1 to 4096 elements adds no allocation and exactly the extra output payload bytes.
    let small = measure_allocations(|| Array::vector(vec![1.0f32]).unwrap(), |array| array.sin().unwrap());
    let large = measure_allocations(
        || Array::vector((0..4096).map(|value| value as f32).collect()).unwrap(),
        |array| array.sin().unwrap(),
    );
    assert_eq!(large.allocation_count, small.allocation_count);
    assert_eq!(large.allocated_byte_count - small.allocated_byte_count, (4096 - 1) * size_of::<f32>());
}

#[test]
fn test_array_add_allocates_one_payload_buffer() {
    // Adding equal shapes needs no stride vectors, so only the output payload grows from scalars to vectors.
    let small = measure_allocations(
        || (Array::scalar(1.0f32).unwrap(), Array::scalar(2.0f32).unwrap()),
        |(left, right)| left.add(&right).unwrap(),
    );
    let large = measure_allocations(
        || {
            (
                Array::vector((0..4096).map(|value| value as f32).collect()).unwrap(),
                Array::vector((0..4096).map(|value| value as f32).collect()).unwrap(),
            )
        },
        |(left, right)| left.add(&right).unwrap(),
    );
    assert_eq!(large.allocation_count, small.allocation_count);
    assert_eq!(large.allocated_byte_count - small.allocated_byte_count, (4096 - 1) * size_of::<f32>());
}

#[test]
fn test_array_scalar_broadcast_allocates_only_output_storage() {
    let matrix = Array::matrix(2, 3, vec![1f32, 2., 3., 4., 5., 6.]).unwrap();
    let scalar = Array::scalar(2f32).unwrap();
    let storage = measure_allocations(
        || ArrayType::new_static(DataType::F32, [2, 3]),
        |r#type| Array::uninitialized(r#type).unwrap(),
    );

    // Exercise both input orders and the specialized type inference of multiplication and division.
    let product = measure_allocations(|| (&scalar, &matrix), |(left, right)| left.mul(right).unwrap());
    let quotient = measure_allocations(|| (&matrix, &scalar), |(left, right)| left.div(right).unwrap());
    assert_eq!(product, storage);
    assert_eq!(quotient, storage);
}

#[test]
fn test_array_fill_like_allocates_only_output_storage() {
    let r#type = ArrayType::new_static(DataType::F32, [2, 3]);
    let storage = measure_allocations(|| r#type.clone(), |r#type| Array::uninitialized(r#type).unwrap());
    let fill = measure_allocations(|| Array::uninitialized(r#type).unwrap(), |array| array.fill_like(2.5f64).unwrap());
    assert_eq!(fill, storage);
}

#[test]
fn test_array_select_allocates_one_payload_buffer() {
    // Equal shapes need no broadcast strides, regardless of rank.
    let scalar = measure_allocations(
        || (Array::scalar(true).unwrap(), Array::scalar(1f32).unwrap(), Array::scalar(2f32).unwrap()),
        |(condition, left, right)| condition.select(&left, &right).unwrap(),
    );
    let vector = measure_allocations(
        || {
            (
                Array::vector(vec![true, false]).unwrap(),
                Array::vector(vec![1f32, 2.0]).unwrap(),
                Array::vector(vec![3f32, 4.0]).unwrap(),
            )
        },
        |(condition, left, right)| condition.select(&left, &right).unwrap(),
    );
    assert_eq!(vector.allocation_count, scalar.allocation_count);
    assert_eq!(vector.allocated_byte_count - scalar.allocated_byte_count, size_of::<f32>());

    // Inference can allocate one descriptor to give the condition the branch data type during broadcasting.
    let storage = measure_allocations(
        || ArrayType::new_static(DataType::F32, [2]),
        |r#type| Array::uninitialized(r#type).unwrap(),
    );
    assert!(vector.allocation_count <= storage.allocation_count + 1);
}

#[test]
fn test_array_rng_bit_generator_allocates_no_narrowing_buffer() {
    // Narrow random outputs retain the generated `u32` words and construct their output storage directly,
    // without a third payload-sized narrowing buffer.
    let small = measure_allocations(
        || {
            (
                RandomState::new(Array::vector(vec![42u64, 7]).unwrap()),
                ArrayType::new(DataType::U16, Shape::new(vec![Dimension::Static(1)])),
            )
        },
        |(state, r#type)| state.rng_bit_generator(RandomAlgorithm::ThreeFry, &r#type).unwrap(),
    );
    let large = measure_allocations(
        || {
            (
                RandomState::new(Array::vector(vec![42u64, 7]).unwrap()),
                ArrayType::new(DataType::U16, Shape::new(vec![Dimension::Static(4096)])),
            )
        },
        |(state, r#type)| state.rng_bit_generator(RandomAlgorithm::ThreeFry, &r#type).unwrap(),
    );
    assert_eq!(large.allocation_count, small.allocation_count);
    assert_eq!(
        large.allocated_byte_count - small.allocated_byte_count,
        (4096 - 1) * (size_of::<u32>() + size_of::<u16>()),
    );
}

#[test]
fn test_eager_context_fill_allocates_one_payload_buffer() {
    let small = measure_allocations(
        || ArrayType::new_static(DataType::F32, [1]),
        |r#type| EagerContext::<Array>::new().fill(&r#type, 2.5f32).unwrap(),
    );
    let large = measure_allocations(
        || ArrayType::new_static(DataType::F32, [4096]),
        |r#type| EagerContext::<Array>::new().fill(&r#type, 2.5f32).unwrap(),
    );
    assert_eq!(large.allocation_count, small.allocation_count);
    assert_eq!(large.allocated_byte_count - small.allocated_byte_count, (4096 - 1) * size_of::<f32>());
}

#[test]
fn test_eager_context_iota_allocates_one_payload_buffer() {
    let small = measure_allocations(
        || ArrayType::new(DataType::U32, Shape::new(vec![Dimension::Static(1)])),
        |r#type| EagerContext::<Array>::new().iota(&r#type, 0).unwrap(),
    );
    let large = measure_allocations(
        || ArrayType::new(DataType::U32, Shape::new(vec![Dimension::Static(4096)])),
        |r#type| EagerContext::<Array>::new().iota(&r#type, 0).unwrap(),
    );
    assert_eq!(large.allocation_count, small.allocation_count);
    assert_eq!(large.allocated_byte_count - small.allocated_byte_count, (4096 - 1) * size_of::<u32>());
}

#[test]
fn test_array_ir_type_derive_identity_renaming_does_not_allocate() {
    let statistics = measure_allocations(
        || {
            vec![
                ArrayIrType::Array(ArrayType::new_static(DataType::F32, [2, 3])),
                ArrayIrType::Dimension(DimensionType::from(Dimension::Static(3))),
            ]
        },
        |types| ArrayIrType::derive_identity_renaming(black_box(&types), black_box(&types)).unwrap(),
    );
    assert_eq!(statistics, AllocationStatistics::default());
}
