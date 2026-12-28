//! Count allocations separately so the atomic operations do not affect the timing build.

use std::alloc::{GlobalAlloc, Layout, System};
use std::hint::black_box;
use std::sync::atomic::{AtomicUsize, Ordering};

use serde_json::{Value, json};

/// Allocator that counts the memory in use, including held results.
struct CountingAllocator;

/// Number of allocations so far.
static ALLOCATION_COUNT: AtomicUsize = AtomicUsize::new(0);

/// Number of allocated bytes.
static ALLOCATED_SIZE: AtomicUsize = AtomicUsize::new(0);

/// Largest value of [`ALLOCATED_SIZE`] since [`measure`] last reset it.
static PEAK_ALLOCATED_SIZE: AtomicUsize = AtomicUsize::new(0);

#[global_allocator]
static ALLOCATOR: CountingAllocator = CountingAllocator;

// SAFETY: Every function forwards its arguments to `System`, which upholds the contract of `GlobalAlloc`. The counters
// do not allocate.
unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        // SAFETY: Pass the caller's layout to the same allocator as in dealloc.
        let pointer = unsafe { System.alloc(layout) };
        if !pointer.is_null() {
            count_allocation(layout.size());
        }
        pointer
    }

    unsafe fn dealloc(&self, pointer: *mut u8, layout: Layout) {
        ALLOCATED_SIZE.fetch_sub(layout.size(), Ordering::Relaxed);
        // SAFETY: The original allocation came from System with this layout.
        unsafe { System.dealloc(pointer, layout) }
    }

    unsafe fn realloc(&self, pointer: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        // SAFETY: Forward the original System allocation and the caller's new size unchanged.
        let pointer = unsafe { System.realloc(pointer, layout, new_size) };
        if !pointer.is_null() {
            ALLOCATED_SIZE.fetch_sub(layout.size(), Ordering::Relaxed);
            count_allocation(new_size);
        }
        pointer
    }
}

/// Counts an allocation of `size` bytes.
fn count_allocation(size: usize) {
    ALLOCATION_COUNT.fetch_add(1, Ordering::Relaxed);
    let allocated = ALLOCATED_SIZE.fetch_add(size, Ordering::Relaxed) + size;
    PEAK_ALLOCATED_SIZE.fetch_max(allocated, Ordering::Relaxed);
}

/// Measures one operation. A cache eviction can leave fewer live bytes than the initial count.
pub(super) fn measure<O>(call: impl FnOnce() -> O) -> Value {
    let count = ALLOCATION_COUNT.load(Ordering::Relaxed);
    let size = ALLOCATED_SIZE.load(Ordering::Relaxed);
    PEAK_ALLOCATED_SIZE.store(size, Ordering::Relaxed);

    let output = black_box(call());
    let count = ALLOCATION_COUNT.load(Ordering::Relaxed) - count;
    let peak = PEAK_ALLOCATED_SIZE.load(Ordering::Relaxed) - size;
    let live = ALLOCATED_SIZE.load(Ordering::Relaxed);

    // Separate memory owned by the result from memory retained by the tokenizer.
    drop(output);
    let retained = ALLOCATED_SIZE.load(Ordering::Relaxed);
    json!({
        "allocations": count,
        "peak_bytes": peak,
        "result_bytes": live as i128 - retained as i128,
        "growth_bytes": retained as i128 - size as i128,
    })
}
