//! Pairs the same executable with both submitting hosts, independently of capture order.
//!
//! The benchmark patch gives each wrapper a borrowed replay target. The owned executable and its scratch remain
//! attached to the original wrapper throughout the experiment.

use std::collections::HashSet;
use std::ffi::c_void;

use super::{CASES, Graph};

/// Selects either the original or exchanged assignment between synchronized batches.
pub(super) fn select(graphs: &mut [Vec<Graph<'_>>; 2], exchanged: bool) {
    let [first, second] = graphs;
    assert_eq!(first.len(), second.len());

    for (left, right) in first.iter_mut().zip(second) {
        let (mut left_target, mut right_target) = (left.binding().0, right.binding().0);
        if exchanged {
            std::mem::swap(&mut left_target, &mut right_target);
        }

        // SAFETY: Matching indices bind the same kernel and user buffers on one stream. Both owners outlive the last
        // wait. Either owner drains the shared stream if a submission fails.
        unsafe {
            left.select(left_target);
            right.select(right_target);
        }
    }
}

/// Verifies distinct live captures and logs the scratch addresses of the two small shifts.
pub(super) fn check_captures(graphs: &[Vec<Graph<'_>>; 2], generation: usize, buffers: usize) {
    let mut handles = HashSet::new();
    let mut addresses = HashSet::new();

    for (slot, group) in graphs.iter().enumerate() {
        for (index, graph) in group.iter().enumerate() {
            let (handle, scratch) = graph.binding();
            assert!(!handle.is_null() && handles.insert(handle));
            assert_eq!(scratch.is_some(), matches!(CASES[index / buffers].0, "shifted" | "reverse"));
            if let Some(address) = scratch {
                assert!(address != 0 && addresses.insert(address));
                println!("SCRATCH {generation} {slot} {index} {handle:p} {address}");
            }
        }
    }
}

impl Graph<'_> {
    /// Returns the owned executable and its scratch address, regardless of the current assignment.
    fn binding(&self) -> (*mut c_void, Option<u64>) {
        match self {
            Self::Baseline(graph) => graph.benchmark_binding(),
            Self::Candidate(graph) => graph.benchmark_binding(),
        }
    }

    /// Borrows an equivalent executable whose owner must remain live through synchronization.
    unsafe fn select(&mut self, target: *mut c_void) {
        // SAFETY: The caller pairs equivalent captures and retains both owners on the same stream.
        unsafe {
            match self {
                Self::Baseline(graph) => graph.select_benchmark_target(target),
                Self::Candidate(graph) => graph.select_benchmark_target(target),
            }
        }
    }
}
