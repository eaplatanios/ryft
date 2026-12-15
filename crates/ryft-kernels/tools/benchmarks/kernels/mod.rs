//! Workloads that compare the same checked inputs across independently built kernel implementations.

mod attention;
mod cache;
mod execution;
mod matrix;
mod page_kernel;
mod page_program;
mod pages;
mod qualification;
mod readback;
#[cfg(feature = "benchmark-tensor-memory")]
mod tensor_memory;
mod traffic;
