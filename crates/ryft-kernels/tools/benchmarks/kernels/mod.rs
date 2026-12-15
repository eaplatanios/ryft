//! Workloads that compare the same checked inputs across independently built kernel implementations.

mod attention;
mod cache;
mod execution;
mod matrix;
mod outlining;
mod page_kernel;
mod page_program;
mod pages;
mod profile;
mod qualification;
mod readback;
mod traffic;
mod workers;

#[cfg(feature = "benchmark-tensor-memory")]
mod gather;
#[cfg(feature = "benchmark-tensor-memory")]
mod tensor_memory;
