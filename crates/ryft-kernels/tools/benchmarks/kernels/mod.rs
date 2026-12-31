//! Workloads that compare the same checked inputs across independently built kernel implementations.

mod artifacts;
mod attention;
mod boundary;
mod cache;
mod conformance;
mod execution;
mod matrix;
mod page_kernel;
mod page_program;
mod pages;
mod profile;
mod qualification;
mod readback;
mod replay;
mod selection;
mod traffic;
mod workers;

#[cfg(feature = "benchmark-tensor-memory")]
mod gather;
#[cfg(feature = "benchmark-tensor-memory")]
mod grouped;
#[cfg(feature = "benchmark-tensor-memory")]
mod tensor_memory;
