//! Grouped-query attention and its gradient on B200 and DGX Spark.
//!
//! The caller writes the mathematics as three portable kernels, and this module supplies a fixed _schedule_ for each of
//! them and each GPU. A schedule decides which warps load, multiply and store, and in which order. Lowering matches a
//! definition against the schedule, takes the formulas and the mask from it and traces the PTX kernel with them:
//!
//! ```text
//!   Workload ──┬── lower(forward, statistics, backward) ──┐
//!   shapes,    │   formulas of the caller                 ├──▶ LoweredPass ── assemble ──▶ Kernels ── run ──▶ O, dQ,
//!   mask, GPU  └── handwritten() ─────────────────────────┘    PTX programs    `ptxas`     images             dK, dV
//!                  formulas of FlashAttention-4
//! ```
//!
//! A definition that the schedule does not implement gives a [`LoweringError`] and never falls back to the handwritten
//! formulas. Everything up to [`LoweredPass::programs`] works without a GPU or a CUDA installation.
//!
//! # Kernels of a Pass
//!
//! One graph launches all kernels in the order of [`Kernel::all`]. The caller supplies the arrays in the first row:
//!
//! ```text
//!   Q, K, V                         dO
//!      │                            │
//!      ▼                            ▼
//!   Forward ──▶ O, normalizers ──▶ Preprocess ──▶ row statistics ──▶ Backward ──▶ sums ──▶ Postprocess ──▶ dQ, dK, dV
//! ```
//!
//! [`Kernel::Backward`] also reads Q, K, V and dO. On B200 many blocks add to the same gradients, so [`Kernel::Zero`]
//! clears the sums of dK and dV first. On DGX Spark one block computes its part of dK and dV completely, and only dQ
//! has such sums. [`Array`] describes every array.
//!
//! # Execution
//!
//! [`Kernels::run`] executes one pass on a [`Device`](super::Device). For repeated passes, [`Kernels::prepare`] and
//! [`PreparedPass::capture`] keep the workspace and the graph across calls of [`CapturedPass::replay`].
//!
//! # Example
//!
//! This prints the PTX of a complete pass for DGX Spark. [`Workload::lower`] returns the same type for three portable
//! kernels, whose parameters have the types of [`Workload::forward_inputs`], [`Workload::statistics_inputs`] and
//! [`Workload::backward_inputs`]. The `kernels_ptx_attention` example of Ryft defines them.
//!
//! ```
//! # use ryft_cuda::kernels::ptx::Target;
//! # use ryft_cuda::kernels::ptx::attention::{Kernel, Workload};
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! // 2,048 tokens, 32 query heads, eight key/value heads and 128 channels.
//! let workload = Workload::for_target(Target::Sm121, 2048, 32, 8, 128)?;
//! let pass = workload.handwritten()?;
//! for (_, program) in pass.programs() {
//!     println!("{}", program.emit(None)?.text());
//! }
//!
//! let kernels = pass.programs().map(|(kernel, _)| kernel).collect::<Vec<_>>();
//! assert_eq!(kernels, [Kernel::Forward, Kernel::Preprocess, Kernel::Backward, Kernel::PostprocessQuery]);
//! # Ok(())
//! # }
//! ```
//!
//! # Origin
//!
//! The schedules adapt FlashAttention-4. See the accompanying `LICENSE-FLASH-ATTENTION-4` and
//! `DIFFERENCES-FLASH-ATTENTION-4.md` for attribution and changes.

mod backward;
mod backward_registers;
mod bindings;
mod compiler;
mod dataflow;
mod definitions;
mod execution;
mod forward;
mod forward_registers;
mod graph;
mod postprocess;
mod preprocess;
mod workload;

pub use bindings::Exponentials;
pub use compiler::{Compiler, LOWERING_SHA256, Options};
pub use execution::{CapturedPass, PreparedPass};
pub use graph::{Kernel, Kernels, LoweredPass, LoweringError};
pub use preprocess::{ZERO_BLOCK_BYTES, ZERO_KERNEL};
pub use workload::{Array, CHANNELS, HEADS_PER_GROUP, Mask, ProductMemory, Tiles, Workload};

#[cfg(test)]
mod tests {
    use std::error::Error;

    use crate::kernels::ptx::assembler::Assembler;
    use crate::kernels::ptx::attention::workload::Arrays;
    use crate::kernels::ptx::device::Device;
    use crate::{CudaKernelArgument, CudaKernelLaunch, CudaKernelLauncher, CudaVersion};

    use super::*;

    /// Returns reproducible `BF16` values with magnitudes between 2⁻⁷ and 2.
    pub(super) fn synthetic(count: usize, seed: u32) -> Vec<u8> {
        let mut state = 0x9e37_79b9 ^ (seed + 1);
        let values = (0..count).flat_map(|_| {
            // This is the 32-bit xorshift generator of Marsaglia.
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            let (sign, exponent, fraction) = (state >> 31, 120 + (state >> 8) % 8, state & 0x7f);
            ((sign << 15 | exponent << 7 | fraction) as u16).to_le_bytes()
        });

        values.collect()
    }

    /// Returns the bytes of an `F32` array.
    pub(super) fn float_bytes(values: &[f32]) -> Vec<u8> {
        values.iter().flat_map(|value| value.to_le_bytes()).collect()
    }

    /// Returns the exact values of a `BF16` array.
    pub(super) fn widen(bytes: &[u8]) -> Vec<f64> {
        let values = bytes.as_chunks::<2>().0.iter();
        values.map(|[low, high]| f64::from(f32::from_le_bytes([0, 0, *low, *high]))).collect()
    }

    /// Launches one kernel and returns `results`. They start with a pattern that no kernel writes, so values that the
    /// kernel skips differ from the expected ones.
    pub(super) fn launch<const N: usize>(
        workload: Workload,
        kernel: Kernel,
        arguments: impl for<'o> FnOnce(
            &Workload,
            &CudaKernelLauncher,
            &Arrays<'o>,
        ) -> Result<Vec<CudaKernelArgument<'o>>, crate::Error>,
        inputs: &[(Array, Vec<u8>)],
        results: [Array; N],
    ) -> Result<[Vec<u8>; N], Box<dyn Error>> {
        let image = Assembler::from_env().assemble(&kernel.verify(&workload)?, kernel.grid(&workload))?;
        assert_eq!((image.usage().spill_store_bytes(), image.usage().spill_load_bytes()), (0, 0));

        let device = Device::new()?;
        let arrays = Arrays::new(&workload, |size_bytes| device.allocate(size_bytes))?;
        for array in results {
            device.write(arrays.get(array), &vec![0xa5; workload.size_bytes(array)])?;
        }

        for (array, bytes) in inputs {
            device.write(arrays.get(*array), bytes)?;
        }

        let mut launcher = CudaKernelLauncher::new(CudaVersion::CUDA_13_0)?;
        let launch = CudaKernelLaunch::new(device.stream(), arguments(&workload, &launcher, &arrays)?);

        // SAFETY: The image comes from a verified program, and the arrays belong to its workload. The device keeps its
        // context current on this thread and outlives the launch.
        unsafe {
            launcher.launch(image.artifact(), &launch)?;
            launcher.shutdown()?;
        }

        let results = results.map(|array| device.read(arrays.get(array), workload.size_bytes(array)));
        Ok(results.into_iter().collect::<Result<Vec<_>, _>>()?.try_into().unwrap())
    }
}
