//! Kernels of the complete pass and the order in which one graph launches them.
//!
//! [`Kernel::all`] depends on the GPU of the workload. DGX Spark needs neither the kernel that clears the accumulators
//! of the keys and values nor the one that converts them.

use std::error::Error;

use ryft_kernels::{KernelCompilationError, VerifiedKernel};

use crate::kernels::ptx::assembler::{AssembledKernel, Assembler};
use crate::kernels::ptx::attention::bindings::Exponentials;
use crate::kernels::ptx::attention::compiler::{Compiler, Options};
use crate::kernels::ptx::attention::workload::{Arrays, ProductMemory, Workload};
use crate::kernels::ptx::attention::{
    backward, backward_registers, definitions, forward, forward_registers, postprocess, preprocess,
};
use crate::kernels::ptx::errors::Error as PtxError;
use crate::kernels::ptx::programs::Program;
use crate::kernels::ptx::targets::Target;
use crate::kernels::ptx::verification::VerifiedProgram;
use crate::{
    CudaKernelArgument, CudaKernelGraph, CudaKernelLaunch, CudaKernelLauncher, CudaStream, CudaVersion,
    Error as CudaError,
};

/// Error of the first stage that failed to lower. Its [source](Error::source) is the original binding or verification
/// error.
#[derive(Debug, thiserror::Error)]
#[error("cannot lower `{kernel:?}` for `{target}`: {source}")]
pub struct LoweringError {
    /// Stage that rejected its definition or failed verification.
    kernel: Kernel,

    /// GPU of the workload.
    target: Target,

    /// Reason for the failure.
    #[source]
    source: Box<dyn Error + Send + Sync>,
}

impl LoweringError {
    /// Returns the stage that rejected the definition or failed verification.
    pub fn kernel(&self) -> Kernel {
        self.kernel
    }

    /// Returns the requested GPU target.
    pub fn target(&self) -> Target {
        self.target
    }
}

/// Kernel with its own image. [`Kernel::all`] tells which of them a workload needs. The graph launches
/// [`Self::PostprocessKeyValue`] twice.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum Kernel {
    /// Computes the output and the normalizers.
    Forward,

    /// Clears the key and value accumulators.
    Zero,

    /// Prepares the statistics of each row and clears the query accumulator.
    Preprocess,

    /// Adds the cotangents of all tiles to the accumulators.
    Backward,

    /// Converts the query accumulator.
    PostprocessQuery,

    /// Converts the key or the value accumulator.
    PostprocessKeyValue,
}

impl Kernel {
    /// Returns the kernels of a workload in the order of their first launch. On DGX Spark, the backward kernel computes
    /// the cotangents of the keys and values without accumulators, so nothing has to clear or convert these.
    pub fn all(workload: &Workload) -> &'static [Self] {
        match workload.product_memory() {
            ProductMemory::TensorMemory => &[
                Self::Forward,
                Self::Zero,
                Self::Preprocess,
                Self::Backward,
                Self::PostprocessQuery,
                Self::PostprocessKeyValue,
            ],
            ProductMemory::Registers => &[Self::Forward, Self::Preprocess, Self::Backward, Self::PostprocessQuery],
        }
    }

    /// Checks the direct PTX implementation of this stage.
    ///
    /// # Errors
    ///
    /// Returns an error for a stage outside [`Self::all`] or a program that fails verification.
    pub fn verify(self, workload: &Workload) -> Result<VerifiedProgram, PtxError> {
        if !Self::all(workload).contains(&self) {
            return Err(PtxError::InvalidLayout {
                message: format!("the schedule for `{}` does not use `{self:?}`", workload.target()),
            });
        }

        self.program(workload)?.verify(workload.target())
    }

    /// Returns the number of blocks along each axis of the grid.
    pub fn grid(self, workload: &Workload) -> [u32; 3] {
        match self {
            Self::Forward => workload.forward_grid(),
            Self::Zero | Self::PostprocessKeyValue => workload.key_tile_grid(),
            Self::Preprocess | Self::PostprocessQuery => workload.query_tile_grid(),
            Self::Backward => workload.backward_grid(),
        }
    }

    /// Returns the arguments of each launch of the kernel. Only [`Self::PostprocessKeyValue`] has two launches.
    fn launches<'o>(
        self,
        workload: &Workload,
        launcher: &CudaKernelLauncher,
        arrays: &Arrays<'o>,
    ) -> Result<Vec<Vec<CudaKernelArgument<'o>>>, CudaError> {
        Ok(match (self, workload.product_memory()) {
            (Self::Forward, ProductMemory::TensorMemory) => vec![forward::arguments(workload, launcher, arrays)?],
            (Self::Forward, ProductMemory::Registers) => {
                vec![forward_registers::arguments(workload, launcher, arrays)?]
            }
            (Self::Zero, _) => vec![preprocess::zero_arguments(workload, arrays)],
            (Self::Preprocess, _) => vec![preprocess::arguments(workload, arrays)],
            (Self::Backward, ProductMemory::TensorMemory) => vec![backward::arguments(workload, launcher, arrays)?],
            (Self::Backward, ProductMemory::Registers) => {
                vec![backward_registers::arguments(workload, launcher, arrays)?]
            }
            (Self::PostprocessQuery, _) => vec![postprocess::query_arguments(workload, arrays)],
            (Self::PostprocessKeyValue, _) => {
                vec![postprocess::key_arguments(workload, arrays), postprocess::value_arguments(workload, arrays)]
            }
        })
    }

    /// Returns the arguments of the first launch of the kernel.
    #[cfg(test)]
    pub(super) fn arguments<'o>(
        self,
        workload: &Workload,
        launcher: &CudaKernelLauncher,
        arrays: &Arrays<'o>,
    ) -> Result<Vec<CudaKernelArgument<'o>>, CudaError> {
        Ok(self.launches(workload, launcher, arrays)?.swap_remove(0))
    }

    /// Traces the kernel that is written directly with [`crate::kernels::ptx`].
    fn program(self, workload: &Workload) -> Result<Program, PtxError> {
        match (self, workload.product_memory()) {
            (Self::Forward, ProductMemory::TensorMemory) => forward::program(workload),
            (Self::Forward, ProductMemory::Registers) => forward_registers::program(workload),
            (Self::Zero, _) => preprocess::zero_program(workload),
            (Self::Preprocess, _) => preprocess::program(workload),
            (Self::Backward, ProductMemory::TensorMemory) => backward::program(workload),
            (Self::Backward, ProductMemory::Registers) => backward_registers::program(workload),
            (Self::PostprocessQuery, _) => postprocess::query_program(workload),
            (Self::PostprocessKeyValue, _) => postprocess::key_value_program(workload),
        }
    }
}

impl Workload {
    /// Lowers three portable definitions into a complete forward and backward pass without requiring CUDA.
    ///
    /// Each definition describes one sequence. All three must match this workload's mask, packing, parameter roles and
    /// tile order. The statistics must pass dO through unchanged because backward reads dO directly. The caller remains
    /// responsible for the mathematics, including the sign of the row sum and the base of the normalizer. The schedule
    /// supplies the zeroing and conversion kernels for the accumulators that it uses.
    ///
    /// # Errors
    ///
    /// Returns the first definition or PTX verification error. An unsupported definition never selects handwritten
    /// attention.
    pub fn lower(
        self,
        forward: VerifiedKernel<'_>,
        statistics: VerifiedKernel<'_>,
        backward: VerifiedKernel<'_>,
        exponentials: Exponentials,
    ) -> Result<LoweredPass, LoweringError> {
        LoweredPass::new(self, |kernel| {
            let conversion;
            let definition = match kernel {
                Kernel::Forward => forward,
                Kernel::Zero => return Ok(kernel.verify(&self)?),
                Kernel::Preprocess => statistics,
                Kernel::Backward => backward,
                Kernel::PostprocessQuery | Kernel::PostprocessKeyValue => {
                    let arrays = if kernel == Kernel::PostprocessQuery {
                        postprocess::QUERY_ARRAYS
                    } else {
                        postprocess::KEY_ARRAYS
                    };

                    conversion = definitions::conversion(&self.single_sequence(), arrays)?;
                    conversion.verify()?
                }
            };

            Ok(Options::new(kernel, self, exponentials).lower(definition, self.target())?)
        })
    }

    /// Checks the direct PTX implementation of each stage, for comparison with the portable definitions.
    ///
    /// # Errors
    ///
    /// Returns the first error of tracing or verifying a stage.
    pub fn handwritten(self) -> Result<LoweredPass, LoweringError> {
        LoweredPass::new(self, |kernel| Ok(kernel.verify(&self)?))
    }
}

/// Verified programs of a complete pass. They own their instructions and no longer borrow the definitions.
pub struct LoweredPass {
    /// Workload whose shapes the programs contain.
    workload: Workload,

    /// Programs in the order of [`Kernel::all`].
    programs: Vec<VerifiedProgram>,
}

impl LoweredPass {
    /// Lowers each kernel of a workload with `lower`.
    fn new(
        workload: Workload,
        lower: impl Fn(Kernel) -> Result<VerifiedProgram, Box<dyn Error + Send + Sync>>,
    ) -> Result<Self, LoweringError> {
        let programs = Kernel::all(&workload)
            .iter()
            .map(|&kernel| lower(kernel).map_err(|source| LoweringError { kernel, target: workload.target(), source }))
            .collect::<Result<_, _>>()?;

        Ok(Self { workload, programs })
    }

    /// Returns the shapes and target used for all programs in this pass.
    pub fn workload(&self) -> Workload {
        self.workload
    }

    /// Returns one program per image in first-launch order. The key and value conversions share an image.
    pub fn programs(&self) -> impl Iterator<Item = (Kernel, &VerifiedProgram)> {
        Kernel::all(&self.workload).iter().copied().zip(&self.programs)
    }

    /// Assembles exactly the programs returned by [`Self::programs`] with their original grids.
    ///
    /// # Errors
    ///
    /// Returns the first assembly error.
    pub fn assemble(&self, assembler: &Assembler) -> Result<Kernels, KernelCompilationError<PtxError>> {
        let compiler = Compiler::new(assembler);
        let images = self.programs().map(|(kernel, program)| compiler.assemble(program, kernel, &self.workload));
        Ok(Kernels { workload: self.workload, images: images.collect::<Result<_, _>>()? })
    }
}

/// Assembled kernels of one workload.
pub struct Kernels {
    /// Workload whose shapes the images contain.
    workload: Workload,

    /// Images in the order of [`Kernel::all`].
    images: Vec<AssembledKernel>,
}

impl Kernels {
    /// Returns the workload for which these images were assembled.
    pub fn workload(&self) -> Workload {
        self.workload
    }

    /// Returns the kernels with their images in the order of their first launch.
    pub fn images(&self) -> impl Iterator<Item = (Kernel, &AssembledKernel)> {
        Kernel::all(&self.workload).iter().copied().zip(&self.images)
    }

    /// Records the complete pass on `arrays` in one graph. FlashAttention-4 uses the same order.
    ///
    /// # Safety
    ///
    /// The arrays must have the sizes of the workload of these kernels. The context of `stream` must be current until
    /// the graph is shut down, and nothing else may use the stream while this function runs.
    pub(super) unsafe fn capture_graph<'o>(
        &self,
        stream: CudaStream<'o>,
        arrays: &Arrays<'o>,
    ) -> Result<CudaKernelGraph<'o>, CudaError> {
        let launcher = CudaKernelLauncher::new(CudaVersion::CUDA_13_0)?;
        let mut launches = Vec::new();
        for (kernel, image) in self.images() {
            for arguments in kernel.launches(&self.workload, &launcher, arrays)? {
                launches.push((image.artifact(), CudaKernelLaunch::new(stream, arguments)));
            }
        }

        let launches = launches.iter().map(|(artifact, launch)| (*artifact, launch)).collect::<Vec<_>>();

        // SAFETY: The images come from verified programs. The caller guarantees the rest.
        unsafe { CudaKernelGraph::capture(CudaVersion::CUDA_13_0, &launches) }
    }
}

#[cfg(test)]
mod tests {
    use std::ptr::without_provenance_mut;

    use crate::CudaDevicePointer;
    use crate::kernels::ptx::attention::workload::Array;
    use crate::launchers::tests::test_launcher_for_version;

    use super::*;

    #[test]
    fn test_kernel_verify() {
        for tokens in [2048, 8192, 32768] {
            let workload = Workload::new(tokens, 32, 8, 128).unwrap();
            let resources = Kernel::all(&workload).iter().map(|kernel| {
                let program = kernel.verify(&workload).unwrap();
                let resources = program.resources();
                assert_eq!(resources.local_bytes(), 0);
                let name = program.signature().name().to_string();
                (name, resources.blocks_per_cluster(), resources.threads(), resources.shared_bytes())
            });

            assert_eq!(
                resources.collect::<Vec<_>>(),
                [
                    ("attention_forward".to_string(), 1, 512, 232448),
                    ("attention_zero".to_string(), 1, 256, 0),
                    ("attention_preprocess".to_string(), 1, 256, 0),
                    ("attention_backward".to_string(), 2, 512, 231424),
                    ("attention_postprocess_query".to_string(), 1, 128, 32768),
                    ("attention_postprocess_key_value".to_string(), 1, 128, 32768),
                ],
            );
        }
    }

    #[test]
    fn test_kernel_verify_registers() {
        for tokens in [64, 2048, 8192, 32768] {
            let workload = Workload::for_target(Target::Sm121, tokens, 32, 8, 128).unwrap();
            let resources = Kernel::all(&workload).iter().map(|kernel| {
                let program = kernel.verify(&workload).unwrap();
                let resources = program.resources();
                assert_eq!((resources.blocks_per_cluster(), resources.local_bytes()), (1, 0));
                (program.signature().name().to_string(), resources.threads(), resources.shared_bytes())
            });

            assert_eq!(
                resources.collect::<Vec<_>>(),
                [
                    ("attention_forward".to_string(), 256, 99328),
                    ("attention_preprocess".to_string(), 256, 0),
                    ("attention_backward".to_string(), 256, 99328),
                    ("attention_postprocess_query".to_string(), 128, 32768),
                ],
            );
        }
    }

    #[test]
    fn test_kernel_verify_unused() {
        let spark = Workload::for_target(Target::Sm121, 64, 8, 2, 128).unwrap();
        for kernel in [Kernel::Zero, Kernel::PostprocessKeyValue] {
            let error = kernel.verify(&spark).unwrap_err();
            assert!(matches!(
                error,
                PtxError::InvalidLayout { message }
                    if message == format!("the schedule for `sm_121` does not use `{kernel:?}`"),
            ));
        }
    }

    #[test]
    fn test_kernel_grid() {
        let workload = Workload::new(512, 8, 2, 128).unwrap();
        let grids = Kernel::all(&workload).iter().map(|kernel| kernel.grid(&workload)).collect::<Vec<_>>();
        assert_eq!(grids, [[8, 2, 1], [4, 2, 1], [8, 4, 1], [4, 4, 1], [8, 4, 1], [4, 2, 1]]);
    }

    #[test]
    fn test_kernel_launches() {
        let launcher = test_launcher_for_version(CudaVersion::CUDA_13_0);
        let b200 = Workload::new(512, 8, 2, 128).unwrap();
        let spark = Workload::for_target(Target::Sm121, 64, 8, 2, 128).unwrap();
        for workload in [b200, b200.with_lengths(2).unwrap(), spark] {
            let mut address = 0usize;
            let arrays = Arrays::new(&workload, |_| {
                address += 256;

                // SAFETY: These distinct identities only reach the test driver's tensor map encoder.
                unsafe { CudaDevicePointer::from_c_api(without_provenance_mut(address)) }
            })
            .unwrap();

            let mut actual = Vec::new();
            for &kernel in Kernel::all(&workload) {
                for arguments in kernel.launches(&workload, &launcher, &arrays).unwrap() {
                    let is_map = |argument: &&CudaKernelArgument| matches!(argument, CudaKernelArgument::TensorMap(_));
                    let maps = arguments.iter().take_while(is_map).count();
                    let pointers = arguments.into_iter().map(|argument| match argument {
                        CudaKernelArgument::TensorMap(map) => map.pointer(),
                        CudaKernelArgument::DevicePointer(pointer) => pointer,
                        CudaKernelArgument::Scalar(_) => panic!("unexpected scalar in {kernel:?}"),
                    });

                    actual.push((kernel, maps, pointers.collect::<Vec<_>>()));
                }
            }

            let mut expected = Vec::new();
            let mut launch = |kernel, maps, roles: &[Array]| {
                let length = workload.uses(Array::Length).then_some(Array::Length);
                let pointers = roles.iter().copied().chain(length).map(|role| arrays.get(role));
                expected.push((kernel, maps, pointers.collect::<Vec<_>>()));
            };

            launch(Kernel::Forward, 4, &[Array::Query, Array::Key, Array::Value, Array::Output, Array::LogNormalizer]);
            if workload != spark {
                launch(Kernel::Zero, 0, &[Array::KeyAccumulator, Array::ValueAccumulator]);
            }

            launch(
                Kernel::Preprocess,
                0,
                &[
                    Array::Output,
                    Array::OutputCotangent,
                    Array::LogNormalizer,
                    Array::RowNormalizer,
                    Array::RowSum,
                    Array::QueryAccumulator,
                ],
            );

            if workload == spark {
                launch(
                    Kernel::Backward,
                    6,
                    &[
                        Array::Query,
                        Array::OutputCotangent,
                        Array::Key,
                        Array::Value,
                        Array::KeyCotangent,
                        Array::ValueCotangent,
                        Array::RowNormalizer,
                        Array::RowSum,
                        Array::QueryAccumulator,
                    ],
                );
            } else {
                launch(
                    Kernel::Backward,
                    7,
                    &[
                        Array::Query,
                        Array::Query,
                        Array::Key,
                        Array::Key,
                        Array::Value,
                        Array::OutputCotangent,
                        Array::OutputCotangent,
                        Array::RowNormalizer,
                        Array::RowSum,
                        Array::QueryAccumulator,
                        Array::KeyAccumulator,
                        Array::ValueAccumulator,
                    ],
                );
            }

            launch(Kernel::PostprocessQuery, 0, &[Array::QueryAccumulator, Array::QueryCotangent]);
            if workload != spark {
                launch(Kernel::PostprocessKeyValue, 0, &[Array::KeyAccumulator, Array::KeyCotangent]);
                launch(Kernel::PostprocessKeyValue, 0, &[Array::ValueAccumulator, Array::ValueCotangent]);
            }

            assert_eq!(actual, expected);
        }
    }

    #[test]
    fn test_workload_lower_unsupported() {
        // A conversion has other parameters than the forward pass, whose definition comes first.
        let workload = Workload::new(512, 8, 2, 128).unwrap();
        let definition = workload.query_conversion().unwrap();
        let kernel = definition.verify().unwrap();
        let error = workload.lower(kernel, kernel, kernel, Exponentials::Hardware).err().unwrap();
        assert_eq!((error.kernel(), error.target()), (Kernel::Forward, Target::Sm100a));
        assert_eq!(error.to_string(), format!("cannot lower `Forward` for `sm_100a`: {}", error.source().unwrap()));
    }

    #[test]
    fn test_workload_handwritten() {
        let register_workload = Workload::for_target(Target::Sm121, 64, 8, 2, 128).unwrap();
        for workload in [Workload::new(512, 8, 2, 128).unwrap(), register_workload] {
            let pass = workload.handwritten().unwrap();
            assert_eq!(pass.workload(), workload);
            assert!(pass.programs().map(|(kernel, _)| kernel).eq(Kernel::all(&workload).iter().copied()));
            for (kernel, program) in pass.programs() {
                let expected = kernel.verify(&workload).unwrap();
                assert!(
                    program.emit(None).unwrap().text() == expected.emit(None).unwrap().text(),
                    "{kernel:?} differs"
                );
            }
        }
    }
}
