//! Kernels of the complete pass and the order in which one graph launches them.

use std::error::Error;

use ryft::cuda::kernels::ptx::{AssembledKernel, Assembler, Program, Target, VerifiedProgram};
use ryft::cuda::{CudaKernelArgument, CudaKernelGraph, CudaKernelLaunch, CudaKernelLauncher, CudaStream, CudaVersion};
use ryft::kernels::KernelSchedule;

use super::compiler::{Compiler, Formulas};
use super::workload::{Arrays, Workload};
use super::{backward, forward, postprocess, preprocess};

/// Kernel with its own image. The graph launches [`Self::PostprocessKeyValue`] twice.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(super) enum Kernel {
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
    /// All kernels in the order of their first launch.
    pub(super) const ALL: [Self; 6] = [
        Self::Forward,
        Self::Zero,
        Self::Preprocess,
        Self::Backward,
        Self::PostprocessQuery,
        Self::PostprocessKeyValue,
    ];

    /// Traces the kernel for one workload and checks it for B200. This needs no assembler.
    ///
    /// # Errors
    ///
    /// Returns an error if the program is invalid or if the kernel does not implement the definition that `formulas`
    /// selects.
    pub(super) fn verify(self, workload: &Workload, formulas: Formulas) -> Result<VerifiedProgram, Box<dyn Error>> {
        match formulas.definition(self, workload)? {
            Some((definition, options)) => Ok(options.lower(definition.verify()?, Target::Sm100a)?),
            None => Ok(self.program(workload)?.verify(Target::Sm100a)?),
        }
    }

    /// Assembles the kernel for one workload.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`Self::verify`] and [`Assembler::assemble`].
    pub(super) fn assemble(
        self,
        workload: &Workload,
        formulas: Formulas,
        assembler: &Assembler,
    ) -> Result<AssembledKernel, Box<dyn Error>> {
        match formulas.definition(self, workload)? {
            Some((definition, options)) => {
                let (compiler, schedule) = (Compiler::new(assembler), KernelSchedule::new());
                Ok(definition.verify()?.compile(&compiler, &Target::Sm100a, &options, &schedule)?)
            }
            None => {
                let program = self.program(workload)?.verify(Target::Sm100a)?;
                Ok(assembler.assemble(&program, self.grid(workload))?)
            }
        }
    }

    /// Returns the number of blocks along each axis of the grid.
    pub(super) fn grid(self, workload: &Workload) -> [u32; 3] {
        match self {
            Self::Forward => workload.forward_grid(),
            Self::Zero | Self::PostprocessKeyValue => workload.key_tile_grid(),
            Self::Preprocess | Self::PostprocessQuery => workload.query_tile_grid(),
            Self::Backward => workload.backward_grid(),
        }
    }

    /// Returns the launches of the complete pass with their arguments. FlashAttention-4 uses the same order.
    fn sequence<'o>(
        workload: &Workload,
        launcher: &CudaKernelLauncher,
        arrays: &Arrays<'o>,
    ) -> Result<Vec<(Self, Vec<CudaKernelArgument<'o>>)>, ryft::cuda::Error> {
        Ok(vec![
            (Self::Forward, forward::arguments(workload, launcher, arrays)?),
            (Self::Zero, preprocess::zero_arguments(arrays)),
            (Self::Preprocess, preprocess::arguments(arrays)),
            (Self::Backward, backward::arguments(workload, launcher, arrays)?),
            (Self::PostprocessQuery, postprocess::query_arguments(arrays)),
            (Self::PostprocessKeyValue, postprocess::key_arguments(arrays)),
            (Self::PostprocessKeyValue, postprocess::value_arguments(arrays)),
        ])
    }

    /// Traces the kernel that is written directly with [`ryft::cuda::kernels::ptx`].
    fn program(self, workload: &Workload) -> Result<Program, ryft::cuda::kernels::ptx::Error> {
        match self {
            Self::Forward => forward::program(workload),
            Self::Zero => preprocess::zero_program(workload),
            Self::Preprocess => preprocess::program(workload),
            Self::Backward => backward::program(workload),
            Self::PostprocessQuery => postprocess::query_program(workload),
            Self::PostprocessKeyValue => postprocess::key_value_program(workload),
        }
    }
}

/// Assembled kernels of one workload.
pub(super) struct Kernels {
    /// Workload whose shapes the images contain.
    workload: Workload,

    /// Images in the order of [`Kernel::ALL`].
    images: Vec<AssembledKernel>,
}

impl Kernels {
    /// Assembles every kernel.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`Kernel::assemble`].
    pub(super) fn assemble(
        workload: Workload,
        formulas: Formulas,
        assembler: &Assembler,
    ) -> Result<Self, Box<dyn Error>> {
        let images = Kernel::ALL
            .into_iter()
            .map(|kernel| kernel.assemble(&workload, formulas, assembler))
            .collect::<Result<_, _>>()?;
        Ok(Self { workload, images })
    }

    /// Returns the image of a kernel.
    pub(super) fn image(&self, kernel: Kernel) -> &AssembledKernel {
        &self.images[kernel as usize]
    }

    /// Records the complete pass on `arrays` in one graph.
    ///
    /// # Safety
    ///
    /// The arrays must have the sizes of the workload of these kernels. The context of `stream` must be current until
    /// the graph is shut down, and nothing else may use the stream while this function runs.
    pub(super) unsafe fn capture<'o>(
        &self,
        stream: CudaStream<'o>,
        arrays: &Arrays<'o>,
    ) -> Result<CudaKernelGraph<'o>, Box<dyn Error>> {
        let launcher = CudaKernelLauncher::new(CudaVersion::CUDA_13_0)?;
        let launches = Kernel::sequence(&self.workload, &launcher, arrays)?
            .into_iter()
            .map(|(kernel, arguments)| (self.image(kernel).artifact(), CudaKernelLaunch::new(stream, arguments)))
            .collect::<Vec<_>>();
        let launches = launches.iter().map(|(artifact, launch)| (*artifact, launch)).collect::<Vec<_>>();

        // SAFETY: The images come from verified programs. The caller guarantees the rest.
        Ok(unsafe { CudaKernelGraph::capture(CudaVersion::CUDA_13_0, &launches)? })
    }
}

#[cfg(test)]
mod tests {
    use std::array::from_fn;

    use super::super::benchmark::synthetic;
    use super::super::device::Device;
    use super::super::tests::widen;
    use super::super::workload::{Array, CHANNELS, HEADS_PER_GROUP};
    use super::*;

    /// Computes the output and the cotangents of the queries, keys and values in `f64`.
    fn attention(workload: &Workload, [queries, keys, values, cotangents]: [Vec<f64>; 4]) -> [Vec<f64>; 4] {
        let (channels, heads) = (CHANNELS as usize, workload.query_heads() as usize);
        let key_value_heads = workload.key_value_heads() as usize;
        let mut results = [&queries, &queries, &keys, &values].map(|array| vec![0.0; array.len()]);
        let dot = |left: &[f64], right: &[f64]| left.iter().zip(right).map(|(left, right)| left * right).sum::<f64>();
        let add = |target: &mut [f64], factor: f64, source: &[f64]| {
            target.iter_mut().zip(source).for_each(|(target, source)| *target += factor * source);
        };

        for token in 0..workload.tokens() as usize {
            for head in 0..heads {
                let row = (token * heads + head) * channels..(token * heads + head + 1) * channels;
                let (query, cotangent) = (&queries[row.clone()], &cotangents[row.clone()]);
                let visible = (0..=token).map(|key| {
                    let start = (key * key_value_heads + head / HEADS_PER_GROUP as usize) * channels;
                    start..start + channels
                });
                let visible = visible.collect::<Vec<_>>();
                let scores = visible.iter().map(|key| dot(query, &keys[key.clone()])).collect::<Vec<_>>();
                let maximum = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let sum = scores.iter().map(|score| (score - maximum).exp()).sum::<f64>();
                let probabilities = scores.iter().map(|score| (score - maximum).exp() / sum).collect::<Vec<_>>();

                for (key, probability) in visible.iter().zip(&probabilities) {
                    add(&mut results[0][row.clone()], *probability, &values[key.clone()]);
                }
                let row_sum = dot(&results[0][row.clone()], cotangent);
                for (key, probability) in visible.iter().zip(&probabilities) {
                    let score_cotangent = probability * (dot(cotangent, &values[key.clone()]) - row_sum);
                    add(&mut results[1][row.clone()], score_cotangent, &keys[key.clone()]);
                    add(&mut results[2][key.clone()], score_cotangent, query);
                    add(&mut results[3][key.clone()], *probability, cotangent);
                }
            }
        }
        results
    }

    #[test]
    fn test_kernel_all() {
        // `Kernels::image` uses the declaration order as its index.
        assert_eq!(Kernel::ALL.map(|kernel| kernel as usize), from_fn(|index| index));
    }

    // FlashAttention-4 launched its kernels with the same resources.
    #[test]
    fn test_kernel_verify() {
        for tokens in [2048, 8192, 32768] {
            let workload = Workload::new(tokens, 32, 8, 128).unwrap();
            let resources = Kernel::ALL.map(|kernel| {
                let program = kernel.verify(&workload, Formulas::Handwritten).unwrap();
                let resources = program.resources();
                assert_eq!(resources.local_bytes(), 0);
                let name = program.signature().name().to_string();
                (name, resources.blocks_per_cluster(), resources.threads(), resources.shared_bytes())
            });
            assert_eq!(
                resources,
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
    #[ignore = "requires a B200 GPU and `ptxas`"]
    fn test_kernels_capture_on_device() {
        const GUARD_BYTES: usize = 4096;
        // As `F32`, four of these bytes are 3.4e38. A kernel that reads values which nothing has written, such as an
        // accumulator that is not clear or a normalizer that is not ready, therefore gives a wrong result.
        const PATTERN: u8 = 0x7f;
        let inputs = [Array::Query, Array::Key, Array::Value, Array::OutputCotangent];
        let outputs = [Array::Output, Array::QueryCotangent, Array::KeyCotangent, Array::ValueCotangent];
        let device = Device::new().unwrap();
        for (pack_factor, formulas) in [(1, "handwritten"), (2, "handwritten"), (1, "derived"), (2, "derived")] {
            let workload = Workload::new(512, 8, 2, CHANNELS).unwrap().with_pack_factor(pack_factor).unwrap();
            let kernels = Kernels::assemble(workload, formulas.parse().unwrap(), &Assembler::from_env()).unwrap();
            let arrays = Arrays::new(&workload, |size_bytes| device.allocate(size_bytes + GUARD_BYTES)).unwrap();
            for array in Array::ALL {
                device.write(arrays.get(array), &vec![PATTERN; workload.size_bytes(array) + GUARD_BYTES]).unwrap();
            }
            let values = inputs.map(|array| synthetic(workload.size_bytes(array) / 2, array as u32));
            for (array, bytes) in inputs.into_iter().zip(&values) {
                device.write(arrays.get(array), bytes).unwrap();
            }

            // SAFETY: The arrays belong to the workload. The device keeps its context current and outlives the graph.
            unsafe {
                let mut graph = kernels.capture(device.stream(), &arrays).unwrap();
                graph.launch().unwrap();
                graph.synchronize().unwrap();
                graph.shutdown().unwrap();
            }

            for array in Array::ALL {
                let size_bytes = workload.size_bytes(array);
                let bytes = device.read(arrays.get(array), size_bytes + GUARD_BYTES).unwrap();
                let guard = &bytes[size_bytes..];
                assert!(guard.iter().all(|byte| *byte == PATTERN), "a {formulas} kernel wrote behind `{array:?}`");
            }
            for (array, bytes) in inputs.into_iter().zip(&values) {
                assert!(device.read(arrays.get(array), bytes.len()).unwrap() == *bytes, "`{array:?}` changed");
            }
            let expected = attention(&workload, values.map(|bytes| widen(&bytes)));
            for (array, expected) in outputs.into_iter().zip(expected) {
                let actual = widen(&device.read(arrays.get(array), workload.size_bytes(array)).unwrap());
                let difference = actual.iter().zip(&expected).map(|(actual, expected)| (actual - expected).powi(2));
                let magnitude = expected.iter().map(|expected| expected.powi(2)).sum::<f64>();
                let error = (difference.sum::<f64>() / magnitude).sqrt();
                assert!(
                    error < 0.01,
                    "`{array:?}` has a relative error of {error} with {formulas} formulas and packing {pack_factor}",
                );
            }
        }
    }
}
