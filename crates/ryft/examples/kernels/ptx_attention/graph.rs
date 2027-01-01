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
            (Self::Zero, preprocess::zero_arguments(workload, arrays)),
            (Self::Preprocess, preprocess::arguments(workload, arrays)),
            (Self::Backward, backward::arguments(workload, launcher, arrays)?),
            (Self::PostprocessQuery, postprocess::query_arguments(workload, arrays)),
            (Self::PostprocessKeyValue, postprocess::key_arguments(workload, arrays)),
            (Self::PostprocessKeyValue, postprocess::value_arguments(workload, arrays)),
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
    use super::super::workload::{Array, CHANNELS, HEADS_PER_GROUP, Mask};
    use super::*;

    /// Inputs of the complete pass besides the lengths.
    const INPUTS: [Array; 4] = [Array::Query, Array::Key, Array::Value, Array::OutputCotangent];

    /// Results of the complete pass besides the log normalizers.
    const OUTPUTS: [Array; 4] = [Array::Output, Array::QueryCotangent, Array::KeyCotangent, Array::ValueCotangent];

    /// Formulas to test.
    const FORMULAS: [&str; 2] = ["handwritten", "derived"];

    /// Computes [`OUTPUTS`] in `f64`. The inputs have the order of [`INPUTS`], and `lengths` contains the number of
    /// tokens of each sequence. Everything that belongs to padding is zero.
    fn attention(workload: &Workload, lengths: &[u32], inputs: &[Vec<f64>; 4]) -> [Vec<f64>; 4] {
        let [queries, keys, values, cotangents] = inputs;
        let (channels, heads) = (CHANNELS as usize, workload.query_heads() as usize);
        let key_value_heads = workload.key_value_heads() as usize;
        let mut results = [queries, queries, keys, values].map(|array| vec![0.0; array.len()]);
        let dot = |left: &[f64], right: &[f64]| left.iter().zip(right).map(|(left, right)| left * right).sum::<f64>();
        let add = |target: &mut [f64], factor: f64, source: &[f64]| {
            target.iter_mut().zip(source).for_each(|(target, source)| *target += factor * source);
        };

        for (sequence, length) in lengths.iter().enumerate() {
            let first = sequence * workload.tokens() as usize;
            for (token, head) in (0..*length as usize).flat_map(|token| (0..heads).map(move |head| (token, head))) {
                let row = ((first + token) * heads + head) * channels;
                let row = row..row + channels;
                let (query, cotangent) = (&queries[row.clone()], &cotangents[row.clone()]);
                let keys_end = match workload.mask() {
                    Mask::Causal => token + 1,
                    Mask::Lengths { .. } => *length as usize,
                };
                let visible = (0..keys_end).map(|key| {
                    let start = ((first + key) * key_value_heads + head / HEADS_PER_GROUP as usize) * channels;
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

    /// Runs the complete pass once on new arrays and returns their contents in the order of [`Array::ALL`]. Checks that
    /// no kernel changes an input or writes behind an array.
    fn run(device: &Device, kernels: &Kernels, inputs: &[(Array, Vec<u8>)]) -> Vec<Vec<u8>> {
        const GUARD_BYTES: usize = 4096;
        // As `F32`, four of these bytes are 3.4e38. A kernel that reads values which nothing has written, such as an
        // accumulator that is not clear or a normalizer that is not ready, therefore gives a wrong result.
        const PATTERN: u8 = 0x7f;
        let workload = &kernels.workload;
        let arrays = Arrays::new(workload, |size_bytes| device.allocate(size_bytes + GUARD_BYTES)).unwrap();
        for array in Array::ALL {
            device.write(arrays.get(array), &vec![PATTERN; workload.size_bytes(array) + GUARD_BYTES]).unwrap();
        }
        for (array, bytes) in inputs {
            assert_eq!(bytes.len(), workload.size_bytes(*array));
            device.write(arrays.get(*array), bytes).unwrap();
        }

        // SAFETY: The arrays belong to the workload. The device keeps its context current and outlives the graph.
        unsafe {
            let mut graph = kernels.capture(device.stream(), &arrays).unwrap();
            graph.launch().unwrap();
            graph.synchronize().unwrap();
            graph.shutdown().unwrap();
        }

        let contents = Array::ALL.map(|array| {
            let size_bytes = workload.size_bytes(array);
            let mut bytes = device.read(arrays.get(array), size_bytes + GUARD_BYTES).unwrap();
            let guard = bytes.split_off(size_bytes);
            assert!(guard.iter().all(|byte| *byte == PATTERN), "a kernel wrote behind `{array:?}` for {workload:?}");
            bytes
        });
        for (array, bytes) in inputs {
            assert!(contents[*array as usize] == *bytes, "`{array:?}` changed for {workload:?}");
        }
        contents.into()
    }

    /// Checks the passes for sequences with the given lengths with all formulas and pack factors. The values of tokens
    /// are compared with [`attention`] for each sequence on its own, and those of padding bit by bit.
    fn check_lengths(device: &Device, workload: Workload, lengths: &[u32]) {
        let workload = workload.with_lengths(lengths.len() as u32).unwrap();
        let tokens = workload.tokens() as usize;

        // Fills the padding of an input with `padding`, or with its negative for every third value.
        let fill = |array: Array, padding: f32| {
            let mut bytes = synthetic(workload.size_bytes(array) / 2, array as u32);
            let token_bytes = 2 * (workload.shape(array)[1] * CHANNELS) as usize;
            for (token, values) in bytes.chunks_mut(token_bytes).enumerate() {
                if token % tokens >= lengths[token / tokens] as usize {
                    for (index, value) in values.as_chunks_mut::<2>().0.iter_mut().enumerate() {
                        let padding = if index % 3 == 0 { -padding } else { padding };
                        *value = ((padding.to_bits() >> 16) as u16).to_le_bytes();
                    }
                }
            }
            (array, bytes)
        };
        let inputs = |padding| {
            let length_bytes = lengths.iter().flat_map(|length| length.to_le_bytes()).collect();
            INPUTS
                .into_iter()
                .map(|array| fill(array, padding))
                .chain([(Array::Length, length_bytes)])
                .collect()
        };
        let inputs: [Vec<_>; 2] = [0.0, 1e18].map(inputs);
        let values = from_fn(|index| widen(&inputs[0][index].1));
        let expected = attention(&workload, lengths, &values);

        for (pack_factor, formulas) in
            [1, 2, 4].into_iter().flat_map(|pack_factor| FORMULAS.map(|formulas| (pack_factor, formulas)))
        {
            let workload = workload.with_pack_factor(pack_factor).unwrap();
            let kernels = Kernels::assemble(workload, formulas.parse().unwrap(), &Assembler::from_env()).unwrap();
            for image in &kernels.images {
                assert_eq!((image.usage().spill_store_bytes(), image.usage().spill_load_bytes()), (0, 0));
            }

            let [contents, padded] = inputs.each_ref().map(|inputs| run(device, &kernels, inputs));
            for (array, expected) in OUTPUTS.into_iter().zip(&expected) {
                let actual = widen(&contents[array as usize]);
                let token_values = (workload.shape(array)[1] * CHANNELS) as usize;
                for (sequence, length) in lengths.iter().enumerate() {
                    let context = format!("{array:?} of sequence {sequence} for {workload:?} with {formulas} formulas");
                    let start = sequence * tokens * token_values;
                    let end = start + *length as usize * token_values;
                    assert!(actual[end..start + tokens * token_values].iter().all(|value| *value == 0.0), "{context}");

                    // The cotangents of the queries and keys are zero for a single token, but the rounded output leaves
                    // small values.
                    let difference = actual[start..end].iter().zip(&expected[start..end]);
                    let difference = difference.map(|(actual, expected)| (actual - expected).powi(2)).sum::<f64>();
                    let magnitude = expected[start..end].iter().map(|expected| expected.powi(2)).sum::<f64>();
                    let bound = 0.01 * magnitude.sqrt() + 1e-3 * ((end - start) as f64).sqrt();
                    let difference = difference.sqrt();
                    assert!(difference <= bound, "{difference} is more than {bound} in {context}");
                }
            }

            let floats =
                |array| contents[array as usize].as_chunks::<4>().0.iter().map(|bytes| f32::from_le_bytes(*bytes));
            for (index, normalizer) in floats(Array::LogNormalizer).enumerate() {
                let sequence = index / tokens / workload.query_heads() as usize;
                let is_padding = index % tokens >= lengths[sequence] as usize;
                assert_eq!(normalizer == f32::NEG_INFINITY, is_padding, "log normalizer {index} for {workload:?}");
            }
            for (index, normalizer) in floats(Array::RowNormalizer).enumerate() {
                let sequence = index / (workload.rows() * workload.row_heads()) as usize;
                let token = index % workload.rows() as usize / pack_factor as usize;
                let is_padding = token >= lengths[sequence] as usize;
                assert_eq!(normalizer == f32::INFINITY, is_padding, "row normalizer {index} for {workload:?}");
            }

            // The accumulators depend on the order of the additions if more than two clusters add to the same value.
            let mut arrays = vec![Array::Output, Array::LogNormalizer, Array::RowNormalizer];
            if tokens <= 512 {
                arrays.push(Array::QueryCotangent);
                if pack_factor >= 2 {
                    arrays.extend([Array::KeyCotangent, Array::ValueCotangent]);
                }
            }
            for array in arrays {
                let [contents, padded] = [&contents, &padded].map(|contents| &contents[array as usize]);
                assert!(contents == padded, "padding changes {array:?} for {workload:?} with {formulas} formulas");
            }
        }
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
        let device = Device::new().unwrap();
        for (pack_factor, formulas) in [(1, "handwritten"), (2, "handwritten"), (1, "derived"), (2, "derived")] {
            let workload = Workload::new(512, 8, 2, CHANNELS).unwrap().with_pack_factor(pack_factor).unwrap();
            let kernels = Kernels::assemble(workload, formulas.parse().unwrap(), &Assembler::from_env()).unwrap();
            let inputs = INPUTS.map(|array| (array, synthetic(workload.size_bytes(array) / 2, array as u32)));
            let contents = run(&device, &kernels, &inputs);
            let expected = attention(&workload, &[512], &inputs.map(|(_, bytes)| widen(&bytes)));
            for (array, expected) in OUTPUTS.into_iter().zip(expected) {
                let actual = widen(&contents[array as usize]);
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

    // Run the ignored device tests after each change of a schedule. The host tests only cover its formulas, coordinates
    // and barriers. They miss most mistakes in what the warps load, multiply and add.
    #[test]
    #[ignore = "requires a B200 GPU and `ptxas`"]
    fn test_kernels_capture_on_device_with_lengths() {
        // The lengths surround the ends of a stage, of a tile of queries, of a block of keys and of a cluster.
        let lengths = [0, 1, 31, 32, 33, 63, 64, 65, 127, 128, 129, 255, 256, 257, 511, 512];
        let device = Device::new().unwrap();
        let workload = |tokens, key_value_heads| {
            Workload::new(tokens, HEADS_PER_GROUP * key_value_heads, key_value_heads, CHANNELS).unwrap()
        };
        check_lengths(&device, workload(512, 1), &lengths);
        check_lengths(&device, workload(512, 2), &lengths.iter().rev().copied().collect::<Vec<_>>());
        check_lengths(&device, workload(512, 4), &[512; 3]);
        check_lengths(&device, workload(256, 1), &[0, 1, 256]);
        check_lengths(&device, workload(256, 1), &[0]);

        // Blocks alternate between the many tiles of one sequence and those of short ones.
        check_lengths(&device, workload(2048, 1), &[2048, 5, 700, 64, 0, 130, 1, 1025]);
    }
}
