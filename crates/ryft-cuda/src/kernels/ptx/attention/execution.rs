//! Execution of a complete pass on one device. [`Kernels::run`] covers a single pass. Repeated passes keep their
//! workspace and their graph, and each step consumes the result of the previous one:
//!
//! ```text
//!   Kernels ── prepare ──▶ PreparedPass ── capture ──▶ CapturedPass ── finish ──▶ O, dQ, dK, dV
//!              allocates                   records       │      ▲
//!              and uploads                 the graph     └──────┘
//!                                                         replay
//! ```

use crate::kernels::ptx::attention::graph::Kernels;
use crate::kernels::ptx::attention::workload::{Array, Arrays, Workload};
use crate::kernels::ptx::device::{Allocations, Device};
use crate::kernels::ptx::targets::Target;
use crate::{CudaKernelGraph, Error};

/// Arrays that the caller supplies, if the workload uses them.
const INPUTS: [Array; 5] = [Array::Query, Array::Key, Array::Value, Array::OutputCotangent, Array::Length];

/// Bytes behind each array that [`Kernels::run_checked`] compares with [`GUARD_PATTERN`].
const GUARD_BYTES: usize = 4096;

/// Initial value of each byte in a checked run. Four of them are 3.4e38 in `F32`, so reading an accumulator that no
/// kernel has cleared gives a wrong result.
const GUARD_PATTERN: u8 = 0x7f;

impl Kernels {
    /// Allocates the workspace and uploads the inputs once, before graph capture.
    ///
    /// Supply one byte slice each for [`Array::Query`], [`Array::Key`], [`Array::Value`] and [`Array::OutputCotangent`]
    /// as little-endian `BF16` in [`Workload::shape`] order. For [`Workload::with_lengths`], also supply
    /// [`Array::Length`] as little-endian `U32` and use finite padding as described there.
    ///
    /// # Errors
    ///
    /// Rejects mismatched targets, missing, unexpected or duplicate inputs, incorrect byte counts and lengths beyond
    /// the padded sequence size. Returns any driver error during allocation or upload.
    pub fn prepare<'o>(&'o self, device: &'o Device, inputs: &[(Array, &[u8])]) -> Result<PreparedPass<'o>, Error> {
        self.prepare_with_guard(device, inputs, 0)
    }

    /// Runs one complete pass and returns O, dQ, dK and dV in that order as little-endian `BF16`.
    ///
    /// # Errors
    ///
    /// Returns any error from [`Self::prepare`], capture, replay, shutdown or download.
    ///
    /// # Safety
    ///
    /// Uphold the assembler and context requirements of [`PreparedPass::capture`] throughout this call.
    pub unsafe fn run(&self, device: &Device, inputs: &[(Array, &[u8])]) -> Result<[Vec<u8>; 4], Error> {
        let prepared = self.prepare(device, inputs)?;

        // SAFETY: The caller guarantees trusted images and exclusive use of the device.
        let mut pass = unsafe { prepared.capture()? };
        pass.replay()?;
        pass.finish()
    }

    /// Runs one diagnostic replay with a sentinel after each allocation and in every scratch array. Returns all arrays
    /// in [`Array::ALL`] order, with empty entries for unused arrays.
    ///
    /// # Errors
    ///
    /// In addition to errors from [`Self::run`], reports changes to inputs or sentinels after arrays.
    ///
    /// # Safety
    ///
    /// Uphold the requirements of [`Self::run`]. Sentinels cannot establish that arbitrary images are safe.
    pub unsafe fn run_checked(&self, device: &Device, inputs: &[(Array, &[u8])]) -> Result<Vec<Vec<u8>>, Error> {
        let prepared = self.prepare_with_guard(device, inputs, GUARD_BYTES)?;

        // SAFETY: The caller guarantees trusted images and exclusive use of the device.
        let mut pass = unsafe { prepared.capture()? };
        pass.replay()?;
        pass.graph.shutdown()?;

        let workload = self.workload();
        let mut contents = Vec::with_capacity(Array::ALL.len());
        for array in Array::ALL {
            if !workload.uses(array) {
                contents.push(Vec::new());
                continue;
            }

            let size = workload.size_bytes(array);
            let mut bytes = device.read(pass.prepared.arrays.get(array), size + GUARD_BYTES)?;
            if bytes[size..].iter().any(|byte| *byte != GUARD_PATTERN) {
                return Err(Error::internal(format!("a kernel wrote behind `{array:?}` for {workload:?}")));
            }

            bytes.truncate(size);
            contents.push(bytes);
        }

        for &(array, bytes) in inputs {
            if contents[array as usize] != bytes {
                return Err(Error::internal(format!("`{array:?}` changed for {workload:?}")));
            }
        }

        Ok(contents)
    }

    /// Prepares a pass like [`Self::prepare`], with `guard` more bytes behind each array. If there are any, every byte
    /// outside of the inputs starts as [`GUARD_PATTERN`].
    fn prepare_with_guard<'o>(
        &'o self,
        device: &'o Device,
        inputs: &[(Array, &[u8])],
        guard: usize,
    ) -> Result<PreparedPass<'o>, Error> {
        let workload = self.workload();
        workload.validate_inputs(device.target()?, inputs)?;

        let allocations = device.allocations();

        // SAFETY: The addresses stay private to this pass. Capture and shutdown retain the storage if cleanup fails.
        let arrays = Arrays::new(&workload, |size| unsafe { allocations.allocate(size + guard) })?;

        if guard > 0 {
            for array in Array::ALL.into_iter().filter(|array| workload.uses(*array)) {
                device.write(arrays.get(array), &vec![GUARD_PATTERN; workload.size_bytes(array) + guard])?;
            }
        }

        for &(array, bytes) in inputs {
            device.write(arrays.get(array), bytes)?;
        }

        Ok(PreparedPass { kernels: self, device, arrays, allocations })
    }
}

/// Workspace with fixed device addresses and the inputs for one pass.
pub struct PreparedPass<'o> {
    /// Images and shapes of the pass.
    kernels: &'o Kernels,

    /// Device that runs the pass.
    device: &'o Device,

    /// Addresses of the arrays in `allocations`.
    arrays: Arrays<'o>,

    /// Storage of the arrays, which ends with this pass.
    allocations: Allocations<'o>,
}

impl<'o> PreparedPass<'o> {
    /// Captures all launches in order without executing them.
    ///
    /// # Errors
    ///
    /// Returns an error if encoding a tensor map or capturing the graph fails.
    ///
    /// # Safety
    ///
    /// The assembler and its cache must be trusted to produce exactly the verified programs for this pass. Keep the
    /// device context current and exclude competing stream use, capture and context teardown until the returned pass
    /// has been finished or dropped, including on error paths.
    pub unsafe fn capture(mut self) -> Result<CapturedPass<'o>, Error> {
        // SAFETY: Only this pass owns these initialized allocations of the validated sizes. The caller guarantees
        // image integrity and exclusive access to the stream for the lifetime of the graph.
        let result = unsafe { self.kernels.capture_graph(self.device.stream(), &self.arrays) };
        match result {
            Ok(graph) => Ok(CapturedPass { graph, prepared: self, is_complete: false }),
            Err(error) => {
                // Capture may have failed while rolling back a graph that still holds these addresses.
                self.allocations.retain();
                Err(error)
            }
        }
    }
}

/// Complete graph and its fixed workspace. Each replay overwrites the previous results.
pub struct CapturedPass<'o> {
    /// Graph with all launches of the pass. It comes first, so it is dropped before the storage that it uses.
    graph: CudaKernelGraph<'o>,

    /// Workspace whose addresses the graph contains.
    prepared: PreparedPass<'o>,

    /// Whether the last replay has finished without an error.
    is_complete: bool,
}

impl CapturedPass<'_> {
    /// Launches the graph once and waits for the result.
    ///
    /// # Errors
    ///
    /// Returns the launch or synchronization error if the replay fails.
    pub fn replay(&mut self) -> Result<(), Error> {
        self.is_complete = false;

        // SAFETY: Capture established exclusive access and fixed addresses. Each replay initializes its accumulators.
        unsafe { self.graph.launch()? };
        self.graph.synchronize()?;
        self.is_complete = true;
        Ok(())
    }

    /// Shuts down the graph and downloads O, dQ, dK and dV from the last replay, in that order.
    ///
    /// # Errors
    ///
    /// Returns an error if no replay completed, the last replay failed, or shutdown or a download fails.
    pub fn finish(mut self) -> Result<[Vec<u8>; 4], Error> {
        if !self.is_complete {
            return Err(Error::invalid_argument("the attention pass needs a completed replay"));
        }

        self.graph.shutdown()?;

        let PreparedPass { kernels, device, arrays, .. } = &self.prepared;
        let workload = kernels.workload();
        let read = |array| device.read(arrays.get(array), workload.size_bytes(array));
        Ok([
            read(Array::Output)?,
            read(Array::QueryCotangent)?,
            read(Array::KeyCotangent)?,
            read(Array::ValueCotangent)?,
        ])
    }
}

impl Drop for CapturedPass<'_> {
    fn drop(&mut self) {
        if let Err(error) = self.graph.shutdown() {
            self.prepared.allocations.retain();
            error.record_cleanup_error();
        }
    }
}

impl Workload {
    /// Checks that the kernels run on `target` and that `inputs` contains each input of a pass once with its size.
    fn validate_inputs(&self, target: Target, inputs: &[(Array, &[u8])]) -> Result<(), Error> {
        if self.target() != target {
            return Err(Error::invalid_argument(format!("expected a device for `{}`, got `{target}`", self.target())));
        }

        for (index, &(array, bytes)) in inputs.iter().enumerate() {
            if !INPUTS.contains(&array) || !self.uses(array) {
                return Err(Error::invalid_argument(format!("unexpected input `{array:?}`")));
            }

            if inputs[..index].iter().any(|(previous, _)| *previous == array) {
                return Err(Error::invalid_argument(format!("duplicate input `{array:?}`")));
            }

            let size = self.size_bytes(array);
            if bytes.len() != size {
                let message = format!("expected {size} bytes for `{array:?}`, got {}", bytes.len());
                return Err(Error::invalid_argument(message));
            }

            if array == Array::Length {
                let mut lengths = bytes.as_chunks::<4>().0.iter().map(|length| u32::from_le_bytes(*length));
                if let Some(length) = lengths.find(|length| *length > self.tokens()) {
                    return Err(Error::invalid_argument(format!(
                        "the length {length} exceeds the {} tokens of a sequence",
                        self.tokens(),
                    )));
                }
            }
        }

        for array in INPUTS.into_iter().filter(|array| self.uses(*array)) {
            if !inputs.iter().any(|(input, _)| *input == array) {
                return Err(Error::invalid_argument(format!("missing input `{array:?}`")));
            }
        }

        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use crate::kernels::ptx::assembler::Assembler;
    use crate::kernels::ptx::attention::tests::{synthetic, widen};

    use super::*;

    #[test]
    #[ignore = "requires a B200 GPU or a DGX Spark and `ptxas`"]
    fn test_kernels_run_on_device() {
        let device = Device::new().unwrap();
        let workload = Workload::for_target(device.target().unwrap(), 256, 8, 2, 128).unwrap();
        let kernels = workload.handwritten().unwrap().assemble(&Assembler::from_env()).unwrap();
        let storage = [Array::Query, Array::Key, Array::Value, Array::OutputCotangent]
            .map(|array| (array, synthetic(workload.size_bytes(array) / 2, array as u32)));
        let inputs = storage.each_ref().map(|(array, bytes)| (*array, bytes.as_slice()));

        // SAFETY: The images come from verified programs, and nothing else uses the device.
        let results = unsafe { kernels.run(&device, &inputs) }.unwrap();

        // SAFETY: See above.
        let contents = unsafe { kernels.run_checked(&device, &inputs) }.unwrap();

        // SAFETY: See above.
        let mut pass = unsafe { kernels.prepare(&device, &inputs).unwrap().capture() }.unwrap();
        pass.replay().unwrap();

        // This replay starts with the accumulators of the first one.
        pass.replay().unwrap();
        let replayed = pass.finish().unwrap();

        // The order of the additions to the accumulators is not fixed, so the last bits of the cotangents can differ.
        let arrays = [Array::Output, Array::QueryCotangent, Array::KeyCotangent, Array::ValueCotangent];
        for ((array, expected), replayed) in arrays.into_iter().zip(&results).zip(&replayed) {
            assert_eq!(expected.len(), workload.size_bytes(array));
            assert!(widen(expected).iter().any(|value| *value != 0.0), "`{array:?}` is zero");
            for actual in [replayed, &contents[array as usize]] {
                for (actual, expected) in widen(actual).into_iter().zip(widen(expected)) {
                    let bound = 1e-3 + 2f64.powi(-7) * expected.abs();
                    assert!((actual - expected).abs() <= bound, "{actual} is not {expected} in `{array:?}`");
                }
            }
        }

        // SAFETY: See above.
        let pass = unsafe { kernels.prepare(&device, &inputs).unwrap().capture() }.unwrap();
        assert_eq!(pass.finish().unwrap_err().to_string(), "the attention pass needs a completed replay");
    }

    #[test]
    fn test_workload_validate_inputs() {
        let b200 = Workload::new(256, 4, 1, 128).unwrap();
        let spark = Workload::for_target(Target::Sm121, 256, 4, 1, 128).unwrap();
        let zeros = vec![0; b200.size_bytes(Array::Query)];
        let key_zeros = &zeros[..b200.size_bytes(Array::Key)];
        let [query, key, value, cotangent] = [
            (Array::Query, zeros.as_slice()),
            (Array::Key, key_zeros),
            (Array::Value, key_zeros),
            (Array::OutputCotangent, zeros.as_slice()),
        ];

        for workload in [b200, spark] {
            workload.validate_inputs(workload.target(), &[cotangent, value, key, query]).unwrap();
        }

        for (target, inputs, expected) in [
            (Target::Sm121, vec![query, key, value, cotangent], "expected a device for `sm_100a`, got `sm_121`"),
            (Target::Sm100a, vec![key, value, cotangent], "missing input `Query`"),
            (Target::Sm100a, vec![query, key, value, cotangent, key], "duplicate input `Key`"),
            (Target::Sm100a, vec![query, key, value, (Array::Output, &zeros)], "unexpected input `Output`"),
            (Target::Sm100a, vec![query, key, value, cotangent, (Array::Length, &[0; 4])], "unexpected input `Length`"),
            (Target::Sm100a, vec![query, (Array::Key, &[0; 4])], "expected 65536 bytes for `Key`, got 4"),
        ] {
            assert_eq!(b200.validate_inputs(target, &inputs).unwrap_err().to_string(), expected);
        }
    }

    #[test]
    fn test_workload_validate_inputs_with_lengths() {
        let workload = Workload::new(256, 4, 1, 128).unwrap().with_lengths(2).unwrap();
        let zeros = vec![0; workload.size_bytes(Array::Query)];
        let mut inputs = [Array::Query, Array::Key, Array::Value, Array::OutputCotangent]
            .map(|array| (array, &zeros[..workload.size_bytes(array)]))
            .to_vec();
        let error = workload.validate_inputs(Target::Sm100a, &inputs).unwrap_err();
        assert_eq!(error.to_string(), "missing input `Length`");

        // A sequence can be empty or have no padding.
        let lengths = [0u32, 256].map(u32::to_le_bytes);
        inputs.push((Array::Length, lengths.as_flattened()));
        workload.validate_inputs(Target::Sm100a, &inputs).unwrap();

        let lengths = [0u32, 257].map(u32::to_le_bytes);
        inputs[4].1 = lengths.as_flattened();
        let error = workload.validate_inputs(Target::Sm100a, &inputs).unwrap_err();
        assert_eq!(error.to_string(), "the length 257 exceeds the 256 tokens of a sequence");
    }
}
