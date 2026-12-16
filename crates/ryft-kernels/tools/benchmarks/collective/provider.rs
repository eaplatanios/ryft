//! Measure the CUDA provider in a private Cargo test target using the same NumPy inputs as the XLA controls.

use std::path::PathBuf;
use std::time::Instant;
use std::{env, fs};

use ryft_core::bf16;
use ryft_cuda::collectives::{CudaAllGatherMatmul, CudaCollectiveGeneration, CudaCollectiveSchedule};
use ryft_kernels::KernelPending;

#[cfg(feature = "cutile")]
mod matrix;
#[cfg(feature = "cutile")]
mod packing;
#[cfg(feature = "cutile")]
mod peer;
#[cfg(feature = "cutile")]
mod products;

const WIDTH: usize = 4096;
const PERIOD: usize = 251;

/// One contiguous gather per generation and one square column shard per rank. Each reference has `PERIOD` columns.
struct Inputs {
    left: [Vec<bf16>; 2],
    right: [Vec<bf16>; 2],
    references: [[Vec<f32>; 2]; 2],
}

impl Inputs {
    /// Read the fixed-size, little-endian fixtures prepared outside the timed process.
    fn read() -> Self {
        let directory = PathBuf::from(env::var_os("RYFT_COLLECTIVE_INPUTS").unwrap());
        let read = |name: String, size| {
            let bytes = fs::read(directory.join(name)).unwrap();
            assert_eq!(bytes.len(), size);
            bytes
        };

        let matrix = |name, count| {
            read(name, 2 * count).chunks_exact(2).map(|v| bf16::from_le_bytes(v.try_into().unwrap())).collect()
        };

        Self {
            left: [0, 1].map(|i| matrix(format!("left-{i}"), 2 * WIDTH * WIDTH)),
            right: [0, 1].map(|rank| matrix(format!("right-{rank}"), WIDTH * WIDTH)),
            references: [0, 1].map(|i| {
                [0, 1].map(|rank| {
                    read(format!("reference-{i}-{rank}"), 8 * WIDTH * PERIOD)
                        .chunks_exact(4)
                        .map(|v| f32::from_le_bytes(v.try_into().unwrap()))
                        .collect()
                })
            }),
        }
    }

    /// Refresh both ranks together, leaving the left operand resident between timed calls.
    fn upload(&self, provider: &mut CudaAllGatherMatmul, i: usize) -> CudaCollectiveGeneration {
        let (first, second) = self.left[i].split_at(WIDTH * WIDTH);
        provider.upload([first, second], self.right.each_ref().map(Vec::as_slice)).unwrap()
    }

    /// Check every row of both outputs, including the final partial period of the reference.
    fn validate(&self, provider: &mut CudaAllGatherMatmul, i: usize, schedule: CudaCollectiveSchedule) {
        let generation = self.upload(provider, i);
        provider.submit(generation, schedule).unwrap().r#await().unwrap();
        for rank in 0..2 {
            let (gathered, product) = provider.download(generation, rank).unwrap();
            self.check(i, rank, &gathered, &product);
        }
    }

    /// Check each full matrix on the host using the common independent reference.
    fn check(&self, i: usize, rank: usize, gathered: &[bf16], product: &[f32]) {
        assert!(gathered == self.left[i], "invalid gather on rank {rank}");
        self.check_product(i, rank, product);
    }

    /// The local control starts with the complete left matrix and only returns the product.
    fn check_product(&self, i: usize, rank: usize, product: &[f32]) {
        assert_eq!(product.len(), 2 * WIDTH * WIDTH);
        let reference = self.references[i][rank].chunks_exact(PERIOD);
        for (row, (values, expected)) in product.chunks_exact(WIDTH).zip(reference).enumerate() {
            for chunk in values.chunks(PERIOD) {
                assert_eq!(chunk, &expected[..chunk.len()], "rank {rank} row {row}");
            }
        }
    }
}

#[test]
fn test_provider() {
    let inputs = Inputs::read();
    let reverse = usize::from(env::var("RYFT_COLLECTIVE_ORDER").unwrap() == "reverse");
    let schedules = [CudaCollectiveSchedule::Serial, CudaCollectiveSchedule::Overlapped];
    let start = Instant::now();
    let mut provider = CudaAllGatherMatmul::new([0, 1], WIDTH).unwrap();
    let generation = inputs.upload(&mut provider, 0);
    let setup = start.elapsed();
    let start = Instant::now();
    provider.submit(generation, schedules[reverse]).unwrap().r#await().unwrap();
    let first = start.elapsed();

    for schedule in schedules {
        for i in [0, 1] {
            inputs.validate(&mut provider, i, schedule);
        }
    }

    // Both schedules use the same resident data. Each runs first equally often in each process.
    let generation = inputs.upload(&mut provider, 0);
    let mut samples = [Vec::with_capacity(36), Vec::with_capacity(36)];
    for trial in 0..42 {
        for position in 0..2 {
            let index = (trial + position + reverse) % 2;
            let start = Instant::now();
            provider.submit(generation, schedules[index]).unwrap().r#await().unwrap();
            let elapsed = start.elapsed();
            if trial >= 6 {
                samples[index].push(elapsed.as_nanos());
            }
        }
    }

    for schedule in schedules {
        for i in [1, 0] {
            inputs.validate(&mut provider, i, schedule);
        }
    }

    let start = Instant::now();
    provider.shutdown().unwrap();
    let close = start.elapsed();

    println!("provider setup_ns {}", setup.as_nanos());
    println!("provider first_call_ns {}", first.as_nanos());
    println!("provider close_ns {}", close.as_nanos());
    println!("provider ryft_serial {:?}", samples[0]);
    println!("provider ryft_overlap {:?}", samples[1]);
}
