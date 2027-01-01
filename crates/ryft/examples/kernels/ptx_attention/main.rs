//! Compute grouped-query attention and its pullback on B200 and DGX Spark with kernels written at the level of PTX
//! instructions.
//!
//! Start with the example `kernels_ptx_matrix_product` in `ptx_matrix_product.rs`, which introduces the language with
//! one short kernel.
//!
//! # Terms
//!
//! - **PTX** is the text form of a GPU program. The tool **`ptxas`** of the CUDA toolkit assembles it for one GPU.
//! - **Tensor cores** are the matrix units of the GPU. One of their instructions multiplies two small matrices.
//! - A **warp** is a group of 32 threads that run together. A **block** is a group of warps on one processor of the
//!   GPU, which exchange values through fast **shared memory**. The **grid** of a launch contains all its blocks.
//! - A **cluster** is a group of blocks on neighboring processors that can access the shared memory of each other.
//! - A **tile** is the part of a matrix that a block or a cluster handles at a time.
//! - A **tensor map** describes the shape and strides of an array, so that one instruction can copy a box of it.
//! - A **CUDA graph** is a recorded sequence of launches that the driver replays as a whole.
//! - In **grouped-query attention**, several **query heads** (four here) share the keys and values of one **key/value
//!   head**. A **row head** is a row axis of the backward pass, which interleaves the rows of one or more query heads.
//! - The **cotangent** of an array, such as dO for O, is the derivative of a scalar with respect to it.
//!   The **pullback** computes dQ, dK and dV from dO.
//!
//! # The Kernels
//!
//! The example translates FlashAttention-4 4.0.0b45, whose kernels combine tensor cores, bulk copies and warps with
//! different roles. [`ryft::cuda::kernels::ptx`] records such a kernel instruction by instruction while a Rust function
//! runs. The program is then checked, converted to PTX and assembled by `ptxas`. Each module names the files and
//! functions that it translates and the differences. The license of the original is in `LICENSE-FLASH-ATTENTION-4`.
//!
//! The two GPUs need different schedules for the products, because only B200 has **tensor memory**. There, one warp
//! starts the products of a whole block, and other warps fetch the results. On DGX Spark, every warp multiplies with
//! its own registers:
//!
//! | Module               | GPU       | Products Go To    | Needs These Helper Kernels                      |
//! | -------------------- | --------- | ----------------- | ----------------------------------------------- |
//! | `forward`            | B200      | Tensor memory     |                                                 |
//! | `backward`           | B200      | Tensor memory     | `preprocess`, `zero`, `postprocess` for all     |
//! | `forward_registers`  | DGX Spark | Registers         |                                                 |
//! | `backward_registers` | DGX Spark | Registers         | `preprocess`, `postprocess` for dQ              |
//!
//! Both pairs have the same formulas, so the derived gradients work on both GPUs. If you only want to understand one
//! pair, take the one for DGX Spark. Its schedules are shorter, because all warps do the same work.
//!
//! # The Pass
//!
//! For queries Q, keys K and values V, the forward pass computes `O = softmax(QKᵀ)V` over the visible keys of each row
//! and saves the logarithm of each row's normalizer. The backward pass receives dO, recomputes the probabilities from
//! Q, K and the normalizer, and adds the contributions of each tile to `F32` accumulators. Smaller kernels prepare
//! these accumulators and convert them. One CUDA graph contains all launches. This is the one for B200:
//!
//! ```text
//!   Q, K, V                      dO                    Q, K, V, dO
//!      │                          │                         │
//!      ▼                          ▼                         ▼
//! ┌─────────┐ O, normalizer ┌────────────┐ row sums,  ┌──────────┐ dQ, dK, dV ┌─────────────────┐
//! │ forward │──────────────▶│ preprocess │───────────▶│ backward │───────────▶│ postprocess dQ  │──▶ dQ
//! └─────────┘               │            │ normalizer │          │ in F32     │ postprocess dK  │──▶ dK
//!      │                    └────────────┘ in base 2, │          │ tiles      │ postprocess dV  │──▶ dV
//!      ▼                    ┌────────────┐ zeros      │          │            └─────────────────┘
//!      O                    │    zero    │───────────▶│          │
//!                           └────────────┘            └──────────┘
//! ```
//!
//! On DGX Spark, `backward` stores dK and dV itself. The graph then has neither `zero` nor the last two kernels.
//!
//! The kernels have two masks. With the causal one, each token attends to itself and to earlier tokens. The other one
//! serves a batch of [sequences with padding](#sequences-with-padding), in which every token attends to all tokens of
//! its sequence. Only the kernels for B200 have it.
//!
//! - `workload` owns the shapes, grids and tensor maps, selects the schedules, and rejects unsupported problems.
//! - `preprocess` prepares the statistics of each row and clears the accumulators. It is a good first kernel to read.
//! - `postprocess` converts the accumulators and shows how threads exchange values through shared memory.
//! - `definitions` states the pass as portable kernels. The gradients can come from automatic differentiation.
//! - `dataflow`, `bindings` and `compiler` run these definitions with the schedules of the PTX kernels.
//! - `graph` owns the launch order and assembles and captures the kernels.
//! - `device` provides the context, stream and memory that a framework normally owns. Other PTX examples share it.
//! - `benchmark` replays the graph and exchanges files with other implementations.
//!
//! # Sequences with Padding
//!
//! The sequences of a batch rarely have the same length. `Workload::with_lengths` gives each of them room for `T`
//! tokens and lets the kernels read from an array how many of these it has. The rest is **padding**. For two sequences
//! with three and five tokens and `T` equal to eight, every token (`t`) attends to all tokens of the same row and to no
//! padding (`.`):
//!
//! ```text
//!   lengths = [3, 5]        Token        0  1  2  3  4  5  6  7
//!                           Sequence 0   t  t  t  .  .  .  .  .
//!                           Sequence 1   t  t  t  t  t  .  .  .
//! ```
//!
//! | Array                       | Tokens                                      | Padding                           |
//! | --------------------------- | ------------------------------------------- | --------------------------------- |
//! | Q, K, V and dO              | Inputs                                      | Finite, at most 1e18 in magnitude |
//! | O, dQ, dK and dV            | Results as if the sequence were alone       | Zero                              |
//! | Logarithm of the normalizer | Over the keys of the tokens of the sequence | Negative infinity                 |
//!
//! - **Lengths:** the array has one `U32` from zero to `T` for each sequence. A sequence of length zero has only
//!   padding. The lengths are data, so the same kernels and the same graph serve every batch with this number of
//!   sequences and this `T`. They must not change while the graph runs, because the warps would wait for different
//!   numbers of messages. The kernels do not check them. `benchmark` rejects a length above `T`.
//! - **Padding of the inputs must be finite:** a caller that does not know what the padding contains has to fill it
//!   with zeros before the launch. NaN or infinity in the padding of V reaches the outputs of real tokens, and in the
//!   padding of any input it reaches their cotangents. No error reports this. The kernels give padding the weight zero,
//!   but zero times NaN or infinity is NaN, which the tensor cores add to the sums of tokens. The magnitude of all
//!   inputs, those of tokens included, can be at most 1e18. A product of two such values stays finite in `F32`, and the
//!   padding then changes no result. FlashAttention-4 accepts any padding, because its copies replace it with zeros.
//! - **Layout:** the sequences follow each other along the first axis of each array, as `workload` describes.
//! - **Limits:** `T` is a multiple of 256, and each token attends in both directions. There is no mask with lengths
//!   that is also causal. The elements of an array need 32-bit indices, so with 32 query heads all sequences together
//!   need fewer than 1,048,576 tokens including padding. They can have at most 65,535 query heads together.
//! - **Work:** the time depends on the lengths, because the kernels skip tiles without tokens. The arrays and the grids
//!   still have their full size, so a much smaller `T` for a batch of short sequences saves memory and launches.
//!
//! # Running the Example
//!
//! ```bash
//! cargo run --release -p ryft --no-default-features --features ptx --example kernels_ptx_attention
//! ```
//!
//! The program traces and checks every kernel for three sequence lengths and prints its resources, which needs neither
//! a GPU nor the CUDA toolkit. With a supported GPU and `ptxas` it then assembles the kernels for the shortest length
//! and replays the graph on synthetic inputs. These variables change a run:
//!
//! | Variable     | Meaning                                                                                      |
//! | ------------ | -------------------------------------------------------------------------------------------- |
//! | `TARGET`     | `sm_100a` for B200 or `sm_121` for DGX Spark. The default is the GPU, or B200 without one    |
//! | `FORMULAS`   | `derived` takes the formulas from the portable definitions with derived gradients            |
//! | `RYFT_PTXAS` | Path of the assembler                                                                        |
//! | `PTX`        | Folder for the PTX of all kernels, which the next section reads                              |
//!
//! `compiler` describes the other choices of `FORMULAS`, and `benchmark` describes runs on given inputs, which is also
//! the way to run sequences with padding.
//!
//! # From Rust to the Machine Code
//!
//! Every recorded instruction becomes one or a few lines of PTX, and `ptxas` turns these into machine instructions.
//! This section follows the product of queries and keys in `forward`, from the call to the warps that wait for it.
//! In `forward_registers` the same product is `RegisterMatrix::add_product`, which becomes `mma.sync` and `HMMA`.
//! Its result is in registers after the instruction, so nothing waits.
//!
//! | Rust                                                    | PTX                                              | Machine Code            |
//! | ------------------------------------------------------- | ------------------------------------------------ | ----------------------- |
//! | `MatrixProduct::issue` in `Block::issue`                | `tcgen05.mma`, eight for the tile                | `UTCHMMA`, one for each |
//! | `TensorMemory::commit` in `Block::commit`               | `tcgen05.commit` with the address of the barrier | `UTCBAR`                |
//! | `scores_ready` and its `wait` in `Block::softmax_block` | `mbarrier.try_wait`, branch                      | `SYNCS.PHASECHK`, `BRA` |
//! | `KernelBuilder::tensor_fence` behind the wait           | `tcgen05.fence::after_thread_sync`               | `NOP`                   |
//! | `TensorColumns::load`                                   | `tcgen05.ld`                                     | `LDTM`                  |
//!
//! - `Block::multiply_scores` runs on the matrix warp. It issues the eight steps of a product with 128 x 128 scores
//!   and returns immediately, because the tensor cores work on their own. The loop in `Block::issue` runs while Rust
//!   records the kernel, so the PTX has eight products in a row instead of a loop. The last operand of the first one
//!   is 0, because it replaces the old result, and the others add to it.
//! - `Block::commit` asks the tensor cores to arrive at the barrier `scores_ready` when they are done. No thread waits.
//! - `Block::softmax_block` runs on the softmax warps. They repeat `mbarrier.try_wait` with the same address in shared
//!   memory until the tensor cores have arrived, and then load the scores from tensor memory. `ptxas` usually puts the
//!   first try in the main path and the loop with the other tries at the end of the kernel.
//! - The fence between the wait and the load has no instruction of its own on B200. It still belongs to the contract of
//!   PTX and restricts the order that `ptxas` may choose. The documentation of `forward` lists the fences that it
//!   omits.
//!
//! In `backward`, `Schedule::multiply_tile` issues the products and `Schedule::complete` commits them. Two things
//! differ. The tensor cores of both blocks compute a product together, although only the first block issues it, so the
//! PTX says `cta_group::2` and the machine code `UTCHMMA.2CTA`. A commit arrives at the same barrier in both blocks,
//! which adds `multicast::cluster` and `UTCBAR.2CTA.MULTICAST`.
//!
//! The same works for any other line. The first command writes the PTX, where the comment behind a line names the Rust
//! file, line and column that recorded it. The others print the machine code, with the number of the PTX line in front
//! of its instructions.
//!
//! ```bash
//! PTX=ptx cargo run --release -p ryft --no-default-features --features ptx --example kernels_ptx_attention
//! ptxas -arch=sm_100a -O3 -lineinfo -o forward.cubin ptx/attention_forward-2048.ptx
//! nvdisasm -c -gp forward.cubin
//! ```
//!
//! `-lineinfo` adds tables to the file and leaves the instructions as they are. `ptxas` moves instructions and merges
//! equal ones, so the instructions of one line can be far apart, and some lines have none. In your own program,
//! `Ptx::origin` returns the Rust line of a PTX line.
//!
//! Rust checks end where the driver takes over. Tracing, checking and assembling a kernel are safe, and an error names
//! the Rust line. The driver cannot check that the arrays of a launch have the sizes that the kernel expects, so the
//! capture and the launch of the graph are `unsafe`. `graph` states what their caller promises.

mod backward;
mod backward_registers;
mod benchmark;
mod bindings;
mod compiler;
mod dataflow;
mod definitions;
#[path = "../ptx_device.rs"]
mod device;
mod forward;
mod forward_registers;
mod graph;
mod postprocess;
mod preprocess;
mod workload;

use std::env;
use std::error::Error;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use ryft::cuda::kernels::ptx::{Assembler, Target, VerifiedProgram};

use benchmark::Protocol;
use device::{Device, NoDevice};
use graph::Kernel;
use workload::Workload;

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("error: {error}");
            ExitCode::FAILURE
        }
    }
}

/// Runs the case that the environment selects, or prints the resources of all kernels and replays synthetic inputs.
fn run() -> Result<(), Box<dyn Error>> {
    let protocol = Protocol::from_env()?;
    if let Some(case) = env::var_os("CASE").map(PathBuf::from) {
        return benchmark::run_case(&Device::new()?, &case, &Assembler::from_env(), protocol);
    }

    let device = match Device::new() {
        Ok(device) => Ok(device),
        Err(error) if error.is::<NoDevice>() => Err(error),
        Err(error) => return Err(error),
    };

    let target = match (env::var_os("TARGET"), &device) {
        (Some(name), _) => parse_target(&name.to_string_lossy())?,
        (None, Ok(device)) => device.target()?,
        (None, Err(_)) => Target::Sm100a,
    };

    let workloads = [2048, 8192, 32768].map(|tokens| Workload::for_target(target, tokens, 32, 8, 128));
    let workloads = workloads.into_iter().collect::<Result<Vec<_>, _>>()?;
    let folder = env::var_os("PTX").map(PathBuf::from);

    for workload in &workloads {
        let (tokens, pack_factor) = (workload.tokens(), workload.pack_factor());
        println!("{tokens} tokens for {target}, query heads for each row head: {pack_factor}");
        for kernel in Kernel::all(workload).iter().copied() {
            let program = kernel.verify(workload, protocol.formulas())?;
            print_resources(kernel, workload, &program)?;
            if let Some(folder) = &folder {
                write_ptx(folder, workload, &program)?;
            }
        }
    }

    match device {
        Ok(device) if device.target()? == target => {
            benchmark::run_synthetic(&device, workloads[0], &Assembler::from_env(), protocol)
        }
        Ok(_) => {
            println!("The graph did not run because the kernels are for another GPU");
            Ok(())
        }
        Err(error) => {
            println!("The graph did not run because {error}");
            Ok(())
        }
    }
}

/// Returns the target with the given name in PTX.
///
/// # Errors
///
/// Returns an error if the example has no kernels for the target.
fn parse_target(name: &str) -> Result<Target, String> {
    let targets = [Target::Sm100a, Target::Sm121];
    let error = || format!("`TARGET` must be `sm_100a` or `sm_121`, got `{name}`");
    targets.into_iter().find(|target| target.name() == name).ok_or_else(error)
}

/// Prints what the launch of a checked kernel provides.
fn print_resources(kernel: Kernel, workload: &Workload, program: &VerifiedProgram) -> Result<(), Box<dyn Error>> {
    let (resources, [columns, rows, _]) = (program.resources(), kernel.grid(workload));
    println!(
        "  {:<32} {:>3} x {:<2} blocks, {} per cluster, {} threads, {:>6} bytes of shared memory, PTX {}",
        program.signature().name(),
        columns,
        rows,
        resources.blocks_per_cluster(),
        resources.threads(),
        resources.shared_bytes(),
        program.emit(None)?.version(),
    );

    Ok(())
}

/// Writes the PTX of a kernel to `<name>-<tokens>.ptx`. The comment behind a line names the Rust call that recorded it.
///
/// # Errors
///
/// Returns an error if the kernel has no PTX form or if the file cannot be written.
fn write_ptx(folder: &Path, workload: &Workload, program: &VerifiedProgram) -> Result<(), Box<dyn Error>> {
    let ptx = program.emit(None)?;
    let lines = ptx.text().lines().zip(1..).map(|(text, line)| match ptx.origin(line) {
        Some(origin) => format!("{} // {}\n", text, origin.location()),
        None => format!("{text}\n"),
    });

    let name = format!("{}-{}.ptx", program.signature().name(), workload.tokens());
    fs::create_dir_all(folder)?;
    Ok(fs::write(folder.join(name), lines.collect::<String>())?)
}

#[cfg(test)]
mod tests {
    use ryft::cuda::{CudaKernelArgument, CudaKernelLaunch, CudaKernelLauncher, CudaVersion};

    use super::compiler::Formulas;
    use super::workload::{Array, Arrays};
    use super::*;

    /// Returns the bytes of an `F32` array.
    pub(super) fn float_bytes(values: &[f32]) -> Vec<u8> {
        values.iter().flat_map(|value| value.to_le_bytes()).collect()
    }

    /// Returns the exact values of a `BF16` array.
    pub(super) fn widen(bytes: &[u8]) -> Vec<f64> {
        let values = bytes.as_chunks::<2>().0.iter();
        values.map(|[low, high]| f64::from(f32::from_le_bytes([0, 0, *low, *high]))).collect()
    }

    #[test]
    fn test_parse_target() {
        assert_eq!(parse_target("sm_100a"), Ok(Target::Sm100a));
        assert_eq!(parse_target("sm_121"), Ok(Target::Sm121));
        assert_eq!(parse_target("sm_90a").unwrap_err(), "`TARGET` must be `sm_100a` or `sm_121`, got `sm_90a`");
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
        ) -> Result<Vec<CudaKernelArgument<'o>>, ryft::cuda::Error>,
        inputs: &[(Array, Vec<u8>)],
        results: [Array; N],
    ) -> Result<[Vec<u8>; N], Box<dyn Error>> {
        let image = kernel.assemble(&workload, Formulas::Handwritten, &Assembler::from_env())?;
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
