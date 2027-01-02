//! Compute grouped-query attention and its pullback on B200 and DGX Spark with kernels written at the level of PTX
//! instructions.
//!
//! # Terms
//!
//! - **PTX** is the text form of a GPU program. The tool **`ptxas`** of the CUDA toolkit assembles it for one GPU.
//! - **Tensor cores** are the matrix units of the GPU. One of their instructions multiplies two small matrices.
//! - **Tensor memory** belongs to the tensor cores of a B200. Each block has 128 rows and 512 columns of `F32` there,
//!   and the products write their results to it.
//! - A **warp** is a group of 32 threads that run together, and a **warpgroup** consists of four consecutive warps,
//!   which have the same number of registers. A **block** is a group of warps on one processor of the GPU, which
//!   exchange values through fast **shared memory**. The **grid** of a launch contains all its blocks.
//! - A **cluster** is a group of blocks on neighboring processors that can access the shared memory of each other.
//! - A **transaction barrier** counts arrivals of threads, bytes of copies and finished products. It completes when all
//!   of them are there.
//! - A **tensor fence** orders accesses to tensor memory with the waits and arrivals around them.
//! - A **proxy fence** orders ordinary loads and stores of shared memory before later accesses of copies and tensor
//!   cores, which reach this memory on another path.
//! - A **tile** is the part of a matrix that a block or a cluster handles at a time.
//! - A **tensor map** describes the shape and strides of an array, so that one instruction can copy a box of it.
//! - A **CUDA graph** is a recorded sequence of launches that the driver replays as a whole.
//! - In **grouped-query attention**, several **query heads** (four here) share the keys and values of one **key/value
//!   head**. A **row head** is a row axis of the backward pass, which interleaves the rows of one or more query heads.
//! - The **cotangent** of an array, such as dO for O, is the derivative of a scalar with respect to it.
//!   The **pullback** computes dQ, dK and dV from dO.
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
//! The scores are not divided by the square root of the number of channels. FlashAttention-4 takes this scale as an
//! argument, and the comparison with it sets the scale to one. To scale the scores, multiply the queries before the
//! call and dQ after it, or change the formula as [Changing the Kernel](#changing-the-kernel) describes.
//!
//! # The Kernels
//!
//! The example translates FlashAttention-4 4.0.0b45 (see `LICENSE-FLASH-ATTENTION-4`).
//! `DIFFERENCES-FLASH-ATTENTION-4.md` lists the original of each module and what the kernels here do in another way.
//! You do not need it to understand them.
//!
//! [`ryft::cuda::kernels::ptx`] records a kernel instruction by instruction while a Rust function runs. The program is
//! then checked, converted to PTX and assembled by `ptxas`. In the large kernels, the warps of a block have different
//! _roles_. One loads the inputs, one starts the products, and others compute the exponentials or store results. All of
//! this then overlaps, so the tensor cores rarely wait. Most of the code makes sure that no role uses data too early.
//!
//! The main line of this guide is attention with a causal mask on B200, in which each token attends to itself and to
//! earlier tokens. Read the files in this order:
//!
//! 1. `ptx_matrix_product.rs`, a separate example. It introduces roles, transaction barriers and tensor memory.
//! 2. `workload` owns the shapes, grids and tensor maps. Read the documentation and skip the functions.
//! 3. `preprocess` prepares the statistics of each row and clears the accumulators. It has one role and no barrier.
//! 4. `postprocess` converts the accumulators. Its threads exchange values through shared memory.
//! 5. `forward` has several roles, a ring of buffers, and products that overlap with the exponentials.
//! 6. `backward` has the same ideas, with two blocks that share each product.
//! 7. `graph` owns the order of the launches. Its tests contain a reference in `f64`.
//!
//! The second part is about formulas from automatic differentiation:
//!
//! 8. `definitions` states the same computation as portable kernels. `tile_gradients` derives the backward formulas.
//! 9. `compiler` and the documentation of `bindings` show how a definition gets the schedule of a kernel, and what is
//!    rejected.
//!
//! The rest is optional:
//!
//! - [Sequences with padding](#sequences-with-padding) need another mask. `forward` and `backward` describe it in their
//!   last sections, and the code for it says `Mask::Lengths`.
//! - [DGX Spark](#dgx-spark) has kernels of its own, `forward_registers` and `backward_registers`.
//! - `dataflow` and the code of `bindings` matter only if you change what a definition may look like.
//! - `device` provides the context, stream and memory that a framework normally owns. Other PTX examples share it.
//! - `benchmark` replays the graph and exchanges files with other implementations.
//!
//! # Lowering Your Own Definitions
//!
//! Start in [`compiler::Formulas::lower`]. The caller chooses the three portable definitions. For example, these
//! lines lower a causal pass for the DGX Spark and inspect the programs before assembly.
//!
//! ```rust,ignore
//! use bindings::Exponentials;
//! use definitions::Derivation;
//!
//! let workload = Workload::for_target(Target::Sm121, 2048, 32, 8, 128)?;
//! let forward = definitions::forward(&workload)?;
//! let statistics = definitions::statistics(&workload, Derivation::Derived)?;
//! let backward = definitions::backward(&workload, Derivation::Derived)?;
//! let pass = workload.lower(forward.verify()?, statistics.verify()?, backward.verify()?, Exponentials::Polynomial)?;
//! for (stage, program) in pass.programs() {
//!     println!("{stage:?} uses {} threads", program.resources().threads());
//! }
//! ```
//!
//! Change the shift threshold in `attend` from `-8.0f32` to `-4.0f32` and inspect the `setp.ge.f32` instruction on
//! B200. The comparison constant changes from `0fc1000000` to `0fc0800000`. A change to the order of the tiles that
//! the schedule cannot implement returns an error identifying the stage and target. The schedule checks how data
//! moves through the pass. Check your derivatives numerically whenever you change the formulas.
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
//! | `PTX`        | Folder for the PTX of all kernels                                                            |
//!
//! `FORMULAS` is `handwritten` by default. With `derived`, automatic differentiation provides the gradient of one tile
//! and the pullback of the division by the row sums. People wrote everything else in both cases. This includes the
//! forward pass, the order of the tiles, the layout of the accumulators and the schedules. `compiler` describes the
//! other choices.
//!
//! `benchmark` describes runs on given inputs, which is also the way to run sequences with padding.
//!
//! # Speed
//!
//! This is the time relative to FlashAttention-4 4.0.0b45 with the causal mask on B200 (handwritten / derived formulas,
//! median of 12 processes, `ptxas` 13.4.92):
//!
//! | Tokens | Forward       | Backward      | Both Passes   |
//! | -----: | ------------- | ------------- | ------------- |
//! |  2,048 | 0.929 / 0.930 | 0.987 / 0.987 | 0.969 / 0.972 |
//! |  8,192 | 0.975 / 0.975 | 0.990 / 0.990 | 0.988 / 0.989 |
//! | 32,768 | 0.981 / 0.983 | 0.992 / 0.992 | 0.990 / 0.990 |
//!
//! - With 8,192 and 32,768 tokens the lead for both passes is about 1%, so single runs can come out level.
//! - The lead of the forward pass depends on the approximation of some exponentials, which FlashAttention-4 uses too.
//!   `compiler` describes it. Without it, the forward kernel takes 8 to 14% longer.
//! - O, dK and dV have the same bits as those of FlashAttention-4, and dQ differs only by the order of its additions.
//! - With padding, the backward pass can be slower. For one sequence of 2,048 tokens all of its launches take 3% more
//!   time, which the faster forward pass more than makes up for.
//!
//! `benchmark` describes how to repeat the comparison and what distorts it.
//!
//! On DGX Spark, both passes together take 0.86, 0.88 and 0.90 of the time of FlashAttention-4 for these lengths.
//!
//! # Reading the PTX and the Machine Code
//!
//! The first command writes the PTX of all kernels. The comment behind a line names the Rust file, line and column that
//! recorded it. The other commands print the machine code, with the number of the PTX line in front of its
//! instructions.
//!
//! ```bash
//! PTX=ptx cargo run --release -p ryft --no-default-features --features ptx --example kernels_ptx_attention
//! ptxas -arch=sm_100a -O3 -lineinfo -o forward.cubin ptx/attention_forward-2048.ptx
//! nvdisasm -c -gp forward.cubin
//! ```
//!
//! `-lineinfo` adds tables to the file and leaves the instructions as they are. `ptxas` moves instructions and merges
//! equal ones, so the instructions of one line can be far apart, and some lines have none. The documentation of
//! `forward` follows one product from Rust to the machine code. In your own program, `Ptx::origin` returns the Rust
//! line of a PTX line.
//!
//! Rust checks end where the driver takes over. Tracing, checking and assembling a kernel are safe, and an error names
//! the Rust line. The driver cannot check that the arrays of a launch have the sizes that the kernel expects, so the
//! capture and the launch of the graph are `unsafe`. `graph` states what their caller promises.
//!
//! # DGX Spark
//!
//! The two GPUs need different schedules for the products, because only B200 has tensor memory. There, one warp starts
//! the products of a whole block, and other warps fetch the results. On DGX Spark, every warp multiplies with its own
//! registers:
//!
//! | Module               | GPU       | Products Go To    | Needs These Helper Kernels                      |
//! | -------------------- | --------- | ----------------- | ----------------------------------------------- |
//! | `forward`            | B200      | Tensor memory     |                                                 |
//! | `backward`           | B200      | Tensor memory     | `preprocess`, `zero`, `postprocess` for all     |
//! | `forward_registers`  | DGX Spark | Registers         |                                                 |
//! | `backward_registers` | DGX Spark | Registers         | `preprocess`, `postprocess` for dQ              |
//!
//! Both pairs have the same formulas, so the derived gradients work on both GPUs. The schedules for DGX Spark are
//! shorter, because all warps do the same work. If that is your GPU, read its pair instead of steps 5 and 6. The
//! kernels are those for your GPU, unless `TARGET` selects the others.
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
//! # Changing the Kernel
//!
//! These are the places to change for another formula, mask, tile or pipeline on B200, and the checks that find
//! mistakes.
//!
//! **A formula.** This example divides the scores by the square root of 128, i.e. it multiplies them by
//! `c = 0.088388346`. These lines of `definitions` change, where `c` stands for the number:
//!
//! | Function                                | New Code                                                               |
//! | --------------------------------------- | ---------------------------------------------------------------------- |
//! | `weights`                               | `(product * c - select(mask, normalizer, infinity)).exp()`             |
//! | `attend`                                | `select((shift - maximum) * (c * 1.442695f32) >= -8.0f32, ...)`        |
//! | `attend`                                | `((shift - next) * c).exp()` and `((scores - next) * c).exp()`         |
//! | `grouped_attention`, `padded_attention` | `shift * c + total.log()`                                              |
//! | `written_tile_gradients`                | `c * (probability * (probability_cotangent + denominator_cotangent))`  |
//!
//! The derived gradient follows from `weights`. The parentheses make one constant of the two. The last line is for
//! `FORMULAS=explicit` and needs the factor in front, because a test compares the order of the operations with the
//! derived one. For `handwritten`, multiply each `LOG2_E` of `FlashAttention` in `forward` and `backward` by `c`, and
//! the cotangents of the scores in `backward` too. `preprocess`, `postprocess` and the schedules stay the same, and the
//! kernels for DGX Spark use the same formulas.
//!
//! The references in the tests are separate. Divide the scores there, and multiply the cotangents of the scores:
//!
//! - `graph`: `attention`
//! - `definitions`: `reference` and `test_definitions_registers_values`. The logarithm in `small_attention` changes
//!   like the one in `grouped_attention`.
//! - `forward` and `backward`: `check_program`. On a GPU, `test_program_on_device` of `forward` then needs larger
//!   queries, because no row would change its shift otherwise. `check_exact_program` of `backward` has to round the
//!   cotangents of the scores, which are no longer exact.
//!
//! The bindings accept only formulas with the same shape. In the forward pass, the probability is the exponential of a
//! score times a constant plus a value of its row. In the backward pass, it can be any elementwise formula that is zero
//! for hidden keys. A constant factor of the scores can be at most one, because the product could otherwise overflow.
//! Everything else is an error that names the missing part.
//!
//! **A mask.** `forward` visits blocks of 128 keys from the last visible one to the first and asks for a mask only in
//! the first visit. `backward` starts with the tile of the diagonal and asks only in its first visits.
//!
//! | Mask                                                       | `forward`                | `backward`                  |
//! | ---------------------------------------------------------- | ------------------------ | --------------------------- |
//! | Hides more or fewer keys at the end of the last block      | `visible_keys`           | `first_visible_row`         |
//! | Ends in another block                                      | Also `key_blocks`        | Also `query_tile`, `visits` |
//! | Hides keys in several blocks                               | Also the calls of `hide` | Also `masked_visits`        |
//! | Hides keys in front of visible ones, like a sliding window | Also `hide` itself       | Also `hide_scores`          |
//!
//! A mask in every visit adds a comparison and a selection for each score. On DGX Spark this changed the time of the
//! forward pass by less than 0.5%. On B200 it was not measured. The bindings know only the two masks of this example,
//! and for `backward` also a causal mask that hides the own key of each token. For any other mask, start with
//! `FORMULAS=handwritten`. A row without any visible key needs a rule of its own, because its sum is zero.
//!
//! **A tile.** Three limits of a block decide the size of a work tile in `forward`, and all three are used up:
//!
//! - **Tensor memory** has 512 columns of 128 rows. A stage of 128 query rows needs 128 columns for the scores and
//!   probabilities and 128 for the output, so a work tile has at most two stages.
//! - **Shared memory** has 232,448 bytes. Seven buffers of 32 KiB fill it. These are the queries and the output of each
//!   stage, and three slots that the blocks of keys and values use in turn.
//! - **Registers** of all warps add up to 2,048 for each thread position.
//!
//! The extents of the boxes that `forward` copies and those in the tensor maps of `workload` must agree, and nothing
//! compares them.
//!
//! **A pipeline.** `KEY_VALUE_SLOTS` in `forward` is the number of these slots, and no other code depends on it. Two
//! slots give correct results, but the loads have less time. Four do not fit next to the other buffers. `test_program`
//! and `test_kernel_verify` state the shared memory and need the new number. For a pipeline of your own, start with the
//! picture in the documentation of [`Pipeline`](ryft::cuda::kernels::ptx::Pipeline). Then give every wait an arrival
//! and count who arrives. The count is the usual mistake, and the verifier reports it.
//!
//! **Which check says what.** Run the checks in this order:
//!
//! - **`cargo run` without a GPU** finds memory that does not fit, missing waits and releases, wrong counts and most
//!   missing tensor fences.
//! - **The tests without a GPU** find tiles that are visited twice or never, and a definition that computes something
//!   else than its reference. For the backward pass they also find every difference between the handwritten and the
//!   derived formulas. For the forward pass they only compare the constants in both, and a mistake in
//!   `padded_attention` that both share shows only on a GPU.
//! - **The tests on the GPU** compare the results with the references. **Run them after every change of a schedule or
//!   of a handwritten formula**, because the other tests miss most mistakes there. `test_kernels_capture_on_device`
//!   also finds writes behind an array and the use of memory that nothing wrote. Its bound of 1% is for whole arrays,
//!   so it can miss an error in a few rows. The tests that start with `test_program_on_device` compare single values.
//! - **`PTX=<folder>`** before and after a change shows what changed in the program. A pure cleanup only changes
//!   comments.
//! - **`benchmark`** shows the effect on the time.
//!
//! Only wrong results on the GPU show the slot of a wrong cursor, a release before the last access or a wrong address.
//! Nothing reports a missing proxy fence, and correct results do not show that a fence is unnecessary. Keep all fences
//! in your own kernel until you have measured what one costs, and then look for a reason why the order holds without
//! it.
//!
//! ```bash
//! cargo test --release -p ryft --no-default-features --features ptx --example kernels_ptx_attention
//! ```
//!
//! These are the tests without a GPU. For those on a GPU, which also need `ptxas`, append
//! `-- --ignored --test-threads=1` and `--skip registers` on B200, or `registers test_run_case` on DGX Spark.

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

    let folder = env::var_os("PTX").map(PathBuf::from);
    let inspect = |tokens| -> Result<_, Box<dyn Error>> {
        let workload = Workload::for_target(target, tokens, 32, 8, 128)?;
        let pack_factor = workload.pack_factor();
        println!("{tokens} tokens for {target}, query heads for each row head: {pack_factor}");
        let (pass, duration) = protocol.trace(workload)?;
        for (kernel, program) in pass.programs() {
            print_resources(kernel, &workload, program);
            if let Some(folder) = &folder {
                write_ptx(folder, &workload, program)?;
            }
        }
        Ok((pass, duration))
    };

    let shortest = inspect(2048)?;
    inspect(8192)?;
    inspect(32768)?;

    match device {
        Ok(device) if device.target()? == target => {
            benchmark::run_synthetic(&device, shortest, &Assembler::from_env(), protocol)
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
fn print_resources(kernel: Kernel, workload: &Workload, program: &VerifiedProgram) {
    let (resources, [columns, rows, _]) = (program.resources(), kernel.grid(workload));
    println!(
        "  {:<32} {:>3} x {:<2} blocks, {} per cluster, {} threads, {:>6} bytes of shared memory, PTX {}",
        program.signature().name(),
        columns,
        rows,
        resources.blocks_per_cluster(),
        resources.threads(),
        resources.shared_bytes(),
        program.ptx_version(),
    );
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
