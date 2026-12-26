//! Paired comparison of two versions of the CUDA launcher in one process.
//!
//! The runner builds this example in a temporary workspace. A is the baseline revision and B is the working crate. Both
//! execute a single compiled complement on the same stream. A generation uses new launchers and graph captures,
//! verifies the entire allocation, and then measures batches without host transfers.

#[cfg(feature = "benchmark-crossover")]
mod crossover;
mod device;

use std::error::Error;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::time::Instant;

use ryft::cuda::kernels::cutile::{CompiledKernel, Compiler, Options, Target};
use ryft::kernels::KernelParameterAccess::{ReadOnly, WriteOnly};
use ryft::kernels::{Grid, KernelCallOperation, KernelDefinition, KernelSchedule, ParameterWindow};
use ryft::{
    ArrayOperation, ArrayType, Context, DataType, NotOperation, ReferenceRead, ReferenceWrite, cuda as candidate,
    cuda_before as baseline,
};
use sha2::{Digest, Sha256};

use crate::device::Device;

/// Propagates errors from either build and the benchmark's input and output files.
type Result<T> = std::result::Result<T, Box<dyn Error>>;

const ELEMENTS: usize = 1024 * 1024;
const GUARD: usize = 64;
const STRIDE: usize = 2 * ELEMENTS + 3 * GUARD;
const CROSSOVER: bool = cfg!(feature = "benchmark-crossover");
const SHIFTED: usize = 2;

// Each pair contains the input and output offsets within one guarded region, in words.
// A two-word shift keeps both pointers aligned to 16 bytes as required by the compiled kernel.
const CASES: [(&str, [usize; 2]); 5] = [
    ("disjoint", [0, ELEMENTS + GUARD]),
    ("exact", [0, 0]),
    ("shifted", [0, 2]),
    ("reverse", [2, 0]),
    ("quarter", [0, ELEMENTS / 4]),
];

/// An explicit capture in one of the two builds. Creation order is independent of execution order.
enum Graph<'o> {
    Baseline(baseline::CudaKernelGraph<'o>),
    Candidate(candidate::CudaKernelGraph<'o>),
}

impl Graph<'_> {
    /// Submits one replay on the fixture's stream.
    fn replay(&mut self) -> Result<()> {
        // SAFETY: The fixture retains both captures, the bindings and the stream through the final wait.
        unsafe {
            match self {
                Self::Baseline(graph) => graph.launch()?,
                Self::Candidate(graph) => graph.launch()?,
            }
        }
        Ok(())
    }

    /// Releases the executable, scratch and module after the last replay.
    fn shutdown(&mut self) -> Result<()> {
        match self {
            Self::Baseline(graph) => graph.shutdown()?,
            Self::Candidate(graph) => graph.shutdown()?,
        }
        Ok(())
    }
}

/// One timed group of invocations. The slot identifies the executable even when the submitting host changes.
#[derive(Copy, Clone)]
struct Batch {
    case: usize,
    replay: bool,
    burst: usize,
    slot: usize,
    round: usize,
}

/// Compiles the whole-array complement once and independently restores both artifacts from the same cubin.
fn complement() -> Result<(baseline::kernels::cutile::CompiledKernel, CompiledKernel)> {
    let matrix = ArrayType::new_static(DataType::I64, [1024, 1024]);
    let parameters =
        vec![(matrix.clone(), ReadOnly, ParameterWindow::WholeArray), (matrix, WriteOnly, ParameterWindow::WholeArray)];
    let call = KernelCallOperation::from_windows(Grid::empty(), parameters, vec![])?;
    let definition: KernelDefinition = KernelDefinition::trace(call, |(references, _)| {
        let result = references[0]
            .context()
            .bind(ArrayOperation::Not(NotOperation::new()), vec![], &[references[0].read()?])?
            .remove(0);
        references[1].write(&result)
    })?;

    let kernel = definition.verify()?;
    let compiler = Compiler::from_env();
    let start = Instant::now();
    let compiled = kernel.compile(&compiler, &Target::new(12, 1)?, &Options::default(), &KernelSchedule::default())?;
    let elapsed = start.elapsed();

    let cubin = compiled.artifact().bytes();
    let earlier =
        baseline::kernels::cutile::CompiledKernel::from_manifest(&kernel, compiled.manifest(), cubin.to_vec())?;
    let current = CompiledKernel::from_manifest(&kernel, compiled.manifest(), cubin.to_vec())?;
    assert_eq!(current, compiled);
    assert_eq!(earlier.artifact().bytes(), cubin);
    assert_eq!(current.artifact().launch_dimensions().grid(), [1024, 1, 1]);

    println!(
        "compiled complement blocks=1024 bytes={} sha256={} compile_ms={:.3} manifest_roundtrip=ok",
        cubin.len(),
        hex::encode(Sha256::digest(cubin)),
        elapsed.as_secs_f64() * 1e3,
    );
    Ok((earlier, current))
}

/// Advances a reproducible sequence for data initialization and balanced shuffling.
fn advance(seed: &mut u64) -> u64 {
    *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    *seed
}

/// Builds the schedule before timing. The small shifts exercise every burst size in the synchronization sweep.
fn schedule(phase: &str, seed: &mut u64) -> Vec<Batch> {
    let modes: &[bool] = match phase {
        "mixed" => &[false, true],
        "replay" => &[true],
        _ => &[false],
    };
    let mut order = Vec::new();
    for (case, &(name, _)) in CASES.iter().enumerate() {
        let small_shift = matches!(name, "shifted" | "reverse");
        let bursts: &[usize] = match phase {
            "mixed" => &[64],
            "sync" if !small_shift => &[1, 64],
            "held" | "replay" if !small_shift => &[],
            "replay" if CROSSOVER => &[64],
            _ => &[1, 4, 16, 64],
        };

        for &burst in bursts {
            for &replay in modes {
                for slot in 0..2 {
                    order.push(Batch { case, replay, burst, slot, round: 0 });
                }
            }
        }
    }

    // Keep consecutive bursts together when measuring synchronization overhead on fixed bindings.
    if phase != "mixed" && !CROSSOVER {
        return order.into_iter().flat_map(|batch| (0..16).map(move |round| Batch { round, ..batch })).collect();
    }

    // Repeat each shuffle with the slots reversed. In the crossover, repeat both orders with exchanged hosts.
    let (rounds, period) = match (phase, CROSSOVER) {
        ("mixed", true) => (16, 4),
        ("replay", true) => (20, 4),
        _ => (12, 2),
    };
    let mut batches = Vec::with_capacity(rounds * order.len());
    for round in 0..rounds {
        if round % period == 0 {
            for index in (1..order.len()).rev() {
                order.swap(index, (advance(seed) >> 32) as usize % (index + 1));
            }
        }

        for batch in &order {
            batches.push(Batch { round, slot: batch.slot ^ (round % 2), ..*batch });
        }
    }
    batches
}

/// Runs one workload in a fresh context. The runner starts a new process for every workload and run index.
fn main() -> Result<()> {
    let arguments = std::env::args().collect::<Vec<_>>();
    let [_, workload, run, output] = arguments.as_slice() else {
        return Err("expected a workload, run index and output path".into());
    };
    let run = run.parse::<usize>()?;

    let (buffers, phases): (usize, &[&str]) = match (workload.as_str(), CROSSOVER) {
        ("sync", false) => (1, &["sync"]),
        ("fixed", false) => (1, &["replay", "mixed", "held"]),
        ("rotating", false) => (8, &["mixed"]),
        ("crossover", true) => (8, &["mixed", "replay"]),
        _ => return Err(format!("unsupported workload `{workload}`").into()),
    };

    let mut output = BufWriter::new(File::create_new(output)?);
    writeln!(
        output,
        "workload,run,generation,pair,offset,phase,case,mode,burst,round,slot,host_slot,version,\
        event_us,host_us,total_us",
    )?;

    let (earlier, current) = complement()?;
    let words = buffers * STRIDE + ELEMENTS / 4;
    let device = Device::new(words);
    let pool = device.pool();
    println!("workload={workload} run={run} pool_threshold={} pointer={}", pool.1, device.address());

    // Balance capture slot and generation parity at both offsets. The final AA and BB pairs measure placement variation
    // within a build. Direct launches in these mixed rounds still use both builds.
    let mut pairs = ["AB", "BA", "BA", "AB", "BA", "AB", "AB", "BA", "AA", "BB"];
    if run % 2 == 1 {
        for pair in pairs.as_chunks_mut::<2>().0 {
            pair.swap(0, 1);
        }
    }

    let mut seed = 17658973u64 + run as u64;
    let mut readback = vec![0i64; words];
    let generations = if workload == "sync" { 8 } else { pairs.len() };

    for (generation, &pair) in pairs[..generations].iter().enumerate() {
        let offset = ((generation / 4 + run / 2) % 2) * (ELEMENTS / 4);
        let start = GUARD + offset;
        let spans = CASES
            .iter()
            .flat_map(|(_, span)| (0..buffers).map(|index| span.map(|word| start + word + index * STRIDE)))
            .collect::<Vec<_>>();

        let baseline_frames =
            spans.iter().map(|&span| device.baseline_frame(&earlier, span)).collect::<Result<Vec<_>>>()?;
        let candidate_frames =
            spans.iter().map(|&span| device.candidate_frame(&current, span)).collect::<Result<Vec<_>>>()?;

        let mut before = baseline::CudaKernelLauncher::new(baseline::CudaVersion::CUDA_12_0)?;
        let mut after = candidate::CudaKernelLauncher::new(candidate::CudaVersion::CUDA_12_0)?;
        let mut graphs = [Vec::new(), Vec::new()];

        // No live captures in the synchronization sweep. Otherwise both groups own independent scratch.
        if workload != "sync" {
            for index in 0..2 * spans.len() {
                let (slot, binding) = if CROSSOVER && run % 4 >= 2 {
                    (index % 2, index / 2)
                } else {
                    (index / spans.len(), index % spans.len())
                };

                // SAFETY: All frames use the verified cubin on one current stream. The device outlives both groups.
                let graph = unsafe {
                    if pair.as_bytes()[slot] == b'A' {
                        Graph::Baseline(baseline::CudaKernelGraph::capture(
                            baseline::CudaVersion::CUDA_12_0,
                            &[(earlier.artifact(), &baseline_frames[binding])],
                        )?)
                    } else {
                        Graph::Candidate(candidate::CudaKernelGraph::capture(
                            candidate::CudaVersion::CUDA_12_0,
                            &[(current.artifact(), &candidate_frames[binding])],
                        )?)
                    }
                };
                graphs[slot].push(graph);
            }
        }
        #[cfg(feature = "benchmark-crossover")]
        crossover::check_captures(&graphs, generation, buffers);

        // SAFETY: Both images were restored from the verified kernel for this device.
        unsafe {
            before.preload(earlier.artifact(), baseline_frames[0].stream())?;
            after.preload(current.artifact(), candidate_frames[0].stream())?;
        }

        let direct = if generation < 8 { pair } else { "AB" };
        let submit = |slot: usize, binding: usize| -> Result<()> {
            // SAFETY: The matching frame borrows the entire allocation and all accesses are ordered on one stream.
            unsafe {
                if direct.as_bytes()[slot] == b'A' {
                    before.launch(earlier.artifact(), &baseline_frames[binding])?;
                } else {
                    after.launch(current.artifact(), &candidate_frames[binding])?;
                }
            }
            Ok(())
        };

        // Derive every expected output from the original input, including when the views overlap.
        let mut value = 91098u64 + (run * 10 + generation) as u64;
        let mut input = (0..words)
            .map(|_| {
                let word = advance(&mut value);
                (word ^ word.rotate_left(19)) as i64
            })
            .collect::<Vec<_>>();
        input[start..start + 5].copy_from_slice(&[0, -1, 1, i64::MIN, i64::MAX]);
        let mut expected = vec![0; words];
        let mut checks = 0;

        // Visit the short shifts first to keep first use independent of the other layouts.
        for case in [SHIFTED, 3, 0, 1, 4] {
            expected.copy_from_slice(&input);
            let base = case * buffers;
            for &[source, destination] in &spans[base..base + buffers] {
                for word in 0..ELEMENTS {
                    expected[destination + word] = !input[source + word];
                }
            }

            // The first forward shift includes any private graph construction after preload.
            for assignment in 0..=usize::from(CROSSOVER) {
                #[cfg(feature = "benchmark-crossover")]
                crossover::select(&mut graphs, assignment == 1);

                for (slot, group) in graphs.iter_mut().enumerate() {
                    if workload != "sync" {
                        device.write(&input);
                        for graph in &mut group[base..base + buffers] {
                            graph.replay()?;
                        }
                        device.wait();
                        device.check(CASES[case].0, &expected, &mut readback);
                        checks += 1;
                    }

                    if assignment == 0 {
                        device.write(&input);
                        if case == SHIFTED && buffers == 1 {
                            let [event, host, total] = device.sample(1, || submit(slot, base))?;
                            let version = direct.as_bytes()[slot] as char;
                            writeln!(
                                output,
                                "{workload},{run},{generation},{pair},{offset},first,shifted,direct,1,0,{slot},{slot},\
                                {version},{event:.7},{host:.7},{total:.7}",
                            )?;
                        } else {
                            for binding in base..base + buffers {
                                submit(slot, binding)?;
                            }
                            device.wait();
                        }

                        device.check(CASES[case].0, &expected, &mut readback);
                        checks += 1;
                    }
                }
            }
        }

        for &phase in phases {
            device.write(&input);
            #[cfg(feature = "benchmark-crossover")]
            let mut previous_round = None;
            for batch in schedule(phase, &mut seed) {
                let Batch { case, replay, burst, slot, round } = batch;

                // Alternate which host assignment comes first across quartets, generations and processes.
                let exchanged = CROSSOVER && (round / 2 + round / 4 + generation + run) % 2 == 1;
                #[cfg(feature = "benchmark-crossover")]
                if previous_round != Some(round) {
                    crossover::select(&mut graphs, exchanged);
                    previous_round = Some(round);
                }
                let host_slot = if replay && exchanged { 1 - slot } else { slot };
                let mut next = 0;

                let [event, host, total] = device.sample(burst, || {
                    let binding = case * buffers + next;
                    next = (next + 1) % buffers;
                    if replay { graphs[host_slot][binding].replay() } else { submit(host_slot, binding) }
                })?;

                let (mode, versions) = if replay { ("replay", pair) } else { ("direct", direct) };
                let version = versions.as_bytes()[host_slot] as char;
                let name = CASES[case].0;
                writeln!(
                    output,
                    "{workload},{run},{generation},{pair},{offset},{phase},{name},{mode},{burst},{round},{slot},\
                    {host_slot},{version},{event:.7},{host:.7},{total:.7}",
                )?;
            }
        }

        // Reuse each fixed capture after the timed bursts with changed data and no wait between replays. Two forward
        // shifts cancel the complements except where the second launch still reads the original input.
        if workload == "fixed" {
            input[start..start + ELEMENTS].reverse();
            expected.copy_from_slice(&input);
            let [source, destination] = spans[SHIFTED];
            for _ in 0..2 {
                expected.copy_within(source..source + ELEMENTS, destination);
                for value in &mut expected[destination..destination + ELEMENTS] {
                    *value = !*value;
                }
            }

            for group in &mut graphs {
                device.write(&input);
                group[SHIFTED].replay()?;
                group[SHIFTED].replay()?;
                device.wait();
                device.check("dependent shifts", &expected, &mut readback);
                checks += 1;
            }
        }

        #[cfg(feature = "benchmark-crossover")]
        crossover::select(&mut graphs, false);
        for graph in graphs.iter_mut().flatten() {
            graph.shutdown()?;
        }

        // SAFETY: All submissions have completed and the owning context is still current.
        unsafe {
            before.shutdown()?;
            after.shutdown()?;
        }

        device.wait();
        assert_eq!(device.pool(), pool);
        assert!(baseline::Error::take_cleanup_errors().is_empty());
        assert!(candidate::Error::take_cleanup_errors().is_empty());

        println!(
            "PASS generation={generation} pair={pair} offset={offset} buffers={buffers} \
            checks={checks} guards pool cleanup",
        );
    }

    output.flush()?;
    Ok(())
}
