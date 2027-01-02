//! Timed replays of the complete pass, on synthetic inputs or on files that another implementation shares.
//!
//! These variables control the comparison.
//!
//! | Variable   | Meaning                                                                                   |
//! | ---------- | ----------------------------------------------------------------------------------------- |
//! | `CASE`     | Folder named `m<query heads for each key/value head>-c<channels>-h<query heads>-<tokens>` |
//! | `CALLS`    | Number of measured replays, 48 by default                                                 |
//! | `WARM_UP`  | Seconds of additional replays before the measured ones, zero by default                   |
//! | `FORMULAS` | `handwritten` (default), `explicit` or `derived`, see [`Formulas`]                        |
//!
//! The kernels are those for the first visible GPU, which is a B200 or a DGX Spark.
//!
//! The folder contains the queries, keys, values and output cotangents in `q.bin`, `k.bin`, `v.bin` and `dy.bin`.
//! They are little-endian `BF16` arrays with one row for each token, head and channel. The run adds the first and the
//! last group of heads of the results of the last replay as `native-o.bin`, `native-dq.bin`, `native-dk.bin` and
//! `native-dv.bin`.
//!
//! A name with the prefix `s<sequences>-` stands for [`Mask::Lengths`] with sequences of `<tokens>` tokens, including
//! padding. Each array then contains one sequence after another, and `lengths.bin` contains the length of each sequence
//! as little-endian `U32`.
//!
//! # Setup Times
//!
//! Each run prints a `SETUP` line with the time in milliseconds for each step before the measured replays.
//!
//! | Name           | Step                                                                             |
//! | -------------- | -------------------------------------------------------------------------------- |
//! | `trace`        | Records and checks all kernels and converts them to PTX                          |
//! | `compile`      | Includes `trace` and assembly of those same programs by `ptxas`                  |
//! | `load`         | Loads all images on the GPU for the first time, as a launch without a graph does |
//! | `graph`        | Records the graph, which loads its own copy of the images                        |
//! | `first_replay` | Replays the graph for the first time                                             |
//!
//! # Comparing with FlashAttention-4
//!
//! Both programs must run the same pass on the same GPU and the same input files. Our files contain normal values with
//! a standard deviation of 128^(-1/4) for the queries and keys, so the one of the scores is about one, and of 1/4 for
//! the values and output cotangents. Build from the repository root and start the binary under Nsight Systems
//! to record the start and end of each kernel. Use `jq` to get the path Cargo chose for this build.
//!
//! ```bash
//! benchmark=$(cargo bench --locked -p ryft-cuda --features ptx,kernels --bench flash_attention_4 \
//!     --no-run --message-format=json | jq -r 'select(.executable != null) | .executable')
//! CASE=inputs/m4-c128-h32-8192 CALLS=48 WARM_UP=1 FORMULAS=derived CUDA_VISIBLE_DEVICES=0 \
//!     nsys profile --trace=cuda --cuda-graph-trace=node --export=sqlite --output=attention \
//!     "$benchmark"
//! ```
//!
//! For FlashAttention-4 4.0.0b45, `reference.py` calls the following two PyTorch functions of
//! `flash_attn.cute.interface` once, so that they compile, and then captures both calls in one `torch.cuda.CUDAGraph`.
//! It replays the graph for one second and then 48 times, with `torch.cuda.synchronize()` after each replay.
//! The arrays have the shape `[1, tokens, heads, channels]`.
//!
//! ```python
//! o, lse, *_ = _flash_attn_fwd(q, k, v, softmax_scale=1.0, causal=True, return_lse=True)
//! dq, dk, dv = _flash_attn_bwd(q, k, v, o, dy, lse, softmax_scale=1.0, causal=True, deterministic=False)
//! ```
//!
//! Run `python trace.py attention.sqlite` to read the timings. In the SQLite export, `CUPTI_ACTIVITY_KIND_KERNEL`
//! contains one row for each kernel of each replay. The two memsets of FlashAttention-4 appear in
//! `CUPTI_ACTIVITY_KIND_MEMSET`. Sort each node's rows by `start` and group them by replay index. The last 48
//! replays are the measured ones. Skip their first eight and take the median of the other 40. Measure the full
//! graph from its first start to its last end. Count everything after the forward kernel as backward time.
//!
//! Start a new process for each measurement, alternate between the programs, and compare
//! neighbors only. Run FlashAttention-4 twice in each round. The difference of these two runs is the noise.
//!
//! ## Limits of the Comparison
//!
//! - With 8,192 and 32,768 tokens, a B200 reaches its power limit of 1,000 W and lowers its clock. Without a warm-up
//!   this happens during the measured replays.
//! - With 8,192 tokens, the 40 replays take only 70 ms and their median can differ by a few percent between two equal
//!   processes. The median of the last three quarters of all replays, with the warm-up, is more stable.
//! - A GPU gains clock while it waits. The replay loop in Python has longer pauses than this one, which favors
//!   FlashAttention-4 by about 0.3% with 8,192 tokens. Discard a run with a pause above 0.5 ms between measured
//!   replays, and leave the GPU and the processor of the machine idle otherwise.
//! - `ptxas` generates other code for kernels whose names contain `cutlass`, as those of FlashAttention-4 do. Keep the
//!   names of both programs, and expect other ratios if you change them.
//! - The setup times under Nsight Systems are longer than without it.

use std::env::{self, VarError};
use std::error::Error;
use std::fs;
use std::path::Path;
use std::time::{Duration, Instant};

use ryft::cuda::kernels::ptx::attention::{
    Array, CHANNELS, HEADS_PER_GROUP, Kernel, LoweredPass, Mask, Workload, ZERO_BLOCK_BYTES, ZERO_KERNEL,
};
use ryft::cuda::kernels::ptx::{Assembler, Device, Target};
use ryft::cuda::{CudaKernelLauncher, CudaVersion};
use sha2::{Digest, Sha256};

use super::compiler::Formulas;
pub(super) use super::flash_attention_4::synthetic;

/// Names of the input files.
const INPUTS: [(Array, &str); 4] =
    [(Array::Query, "q"), (Array::Key, "k"), (Array::Value, "v"), (Array::OutputCotangent, "dy")];

/// Names of the output files.
const OUTPUTS: [(Array, &str); 4] =
    [(Array::Output, "o"), (Array::QueryCotangent, "dq"), (Array::KeyCotangent, "dk"), (Array::ValueCotangent, "dv")];

/// Replays to run and measure.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(super) struct Protocol {
    /// Number of measured replays.
    calls: usize,

    /// Duration of additional replays before the measured ones.
    warm_up: Duration,

    /// Origin of the formulas.
    formulas: Formulas,
}

impl Protocol {
    /// Reads `CALLS`, `WARM_UP` and `FORMULAS`.
    ///
    /// # Errors
    ///
    /// Returns an error if a variable has an invalid value or requests no replays.
    pub(super) fn from_env() -> Result<Self, Box<dyn Error>> {
        let read = |name| match env::var(name) {
            Ok(value) => Ok(Some(value)),
            Err(VarError::NotPresent) => Ok(None),
            Err(error) => Err(format!("invalid `{name}`: {error}")),
        };

        let (calls, warm_up, formulas) = (read("CALLS")?, read("WARM_UP")?, read("FORMULAS")?);
        Self::new(calls.as_deref(), warm_up.as_deref(), formulas.as_deref())
    }

    /// Measures tracing and PTX emission separately from assembly. Keep the checked programs for both inspection
    /// and replay so that the graph uses exactly the formulas that the caller inspected.
    pub(super) fn trace(self, workload: Workload) -> Result<(LoweredPass, Duration), Box<dyn Error>> {
        let start = Instant::now();
        let pass = self.formulas.lower(workload)?;
        for (_, program) in pass.programs() {
            program.emit(None)?;
        }
        Ok((pass, start.elapsed()))
    }

    /// Parses the values of `CALLS`, `WARM_UP` and `FORMULAS`.
    fn new(calls: Option<&str>, warm_up: Option<&str>, formulas: Option<&str>) -> Result<Self, Box<dyn Error>> {
        let calls = calls.unwrap_or("48").parse().map_err(|error| format!("invalid `CALLS`: {error}"))?;
        if calls == 0 {
            return Err("`CALLS` must be positive".into());
        }

        let warm_up = warm_up.unwrap_or("0").parse().map_err(|error| format!("invalid `WARM_UP`: {error}"))?;
        let warm_up = Duration::try_from_secs_f64(warm_up).map_err(|error| format!("invalid `WARM_UP`: {error}"))?;
        let formulas = formulas.map_or(Ok(Formulas::Handwritten), str::parse)?;
        Ok(Self { calls, warm_up, formulas })
    }
}

/// Runs the pass on synthetic inputs and prints the median duration of the measured replays.
///
/// # Errors
///
/// Returns an error if a kernel does not assemble or if the driver fails.
pub(super) fn run_synthetic(
    device: &Device,
    traced: (LoweredPass, Duration),
    assembler: &Assembler,
    protocol: Protocol,
) -> Result<(), Box<dyn Error>> {
    let workload = traced.0.workload();
    let inputs = INPUTS.map(|(array, _)| (array, synthetic(workload.size_bytes(array) / 2, array as u32)));
    let (mut times, _) = replay(device, traced, assembler, protocol, &inputs)?;
    times.sort_by(f64::total_cmp);
    let (tokens, median) = (workload.tokens(), (times[(times.len() - 1) / 2] + times[times.len() / 2]) / 2.0);
    println!("{} tokens, {} formulas: median {:.3} ms of {} replays", tokens, protocol.formulas, median, times.len());
    Ok(())
}

/// Runs the pass on the inputs in the folder `case`. Prints the origin of the formulas, the SHA-256 digest of each
/// image, the setup times, the duration of each measured replay in milliseconds and the SHA-256 digest of each
/// complete output, and writes the sampled heads. A line that starts with `ZERO` states the bytes that each block of
/// the zero kernel clears, if the workload has this kernel.
///
/// # Errors
///
/// Returns an error if the name of the folder or the size of an input is invalid, if a file cannot be read or written,
/// if a kernel does not assemble or if the driver fails.
pub(super) fn run_case(
    device: &Device,
    case: &Path,
    assembler: &Assembler,
    protocol: Protocol,
) -> Result<(), Box<dyn Error>> {
    let workload = parse_case(device.target()?, case)?;
    let inputs = read_inputs(case, &workload)?;
    let (times, outputs) = replay(device, protocol.trace(workload)?, assembler, protocol, &inputs)?;
    println!("HOST {times:?}");
    if Kernel::all(&workload).contains(&Kernel::Zero) {
        println!("ZERO {ZERO_KERNEL} {ZERO_BLOCK_BYTES}");
    }

    write_outputs(case, &workload, outputs)
}

fn read_inputs(case: &Path, workload: &Workload) -> Result<Vec<(Array, Vec<u8>)>, Box<dyn Error>> {
    let mut files = INPUTS.to_vec();
    if let Mask::Lengths { .. } = workload.mask() {
        files.push((Array::Length, "lengths"));
    }

    let mut inputs = Vec::new();
    for (array, name) in files {
        let path = case.join(format!("{name}.bin"));
        let bytes = fs::read(&path).map_err(|error| format!("cannot read `{}`: {}", path.display(), error))?;
        if bytes.len() != workload.size_bytes(array) {
            let (path, expected) = (path.display(), workload.size_bytes(array));
            return Err(format!("`{}` has {} bytes instead of {}", path, bytes.len(), expected).into());
        }

        if array == Array::Length {
            let lengths = bytes.as_chunks::<4>().0.iter().map(|bytes| u32::from_le_bytes(*bytes));
            if let Some(length) = lengths.max().filter(|length| *length > workload.tokens()) {
                return Err(
                    format!("the length {} exceeds the {} tokens of a sequence", length, workload.tokens()).into()
                );
            }
        }

        inputs.push((array, bytes));
    }

    Ok(inputs)
}

fn write_outputs(case: &Path, workload: &Workload, outputs: Vec<Vec<u8>>) -> Result<(), Box<dyn Error>> {
    for ((array, name), bytes) in OUTPUTS.into_iter().zip(outputs) {
        let digest = Sha256::digest(&bytes).iter().map(|byte| format!("{byte:02x}")).collect::<String>();
        println!("OUTPUT {name} {digest}");
        fs::write(case.join(format!("native-{name}.bin")), sample(workload, array, &bytes))?;
    }

    Ok(())
}

/// Assembles the kernels, captures the pass in one graph, replays it and prints the setup times. Returns the duration
/// of each measured replay in milliseconds and the arrays in [`OUTPUTS`] after the last one.
///
/// # Errors
///
/// Returns an error if a kernel does not assemble or if the driver fails.
fn replay(
    device: &Device,
    traced: (LoweredPass, Duration),
    assembler: &Assembler,
    protocol: Protocol,
    inputs: &[(Array, Vec<u8>)],
) -> Result<(Vec<f64>, Vec<Vec<u8>>), Box<dyn Error>> {
    let milliseconds = |start: Instant| start.elapsed().as_secs_f64() * 1e3;
    let (pass, duration) = traced;
    let trace = duration.as_secs_f64() * 1e3;
    let start = Instant::now();
    let kernels = pass.assemble(assembler)?;
    let compile = trace + milliseconds(start);
    println!("FORMULAS {}", protocol.formulas);

    for (kernel, image) in kernels.images() {
        println!("KERNEL {:?} {}", kernel, image.digest());
    }

    let mut launcher = CudaKernelLauncher::new(CudaVersion::CUDA_13_0)?;
    let start = Instant::now();
    for (_, image) in kernels.images() {
        // SAFETY: The images come from verified programs. The device keeps its context current on this thread and
        // outlives the launcher, and nothing captures its stream.
        unsafe { launcher.preload(image.artifact(), device.stream())? };
    }

    let load = milliseconds(start);

    // SAFETY: The context is still current, and nothing captures its stream.
    unsafe { launcher.shutdown()? };

    let prepared = kernels.prepare(device, &borrow_inputs(inputs))?;
    let start = Instant::now();
    // SAFETY: We trust the assembler and its cache and have exclusive use of the device through the last replay.
    let mut graph = unsafe { prepared.capture()? };
    let capture = milliseconds(start);
    let mut launch = || -> Result<f64, Box<dyn Error>> {
        let start = Instant::now();
        graph.replay()?;
        Ok(milliseconds(start))
    };

    let mut first = None;
    let start = Instant::now();
    while start.elapsed() < protocol.warm_up {
        let duration = launch()?;
        first.get_or_insert(duration);
    }

    let times = (0..protocol.calls).map(|_| launch()).collect::<Result<Vec<_>, _>>()?;
    let outputs = graph.finish()?;

    let first = first.unwrap_or(times[0]);
    println!("SETUP trace={trace:.3} compile={compile:.3} load={load:.3} graph={capture:.3} first_replay={first:.3}");

    Ok((times, outputs.into()))
}

pub(super) fn borrow_inputs(inputs: &[(Array, Vec<u8>)]) -> Vec<(Array, &[u8])> {
    inputs.iter().map(|(array, bytes)| (*array, bytes.as_slice())).collect()
}

/// Reads the shape in the name of the folder `case` for a workload on the GPU `target`.
///
/// # Errors
///
/// Returns an error if the name has another form or describes a shape that the kernels do not support.
fn parse_case(target: Target, case: &Path) -> Result<Workload, Box<dyn Error>> {
    let name = case.file_name().and_then(|name| name.to_str()).unwrap_or_default();
    let numbers = |name: &str, prefixes: &[&str]| {
        let parts = name.split('-').zip(prefixes);
        let numbers = parts.map(|(part, prefix)| part.strip_prefix(prefix)?.parse::<u32>().ok());
        numbers.collect::<Option<Vec<_>>>().filter(|_| name.split('-').count() == prefixes.len())
    };

    let numbers = numbers(name, &["m", "c", "h", ""]).or_else(|| numbers(name, &["s", "m", "c", "h", ""]));
    match numbers.as_deref() {
        Some(&[ref sequences @ .., members, channels, heads, tokens]) if members != 0 => {
            let workload = Workload::for_target(target, tokens, heads, heads / members, channels)?;
            Ok(sequences.first().map_or(Ok(workload), |sequences| workload.with_lengths(*sequences))?)
        }
        _ => Err(format!("`{name}` does not have the form `m4-c128-h32-2048` or `s4-m4-c128-h32-2048`").into()),
    }
}

/// Returns the first and the last group of heads of a complete output.
fn sample(workload: &Workload, array: Array, bytes: &[u8]) -> Vec<u8> {
    let heads = workload.shape(array)[1];
    let group = heads / workload.key_value_heads();
    debug_assert!(matches!(group, 1 | HEADS_PER_GROUP));

    let head_bytes = 2 * CHANNELS as usize;
    let group_bytes = group as usize * head_bytes;
    let tokens = bytes.chunks_exact(heads as usize * head_bytes);
    tokens
        .flat_map(|token| [&token[..group_bytes], &token[token.len() - group_bytes..]].concat())
        .collect()
}

#[cfg(test)]
#[allow(dead_code, unused_imports)]
mod tests {
    use super::*;

    #[test]
    fn test_protocol_new() {
        assert_eq!(
            Protocol::new(None, None, None).unwrap(),
            Protocol { calls: 48, warm_up: Duration::ZERO, formulas: Formulas::Handwritten },
        );
        assert_eq!(
            Protocol::new(Some("3"), Some("1.5"), Some("derived")).unwrap(),
            Protocol { calls: 3, warm_up: Duration::from_millis(1500), formulas: "derived".parse().unwrap() },
        );

        for (calls, warm_up, expected) in [
            ("0", "0", "`CALLS` must be positive"),
            ("many", "0", "invalid `CALLS`: invalid digit found in string"),
            ("1", "long", "invalid `WARM_UP`: invalid float literal"),
        ] {
            assert_eq!(Protocol::new(Some(calls), Some(warm_up), None).unwrap_err().to_string(), expected);
        }
        assert!(Protocol::new(None, Some("-1"), None).is_err());
    }

    #[test]
    fn test_read_inputs() {
        let directory = tempfile::tempdir().unwrap();
        let case = directory.path();
        let causal = Workload::for_target(Target::Sm100a, 256, 32, 8, 128).unwrap();
        let padded = causal.with_lengths(2).unwrap();
        for workload in [padded, causal] {
            let mut expected = Vec::new();
            for (index, (array, name)) in INPUTS.into_iter().enumerate() {
                let bytes = vec![index as u8; workload.size_bytes(array)];
                fs::write(case.join(format!("{name}.bin")), &bytes).unwrap();
                expected.push((array, bytes));
            }
            if workload == padded {
                let path = case.join("lengths.bin");
                fs::write(&path, [0u32.to_le_bytes(), 257u32.to_le_bytes()].concat()).unwrap();
                let error = read_inputs(case, &workload).unwrap_err();
                assert_eq!(error.to_string(), "the length 257 exceeds the 256 tokens of a sequence");

                let lengths = [0u32.to_le_bytes(), 256u32.to_le_bytes()].concat();
                fs::write(path, &lengths).unwrap();
                expected.push((Array::Length, lengths));
            }
            assert_eq!(read_inputs(case, &workload).unwrap(), expected);
        }

        let path = case.join("k.bin");
        fs::write(&path, [0; 2]).unwrap();
        let error = read_inputs(case, &causal).unwrap_err();
        assert_eq!(error.to_string(), format!("`{}` has 2 bytes instead of 524288", path.display()));
    }

    #[test]
    fn test_write_outputs() {
        let directory = tempfile::tempdir().unwrap();
        let workload = Workload::for_target(Target::Sm121, 256, 32, 8, 128).unwrap();
        let outputs = [32, 32, 8, 8].into_iter().enumerate().map(|(i, heads)| vec![i as u8; 256 * heads * 128 * 2]);
        write_outputs(directory.path(), &workload, outputs.collect()).unwrap();

        for (i, (name, heads)) in [("o", 8), ("dq", 8), ("dk", 2), ("dv", 2)].into_iter().enumerate() {
            let bytes = fs::read(directory.path().join(format!("native-{name}.bin"))).unwrap();
            assert_eq!(bytes, vec![i as u8; 256 * heads * 128 * 2]);
        }
    }

    #[test]
    fn test_parse_case() {
        assert_eq!(
            parse_case(Target::Sm100a, Path::new("/inputs/m4-c128-h32-8192")).unwrap(),
            Workload::for_target(Target::Sm100a, 8192, 32, 8, 128).unwrap(),
        );
        assert_eq!(
            parse_case(Target::Sm100a, Path::new("s4-m4-c128-h32-8192")).unwrap(),
            Workload::for_target(Target::Sm100a, 8192, 32, 8, 128).unwrap().with_lengths(4).unwrap(),
        );
        for name in ["m4-c128-h32", "4-m4-c128-h32-2048", "m0-c128-h32-2048", "m4-c128-h32-2048-1", "m4-h32-c128-2048"]
        {
            let expected = format!("`{name}` does not have the form `m4-c128-h32-2048` or `s4-m4-c128-h32-2048`");
            assert_eq!(parse_case(Target::Sm100a, Path::new(name)).unwrap_err().to_string(), expected);
        }
    }

    #[test]
    fn test_sample() {
        let workload = Workload::for_target(Target::Sm100a, 256, 32, 8, 128).unwrap();
        for (array, heads, expected) in
            [(Array::Output, 32, vec![0, 1, 2, 3, 28, 29, 30, 31]), (Array::KeyCotangent, 8, vec![0, 7])]
        {
            // Each value is the index of its token and head.
            let bytes = (0..256 * heads).flat_map(|index: u16| index.to_le_bytes().repeat(128)).collect::<Vec<_>>();
            let expected = (0..256)
                .flat_map(|token| expected.iter().map(move |head| token * heads + head))
                .flat_map(|index: u16| index.to_le_bytes().repeat(128))
                .collect::<Vec<_>>();
            assert_eq!(sample(&workload, array, &bytes), expected);
        }
    }

    #[test]
    #[ignore = "requires a B200 GPU or a DGX Spark and `ptxas`"]
    fn test_run_case_on_device() {
        let directory = tempfile::tempdir().unwrap();
        let case = directory.path().join("m4-c128-h32-256");
        fs::create_dir(&case).unwrap();
        let device = Device::new().unwrap();
        let workload = parse_case(device.target().unwrap(), &case).unwrap();
        for (array, name) in INPUTS {
            let bytes = synthetic(workload.size_bytes(array) / 2, 0);
            fs::write(case.join(format!("{name}.bin")), bytes).unwrap();
        }

        let protocol = Protocol { calls: 2, warm_up: Duration::ZERO, formulas: "derived".parse().unwrap() };
        run_case(&device, &case, &Assembler::from_env(), protocol).unwrap();
        for (name, heads) in [("o", 8), ("dq", 8), ("dk", 2), ("dv", 2)] {
            let bytes = fs::read(case.join(format!("native-{name}.bin"))).unwrap();
            assert_eq!(bytes.len(), 256 * heads * 128 * 2);
        }

        fs::write(case.join("k.bin"), [0; 2]).unwrap();
        let error = run_case(&device, &case, &Assembler::from_env(), protocol).unwrap_err();
        let expected = format!("`{}` has 2 bytes instead of 524288", case.join("k.bin").display());
        assert_eq!(error.to_string(), expected);
    }
}
