//! Profiles one resident Inkling 2 decoder step on a single XLA device.
//!
//! The experiment builds the prefix by advancing the same executable one token at a time. Each timed invocation
//! starts with the same resident parameters, token IDs, activity mask and cache. The host waits for all results
//! before dispatching another invocation. The report separates submission and waiting, and retains paired timings.
//! Transfers, compilation, prefix construction, warmup and comparison to a full sequence run outside that interval.

use std::collections::HashSet;
use std::error::Error;
use std::path::PathBuf;
use std::time::Instant;

use ryft_checkpoints::{CheckpointError, Importer, LeafHandler, SafetensorsCheckpoint, XlaLeafHandler};
use ryft_core::{
    Array as HostArray, ArrayType, DataType, MeshAxis, MeshAxisType, ParameterPath, Parameterized, Typed, bf16,
};
use ryft_experiments::inkling2::Inkling2Batch;
use ryft_models::FloatingExpertProjector;
use ryft_models::inkling2::{
    INKLING_2_MINI_CHECKPOINT_FILE, Inkling2Cache, Inkling2Configuration, Inkling2Decoder, Inkling2Importer,
    Inkling2Inputs, inkling_2_mini_manifest,
};
use ryft_xla::{
    Array, ArrayCompilationTracer, CompilationOptions, CompiledFunction, ExecutableFunction, Platform, Session,
};
use serde_json::{Value, json};

/// Usage text of this binary.
const USAGE: &str = "\
usage: inkling2_decode [options]
  --platform <auto|cpu|cuda>   XLA platform (default: auto)
  --mini <directory>           pinned Mini release with config.json and its safetensors file
  --configuration <file>       custom config.json (default: reduced configuration)
  --checkpoint <file>          custom safetensors file (default: reproducible random weights)
  --compute-type <bf16|f32>    floating expert projections and decoder computation (default: bf16)
  --batch-size <count>         independent rows (default: 1)
  --capacity <count>           cache slots per row (default: 16)
  --prefix-lengths <counts>    one length or a comma-separated length per row (default: 3)
  --shared-prefix <count>      leading tokens common to every row (default: 0)
  --seed <number>              seed for inputs and random weights (default: 0)
  --samples <count>            paired measurements after warmup (default: 16)
  --append-kernel              use the cuTile cache update (requires cutile and CUDA)
  --skip-reference             omit the full-sequence comparison on memory-limited Mini runs
  --memory-budget-mib <count>  budget for parameters and live cache storage in MiB (default: 65536)
  --estimate-only              report storage without opening weights or initializing XLA";

/// Parameters and state of one token step.
type StepInputs<P> = (Inkling2Decoder<P>, P, P, Inkling2Cache<P>);

/// Logits and all updated state of one token step.
type StepOutputs<P> = (P, Inkling2Cache<P>);

/// The executable accepts all weights and state at runtime.
type Step = ExecutableFunction<StepInputs<ArrayType>, StepOutputs<ArrayType>>;

/// Resident representation of the decoder and cache, computed before allocating any arrays.
struct Storage {
    /// Parameter paths of expert projections that can be rounded once on upload.
    bf16_projections: HashSet<ParameterPath>,

    /// Size of the uploaded parameters.
    weight_bytes: usize,

    /// Size of the full-precision decoder that random initialization creates on the host.
    master_bytes: usize,

    /// Size of one fixed-capacity cache including its convolution histories and lengths.
    cache_bytes: usize,
}

impl Storage {
    /// Accounts for one state per visit to a layer and one weight per physical parameter.
    fn new(configuration: &Inkling2Configuration, batch: usize, capacity: usize) -> Result<Self, Box<dyn Error>> {
        let mut bf16_projections = HashSet::new();
        let mut weight_bytes = 0usize;
        let mut master_bytes = 0usize;
        for (path, leaf) in Inkling2Decoder::specification(configuration).named_parameters() {
            let name = leaf.name();
            let elements = leaf.r#type().element_count()?.ok_or("expected static weights")?;
            let width = if configuration.compute_type() == DataType::BF16
                && (name.ends_with(".mlp.experts.w13_weight") || name.ends_with(".mlp.experts.w2_weight"))
            {
                bf16_projections.insert(path);
                2
            } else {
                4
            };
            weight_bytes = weight_bytes
                .checked_add(elements.checked_mul(width).ok_or("weight size overflow")?)
                .ok_or("weight size overflow")?;
            master_bytes = master_bytes
                .checked_add(elements.checked_mul(size_of::<f32>()).ok_or("weight size overflow")?)
                .ok_or("weight size overflow")?;
        }
        let width = if configuration.compute_type() == DataType::BF16 { 2 } else { 4 };
        let visits = configuration.layer_schedule().len();
        let channels = configuration.key_value_head_count() * configuration.head_size();
        let history = (configuration.convolution_width() - 1) * (channels + configuration.hidden_size());
        let row = capacity
            .checked_mul(channels)
            .and_then(|size| size.checked_add(history))
            .and_then(|size| size.checked_mul(2 * width * visits))
            .and_then(|size| size.checked_add(size_of::<i32>()))
            .ok_or("cache size overflow")?;
        let cache_bytes = batch.checked_mul(row).ok_or("cache size overflow")?;
        Ok(Self { bf16_projections, weight_bytes, master_bytes, cache_bytes })
    }

    /// Includes the ordinary comparison cache when testing the kernel. Random initialization materializes
    /// every master on the host before upload, whereas the importer streams masters from the checkpoint.
    fn budget_bytes(&self, append_kernel: bool, random: bool) -> u128 {
        let caches = if append_kernel { 3 } else { 2 };
        let host = if random { self.master_bytes } else { 0 };
        self.weight_bytes as u128 + caches * self.cache_bytes as u128 + host as u128
    }

    /// Uploads one leaf at a time. Both floating projections convert their weights to the compute type before
    /// contraction. Doing that here avoids keeping full-precision expert masters during inference.
    fn upload(
        &self,
        handler: &XlaLeafHandler<'_>,
        path: &ParameterPath,
        array: HostArray,
    ) -> Result<Array, CheckpointError> {
        let array = if self.bf16_projections.contains(path) {
            let bytes = array
                .storage_bytes()
                .as_chunks::<{ size_of::<f32>() }>()
                .0
                .iter()
                .flat_map(|&bytes| bf16::from_f32(f32::from_ne_bytes(bytes)).to_ne_bytes())
                .collect();
            let r#type = array.r#type().into_owned().with_data_type(DataType::BF16);
            // Release the decoded master before PJRT allocates any transfer staging for this leaf.
            drop(array);
            HostArray::new(r#type, bytes)?
        } else {
            array
        };
        let array = handler.deserialize(path, array)?;
        array
            .block_until_ready()
            .map_err(|error| CheckpointError::Leaf { path: path.to_string(), message: error.to_string() })?;
        Ok(array)
    }
}

/// Parses the value of one command line option.
fn parse<T: std::str::FromStr>(name: &str, value: Option<String>) -> Result<T, Box<dyn Error>> {
    let value = value.ok_or_else(|| format!("option `{name}` needs a value"))?;
    value.parse().map_err(|_| format!("invalid value `{value}` for option `{name}`").into())
}

/// Checks the schedule and broadcasts a single prefix length to every row.
fn prefixes(batch: usize, capacity: usize, lengths: &str, shared: usize) -> Result<Vec<usize>, Box<dyn Error>> {
    let mut lengths = lengths.split(',').map(str::parse).collect::<Result<Vec<usize>, _>>()?;
    if batch == 0 || capacity > i32::MAX as usize || (lengths.len() != 1 && lengths.len() != batch) {
        return Err("expected a positive batch, an i32 capacity and one prefix length or one per row".into());
    }
    if lengths.iter().any(|&length| shared > length || length >= capacity) {
        return Err("prefix lengths must include the shared prefix and leave room for another token".into());
    }
    lengths.resize(batch, lengths[0]);
    Ok(lengths)
}

/// Generates one reproducible sequence per row, through the token to be measured.
fn sequences(
    configuration: &Inkling2Configuration,
    lengths: &[usize],
    shared: usize,
    seed: u64,
) -> Result<Vec<Vec<i32>>, Box<dyn Error>> {
    let width = (lengths.iter().max().unwrap() + 1).max(2);
    let batch = Inkling2Batch::synthetic(configuration, lengths.len(), width, seed)?;
    let tokens = batch.inputs().tokens().elements::<i32>()?;
    let mut rows = tokens.chunks_exact(width).map(<[i32]>::to_vec).collect::<Vec<_>>();
    for row in rows.iter_mut().skip(1) {
        row[..shared].copy_from_slice(&tokens[..shared]);
    }
    Ok(rows)
}

/// Selects one token per row. Prefix construction masks rows that have reached their requested length.
fn step_inputs(
    rows: &[Vec<i32>],
    lengths: &[usize],
    position: Option<usize>,
) -> Result<(HostArray, HostArray), Box<dyn Error>> {
    let tokens = rows.iter().zip(lengths).map(|(row, &length)| row[position.unwrap_or(length)]).collect();
    let active = lengths.iter().map(|&length| position.is_none_or(|index| index < length)).collect();
    Ok((HostArray::matrix(rows.len(), 1, tokens)?, HostArray::matrix(rows.len(), 1, active)?))
}

/// Returns the logits of the final valid position of each row from a single full-sequence invocation.
fn reference(
    session: &Session,
    handler: &XlaLeafHandler<'_>,
    configuration: &Inkling2Configuration,
    decoder: &Inkling2Decoder<Array>,
    rows: &[Vec<i32>],
    lengths: &[usize],
) -> Result<Vec<f32>, Box<dyn Error>> {
    let batch = rows.len();
    let width = lengths.iter().max().unwrap() + 1;
    let inputs = Inkling2Inputs::new(
        HostArray::matrix(batch, width, rows.iter().flat_map(|row| row[..width].iter().copied()).collect())?,
        HostArray::matrix(batch, width, (0..batch * width).map(|index| (index % width) as i32).collect())?,
        HostArray::matrix(batch, width, vec![0i32; batch * width])?,
        HostArray::matrix(batch, width, lengths.iter().flat_map(|&end| (0..width).map(move |i| i <= end)).collect())?,
    );
    let inputs = inputs.try_map_named_parameters(|path, leaf| handler.deserialize(path, leaf))?;
    let arguments = (decoder.clone(), inputs);
    let projector = FloatingExpertProjector::new(configuration.compute_type());
    let function = CompiledFunction::<(Inkling2Decoder<ArrayType>, Inkling2Inputs<ArrayType>), ArrayType>::compile(
        |_, _, (decoder, inputs)| Ok(decoder.logits(configuration, &projector, &inputs)?),
        vec![],
        arguments.clone().map_parameters(|array| array.r#type().into_owned())?,
        session,
        CompilationOptions::new(handler.mesh().clone()),
    )?
    .into_executable();
    let output = function.execute_async(session, arguments).r#await()?.copy_to_host()?.elements::<f32>()?;
    let vocabulary = configuration.usable_vocabulary_size();
    let mut selected = Vec::with_capacity(batch * vocabulary);
    for (row, &length) in lengths.iter().enumerate() {
        let index = (row * width + length) * vocabulary;
        selected.extend_from_slice(&output[index..index + vocabulary]);
    }
    Ok(selected)
}

/// Compares the full vocabulary distributions of two rows at unit temperature. Both normalizers use the
/// largest logit in their own row to avoid overflow.
fn total_variation(actual: &[f32], expected: &[f32]) -> f64 {
    let probabilities = |row: &[f32]| {
        let largest = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let weights = row.iter().map(|&x| (f64::from(x) - f64::from(largest)).exp()).collect::<Vec<_>>();
        let sum = weights.iter().sum::<f64>();
        weights.into_iter().map(move |weight| weight / sum)
    };
    probabilities(actual).zip(probabilities(expected)).map(|(p, q)| (p - q).abs()).sum::<f64>() * 0.5
}

/// Compares all usable logits, including agreement on the greedy token chosen for each row.
fn comparison(actual: &[f32], expected: &[f32], vocabulary: usize) -> Result<Value, Box<dyn Error>> {
    if actual.len() != expected.len() || !actual.iter().chain(expected).all(|value| value.is_finite()) {
        return Err("logits differ in size or contain non-finite values".into());
    }
    let mut maximum = 0.0f64;
    let mut squared_error = 0.0f64;
    for (&value, &reference) in actual.iter().zip(expected) {
        let error = f64::from(value) - f64::from(reference);
        maximum = maximum.max(error.abs());
        squared_error += error * error;
    }
    let greedy = |row: &[f32]| (0..row.len()).rev().max_by(|&a, &b| row[a].total_cmp(&row[b])).unwrap();
    let mut matches = 0usize;
    let mut variation = 0.0f64;
    for (a, b) in actual.chunks_exact(vocabulary).zip(expected.chunks_exact(vocabulary)) {
        matches += usize::from(greedy(a) == greedy(b));
        variation = variation.max(total_variation(a, b));
    }
    Ok(json!({
        "max_absolute_error": maximum,
        "root_mean_square_error": (squared_error / actual.len() as f64).sqrt(),
        "max_total_variation": variation,
        "greedy_matches": matches,
    }))
}

/// Reports paired measurements and nearest-rank percentiles in the original units.
fn timings(samples: &[u64]) -> Value {
    let mut sorted = samples.to_vec();
    sorted.sort_unstable();
    let percentile = |p: usize| sorted[(p * sorted.len()).div_ceil(100) - 1];
    json!({"samples": samples, "p50": percentile(50), "p95": percentile(95), "p99": percentile(99)})
}

/// Compiles one shape. The implementation choice is static and the current lengths are resident arguments.
fn compile_step(
    session: &Session,
    configuration: &Inkling2Configuration,
    inputs: &StepInputs<Array>,
    options: CompilationOptions,
    append_kernel: bool,
) -> Result<Step, Box<dyn Error>> {
    #[cfg(feature = "cutile")]
    let options = if append_kernel {
        options.with_kernel_compiler_binding(ryft_experiments::inkling2_decode::binding(session.client())?)
    } else {
        options
    };
    let projector = FloatingExpertProjector::new(configuration.compute_type());
    let function = CompiledFunction::<StepInputs<ArrayType>, StepOutputs<ArrayType>>::compile(
        |_, _, (decoder, tokens, active, cache): StepInputs<ArrayCompilationTracer>| {
            if append_kernel {
                #[cfg(feature = "cutile")]
                return Ok(decoder.decode_step_with_append(
                    configuration,
                    &projector,
                    &tokens,
                    &active,
                    &cache,
                    ryft_experiments::inkling2_decode::append,
                )?);
                #[cfg(not(feature = "cutile"))]
                unreachable!("checked the feature before initializing XLA");
            }
            Ok(decoder.decode_step(configuration, &projector, &tokens, &active, &cache)?)
        },
        vec![],
        inputs.clone().map_parameters(|array| array.r#type().into_owned())?,
        session,
        options,
    )?;
    Ok(function.into_executable())
}

/// Times one executable from an immutable prefix. Only the warmup and final calls download logits, forming
/// two unambiguous markers around the series in a CUDA trace. The last call also returns its cache for validation.
fn measure(
    session: &Session,
    function: &Step,
    inputs: &StepInputs<Array>,
    vocabulary: usize,
    samples: usize,
    report: &mut Value,
) -> Result<(Vec<f32>, Inkling2Cache<Array>), Box<dyn Error>> {
    let (logits, state) = function.execute_async(session, inputs.clone()).r#await()?;
    let warm = logits.copy_to_host()?.elements::<f32>()?;
    if !warm.iter().all(|value| value.is_finite()) {
        return Err("the warmup produced non-finite logits".into());
    }
    drop((logits, state));

    // Reuse one resident state without donation. Time submission through the asynchronous API and then the
    // additional wait for all outputs, with one clock origin per pair.
    let mut dispatch = Vec::with_capacity(samples);
    let mut wait = Vec::with_capacity(samples);
    let mut total = Vec::with_capacity(samples);
    let mut offsets = Vec::with_capacity(samples);
    let mut result = None;
    session.clear_device_memory_statistics()?;
    eprintln!("starting {samples} resident calls after the warmup logits download");
    let origin = Instant::now();
    for sample in 0..samples {
        let arguments = inputs.clone();
        let start = Instant::now();
        let pending = function.execute_async(session, arguments);
        let submitted = start.elapsed();
        let output = pending.r#await()?;
        let ready = start.elapsed();
        offsets.push(start.duration_since(origin).as_nanos() as u64);
        dispatch.push(submitted.as_nanos() as u64);
        wait.push((ready - submitted).as_nanos() as u64);
        total.push(ready.as_nanos() as u64);
        if sample + 1 == samples {
            result = Some(output);
        }
    }
    let (logits, cache) = result.unwrap();
    let start = Instant::now();
    let logits = logits.copy_to_host()?;
    let transfer = start.elapsed();
    eprintln!("resident calls complete, downloaded {} bytes of logits", logits.storage_bytes().len());
    report["start_offsets_ns"] = json!(offsets);
    report["final_logits_copy_ns"] = json!(transfer.as_nanos() as u64);
    report["final_logits_bytes"] = json!(logits.storage_bytes().len());
    report["dispatch_ns"] = timings(&dispatch);
    report["wait_ns"] = timings(&wait);
    report["total_ns"] = timings(&total);
    if let Some((_, Some(memory))) = session.device_memory_statistics()?.first() {
        report["device_memory"] = json!({
            "bytes_in_use": memory.bytes_in_use,
            "peak_bytes_in_use": memory.peak_bytes_in_use,
            "bytes_limit": memory.bytes_limit,
        });
    }
    let actual = logits.elements::<f32>()?;
    report["warmup_comparison"] = comparison(&actual, &warm, vocabulary)?;
    Ok((actual, cache))
}

/// Runs one workload, writing progress to standard error and the report as one JSON object to standard output.
fn main() -> Result<(), Box<dyn Error>> {
    let mut platform = Platform::Auto;
    let mut configuration_file = None;
    let mut checkpoint = None;
    let mut mini = None;
    let mut compute_type = DataType::BF16;
    let mut batch = 1;
    let mut capacity = 16;
    let mut lengths = "3".to_string();
    let mut shared = 0;
    let mut seed = 0;
    let mut samples = 16;
    let mut append_kernel = false;
    let mut skip_reference = false;
    let mut memory_budget_mib = 65536usize;
    let mut estimate_only = false;
    let mut arguments = std::env::args().skip(1);
    while let Some(argument) = arguments.next() {
        match argument.as_str() {
            "--platform" => {
                platform = match parse::<String>(&argument, arguments.next())?.as_str() {
                    "auto" => Platform::Auto,
                    "cpu" => Platform::Cpu,
                    "cuda" => Platform::Cuda,
                    value => return Err(format!("unknown platform `{value}`").into()),
                };
            }
            "--configuration" => configuration_file = Some(parse::<PathBuf>(&argument, arguments.next())?),
            "--checkpoint" => checkpoint = Some(parse::<PathBuf>(&argument, arguments.next())?),
            "--mini" => mini = Some(parse::<PathBuf>(&argument, arguments.next())?),
            "--compute-type" => {
                compute_type = match parse::<String>(&argument, arguments.next())?.as_str() {
                    "bf16" => DataType::BF16,
                    "f32" => DataType::F32,
                    value => return Err(format!("unknown compute data type `{value}`").into()),
                };
            }
            "--batch-size" => batch = parse(&argument, arguments.next())?,
            "--capacity" => capacity = parse(&argument, arguments.next())?,
            "--prefix-lengths" => lengths = parse(&argument, arguments.next())?,
            "--shared-prefix" => shared = parse(&argument, arguments.next())?,
            "--seed" => seed = parse(&argument, arguments.next())?,
            "--samples" => samples = parse(&argument, arguments.next())?,
            "--append-kernel" => append_kernel = true,
            "--skip-reference" => skip_reference = true,
            "--memory-budget-mib" => memory_budget_mib = parse(&argument, arguments.next())?,
            "--estimate-only" => estimate_only = true,
            "--help" => {
                println!("{USAGE}");
                return Ok(());
            }
            argument => return Err(format!("unknown argument `{argument}`\n{USAGE}").into()),
        }
    }

    if samples == 0 {
        return Err("expected at least one timed sample".into());
    }
    if append_kernel && !estimate_only {
        if !cfg!(feature = "cutile") || platform != Platform::Cuda || compute_type != DataType::BF16 {
            return Err("option `--append-kernel` requires the cutile feature, CUDA and bf16".into());
        }
        let flags = std::env::var("XLA_FLAGS").unwrap_or_default();
        let command_buffer = flags.split_whitespace().rfind(|flag| flag.starts_with("--xla_gpu_enable_command_buffer"));
        if command_buffer != Some("--xla_gpu_enable_command_buffer=") {
            return Err("disable CUDA graph capture with `XLA_FLAGS=--xla_gpu_enable_command_buffer=`".into());
        }
    }
    if skip_reference && mini.is_none() {
        return Err("option `--skip-reference` is reserved for memory-limited Mini runs".into());
    }
    let configuration = if let Some(directory) = &mini {
        if configuration_file.is_some() || checkpoint.is_some() {
            return Err("option `--mini` supplies both the configuration and the checkpoint".into());
        }
        let configuration = Inkling2Configuration::inkling_2_mini();
        let released = Inkling2Configuration::from_json(&std::fs::read_to_string(directory.join("config.json"))?)?;
        if released.with_nvfp4_layer_count(configuration.nvfp4_layer_count()) != configuration {
            return Err("the release configuration does not match Inkling 2 Mini".into());
        }
        checkpoint = Some(directory.join(INKLING_2_MINI_CHECKPOINT_FILE));
        configuration
    } else if let Some(path) = &configuration_file {
        Inkling2Configuration::from_json(&std::fs::read_to_string(path)?)?
    } else {
        Inkling2Configuration::reduced()
    }
    .with_compute_type(compute_type);
    configuration.validate()?;
    let storage = Storage::new(&configuration, batch, capacity)?;
    let budget_bytes = storage.budget_bytes(append_kernel, checkpoint.is_none());
    if !estimate_only && budget_bytes > (memory_budget_mib as u128) << 20 {
        return Err(format!("parameters and caches require {budget_bytes} bytes, exceeding the memory budget").into());
    }
    let lengths = prefixes(batch, capacity, &lengths, shared)?;
    let mut report = json!({
        "configuration": configuration_file,
        "configuration_values": format!("{configuration:?}"),
        "checkpoint": checkpoint,
        "revision": mini.as_ref().map(|_| inkling_2_mini_manifest().revision().to_string()),
        "compute_type": compute_type.to_string(),
        "physical_layers": configuration.layer_count(),
        "layer_visits": configuration.layer_schedule().len(),
        "batch_size": batch, "capacity": capacity, "prefix_lengths": lengths, "shared_prefix": shared,
        "samples": samples, "skip_reference": skip_reference,
        "seed": seed, "append_kernel": append_kernel, "memory_budget_mib": memory_budget_mib,
        "weight_bytes": storage.weight_bytes, "cache_bytes": storage.cache_bytes,
        "budgeted_bytes": budget_bytes,
        "bf16_expert_projections": storage.bf16_projections.len(),
    });
    if estimate_only {
        println!("{report}");
        return Ok(());
    }
    let builder = Session::builder().platform(platform);
    #[cfg(feature = "cutile")]
    let builder = if append_kernel {
        // SAFETY: This private session only runs the decoder and the verified append compiled in this process.
        // All inputs remain live through completion. We own the device context and never capture a graph.
        let provider = unsafe { ryft_cuda::xla::runtime_provider() };
        builder.runtime_extensions(ryft_xla::RuntimeExtensions::new().with_provider(provider)?)
    } else {
        builder
    };
    let session = builder.build()?;
    let target = session.target()?;
    report["platform"] = json!(target.platform_name());
    report["platform_version"] = json!(target.platform_version());
    report["pjrt_version"] = json!(format!("{:?}", target.pjrt_version()));
    let mesh = session.mesh([MeshAxis::new("device", 1, MeshAxisType::Auto)?])?;
    report["devices"] = json!(target.mesh_device_kinds(&mesh)?);
    let handler = XlaLeafHandler::new(&session, mesh.clone());
    let start = Instant::now();
    let upload = |path: &ParameterPath, array| storage.upload(&handler, path, array);
    let decoder = if let Some(path) = &checkpoint {
        if mini.is_some() {
            inkling_2_mini_manifest().validate_file(INKLING_2_MINI_CHECKPOINT_FILE, path)?;
        }
        let checkpoint = SafetensorsCheckpoint::open(path)?;
        Inkling2Importer::new(configuration.clone()).import(&checkpoint, upload)?
    } else {
        Inkling2Decoder::random(&configuration, seed)?.try_map_named_parameters(upload)?
    };
    report["load_seconds"] = json!(start.elapsed().as_secs_f64());
    eprintln!("loaded weights in {:.3} s", start.elapsed().as_secs_f64());

    let rows = sequences(&configuration, &lengths, shared, seed)?;
    let cache = Inkling2Cache::zeros(&configuration, batch, capacity)?;
    let (tokens, active) = step_inputs(&rows, &lengths, None)?;
    report["step_tokens"] = json!(tokens.elements::<i32>()?);
    let (tokens, active, cache) =
        (tokens, active, cache).try_map_named_parameters(|path, leaf| handler.deserialize(path, leaf))?;
    let mut inputs = (decoder, tokens, active, cache);
    let start = Instant::now();
    let options = CompilationOptions::new(mesh);
    let function = compile_step(&session, &configuration, &inputs, options.clone(), append_kernel)?;
    report["compile_seconds"] = json!(start.elapsed().as_secs_f64());
    eprintln!("compiled step in {:.3} s", start.elapsed().as_secs_f64());

    let advance_prefix = |step: &Step, inputs: &mut StepInputs<Array>| -> Result<(), Box<dyn Error>> {
        for position in 0..*lengths.iter().max().unwrap() {
            let (tokens, active) = step_inputs(&rows, &lengths, Some(position))?
                .try_map_named_parameters(|path, leaf| handler.deserialize(path, leaf))?;
            let arguments = (inputs.0.clone(), tokens, active, inputs.3.clone());
            inputs.3 = step.execute_async(&session, arguments).r#await()?.1;
        }
        Ok(())
    };
    let start = Instant::now();
    advance_prefix(&function, &mut inputs)?;
    report["prefix_seconds"] = json!(start.elapsed().as_secs_f64());
    let vocabulary = configuration.usable_vocabulary_size();
    let (actual, cache) = measure(&session, &function, &inputs, vocabulary, samples, &mut report)?;
    let prefix = lengths.iter().map(|&length| length as i32).collect::<Vec<_>>();
    let next = cache.lengths().copy_to_host()?.elements::<i32>()?;
    if inputs.3.lengths().copy_to_host()?.elements::<i32>()? != prefix
        || next != prefix.iter().map(|length| length + 1).collect::<Vec<_>>()
    {
        return Err("the resident prefix changed or an active row did not advance exactly once".into());
    }
    report["next_lengths"] = json!(next);
    if append_kernel {
        // An incorrect write while building the prefix would contaminate both sides of a comparison that
        // starts from the same populated cache. Rebuild the ordinary prefix from empty storage instead.
        let ordinary = compile_step(&session, &configuration, &inputs, options, false)?;
        drop(inputs.3);
        inputs.3 = Inkling2Cache::zeros(&configuration, batch, capacity)?
            .try_map_named_parameters(|path, leaf| handler.deserialize(path, leaf))?;
        advance_prefix(&ordinary, &mut inputs)?;
        let (expected, expected_cache) =
            measure(&session, &ordinary, &inputs, vocabulary, samples, &mut report["ordinary"])?;
        report["ordinary_comparison"] = comparison(&actual, &expected, vocabulary)?;
        let mut differences = Vec::new();
        for ((path, output), reference) in cache.named_parameters().zip(expected_cache.parameters()) {
            let output = output.copy_to_host()?;
            let reference = reference.copy_to_host()?;
            if output.r#type() != reference.r#type() {
                return Err(format!("different cache types at `{path}`").into());
            }
            let bytes = output.storage_bytes().iter().zip(reference.storage_bytes());
            let mut mismatches = bytes.enumerate().filter(|(_, (x, y))| x != y);
            if let Some((offset, (actual, expected))) = mismatches.next() {
                differences.push(json!({
                    "path": path.to_string(), "first_byte": offset, "different_bytes": 1 + mismatches.count(),
                    "actual": actual, "expected": expected,
                }));
            }
        }
        report["ordinary_state_equal"] = json!(differences.is_empty());
        report["state_differences"] = json!(differences);
    }
    if !skip_reference {
        let expected = reference(&session, &handler, &configuration, &inputs.0, &rows, &lengths)?;
        report["reference_comparison"] = comparison(&actual, &expected, vocabulary)?;
    }
    println!("{report}");
    if append_kernel && report["ordinary_state_equal"] != true {
        return Err("the cuTile and ordinary steps produced different cache bytes".into());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;

    use super::*;

    #[test]
    fn test_storage_new() {
        let configuration = Inkling2Configuration::reduced();
        let storage = Storage::new(&configuration, 2, 16).unwrap();
        let cache = Inkling2Cache::zeros(&configuration, 2, 16).unwrap();
        assert_eq!(storage.cache_bytes, cache.parameters().map(|leaf| leaf.storage_bytes().len()).sum::<usize>());
        assert_eq!(storage.bf16_projections.len(), 2 * configuration.layer_count());
        let configuration = configuration.with_compute_type(DataType::F32);
        let f32_storage = Storage::new(&configuration, 2, 16).unwrap();
        assert!(f32_storage.bf16_projections.is_empty());
        let elements = configuration.layer_count()
            * configuration.expert_count()
            * 3
            * configuration.expert_size()
            * configuration.hidden_size();
        assert_eq!(f32_storage.weight_bytes, storage.weight_bytes + 2 * elements);
        assert_eq!(f32_storage.cache_bytes, 2 * storage.cache_bytes - 2 * size_of::<i32>());
        assert_eq!(storage.master_bytes, f32_storage.weight_bytes);
    }

    #[test]
    fn test_storage_budget_bytes() {
        let storage = Storage { bf16_projections: HashSet::new(), weight_bytes: 10, master_bytes: 18, cache_bytes: 2 };
        assert_eq!(storage.budget_bytes(false, false), 14);
        assert_eq!(storage.budget_bytes(true, false), 16);
        assert_eq!(storage.budget_bytes(true, true), 34);
    }

    #[test]
    fn test_prefixes() {
        assert_eq!(prefixes(2, 8, "0", 0).unwrap(), [0, 0]);
        assert_eq!(prefixes(2, 8, "2,7", 1).unwrap(), [2, 7]);
        assert_eq!(
            prefixes(2, 8, "0,1,2", 0).unwrap_err().to_string(),
            "expected a positive batch, an i32 capacity and one prefix length or one per row",
        );
        for (lengths, shared) in [("2,7", 3), ("2,8", 0)] {
            assert_eq!(
                prefixes(2, 8, lengths, shared).unwrap_err().to_string(),
                "prefix lengths must include the shared prefix and leave room for another token",
            );
        }
    }

    #[test]
    fn test_sequences() {
        let configuration = Inkling2Configuration::reduced();
        let independent = sequences(&configuration, &[2, 3], 0, 0).unwrap();
        let shared = sequences(&configuration, &[2, 3], 2, 0).unwrap();
        assert_eq!(shared[0], independent[0]);
        assert_eq!(&shared[1][..2], &independent[0][..2]);
        assert_eq!(&shared[1][2..], &independent[1][2..]);
    }

    #[test]
    fn test_step_inputs() {
        let rows = [vec![2, 3, 4], vec![5, 6, 7]];
        let (tokens, active) = step_inputs(&rows, &[1, 2], Some(1)).unwrap();
        assert_eq!(tokens.elements::<i32>().unwrap(), [3, 6]);
        assert_eq!(active.elements::<bool>().unwrap(), [false, true]);
        let (tokens, active) = step_inputs(&rows, &[1, 2], None).unwrap();
        assert_eq!(tokens.elements::<i32>().unwrap(), [3, 7]);
        assert_eq!(active.elements::<bool>().unwrap(), [true, true]);
    }

    #[test]
    fn test_total_variation() {
        assert_eq!(total_variation(&[0.0, 1.0], &[1000.0, 1001.0]), 0.0);
        assert_eq!(total_variation(&[0.0, 0.0], &[0.0, 1000.0]), 0.5);
    }

    #[test]
    fn test_comparison() {
        let result = comparison(&[0.0, 1.0, 2.0, 3.0], &[0.0, 1.0, 4.0, 3.0], 2).unwrap();
        assert_eq!(result["max_absolute_error"], 2.0);
        assert_eq!(result["root_mean_square_error"], 1.0);
        assert_eq!(result["greedy_matches"], 1);
        let variation = result["max_total_variation"].as_f64().unwrap();
        assert!((variation - 0.5f64.tanh()).abs() < 1e-12);
        assert_eq!(
            comparison(&[f32::NAN], &[0.0], 1).unwrap_err().to_string(),
            "logits differ in size or contain non-finite values",
        );
    }

    #[test]
    fn test_timings() {
        assert_eq!(timings(&[3, 2, 4, 1]), json!({"samples": [3, 2, 4, 1], "p50": 2, "p95": 4, "p99": 4}));
    }
}
